"""Stage 11 reporting: aggregation -> figures -> verification -> completion status -> MD / HTML / XLSX reports and an
updated Stage 00-11 copy of the complete research HTML report (the historical Stage 00-10 reports are not modified).

Every number in the reports is read from the tables produced by src/stage11/aggregate.py. Research-question answers
are generated from those numbers with fixed, pre-declared decision rules (stated next to each answer); interpretation
is kept separate from verified measurements, hypotheses and limitations.
"""
from __future__ import annotations

import base64
import csv
import html
import shutil

import numpy as np

from src.stage11.common import (ARCH_LABEL, ARCHS, CORRUPTIONS, DATASETS_, DS_LABEL, LOG11, OUT11, PROJECT_ROOT, R11,
                                load_json, now, rel, save_json)

HIST_HTML = PROJECT_ROOT / "results/stage10/PointCloud_Complete_Research_Report_Stage10.html"
NEW_HTML = R11 / "PointCloud_Complete_Research_Report_Stage00_11.html"
RESUME = ("ssh <SSH_HOST>; cd <REMOTE_PROJECT_ROOT>; "
          "tmux new-session -d -s <TMUX_SESSION> \"bash scripts/run_stage11.sh\"   "
          "# restart-safe; finished jobs are skipped")


def f2(x, d=2, s=100.0):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{s * x:.{d}f}"


def sgn(x, d=2, s=100.0):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{s * x:+.{d}f}"


def read_csv(name):
    p = R11 / "tables" / name
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []


# ------------------------------------------------------------------ completion status
def completion(agg, ver):
    state = load_json(LOG11 / "STATE.json", {})
    jobs = state.get("jobs", {})
    A, B, C, D = agg["A"], agg["B"], agg["C"], agg["D"]
    crit = {}
    crit["11A latency (head, fixed-input, end-to-end warm + cold) completed and verified"] = \
        all(A["status"].values()) and not any(x["status"] == "FAIL" for x in ver["checks"] if x["group"] == "timing")
    nb = sum(1 for m in B["manifest"] if m["valid"])
    crit[f"36/36 baseline seed combinations valid (have {nb})"] = nb == 36
    nlg = sum(1 for m in C["manifest"] if m["variant"] == "LG" and m["evaluated"])
    crit[f"36/36 primary LG-CPAR combinations valid (have {nlg})"] = nlg == 36
    nneu = sum(1 for m in C["manifest"] if m["variant"] == "NEUTRAL" and m["evaluated"])
    nd = sum(1 for m in D["manifest"] if m["status"] == "COMPLETED")
    crit[f"mandatory 11D corruption evaluations ({nd}/{len(D['manifest'])} conditions)"] = nd == len(D["manifest"]) and nd > 0
    crit["historical artifacts unchanged"] = not ver["integrity"]["changed"] and not ver["integrity"]["missing"]
    crit["mandatory tables generated"] = all((R11 / "tables" / n).exists() for n in TABLES)
    crit["independent verification passed (0 FAIL)"] = ver["counts"]["FAIL"] == 0
    done = all(crit.values())
    unfinished = []
    for jid in state.get("order", []):
        j = jobs[jid]
        if j["status"] not in ("COMPLETED", "SKIPPED_VALID_EXISTING") and jid != "REPORT":
            unfinished.append({"job": jid, "status": j["status"], "reason": j.get("failure") or
                               (", ".join(j["blocked_by"]) if j.get("blocked_by") else "not yet executed"),
                               "log": j.get("log"), "attempts": j.get("attempts")})
    return {"status": "STAGE11_COMPLETED" if done else "STAGE11_PARTIAL_COMPLETE", "criteria": crit,
            "neutral_controls_evaluated": nneu, "unfinished": unfinished, "resume": RESUME,
            "controller_counts": state.get("counts")}


TABLES = ["T11A_01_refinement_head_latency.csv", "T11A_02_fixed_input_latency.csv", "T11A_03_end_to_end_runtime.csv",
          "T11A_04_runtime_breakdown.csv", "T11A_05_memory_throughput.csv", "T11B_01_experiment_manifest.csv",
          "T11B_02_individual_seed_results.csv", "T11B_03_multiseed_validation.csv", "T11B_04_multiseed_heldout.csv",
          "T11B_05_per_class_stability.csv", "T11B_06_training_efficiency.csv", "T11C_01_backbone_feature_interfaces.csv",
          "T11C_02_experiment_manifest.csv", "T11C_03_cross_backbone_validation.csv", "T11C_04_cross_backbone_heldout.csv",
          "T11C_05_paired_improvements.csv", "T11C_06_classwise_improvements.csv", "T11C_07_switch_analysis.csv",
          "T11C_08_computational_overhead.csv", "T11C_09_neutral_prior_controls.csv", "T11D_01_corruption_manifest.csv",
          "T11D_02_corruption_results.csv", "T11D_03_robustness_summary.csv", "T11D_04_per_class_degradation.csv"]


# ------------------------------------------------------------------ research questions
def answers(agg):
    A, B, C, D = agg["A"], agg["B"], agg["C"], agg["D"]
    out = []

    def hrow(ds, m, n):
        r = [x for x in A["head"] if x["dataset"] == ds and x["method"] == m and x["candidates"] == n]
        return r[0] if r else None
    # RQ1
    t = []
    for ds in DATASETS_:
        parts = []
        for m in ("E1", "LG_CPAR"):
            for n in (4096, 65536):
                r = hrow(ds, m, n)
                if r:
                    parts.append(f"{m} {n:,} cand. {r['mean_ms']:.3f} ± {r['std_ms']:.3f} ms (P95 {r['p95_ms']:.3f})")
        fx = [x for x in A["fixed"] if x["dataset"] == ds and x["method"] in ("E0", "E1", "LG_CPAR")
              and x["target_block_voxels"] == 16384]
        parts += [f"fixed-input 16,384-voxel block {x['method']} {x['mean_ms']:.0f} ± {x['std_ms']:.0f} ms "
                  f"(input incl. support {x['input_voxels_with_support']:,})" for x in fx]
        e = [x for x in A["e2e"] if x["dataset"] == DS_LABEL[ds] and x["mode"] == "warm"]
        parts += [f"full scene warm {x['method']}/{x['context_scope']} {x['total_s_mean']:.1f} ± {x['total_s_sd'] or 0:.1f} s"
                  for x in e]
        if parts:
            t.append(f"{DS_LABEL[ds]}: " + "; ".join(parts) + ".")
    out.append(("1. Latency of E1 and LG-CPAR under standardized input sizes", t or ["11A not yet measured."],
                "verified measurement" if t else "pending"))
    # RQ2
    t = []
    for ds in DATASETS_:
        for n in (4096, 65536):
            lg, e3, e2 = hrow(ds, "LG_CPAR", n), hrow(ds, "E3_CPAR", n), hrow(ds, "E2", n)
            if lg and e3 and e2:
                t.append(f"{DS_LABEL[ds]}, {n:,} candidates: LG-CPAR {lg['mean_ms']:.3f} ms vs identical-architecture neutral "
                         f"prior E3-CPAR {e3['mean_ms']:.3f} ms (Δ {lg['mean_ms'] - e3['mean_ms']:+.3f} ms) and vs the "
                         f"unmodulated E2 head {e2['mean_ms']:.3f} ms (Δ {lg['mean_ms'] - e2['mean_ms']:+.3f} ms, "
                         f"{100 * (lg['mean_ms'] / e2['mean_ms'] - 1):+.1f} %); instrumented modulation part "
                         f"{lg.get('part_modulation_ms', float('nan')):.3f} ms; extra parameters "
                         f"{lg['modulator_parameters']:,} (modulator) on {lg['parameters']:,}.")
    out.append(("2. Computational overhead of the language-guided modulation", t or ["pending (11A)."],
                "verified measurement; the language prior itself is a frozen buffer (0 online LLM calls), so LG-CPAR and "
                "E3-CPAR have identical cost by construction - the overhead is that of the class-pair modulation" if t else "pending"))
    # RQ3
    t = []
    for ds in DATASETS_:
        rr = [r for r in read_csv("T11B_04_multiseed_heldout.csv") if r["dataset"] == DS_LABEL[ds] and r["mIoU_sd"]]
        if rr:
            rr.sort(key=lambda r: float(r["mIoU_sd"]))
            t.append(f"{DS_LABEL[ds]} held-out mIoU SD over seeds: " + ", ".join(
                f"{r['architecture']} {100 * float(r['mIoU_mean']):.2f} ± {100 * float(r['mIoU_sd']):.2f} "
                f"(range {100 * float(r['mIoU_range']):.2f} pp, n={r['n_seeds']})" for r in rr) +
                f". Most stable: {rr[0]['architecture']}; least stable: {rr[-1]['architecture']}.")
    out.append(("3. Stability of the six previous-work architectures across three seeds", t or ["11B incomplete."],
                "verified measurement (3 seeds: descriptive, not a significance test)" if t else "pending"))
    # RQ4-6
    cells = []
    for arch in ARCHS:
        for ds in DATASETS_:
            a = C["agg"].get((arch, ds, "heldout"))
            av = C["agg"].get((arch, ds, "validation"))
            if a and a["delta"]["n"]:
                cells.append((arch, ds, a, av))
    if cells:
        pos = [c for c in cells if c[2]["delta"]["mean"] > 0 and all(d > 0 for d in c[2]["deltas"])]
        neg = [c for c in cells if c[2]["delta"]["mean"] <= 0]
        ci_pos = [c for c in cells if c[2]["delta"]["ci95_lo"] is not None and c[2]["delta"]["ci95_lo"] > 0]
        t = [f"{len(pos)}/{len(cells)} backbone×dataset cells improve on held-out in every seed pair; "
             f"{len(ci_pos)}/{len(cells)} have a 95 % t-interval of the paired delta above 0; {len(neg)} cells have a mean "
             f"delta ≤ 0."]
        t += [f"{ARCH_LABEL[a]} / {DS_LABEL[d]}: held-out Δ {sgn(x['delta']['mean'])} ± {f2(x['delta']['sd'])} pp "
              f"(seeds: {', '.join(sgn(v) for v in x['deltas'])}); validation Δ "
              f"{sgn(y['delta']['mean']) if y and y['delta']['n'] else 'n/a'} pp; top-2 oracle headroom in the gate "
              f"{sgn(x['oracle_gain']['mean'])} pp" for a, d, x, y in cells]
        rule = ("decision rule: 'effective' for a cell = positive paired delta in all seeds on held-out; 'not shown' "
                "otherwise. With 3 seeds no significance claim is made.")
        out.append(("4. Is LG-CPAR effective across backbone architectures?", t, rule))
        best, worst = {}, {}
        for ds in DATASETS_:
            cc = [c for c in cells if c[1] == ds]
            if cc:
                best[ds] = max(cc, key=lambda c: c[2]["delta"]["mean"])
                worst[ds] = min(cc, key=lambda c: c[2]["delta"]["mean"])
        out.append(("5. Which backbone benefits most?", [f"{DS_LABEL[d]}: {ARCH_LABEL[c[0]]} "
                    f"(held-out Δ {sgn(c[2]['delta']['mean'])} ± {f2(c[2]['delta']['sd'])} pp)" for d, c in best.items()],
                    "ranking of mean paired held-out deltas (descriptive)"))
        out.append(("6. Which backbone benefits least or deteriorates?", [f"{DS_LABEL[d]}: {ARCH_LABEL[c[0]]} "
                    f"(held-out Δ {sgn(c[2]['delta']['mean'])} ± {f2(c[2]['delta']['sd'])} pp"
                    + ("; deterioration" if c[2]['delta']['mean'] < 0 else "") + ")" for d, c in worst.items()],
                    "ranking of mean paired held-out deltas (descriptive)"))
    else:
        out += [("4. Is LG-CPAR effective across backbone architectures?", ["11C incomplete."], "pending"),
                ("5. Which backbone benefits most?", ["11C incomplete."], "pending"),
                ("6. Which backbone benefits least or deteriorates?", ["11C incomplete."], "pending")]
    # RQ7
    t = []
    for ds in DATASETS_:
        clean = D["clean"].get(ds, {}).get("methods", {})
        if not clean:
            continue
        cd = clean["LG_CPAR"]["mIoU"] - clean["E0"]["mIoU"]
        segs = []
        for k in CORRUPTIONS:
            s = [x for x in D["summ"] if x["ds"] == ds and x["kind"] == k and x["level"] == "ALL"]
            lg = [x for x in s if x["method"] == "LG_CPAR"]
            e0 = [x for x in s if x["method"] == "E0"]
            if lg and e0:
                segs.append(f"{k}: LG−E0 {sgn(lg[0]['delta_vs_E0_mIoU_mean'])} pp (clean {sgn(cd)} pp), retention LG "
                            f"{lg[0]['relative_retention_pct_mean']:.1f} % vs E0 {e0[0]['relative_retention_pct_mean']:.1f} %")
        if segs:
            t.append(f"{DS_LABEL[ds]} (PointNet++ seed-42 family): " + "; ".join(segs) + ".")
    out.append(("7. Does LG-CPAR improve robustness to noise, missing points, reduced density and occlusion?",
                t or ["11D incomplete."],
                "rule: 'improves robustness' requires a larger LG−E0 gap under corruption than on clean data AND higher "
                "retention; a constant gap means the clean-data gain is preserved, not that robustness improved. "
                "Seed-42 family only; custom corruptions (not Robo3D)." if t else "pending"))
    # RQ8
    t = []
    for o in sorted({(r["backbone"], r["dataset"]) for r in C["ovh"] if r["variant"] == "LG"}):
        rr = [r for r in C["ovh"] if (r["backbone"], r["dataset"]) == o and r["variant"] == "LG"]
        arch = [a for a in ARCHS if ARCH_LABEL[a] == o[0]][0]
        rep = load_json(OUT11 / "caches" / arch / [d for d in DATASETS_ if DS_LABEL[d] == o[1]][0] / f"seed{rr[0]['seed']}"
                        / "EXTRACTION_REPORT.json", {})
        bp = rep.get("backbone", {}).get("n_parameters")
        hp = int(rr[0]["head_parameters_total"])
        t.append(f"{o[0]} / {o[1]}: head {hp:,} parameters (adapter {int(rr[0]['adapter_parameters']):,}, modulator "
                 f"{int(rr[0]['modulator_parameters']):,})" + (f" = {100 * hp / bp:.2f} % of the frozen backbone "
                                                                 f"({bp:,})" if bp else ""))
    out.append(("8. Does LG-CPAR preserve its parameter-efficiency advantage?", t or ["11C incomplete."],
                "verified counts; the per-backbone feature caches (extraction + semantic context) are the dominant "
                "non-parametric cost and are reported in T11C_08" if t else "pending"))
    # RQ9
    t = []
    for r in A["breakdown"]:
        if r.get("mode") == "warm" and r.get("total_direct_s_mean"):
            comp = {k: r.get(f"{k}_mean") or 0 for k in ("load_voxels_kdtree_s", "backbone_s", "gate_s", "context_s",
                                                          "head_s", "reconstruct_s")}
            top = sorted(comp.items(), key=lambda kv: -kv[1])[:2]
            t.append(f"{r['dataset']} {r['method']}/{r['context_scope']}: total {r['total_direct_s_mean']:.1f} s; largest "
                     + ", ".join(f"{k.replace('_s', '')} {v:.1f} s ({100 * v / r['total_direct_s_mean']:.0f} %)" for k, v in top))
    out.append(("9. Main computational bottlenecks", t or ["pending (11A end-to-end)."],
                "verified measurement (warm, mean of 5 runs)" if t else "pending"))
    # RQ10
    sup, hyp, lim = [], [], []
    if cells:
        pos = [c for c in cells if all(d > 0 for d in c[2]["deltas"])]
        allpos = len(pos) == len(cells)
        sup.append(f"LG-CPAR, applied unchanged (frozen operating point) to the frozen backbones, improves held-out mIoU in "
                   f"every seed pair for {len(pos)}/{len(cells)} backbone×dataset cells (T11C_05)"
                   + ("." if allpos else "; it is therefore not universally effective."))
        lmn = [r for r in C["ctrl"] if r["split"] == "heldout" and r["LG_minus_NEUTRAL_mean"] is not None]
        if lmn:
            ci0 = sum(1 for r in lmn if r["LG_minus_NEUTRAL_ci95_lo"] is not None and r["LG_minus_NEUTRAL_ci95_lo"] > 0)
            txt = (f"LG-CPAR minus the matched neutral-prior control (held-out, per-seed paired): mean differences from "
                   f"{min(100 * r['LG_minus_NEUTRAL_mean'] for r in lmn):+.2f} to "
                   f"{max(100 * r['LG_minus_NEUTRAL_mean'] for r in lmn):+.2f} pp; {ci0}/{len(lmn)} cells have a 95 % "
                   f"t-interval above 0.")
            if ci0 == 0:
                hyp.append(txt + " An independent benefit of the language prior is NOT established; the cross-backbone "
                           "gains are attributable to the refinement architecture (top-2 KEEP/SWITCH head with context).")
            else:
                hyp.append(txt + " Evidence for an independent prior contribution is limited to those cells (3 seeds).")
    if any(A["status"].values()):
        sup.append("Refinement-head latency is in the millisecond range for up to 65,536 candidates; the end-to-end cost "
                   "is dominated by the backbone and the context-feature computation (T11A_03/04).")
    sup.append("Multi-seed means ± SD (n=3) for the six previous-work baselines (T11B_00/04) can replace the single-seed "
               "Stage 10 numbers, described as reproducibility / training stability.")
    lim += ["Held-out scenes L002 / Lille2 were inspected in Stages 08-10; Stage 11 extends evaluation, it is not an "
            "untouched final test.",
            "Three seeds: SDs and t-intervals are descriptive; no significance claims.",
            "Corruptions are custom (not Robo3D) and evaluated on the PointNet++ seed-42 family only.",
            "Latency on one shared RTX 3090; contention (if any) is recorded per row (T11A_*).",
            "Non-PointNet++ backbones use their native coverage inference as the matched reference; the PointNet++ "
            "reference is the Stage 03 multipass_r2 protocol."]
    out.append(("10. Conclusions sufficiently supported for the conference paper",
                ["Supported: " + s for s in sup] + ["Hypothesis / not established: " + h for h in hyp] +
                ["Limitation: " + x for x in lim], "classification of evidence"))
    return out


# ------------------------------------------------------------------ writers
def md_table(rows, cols=None, maxrows=200):
    if not rows:
        return "_no data_\n"
    cols = cols or list(rows[0].keys())
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows[:maxrows]:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out) + "\n"


def fmt_rows(rows, pctcols=(), d=2):
    out = []
    for r in rows:
        q = {}
        for k, v in r.items():
            if k in pctcols and v not in ("", None):
                q[k] = f"{100 * float(v):.{d}f}"
            elif isinstance(v, str):
                try:
                    fv = float(v)
                    q[k] = f"{fv:.4g}" if not v.isdigit() else v
                except ValueError:
                    q[k] = v
            else:
                q[k] = v
        out.append(q)
    return out


def sections(agg, comp, ver, figs):
    """Ordered (title, markdown-ish blocks) used by both MD and HTML writers."""
    S = []
    S.append(("Status", [("p", f"**{comp['status']}** (generated {now()})."),
                         ("table", [{"criterion": k, "met": "yes" if v else "NO"} for k, v in comp["criteria"].items()]),
                         ("p", f"Neutral-prior controls evaluated: {comp['neutral_controls_evaluated']}/36. Controller "
                               f"job counts: {comp['controller_counts']} (REPORT itself is RUNNING while this report is "
                               f"written).")]))
    if comp["unfinished"]:
        S.append(("Unfinished experiments and resume command",
                  [("table", comp["unfinished"][:80]), ("p", f"Resume: `{comp['resume']}`"),
                   ("p", f"({len(comp['unfinished'])} unfinished job(s) in total; full list in manifests/STATE.json.)")]))
    S.append(("Protocol", [("p", "Frozen protocol: results/stage11/configs/STAGE11_PROTOCOL.json (sha256 recorded). "
                                 "XYZ-only; validation-only selection; held-out L002 / Lille2 were already inspected in "
                                 "Stages 08-10 (Stage 11 extends, not an untouched test); 0 online LLM calls; no new LLM "
                                 "priors (frozen Stage 07 banks); historical artifacts read-only (hash-verified).")]))
    S.append(("11B - Multi-seed previous-work baselines (held-out, mean ± sample SD over seeds 42/123/2027, %)",
              [("table", agg["B"]["main"]), ("p", "Validation counterpart:"), ("table", agg["B"]["main_validation"]),
               ("fig", "Fig11B_01_mIoU_mean_std"), ("fig", "Fig11B_04_seed_variability"),
               ("fig", "Fig11B_03_training_curves")]))
    S.append(("11C - Cross-backbone LG-CPAR (held-out; Delta = mean ± SD of per-seed paired differences, pp)",
              [("table", agg["C"]["main"]), ("p", "Validation counterpart:"), ("table", agg["C"]["main_validation"]),
               ("table", fmt_rows([{k: r[k] for k in ("backbone", "dataset", "split", "n_pairs", "LG_delta_mean",
                                                      "NEUTRAL_delta_mean", "LG_minus_NEUTRAL_mean", "LG_minus_NEUTRAL_sd")}
                                   for r in agg["C"]["ctrl"]],
                                  pctcols=("LG_delta_mean", "NEUTRAL_delta_mean", "LG_minus_NEUTRAL_mean", "LG_minus_NEUTRAL_sd"))),
               ("table", agg["C"]["iface"]),
               ("fig", "Fig11C_02_cross_backbone_delta_mIoU"), ("fig", "Fig11C_01_cross_backbone_mIoU"),
               ("fig", "Fig11C_04_top2_correctability"), ("fig", "Fig11C_03_accuracy_efficiency_tradeoff")]))
    S.append(("11D - Corruption robustness (PointNet++ seed-42 family; custom corruptions, not Robo3D)",
              [("table", [{"dataset": s["dataset"], "kind": s["kind"], "method": s["method"],
                           "mean corrupted mIoU %": f2(s["corrupted_mIoU_mean"]),
                           "worst-severity mIoU %": f2(s.get("worst_severity_corrupted_mIoU")),
                           "mean degradation pp": f"{s['abs_degradation_pp_mean']:.2f}",
                           "mean retention %": f"{s['relative_retention_pct_mean']:.2f}",
                           "LG/x - E0 pp": sgn(s.get("delta_vs_E0_mIoU_mean"))}
                          for s in agg["D"]["summ"] if s["level"] == "ALL"]),
               ("fig", "Fig11D_05_robustness_summary"), ("fig", "Fig11D_01_noise_robustness"),
               ("fig", "Fig11D_02_dropout_robustness"), ("fig", "Fig11D_03_density_robustness"),
               ("fig", "Fig11D_04_occlusion_robustness")]))
    S.append(("11A - Latency (RTX 3090, bf16; contention recorded per row)",
              [("table", [{k: r.get(k) for k in ("dataset", "method", "candidates", "mean_ms", "std_ms", "p50_ms",
                                                   "p95_ms", "throughput_points_per_s", "contention_foreign_apps")}
                          for r in agg["A"]["head"]]),
               ("table", [{k: r.get(k) for k in ("dataset", "method", "target_block_voxels", "input_voxels_with_support",
                                                   "mean_ms", "std_ms", "p95_ms", "contention_foreign_apps")}
                          for r in agg["A"]["fixed"]]),
               ("table", [{k: r.get(k) for k in ("dataset", "method", "context_scope", "mode", "n_runs", "total_s_mean",
                                                   "total_s_sd", "p95_s", "raw_points_per_s", "peak_gpu_GB_max",
                                                   "contention_foreign_apps_max", "online_llm_calls")}
                          for r in agg["A"]["e2e"]]),
               ("fig", "Fig11A_03_latency_scaling"), ("fig", "Fig11A_01_latency_comparison"),
               ("fig", "Fig11A_02_runtime_breakdown")]))
    S.append(("Research questions", [("rq", answers(agg))]))
    S.append(("Verification audit", [("p", f"PASS {ver['counts']['PASS']}, FAIL {ver['counts']['FAIL']}, PENDING "
                                          f"{ver['counts']['PENDING']} (details: audits/VERIFICATION.md / .json)."),
                                     ("table", [c for c in ver["checks"] if c["status"] != "PASS"][:60] or
                                      [{"result": "all executed checks passed"}])]))
    S.append(("Artifacts", [("p", "Tables: results/stage11/tables (T11A-T11D CSV). Figures: results/stage11/figures "
                                  "(PNG 600 dpi + PDF + SVG, plotted data in figures/data, MATLAB sources in "
                                  "figures/matlab - rendered with matplotlib; MATLAB is not installed). Paper-ready subset: "
                                  "results/stage11/paper_ready. Workbook: Stage11_Complete_Evaluation.xlsx.")]))
    return S


def write_md(S):
    lines = ["# Stage 11 - Extended evaluation, robustness and cross-backbone generalization of LG-CPAR", ""]
    for title, blocks in S:
        lines += [f"## {title}", ""]
        for kind, b in blocks:
            if kind == "p":
                lines += [b, ""]
            elif kind == "table":
                lines += [md_table(b), ""]
            elif kind == "fig":
                lines += [f"![{b}](figures/{b}.png)", ""]
            elif kind == "rq":
                for q, items, ev in b:
                    lines += [f"**{q}**  ", f"_Evidence: {ev}_", ""] + [f"- {x}" for x in items] + [""]
    # English report; STAGE11_COMPLETE_REPORT.md is the Vietnamese consolidated report (src/stage11/consolidate_text.py)
    (R11 / "STAGE11_COMPLETE_REPORT_EN.md").write_text("\n".join(lines), encoding="utf-8")


def html_table(rows):
    if not rows:
        return "<p class='muted'>no data</p>"
    cols = list(dict.fromkeys(k for r in rows for k in r))
    h = ["<div class='tbl-wrap static'><table class='data'><thead><tr>"] + [f"<th>{html.escape(str(c))}</th>" for c in cols] + \
        ["</tr></thead><tbody>"]
    for r in rows:
        h.append("<tr>" + "".join(f"<td>{html.escape(str(r.get(c, '')))}</td>" for c in cols) + "</tr>")
    h.append("</tbody></table></div>")
    return "".join(h)


def img64(name):
    p = R11 / "figures" / f"{name}_preview.png"
    if not p.exists():
        return f"<p class='muted'>figure {name} not available</p>"
    b = base64.b64encode(p.read_bytes()).decode()
    return (f"<figure><img alt='{name}' style='max-width:100%' src='data:image/png;base64,{b}'>"
            f"<figcaption>{name} (600 dpi PNG / PDF / SVG in results/stage11/figures)</figcaption></figure>")


def anchor(title):
    return "s11-" + "".join(ch if ch.isalnum() else "-" for ch in title.lower())[:60].strip("-")


def toc_html(S):
    return ("<nav class='toc'><strong>Contents</strong><ol>" +
            "".join(f"<li><a href='#{anchor(t)}'>{html.escape(t)}</a></li>" for t, _ in S) + "</ol></nav>")


def body_html(S, level=2):
    out = []
    for title, blocks in S:
        out.append(f"<h{level} id='{anchor(title)}'>{html.escape(title)}</h{level}>")
        for kind, b in blocks:
            if kind == "p":
                t = html.escape(b).replace("**", "")
                out.append(f"<p>{t}</p>")
            elif kind == "table":
                out.append(html_table(b))
            elif kind == "fig":
                out.append(img64(b))
            elif kind == "rq":
                for q, items, ev in b:
                    out.append(f"<h{level + 1}>{html.escape(q)}</h{level + 1}><p class='small muted'>Evidence: "
                               f"{html.escape(ev)}</p><ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in items) + "</ul>")
    return "\n".join(out)


CSS = ("body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:24px auto;max-width:1180px;color:#1b1f24;"
       "line-height:1.45;padding:0 16px}table{border-collapse:collapse;font-size:12px;margin:8px 0}"
       "th,td{border:1px solid #dfe3e8;padding:3px 6px;text-align:left}th{background:#f0f2f5}"
       ".tbl-wrap{overflow-x:auto}.muted{color:#5a636e}.small{font-size:12px}h2{border-bottom:1px solid #dfe3e8;"
       "padding-bottom:4px;margin-top:32px}figure{margin:12px 0}figcaption{font-size:11px;color:#5a636e}"
       ".toc{background:#f6f8fa;border:1px solid #dfe3e8;padding:8px 16px;font-size:13px}.toc ol{margin:4px 0}")


def write_html(S):
    doc = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Stage 11 complete report</title>"
           f"<style>{CSS}</style></head><body><h1>Stage 11 - Extended evaluation, robustness and cross-backbone "
           f"generalization of LG-CPAR</h1>{toc_html(S)}{body_html(S)}</body></html>")
    (R11 / "STAGE11_COMPLETE_REPORT.html").write_text(doc, encoding="utf-8")


def write_xlsx(S, comp):
    from openpyxl import Workbook
    from openpyxl.styles import Font
    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    ws.append(["Stage 11 complete evaluation workbook", comp["status"], now()])
    ws.append(["Every sheet is a CSV table from results/stage11/tables (fractions unless the column says pp / % / ms / s)."])
    for k, v in comp["criteria"].items():
        ws.append([k, "yes" if v else "NO"])
    ws["A1"].font = Font(bold=True)
    for p in sorted((R11 / "tables").glob("*.csv")):
        sh = wb.create_sheet(p.stem[:31])
        for i, row in enumerate(csv.reader(open(p, encoding="utf-8"))):
            conv = []
            for x in row:
                try:
                    conv.append(float(x) if i > 0 and x not in ("", "True", "False") and not x.isalpha() else x)
                except ValueError:
                    conv.append(x)
            sh.append(conv)
        for c in sh[1]:
            c.font = Font(bold=True)
        sh.freeze_panes = "A2"
    wb.save(R11 / "Stage11_Complete_Evaluation.xlsx")


def write_combined_html(S, comp):
    if not HIST_HTML.exists():
        return None
    s = HIST_HTML.read_text(encoding="utf-8")
    ok = comp["status"] == "STAGE11_COMPLETED"
    vn = ("<div class='callout " + ("ok" if ok else "warn") + "'><strong>Stage 11 (" + comp["status"] + ").</strong> "
          "Đánh giá mở rộng: độ trễ chuẩn hoá (11A), huấn luyện đa seed cho 6 baseline (11B), LG-CPAR trên 6 backbone "
          "(11C) và độ bền trước nhiễu/khuyết điểm (11D). Mọi số liệu dưới đây đọc trực tiếp từ results/stage11/tables; "
          "nội dung chi tiết bằng tiếng Anh. Báo cáo Stage 00-10 gốc được giữ nguyên.</div>")
    sec = (f"<section class=\"report-section\" id=\"s11x\"><h2>2b. Stage 11: đánh giá mở rộng, độ bền &amp; tổng quát "
           f"hoá đa backbone <small class=muted>· Stage 11 update</small></h2>{vn}{toc_html(S)}{body_html(S, level=3)}</section>")
    anchor = '<section class="report-section" id="s02">'
    nav_anchor = '<li><a href="#s02">'
    if anchor not in s or nav_anchor not in s:
        s = s.replace("</body>", sec + "</body>")
    else:
        s = s.replace(anchor, sec + anchor, 1)
        s = s.replace(nav_anchor, '<li><a href="#s11x">2b. Stage 11: đánh giá mở rộng</a></li>' + nav_anchor, 1)
    s = s.replace("<title>", "<title>[Stage 00-11] ", 1)
    NEW_HTML.write_text(s, encoding="utf-8")
    return NEW_HTML


def copy_logs():
    d = R11 / "logs"
    (d / "jobs").mkdir(parents=True, exist_ok=True)
    for p in (LOG11 / "CONTROLLER.log",):
        if p.exists():
            shutil.copy2(p, d / p.name)
    for p in (LOG11 / "jobs").glob("*.log"):
        lines = p.read_text(errors="replace").splitlines()
        keep = [x for x in lines if "Warning" not in x and "def backward" not in x and "custom_fwd" not in x]
        (d / "jobs" / p.name).write_text("\n".join(keep[:200] + (["..."] if len(keep) > 400 else []) + keep[-200:]),
                                         encoding="utf-8")
    m = R11 / "manifests"
    m.mkdir(parents=True, exist_ok=True)
    if (LOG11 / "STATE.json").exists():
        shutil.copy2(LOG11 / "STATE.json", m / "STATE.json")


def build_all(log=print):
    from src.stage11 import aggregate, figures, verify
    for d in ("manifests", "configs", "logs", "audits", "tables", "figures", "paper_ready"):
        (R11 / d).mkdir(parents=True, exist_ok=True)
    log("aggregating ...")
    agg = aggregate.build_all()
    log("figures ...")
    figs = figures.build_all(agg)
    log(f"figures: {figs}")
    log("verification ...")
    ver = verify.run(agg)
    comp = completion(agg, ver)
    copy_logs()
    S = sections(agg, comp, ver, figs)
    from src.stage11 import consolidate
    log("consolidation ...")
    C = consolidate.build(log, comp)
    i = next((k for k, (t, _) in enumerate(S) if t == "Research questions"), len(S))
    S[i:i] = consolidate.sections(C)
    write_md(S)
    write_html(S)
    write_xlsx(S, comp)
    nh = write_combined_html(S, comp)
    save_json(R11 / "STAGE11_STATUS.json", {**comp, "verification_counts": ver["counts"], "figures": figs,
                                             "combined_html": rel(nh) if nh else None, "created": now()})
    for p in R11.glob("tables/*00_main_table*.csv"):
        shutil.copy2(p, R11 / "paper_ready" / p.name)
    log(f"{comp['status']}: {comp['criteria']}")
    return comp
