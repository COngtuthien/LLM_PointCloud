"""Stage 11 final consolidation (CPU only; no training, no GPU, no LLM call; reads the finished tables only).

Called at the end of src.stage11.report.build_all (and runnable alone: python -m src.stage11.consolidate). It adds:

  tables/T11E_*.csv   previous-work comparison (all metrics, cost), historical LG-CPAR ablation (Stage 08, separate
                      protocol), per-seed and compact cross-backbone tables, independent-LLM-contribution statistics,
                      runtime / Full-vs-Selective context summary and equivalence status, robustness per severity,
                      corrected-vs-introduced errors, training / evaluation audit per run, verification-FAIL analysis.
  figures/FigS11_*    LLM contribution, class-wise deltas (one figure per dataset), Full vs Selective runtime,
                      model size / cost, accuracy-runtime trade-off, corrected vs introduced errors.
  audits/FIGURE_VALUE_CHECK.json   every new plotted value re-derived from its source table (+ checks of three
                      existing Stage 11 figures).
  extra report sections (returned to report.py) and the Vietnamese report, executive summary, paper
  recommendations and verification-failure analysis.

Statistics are descriptive / exploratory: 3 seeds per cell, one held-out scene per dataset (L002 / Lille2) shared by
all cells, so cells are not independent. Assumptions are written next to every interval.
"""
from __future__ import annotations

import csv
import json
import math

import numpy as np

from src.stage11.common import ARCH_LABEL, ARCHS, DATASETS_, DS_LABEL, LOG11, OUT11, PROJECT_ROOT, R11, load_json, now

TAB = R11 / "tables"
HIST = PROJECT_ROOT / "results/stage08/tables"
TQ = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
      11: 2.201, 17: 2.110, 23: 2.069, 35: 2.030}
TIE = 0.0005                       # |difference| < 0.05 pp counts as a tie (as in Stage 08 T14/T15/T16)
LBL = [ARCH_LABEL[a] for a in ARCHS]
DSL = [DS_LABEL[d] for d in DATASETS_]
SPLITS = ("validation", "heldout")
LLM_COST = {"source": "results/ugl_net_stage07_revised/API_COST_REPORT.md", "usd": 0.2488, "requests": 131,
            "note": "one-off offline generation + review of the frozen knowledge banks (Stage 07 Revised); "
                    "0 online LLM calls at inference (verified in 11A: online_llm_calls = 0)"}


# ------------------------------------------------------------------ helpers
def rd(name, base=TAB):
    p = base / name
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []


def fl(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def dsl(x):
    return DS_LABEL.get(x, x)


def stats(vals):
    v = np.asarray([x for x in vals if x is not None], np.float64)
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": None, "median": None, "sd": None, "lo": None, "hi": None, "dz": None,
                "W": 0, "T": 0, "L": 0}
    sd = float(v.std(ddof=1)) if n > 1 else None
    m = float(v.mean())
    h = TQ.get(n - 1, 1.96) * sd / math.sqrt(n) if sd else None
    return {"n": n, "mean": m, "median": float(np.median(v)), "sd": sd, "lo": m - h if h else None,
            "hi": m + h if h else None, "dz": (m / sd) if sd else None, "W": int((v > TIE).sum()),
            "T": int((np.abs(v) <= TIE).sum()), "L": int((v < -TIE).sum())}


def signflip_p(vals):
    """Exact two-sided sign-flip (randomisation) test of mean = 0 over the given cluster means."""
    v = np.asarray(vals, np.float64)
    n = len(v)
    if n == 0 or n > 16:
        return None
    obs = abs(v.mean())
    cnt = 0
    for k in range(2 ** n):
        s = np.array([1 if (k >> i) & 1 else -1 for i in range(n)])
        cnt += abs((s * v).mean()) >= obs - 1e-15
    return cnt / 2 ** n


def pp(x, d=2):
    return "n/a" if x is None else f"{100 * x:+.{d}f}"


def p2(x, d=2):
    return "n/a" if x is None else f"{100 * x:.{d}f}"


def pmsd(m, s, d=2, sc=100.0):
    if m is None:
        return "n/a"
    return f"{sc * m:.{d}f}" + (f" ± {sc * s:.{d}f}" if s is not None else "")


def wcsv(name, rows):
    from src.stage11.aggregate import write_csv
    return write_csv(name, rows)


def md(rows, cols=None):
    if not rows:
        return "_(no rows)_"
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")).replace("|", "/") for c in cols) + " |")
    return "\n".join(out)


# ------------------------------------------------------------------ data
def load():
    d = {k: rd(f) for k, f in {
        "B1": "T11B_01_experiment_manifest.csv", "B2": "T11B_02_individual_seed_results.csv",
        "B5": "T11B_05_per_class_stability.csv", "B6": "T11B_06_training_efficiency.csv",
        "C2": "T11C_02_experiment_manifest.csv", "C3": "T11C_03_cross_backbone_validation.csv",
        "C4": "T11C_04_cross_backbone_heldout.csv", "C5": "T11C_05_paired_improvements.csv",
        "C6": "T11C_06_classwise_improvements.csv", "C7": "T11C_07_switch_analysis.csv",
        "C8": "T11C_08_computational_overhead.csv", "C9": "T11C_09_neutral_prior_controls.csv",
        "D1": "T11D_01_corruption_manifest.csv", "D2": "T11D_02_corruption_results.csv",
        "D3": "T11D_03_robustness_summary.csv", "A1": "T11A_01_refinement_head_latency.csv",
        "A2": "T11A_02_fixed_input_latency.csv", "A3": "T11A_03_end_to_end_runtime.csv",
        "A4": "T11A_04_runtime_breakdown.csv", "A5": "T11A_05_memory_throughput.csv"}.items()}
    d["H7"] = rd("T07_mean_sd.csv", HIST)
    d["H14"] = rd("T14_static_vs_dynamic.csv", HIST)
    d["H15"] = rd("T15_rule_vs_gpt.csv", HIST)
    d["H16"] = rd("T16_paired_differences.csv", HIST)
    d["ver"] = load_json(R11 / "audits/VERIFICATION.json", {})
    d["state"] = load_json(LOG11 / "STATE.json", {})
    d["status"] = load_json(R11 / "STAGE11_STATUS.json", {})
    return d


def backbone_params(arch, ds):
    for s in (42, 123, 2027):
        for base in (OUT11 / "cross_backbone" / arch / ds / f"seed{s}" / "LG" / "evaluation",):
            e = load_json(base / "efficiency_metrics.json", {})
            bp = e.get("parameters", {}).get("backbone_frozen")
            if bp:
                return int(bp)
        rep = load_json(OUT11 / "caches" / arch / ds / f"seed{s}" / "EXTRACTION_REPORT.json", {})
        bp = rep.get("backbone", {}).get("n_parameters")
        if bp:
            return int(bp)
    return None


# ------------------------------------------------------------------ tables
def t_previous_work(d):
    rows = []
    eff = {(r["architecture"], dsl(r["dataset"])): r for r in d["B6"]}
    heads = {}
    for r in d["C8"]:
        if r["variant"] == "LG":
            heads[(r["backbone"], dsl(r["dataset"]))] = r
    for arch in ARCHS:
        for ds in DATASETS_:
            rr = [r for r in d["B2"] if r["architecture"] == ARCH_LABEL[arch] and dsl(r["dataset"]) == DS_LABEL[ds]]
            e = eff.get((ARCH_LABEL[arch], DS_LABEL[ds]), {})
            h = heads.get((ARCH_LABEL[arch], DS_LABEL[ds]), {})
            row = {"backbone": ARCH_LABEL[arch], "dataset": DS_LABEL[ds], "n_seeds": len(rr)}
            for sp in SPLITS:
                for m in ("mIoU", "OA", "mAcc", "macro_F1"):
                    s = stats([fl(r[f"{sp}_{m}"]) for r in rr])
                    row[f"{sp}_{m}"] = pmsd(s["mean"], s["sd"])
            row["backbone_parameters"] = backbone_params(arch, ds)
            row["LG_CPAR_trainable_parameters"] = h.get("head_parameters_total")
            row["training_hours_mean_sd"] = pmsd(fl(e.get("training_hours_mean")), fl(e.get("training_hours_sd")), 2, 1)
            row["best_epoch_per_seed"] = "/".join(e.get(f"best_epoch_seed{s}", "") for s in (42, 123, 2027))
            row["total_epochs_per_seed"] = "/".join(e.get(f"total_epochs_seed{s}", "") for s in (42, 123, 2027))
            row["peak_train_GPU_GB"] = pmsd(fl(e.get("peak_train_gpu_GB_mean")), fl(e.get("peak_train_gpu_GB_sd")), 2, 1)
            row["heldout_BASE_inference_s (shared GPU, not a benchmark)"] = pmsd(
                fl(e.get("heldout_inference_s_mean")), fl(e.get("heldout_inference_s_sd")), 1, 1)
            rows.append(row)
    wcsv("T11E_01_previous_work_comparison.csv", rows)
    return rows


HIST_MAIN = [("PointNet2_MSG", "Original PointNet++ MSG (single-pass coverage inference)"),
             ("E0", "E0 - matched backbone reference (PointNet++ multipass_r2)"),
             ("E1", "E1 - Context Refinement"), ("E2", "E2 - Uncertainty-Guided Refinement"),
             ("E3_CPAR", "E3-CPAR - Neutral Prior"), ("E4_Rule", "E4-Rule - Rule-Based Prior"),
             ("E4_LG_CPAR", "E4-LG - LG-CPAR (GPT knowledge bank)")]
HIST_SUPP = [("E1_gated", "E1 with inference gate (diagnostic)"), ("E2_CrossFit", "E2-CrossFit (1 seed)"),
             ("E5_Dynamic", "E5 - Dynamic CPAR (no prior)"), ("E6_Dynamic_Rule", "E6 - Dynamic CPAR + rule prior"),
             ("E6_Dynamic_LG", "E6 - Dynamic CPAR + LLM prior")]
HIST_PROTOCOL = ("Stage 08 historical protocol: ONE frozen PointNet++ MSG backbone (seed 42); refinement heads trained "
                 "with seeds 42/123/2027; validation-best checkpoints; held-out L002 / Lille2")


def t_historical(d):
    out = {}
    for name, lst in (("T11E_02_historical_ablation.csv", HIST_MAIN), ("T11E_03_historical_dynamic_supplementary.csv",
                                                                       HIST_SUPP)):
        rows = []
        for ds in DATASETS_:
            for m, lab in lst:
                r = [x for x in d["H7"] if x["dataset"] == ds and x["method"] == m]
                if not r:
                    continue
                r = r[0]
                rows.append({"dataset": DS_LABEL[ds], "method": lab, "n_head_seeds": r["n_seeds"],
                             "heldout_mIoU": pmsd(fl(r["mIoU_mean"]), fl(r["mIoU_sd"])),
                             "heldout_OA": pmsd(fl(r["OA_mean"]), fl(r["OA_sd"])),
                             "heldout_mAcc": pmsd(fl(r["mAcc_mean"]), fl(r["mAcc_sd"])),
                             "heldout_macro_F1": pmsd(fl(r["macro_F1_mean"]), fl(r["macro_F1_sd"])),
                             "validation_mIoU": pmsd(fl(r["val_mIoU_mean"]), fl(r["val_mIoU_sd"])),
                             "heldout_mIoU_mean": fl(r["mIoU_mean"]), "protocol": HIST_PROTOCOL})
        wcsv(name, rows)
        out[name] = rows
    return out[ "T11E_02_historical_ablation.csv"], out["T11E_03_historical_dynamic_supplementary.csv"]


def switch(d, bb, ds, seed, split, var):
    r = [x for x in d["C7"] if x["backbone"] == bb and dsl(x["dataset"]) == ds and x["seed"] == str(seed)
         and x["split"] == split and x["variant"] == var]
    return r[0] if r else {}


def t_cross_per_seed(d):
    rows = []
    for sp, src in (("heldout", d["C4"]), ("validation", d["C3"])):
        for r in src:
            ds = dsl(r["dataset"])
            lg, ne, ref = fl(r["LG_mIoU"]), fl(r["NEUTRAL_mIoU"]), fl(r["ref_mIoU"])
            swl = switch(d, r["backbone"], ds, r["seed"], sp, "LG")
            swn = switch(d, r["backbone"], ds, r["seed"], sp, "NEUTRAL")
            rows.append({"split": sp, "backbone": r["backbone"], "dataset": ds, "seed": int(r["seed"]),
                         "matched_baseline_mIoU": ref, "neutral_prior_mIoU": ne, "LG_CPAR_mIoU": lg,
                         "LG_minus_baseline": lg - ref, "LG_minus_neutral": lg - ne, "neutral_minus_baseline": ne - ref,
                         "baseline_OA": fl(r["ref_OA"]), "LG_OA": fl(r["LG_OA"]), "LG_delta_OA": fl(r["LG_delta_OA"]),
                         "LG_beneficial_raw": fl(swl.get("beneficial_raw")), "LG_harmful_raw": fl(swl.get("harmful_raw")),
                         "LG_net_corrected_raw": fl(swl.get("net_corrected_raw")),
                         "NEUTRAL_net_corrected_raw": fl(swn.get("net_corrected_raw")),
                         "LG_switch_precision": fl(swl.get("switch_precision"))})
    rows.sort(key=lambda x: (x["split"] != "heldout", DSL.index(x["dataset"]), LBL.index(x["backbone"]), x["seed"]))
    wcsv("T11E_04_cross_backbone_per_seed.csv", rows)
    return rows


def t_cross_compact(per_seed):
    rows = []
    for sp in ("heldout", "validation"):
        for ds in DSL:
            for bb in LBL:
                rr = [r for r in per_seed if r["split"] == sp and r["dataset"] == ds and r["backbone"] == bb]
                if not rr:
                    continue
                b, n, l_ = (stats([r[k] for r in rr]) for k in ("matched_baseline_mIoU", "neutral_prior_mIoU",
                                                                 "LG_CPAR_mIoU"))
                dl, dn = stats([r["LG_minus_baseline"] for r in rr]), stats([r["LG_minus_neutral"] for r in rr])
                oa = stats([r["LG_delta_OA"] for r in rr])
                net = stats([r["LG_net_corrected_raw"] for r in rr])
                rows.append({"split": sp, "dataset": ds, "backbone": bb, "n_seeds": len(rr),
                             "matched_baseline": pmsd(b["mean"], b["sd"]), "neutral_prior": pmsd(n["mean"], n["sd"]),
                             "LG_CPAR": pmsd(l_["mean"], l_["sd"]),
                             "LG_minus_baseline_pp": f"{pp(dl['mean'])} ± {p2(dl['sd'])}",
                             "LG_vs_baseline_W/T/L": f"{dl['W']}/{dl['T']}/{dl['L']}",
                             "LG_minus_neutral_pp": f"{pp(dn['mean'])} ± {p2(dn['sd'])}",
                             "LG_vs_neutral_W/T/L": f"{dn['W']}/{dn['T']}/{dn['L']}",
                             "delta_OA_pp": pp(oa["mean"]),
                             "net_corrected_raw_points_mean": None if net["mean"] is None else int(round(net["mean"])),
                             "seeds_with_negative_net_correction": sum(1 for r in rr if (r["LG_net_corrected_raw"] or 0) < 0),
                             "_dl": dl["mean"], "_dn": dn["mean"]})
    wcsv("T11E_05_cross_backbone_compact.csv", [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    return rows


def t_llm(d, per_seed):
    rows = []
    for sp in ("heldout", "validation"):
        cells = {}
        for ds in DSL:
            for bb in LBL:
                rr = [r for r in per_seed if r["split"] == sp and r["dataset"] == ds and r["backbone"] == bb]
                if not rr:
                    continue
                s = stats([r["LG_minus_neutral"] for r in rr])
                tot = stats([r["LG_minus_baseline"] for r in rr])["mean"]
                cells[(ds, bb)] = s
                rows.append({"protocol": "Stage 11 (independent backbone seeds)", "split": sp, "scope": "cell",
                             "dataset": ds, "backbone": bb, "n": s["n"], "mean_pp": pp(s["mean"], 3),
                             "median_pp": pp(s["median"], 3), "sd_pp": p2(s["sd"], 3),
                             "effect_size_dz": None if s["dz"] is None else round(s["dz"], 2),
                             "ci95_pp": f"[{pp(s['lo'], 3)}, {pp(s['hi'], 3)}]", "W/T/L": f"{s['W']}/{s['T']}/{s['L']}",
                             "share_of_LG_gain_attributable_to_prior": None if not tot else round(s["mean"] / tot, 3),
                             "assumption": "t-interval over 3 per-seed paired differences (df = 2); seeds treated as "
                                           "independent replicates; descriptive"})
        for ds in DSL + ["both"]:
            keys = [k for k in cells if ds == "both" or k[0] == ds]
            allv = [r["LG_minus_neutral"] for r in per_seed if r["split"] == sp and (ds == "both" or r["dataset"] == ds)]
            sp_ = stats(allv)
            cm = [cells[k]["mean"] for k in keys]
            sc = stats(cm)
            rows.append({"protocol": "Stage 11 (independent backbone seeds)", "split": sp, "scope": "pooled pairs",
                         "dataset": ds, "backbone": "all", "n": sp_["n"], "mean_pp": pp(sp_["mean"], 3),
                         "median_pp": pp(sp_["median"], 3), "sd_pp": p2(sp_["sd"], 3),
                         "effect_size_dz": None if sp_["dz"] is None else round(sp_["dz"], 2),
                         "ci95_pp": f"[{pp(sp_['lo'], 3)}, {pp(sp_['hi'], 3)}]", "W/T/L": f"{sp_['W']}/{sp_['T']}/{sp_['L']}",
                         "assumption": "naive t-interval treating every (backbone, seed) pair as independent - "
                                       "ANTI-CONSERVATIVE: all pairs share the same held-out scene and dataset"})
            rows.append({"protocol": "Stage 11 (independent backbone seeds)", "split": sp, "scope": "cluster means",
                         "dataset": ds, "backbone": "all", "n": sc["n"], "mean_pp": pp(sc["mean"], 3),
                         "median_pp": pp(sc["median"], 3), "sd_pp": p2(sc["sd"], 3),
                         "effect_size_dz": None if sc["dz"] is None else round(sc["dz"], 2),
                         "ci95_pp": f"[{pp(sc['lo'], 3)}, {pp(sc['hi'], 3)}]", "W/T/L": f"{sc['W']}/{sc['T']}/{sc['L']}",
                         "sign_flip_p_two_sided": signflip_p(cm),
                         "assumption": "one mean per backbone x dataset cell (seeds averaged); t-interval and exact "
                                       "sign-flip test over cells; cells still share scenes -> exploratory"})
    for r in d["H15"]:
        if r["family"] != "static":
            continue
        rows.append({"protocol": "Stage 08 historical (one PointNet++ backbone, 3 head seeds)",
                     "split": "heldout" if r["split"] == "held-out" else r["split"], "scope": "LG - Rule prior",
                     "dataset": dsl(r["dataset"]), "backbone": "PointNet++ MSG", "n": 3,
                     "mean_pp": f"{fl(r['LG_minus_Rule_pp_mean']):+.3f}", "sd_pp": f"{fl(r['LG_minus_Rule_pp_sd']):.3f}",
                     "W/T/L": r["W/T/L_vs_Rule"], "per_seed_pp": r["per_seed"],
                     "assumption": "historical T15 (static family); head seeds only, same backbone"})
        rows.append({"protocol": "Stage 08 historical (one PointNet++ backbone, 3 head seeds)",
                     "split": "heldout" if r["split"] == "held-out" else r["split"], "scope": "LG - Neutral prior",
                     "dataset": dsl(r["dataset"]), "backbone": "PointNet++ MSG", "n": 3,
                     "mean_pp": f"{fl(r['LG_minus_Neutral_pp_mean']):+.3f}",
                     "assumption": "historical T15 (static family); head seeds only, same backbone"})
    wcsv("T11E_06_llm_contribution.csv", rows)
    return rows


def t_llm_classwise(d):
    rows = []
    idx = {}
    for r in d["C6"]:
        idx[(r["backbone"], dsl(r["dataset"]), r["split"], r["variant"], r["class"])] = r
    for (bb, ds, sp, var, cl), r in idx.items():
        if var != "LG" or sp != "heldout":
            continue
        n = idx.get((bb, ds, sp, "NEUTRAL", cl))
        if not n:
            continue
        diffs = [fl(r[f"delta_seed{s}"]) - fl(n[f"delta_seed{s}"]) for s in (42, 123, 2027)
                 if fl(r.get(f"delta_seed{s}")) is not None and fl(n.get(f"delta_seed{s}")) is not None]
        s = stats(diffs)
        rows.append({"dataset": ds, "class": cl, "backbone": bb, "LG_delta_IoU_pp": pp(fl(r["delta_IoU_mean"])),
                     "NEUTRAL_delta_IoU_pp": pp(fl(n["delta_IoU_mean"])), "LG_minus_NEUTRAL_IoU_pp": pp(s["mean"]),
                     "W/T/L": f"{s['W']}/{s['T']}/{s['L']}", "_d": s["mean"], "_lg": fl(r["delta_IoU_mean"])})
    rows.sort(key=lambda x: (DSL.index(x["dataset"]), x["class"], LBL.index(x["backbone"])))
    summ = []
    for ds in DSL:
        for cl in dict.fromkeys(r["class"] for r in rows if r["dataset"] == ds):
            rr = [r for r in rows if r["dataset"] == ds and r["class"] == cl]
            s = stats([r["_d"] for r in rr])
            sl = stats([r["_lg"] for r in rr])
            summ.append({"dataset": ds, "class": cl, "backbones": len(rr),
                         "LG_delta_IoU_pp_mean_over_backbones": pp(sl["mean"]),
                         "LG_minus_NEUTRAL_IoU_pp_mean_over_backbones": pp(s["mean"]),
                         "backbones_LG_better/tied/worse_than_NEUTRAL": f"{s['W']}/{s['T']}/{s['L']}",
                         "_d": s["mean"], "_lg": sl["mean"]})
    wcsv("T11E_07_llm_contribution_per_class.csv", [{k: v for k, v in r.items() if not k.startswith("_")}
                                                     for r in rows + summ])
    return rows, summ


def t_runtime(d):
    rows = []
    get = lambda ds, m, sc, mode: next((r for r in d["A3"] if r["dataset"] == ds and r["method"] == m and
                                        r["context_scope"] == sc and r["mode"] == mode), None)
    bk = lambda ds, m, sc, mode: next((r for r in d["A4"] if r["dataset"] == ds and r["method"] == m and
                                       r["context_scope"] == sc and r["mode"] == mode), None)
    for ds in DSL:
        for mode in ("warm", "cold"):
            e0 = get(ds, "E0", "all", mode)
            full = get(ds, "LG_CPAR", "all", mode)
            sel = get(ds, "LG_CPAR", "gated", mode)
            for m, sc, lab in (("E0", "all", "E0 backbone reference"), ("E1", "all", "E1 Context Refinement"),
                               ("E3_CPAR", "all", "E3-CPAR Neutral Prior (full context)"),
                               ("LG_CPAR", "all", "LG-CPAR Full Context"), ("LG_CPAR", "gated", "LG-CPAR Selective Context")):
                r = get(ds, m, sc, mode)
                if not r:
                    continue
                t = fl(r["total_s_mean"])
                b = bk(ds, m, sc, "warm") if mode == "warm" else None
                rows.append({"dataset": ds, "mode": mode, "method": lab, "n_runs": r["n_runs"],
                             "total_s": pmsd(t, fl(r["total_s_sd"]), 2, 1), "total_s_mean": t,
                             "overhead_vs_E0_s": None if not e0 else round(t - fl(e0["total_s_mean"]), 2),
                             "overhead_vs_E0_pct": None if not e0 else round(100 * (t / fl(e0["total_s_mean"]) - 1), 1),
                             "reduction_vs_LG_full_pct": None if not full or m != "LG_CPAR" or sc != "gated" else
                             round(100 * (1 - t / fl(full["total_s_mean"])), 1),
                             "speedup_vs_LG_full_x": None if not full or m != "LG_CPAR" or sc != "gated" else
                             round(fl(full["total_s_mean"]) / t, 2),
                             "context_rows": r.get("context_rows"), "candidates": r.get("candidates"),
                             "backbone_s": None if not b else round(fl(b["backbone_s_mean"]), 2),
                             "context_s": None if not b else round(fl(b["context_s_mean"]), 2),
                             "head_s": None if not b else round(fl(b["head_s_mean"]), 3),
                             "peak_gpu_GB": round(fl(r["peak_gpu_GB_max"]), 2), "raw_points_per_s": round(fl(r["raw_points_per_s"])),
                             "foreign_gpu_apps_max": r["contention_foreign_apps_max"],
                             "online_llm_calls": r["online_llm_calls"]})
            _ = sel
    rows.append({"dataset": "both", "mode": "offline", "method": "LLM knowledge-bank generation (one-off, Stage 07 Revised)",
                 "total_s": "n/a", "note": f"USD {LLM_COST['usd']} for {LLM_COST['requests']} requests; "
                                           f"{LLM_COST['note']}; source {LLM_COST['source']}"})
    wcsv("T11E_08_runtime_summary.csv", rows)
    return rows


def t_selective():
    rows = [
        {"item": "Selected voxel indices", "status": "identical by construction (code), NOT empirically compared",
         "evidence": "src/stage11/pipeline.py run(): the 5 % scene-wise lowest-margin gate (sel05) is computed from "
                     "the backbone output BEFORE the context step, by the same code in both scopes; requires a "
                     "deterministic backbone pass (PointNet++ multipass_r2 caches were bit-identical across runs)."},
        {"item": "Context descriptors", "status": "expected identical (same row-wise functions), NOT verified",
         "evidence": "src/stage11/context.py: 'gated' calls geometry_scene/semantic_scene with centres = gated rows: "
                     "same KD-tree (whole scene), same k, same column features (computed on all voxels, indexed); "
                     "chunk composition differs from the 'all' path, so floating-point equality is plausible but "
                     "was never tested; tests/stage11 contain no all-vs-gated test."},
        {"item": "Context normalisation", "status": "identical by construction",
         "evidence": "z-score buffers ctx_mean / ctx_std (and struct_mean / struct_std) are frozen in the trained head "
                     "(src/models/ugl_net.py register_buffer); no statistic is recomputed from the evaluated rows."},
        {"item": "Refinement scores P(SWITCH)", "status": "NOT measured",
         "evidence": "the end-to-end runs (src/stage11/latency.py full_scene_warm / cold) discard the predictions "
                     "(`comp, _ = full_run(...)`); no score comparison was stored."},
        {"item": "Final point predictions", "status": "NOT measured", "evidence": "as above: raw predictions discarded."},
        {"item": "mIoU / OA of Selective Context", "status": "NOT measured",
         "evidence": "no accuracy evaluation used context_scope = 'gated' (11C/11D and all head evaluations use full "
                     "context); the docstring claim 'output-identical for the candidates' is a design statement, "
                     "not a verified result."},
        {"item": "Runtime", "status": "measured (11A, exclusive GPU, 5 warm + 3 cold runs)",
         "evidence": "T11A_03 / T11A_04, T11E_08."}]
    wcsv("T11E_09_selective_context_equivalence_status.csv", rows)
    return rows


def t_robust(d):
    man = {}
    for r in d["D1"]:
        man.setdefault((r["dataset"], r["kind"], r["level"]), []).append(r)
    rows = []
    groups = {}
    for r in d["D2"]:
        groups.setdefault((r["dataset"], r["kind"], r["level"], r["method"]), []).append(r)
    e0 = {}
    for (ds, k, lv, m), rr in groups.items():
        if m == "E0":
            e0[(ds, k, lv)] = {r["corruption_seed"]: fl(r["corrupted_mIoU"]) for r in rr}
    for (ds, k, lv, m), rr in sorted(groups.items(), key=lambda x: (DSL.index(x[0][0]), x[0][1], float(x[0][2]),
                                                                    ["E0", "E1", "E2", "E3_CPAR", "LG_CPAR"].index(x[0][3]))):
        mi = stats([fl(r["corrupted_mIoU"]) for r in rr])
        oa = stats([fl(r["corrupted_OA"]) for r in rr])
        dg = stats([fl(r["abs_degradation_pp"]) / 100 for r in rr])
        dv = stats([fl(r["corrupted_mIoU"]) - e0[(ds, k, lv)].get(r["corruption_seed"]) for r in rr
                    if e0.get((ds, k, lv), {}).get(r["corruption_seed"]) is not None])
        mm = man.get((ds, k, lv), [])
        real = [fl(x["realised_sigma_m"]) if k == "noise" else fl(x["realised_removed_fraction"]) for x in mm]
        real = [x for x in real if x is not None]
        rows.append({"dataset": ds, "kind": k, "target_level": lv, "method": m, "n_corruption_seeds": len(rr),
                     "clean_mIoU": p2(fl(rr[0]["clean_mIoU"])), "corrupted_mIoU": pmsd(mi["mean"], mi["sd"]),
                     "corrupted_OA": pmsd(oa["mean"], oa["sd"]),
                     "delta_vs_corrupted_baseline_pp": f"{pp(dv['mean'])} ± {p2(dv['sd'])}",
                     "degradation_vs_clean_pp": f"{p2(dg['mean'])} ± {p2(dg['sd'])}",
                     "realised_severity_mean": None if not real else round(float(np.mean(real)), 5),
                     "realised_differs_from_target": None if not real else
                     abs(float(np.mean(real)) - float(lv)) > 0.01 * float(lv) + 1e-9,
                     "realised_severity_note": "" if not real else ("realised removed fraction" if k != "noise"
                                                                     else "realised sigma (m)"),
                     "_dv": dv["mean"], "_mi": mi["mean"]})
    wcsv("T11E_10_robustness_per_severity.csv", [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    return rows


def t_errors(d):
    rows = []
    for sp in SPLITS:
        for var in ("LG", "NEUTRAL"):
            for ds in DSL:
                for bb in LBL:
                    rr = [r for r in d["C7"] if r["split"] == sp and r["variant"] == var and dsl(r["dataset"]) == ds
                          and r["backbone"] == bb]
                    if not rr:
                        continue
                    g = lambda k: stats([fl(r[k]) for r in rr])
                    b, h, n, pr = g("beneficial_raw"), g("harmful_raw"), g("net_corrected_raw"), g("switch_precision")
                    rows.append({"split": sp, "variant": var, "dataset": ds, "backbone": bb, "n_seeds": len(rr),
                                 "corrected_raw_points_mean": int(round(b["mean"])), "corrected_sd": int(round(b["sd"] or 0)),
                                 "newly_introduced_errors_raw_mean": int(round(h["mean"])),
                                 "introduced_sd": int(round(h["sd"] or 0)), "net_corrected_raw_mean": int(round(n["mean"])),
                                 "seeds_net_negative": sum(1 for r in rr if fl(r["net_corrected_raw"]) < 0),
                                 "switch_precision_mean": round(pr["mean"], 4),
                                 "_b": b["mean"], "_bs": b["sd"], "_h": h["mean"], "_hs": h["sd"], "_n": n["mean"]})
    wcsv("T11E_11_corrected_vs_introduced_errors.csv", [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    return rows


def t_run_audit(d):
    eff = {(r["architecture"], dsl(r["dataset"])): r for r in d["B6"]}
    c2 = d["C2"]
    rows = []
    for r in d["B1"]:
        arch, ds, seed = r["arch_id"], dsl(r["dataset"]), int(r["seed"])
        dsid = [k for k, v in DS_LABEL.items() if v == ds][0]
        st = load_json(PROJECT_ROOT / r["run_dir"] / "status.json", {})
        cfg_pat = None
        try:
            import yaml
            cfg = yaml.safe_load(open(PROJECT_ROOT / r["run_dir"] / "config.yaml"))
            cfg_pat = (cfg.get("training", {}) or {}).get("early_stopping_patience") or \
                (cfg.get("training", {}) or {}).get("patience") or cfg.get("patience")
        except Exception:
            pass
        ep, be, mx = st.get("epoch"), st.get("best_epoch"), st.get("max_epochs")
        logged = None
        for lf in ("training.log", "train_stdout.log"):
            try:
                for line in open(PROJECT_ROOT / r["run_dir"] / lf, errors="replace"):
                    if "training finished:" in line:
                        logged = line.split("training finished:", 1)[1].strip()
            except OSError:
                pass
            if logged:
                break
        if logged:
            reason = logged + f" [final epoch {ep}, best epoch {be}, max {mx}]"
        elif ep is not None and mx is not None and ep < mx:
            reason = f"early stopping (no validation-mIoU improvement for {ep - be} epochs" + \
                     (f", patience {cfg_pat})" if cfg_pat else ")")
        elif ep is not None:
            reason = "maximum epochs reached"
        else:
            reason = "n/a"
        e = eff.get((r["architecture"], ds), {})
        base_j = OUT11 / "eval" / "base" / dsid / f"BASE__{arch}__seed{seed}.json"
        bj = load_json(base_j, {})
        heads = [x for x in c2 if x.get("arch", x.get("backbone")) in (arch, r["architecture"])
                 and dsl(x.get("dataset", "")) == ds and str(x.get("seed")) == str(seed)]
        b2 = [x for x in d["B2"] if x["architecture"] == r["architecture"] and dsl(x["dataset"]) == ds
              and x["seed"] == str(seed)]
        c4 = [x for x in d["C4"] if x["backbone"] == r["architecture"] and dsl(x["dataset"]) == ds
              and x["seed"] == str(seed)]
        rows.append({"backbone": r["architecture"], "dataset": ds, "seed": seed, "origin": r["origin"],
                     "training_status": r["training_status"], "final_epoch": ep, "best_epoch": be, "max_epochs": mx,
                     "stopping_reason": reason, "training_hours": fl(e.get(f"training_hours_seed{seed}")),
                     "checkpoint": r["checkpoint"], "checkpoint_sha256": r["checkpoint_sha256"][:16] + "...",
                     "selection": "best validation mIoU (best.pth); held-out never used",
                     "BASE_validation": "validation" in bj.get("splits", {}), "BASE_heldout": "heldout" in bj.get("splits", {}),
                     "rows_in_T11B_02": len(b2), "rows_in_T11C_04": len(c4),
                     "heads_evaluated": ";".join(sorted({str(x.get("variant")) for x in heads if
                                                         str(x.get("evaluated")) in ("True", "true", "1")})),
                     "valid": r["valid"]})
    wcsv("T11E_13_run_audit.csv", rows)
    return rows


def t_verification_fail(d):
    rows = []
    for c in d["ver"].get("checks", []):
        if c["status"] != "FAIL":
            continue
        tag = c["check"].split(" ")[0]
        arch, ds, seed = tag.split("/")
        ag = fl(c["detail"].split()[-1])
        sp = "validation" if " validation " in c["check"] else "heldout"
        vox = {"Toronto3D": {"validation": 1877530, "heldout": 4255054},
               "ParisLille3D": {"validation": 4576297, "heldout": 5558814}}[ds][sp]
        if arch == "PointNet2_MSG":
            cls = ("EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every "
                   "PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass "
                   "coverage inference of the original backbone; the check wrongly required equality")
        else:
            cls = ("NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in "
                   "the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, "
                   "so all paired deltas are internally consistent")
        rows.append({"backbone": ARCH_LABEL.get(arch, arch), "dataset": DS_LABEL[ds], "seed": seed, "split": sp,
                     "top1_agreement": ag, "mismatched_voxels_approx": int(round((1 - ag) * vox)),
                     "classification": cls})
    wcsv("T11E_12_verification_fail_analysis.csv", rows)
    return rows


# ------------------------------------------------------------------ figures
def figures_all(per_seed, cls_rows, rt_rows, errs, prev, d):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from src.stage11 import figures as F
    F.style()
    made, checks = [], []

    # FigS11_01 - independent LLM contribution
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    data = []
    for ax, ds in zip(axes, DSL):
        for j, (sp, col, mk, off) in enumerate((("heldout", F.SERIES[0], "o", -0.15), ("validation", F.SERIES[1], "s", 0.15))):
            for i, bb in enumerate(LBL):
                v = [100 * r["LG_minus_neutral"] for r in per_seed if r["dataset"] == ds and r["backbone"] == bb
                     and r["split"] == sp]
                s = stats([x / 100 for x in v])
                ax.scatter([i + off] * len(v), v, s=9, color=F.INK2, zorder=3, linewidths=0)
                ax.errorbar(i + off, 100 * s["mean"], yerr=None if s["lo"] is None else 100 * (s["hi"] - s["mean"]),
                            fmt=mk, color=col, ms=5, capsize=2, lw=1, zorder=4,
                            label=("held-out" if sp == "heldout" else "validation") + " mean, 95 % t-CI (n=3)" if i == 0 else None)
                data.append({"panel": ds, "category": bb, "series": sp, "y": 100 * s["mean"],
                             "err": None if s["lo"] is None else 100 * (s["hi"] - s["mean"]),
                             "seed_values": ";".join(f"{x:.4f}" for x in v), "ylabel": "LG-CPAR - Neutral Prior (pp mIoU)"})
        ax.axhline(0, color=F.AXIS, lw=0.8)
        ax.set_xticks(range(len(LBL)))
        ax.set_xticklabels(LBL, rotation=30, ha="right")
        ax.set_title(ds)
    axes[0].set_ylabel("LG-CPAR − Neutral Prior (pp mIoU)")
    axes[0].legend(loc="upper left")
    fig.suptitle("Independent contribution of the language-generated prior (paired by backbone seed)")
    made.append(F.save(fig, "FigS11_01_llm_contribution", data, F.M_CATS))
    for r in data:
        if r["series"] == "heldout":
            v = [x for x in per_seed if x["dataset"] == r["panel"] and x["backbone"] == r["category"] and x["split"] == "heldout"]
            checks.append(("FigS11_01", r["panel"], r["category"], r["y"],
                           100 * float(np.mean([x["LG_minus_neutral"] for x in v]))))
    c9 = {(x["backbone"], dsl(x["dataset"]), x["split"]): fl(x["LG_minus_NEUTRAL_mean"]) for x in d["C9"]}
    for r in data:
        ref = c9.get((r["category"], r["panel"], r["series"]))
        if ref is not None:
            checks.append(("FigS11_01 vs T11C_09", r["panel"], f"{r['category']} {r['series']}", r["y"], 100 * ref))

    # FigS11_02 - class-wise LG delta per dataset (separate figures: class sets differ)
    cmap = LinearSegmentedColormap.from_list("div", [F.SERIES[1], "#ffffff", F.SERIES[0]])
    for ds, dsid in zip(DSL, DATASETS_):
        rr = [r for r in cls_rows if r["dataset"] == ds]
        classes = list(dict.fromkeys(r["class"] for r in rr))
        M = np.full((len(LBL), len(classes)), np.nan)
        data = []
        for r in rr:
            M[LBL.index(r["backbone"]), classes.index(r["class"])] = 100 * r["_lg"]
            data.append({"panel": ds, "category": r["class"], "series": r["backbone"], "y": 100 * r["_lg"], "err": "",
                         "ylabel": "LG-CPAR - matched baseline IoU (pp), held-out, mean of 3 seeds"})
        lim = float(np.nanmax(np.abs(M))) if np.isfinite(M).any() else 1.0
        fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(classes), 2.9))
        ax.grid(False)
        im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=6, color=F.INK)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=35, ha="right")
        ax.set_yticks(range(len(LBL)))
        ax.set_yticklabels(LBL)
        cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cb.set_label("Δ IoU (pp)")
        ax.set_title(f"{ds}: per-class IoU change of LG-CPAR vs matched baseline (held-out, mean of 3 seeds)")
        made.append(F.save(fig, f"FigS11_02_classwise_delta_{dsid}", data, F.M_HEADER + "% heatmap: see data CSV\n"))

    # FigS11_03 - Full vs Selective context runtime (warm, measured 11A)
    comps = [("backbone_s", "backbone"), ("context_s", "context"), ("head_s", "head"), ("other", "load + gate + reconstruct")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharex=False)
    data = []
    for ax, ds in zip(axes, DSL):
        rr = [r for r in rt_rows if r["dataset"] == ds and r["mode"] == "warm" and r["method"] != "E3-CPAR Neutral Prior (full context)"]
        names = [r["method"].replace(" backbone reference", "").replace(" Context Refinement", "") for r in rr]
        left = np.zeros(len(rr))
        for k, (key, lab) in enumerate(comps):
            vals = []
            for r in rr:
                if key == "other":
                    vals.append(r["total_s_mean"] - sum((r[x] or 0) for x in ("backbone_s", "context_s", "head_s")))
                else:
                    vals.append(r[key] or 0.0)
            ax.barh(range(len(rr)), vals, left=left, color=F.SERIES[k], label=lab, height=0.6, edgecolor="white", lw=0.5)
            for i, v in enumerate(vals):
                data.append({"panel": ds, "category": names[i], "series": lab, "y": v, "xlabel": "time (s)"})
            left += np.asarray(vals)
        for i, r in enumerate(rr):
            ov = "" if r["overhead_vs_E0_pct"] in (None, 0.0) else f"  (+{r['overhead_vs_E0_pct']:.0f} % vs E0)"
            ax.text(left[i] + 0.8, i, f"{r['total_s_mean']:.1f} s{ov}", va="center", fontsize=6.5, color=F.INK)
        ax.set_yticks(range(len(rr)))
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.set_xlim(0, max(left) * 1.45)
        ax.set_xlabel("full held-out scene, warm (s; mean of 5 runs)")
        ax.set_title(ds)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Runtime: E0, E1, LG-CPAR Full vs Selective Context (11A, exclusive RTX 3090)")
    made.append(F.save(fig, "FigS11_03_full_vs_selective_runtime", data, F.M_STACK))
    for r in rt_rows:
        if r["mode"] == "warm" and r.get("total_s_mean") is not None:
            ref = next(x for x in d["A3"] if x["dataset"] == r["dataset"] and x["mode"] == "warm" and
                       fl(x["total_s_mean"]) == r["total_s_mean"])
            checks.append(("FigS11_03 total", r["dataset"], r["method"], r["total_s_mean"], fl(ref["total_s_mean"])))

    # FigS11_04 - model size and cost
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    data = []
    sub = [r for r in prev if r["dataset"] == DSL[1]]
    bp = [r["backbone_parameters"] or 0 for r in sub]
    hp = [float(r["LG_CPAR_trainable_parameters"] or 0) for r in sub]
    x = np.arange(len(sub))
    axes[0].scatter(x, np.asarray(bp) / 1e6, marker="o", s=22, color=F.SERIES[0], label="frozen backbone", zorder=3)
    axes[0].scatter(x, np.asarray(hp) / 1e6, marker="s", s=22, color=F.SERIES[1], label="LG-CPAR trainable head", zorder=3)
    for i in range(len(x)):
        axes[0].plot([x[i], x[i]], [hp[i] / 1e6, bp[i] / 1e6], color=F.GRID, lw=1, zorder=2)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("parameters (M, log)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([r["backbone"] for r in sub], rotation=30, ha="right")
    axes[0].set_title("Parameters (Paris heads; Toronto within 0.3 %)")
    axes[0].legend(fontsize=6)
    for i, r in enumerate(sub):
        data.append({"panel": "parameters", "category": r["backbone"], "series": "backbone", "y": bp[i]})
        data.append({"panel": "parameters", "category": r["backbone"], "series": "LG-CPAR head", "y": hp[i]})
    eff = {(r["architecture"], dsl(r["dataset"])): r for r in d["B6"]}
    for j, ds in enumerate(DSL):
        m = [fl(eff[(bb, ds)]["training_hours_mean"]) for bb in LBL]
        s = [fl(eff[(bb, ds)]["training_hours_sd"]) or 0 for bb in LBL]
        axes[1].bar(np.arange(len(LBL)) + (j - 0.5) * 0.4, m, 0.4, yerr=s, capsize=2, color=F.SERIES[2 + j], label=ds,
                    error_kw={"lw": 0.8})
        for i, bb in enumerate(LBL):
            data.append({"panel": "training hours", "category": bb, "series": ds, "y": m[i], "err": s[i]})
    axes[1].set_xticks(np.arange(len(LBL)))
    axes[1].set_xticklabels(LBL, rotation=30, ha="right")
    axes[1].set_ylabel("training time (h)")
    axes[1].set_title("Backbone training, mean ± SD of 3 seeds\n(shared GPU; not a benchmark)")
    axes[1].legend(fontsize=6)
    fig.suptitle("Model size and computational cost")
    made.append(F.save(fig, "FigS11_04_model_size_cost", data, F.M_CATS))

    # FigS11_05 - accuracy-runtime trade-off (PointNet++ seed-42 family; accuracy from Stage 08 historical heads)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    data = []
    hmap = {"E0": "E0", "E1": "E1", "LG_CPAR": "E4_LG_CPAR", "E3_CPAR": "E3_CPAR"}
    for ax, ds, dsid in zip(axes, DSL, DATASETS_):
        for k, (m, sc, lab) in enumerate((("E0", "all", "E0"), ("E1", "all", "E1"), ("E3_CPAR", "all", "E3-CPAR (neutral)"),
                                          ("LG_CPAR", "all", "LG-CPAR Full"))):
            r = next((x for x in d["A3"] if x["dataset"] == ds and x["method"] == m and x["context_scope"] == sc
                      and x["mode"] == "warm"), None)
            h = next((x for x in d["H7"] if x["dataset"] == dsid and x["method"] == hmap[m]), None)
            if not r or not h:
                continue
            y, e = 100 * fl(h["mIoU_mean"]), 100 * (fl(h["mIoU_sd"]) or 0)
            ax.errorbar(fl(r["total_s_mean"]), y, yerr=e, fmt=F.MARKERS[k], color=F.SERIES[k], ms=5, capsize=2, label=lab)
            data.append({"panel": ds, "series": lab, "x": fl(r["total_s_mean"]), "y": y, "err": e,
                         "xlabel": "warm full-scene runtime (s)", "ylabel": "held-out mIoU (%)"})
        sel = next((x for x in d["A3"] if x["dataset"] == ds and x["method"] == "LG_CPAR" and x["context_scope"] == "gated"
                    and x["mode"] == "warm"), None)
        if sel:
            ax.axvline(fl(sel["total_s_mean"]), color=F.INK2, ls="--", lw=0.8)
            ax.text(fl(sel["total_s_mean"]) + 0.8, ax.get_ylim()[0] + 0.05 * np.ptp(ax.get_ylim()),
                    "LG-CPAR Selective:\nruntime measured,\naccuracy NOT measured", fontsize=6, color=F.INK2)
            data.append({"panel": ds, "series": "LG-CPAR Selective (runtime only)", "x": fl(sel["total_s_mean"]),
                         "y": "", "err": ""})
        ax.set_xlabel("warm full-scene runtime, held-out scene (s)")
        ax.set_ylabel("held-out mIoU (%)")
        ax.set_title(ds)
    axes[0].legend(fontsize=6, loc="lower right")
    fig.suptitle("Accuracy–runtime trade-off, PointNet++ family (accuracy: Stage 08, 3 head seeds; runtime: 11A)")
    made.append(F.save(fig, "FigS11_05_accuracy_runtime_tradeoff", data, F.M_HEADER + "% scatter: see data CSV\n"))

    # FigS11_06 - corrected vs newly introduced errors (held-out, LG-CPAR)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    data = []
    for ax, ds in zip(axes, DSL):
        rr = [r for r in errs if r["split"] == "heldout" and r["variant"] == "LG" and r["dataset"] == ds]
        x = np.arange(len(rr))
        ax.bar(x - 0.2, [r["_b"] / 1e3 for r in rr], 0.4, yerr=[(r["_bs"] or 0) / 1e3 for r in rr], capsize=2,
               color=F.SERIES[2], label="corrected (wrong → right)", error_kw={"lw": 0.8})
        ax.bar(x + 0.2, [r["_h"] / 1e3 for r in rr], 0.4, yerr=[(r["_hs"] or 0) / 1e3 for r in rr], capsize=2,
               color=F.SERIES[7], label="newly introduced (right → wrong)", error_kw={"lw": 0.8})
        ax.scatter(x, [r["_n"] / 1e3 for r in rr], marker="D", color=F.INK, s=14, zorder=4, label="net")
        ax.axhline(0, color=F.AXIS, lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([r["backbone"] for r in rr], rotation=30, ha="right")
        ax.set_ylabel("raw points (×1000)")
        ax.set_title(ds)
        for r in rr:
            for ser, key in (("corrected", "_b"), ("introduced", "_h"), ("net", "_n")):
                data.append({"panel": ds, "category": r["backbone"], "series": ser, "y": r[key] / 1e3,
                             "err": (r["_bs"] if key == "_b" else r["_hs"] if key == "_h" else 0) and
                             ((r["_bs"] if key == "_b" else r["_hs"]) / 1e3), "ylabel": "raw points (thousands)"})
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("LG-CPAR on held-out: corrected vs newly introduced errors (mean ± SD of 3 seeds)")
    made.append(F.save(fig, "FigS11_06_corrected_vs_introduced_errors", data, F.M_CATS))
    for r in errs:
        if r["split"] == "heldout" and r["variant"] == "LG":
            src = [fl(x["net_corrected_raw"]) for x in d["C7"] if x["split"] == "heldout" and x["variant"] == "LG" and
                   dsl(x["dataset"]) == r["dataset"] and x["backbone"] == r["backbone"]]
            checks.append(("FigS11_06 net", r["dataset"], r["backbone"], r["_n"], float(np.mean(src))))

    # checks of three existing Stage 11 figures against their source tables
    c5 = {(x["backbone"], dsl(x["dataset"]), x["split"]): fl(x["delta_mIoU_mean"]) for x in d["C5"]}
    for r in rd("Fig11C_02_cross_backbone_delta_mIoU.csv", R11 / "figures/data"):
        if r["series"] == "LG-CPAR":
            ds, sp = r["panel"].rsplit(" ", 1)
            ref = c5.get((r["category"], ds, "heldout" if sp == "held-out" else sp))
            if ref is not None:
                checks.append(("Fig11C_02 vs T11C_05", r["panel"], r["category"], fl(r["y"]), 100 * ref))
    for name, tab in (("validation", "T11B_03_multiseed_validation.csv"), ("held-out", "T11B_04_multiseed_heldout.csv")):
        t = {(x["architecture"], dsl(x["dataset"])): fl(x["mIoU_mean"]) for x in rd(tab)}
        for r in rd("Fig11B_01_mIoU_mean_std.csv", R11 / "figures/data"):
            ds, sp = [s.strip() for s in r["panel"].split(" - ")]
            if sp == name and (r["category"], ds) in t:
                checks.append(("Fig11B_01 vs " + tab[:7], r["panel"], r["category"], fl(r["y"]), 100 * t[(r["category"], ds)]))
    d3 = {(x["dataset"], x["kind"], x["level"], x["method"]): fl(x["corrupted_mIoU_mean"]) for x in d["D3"]}
    lab2m = {"E0 (backbone)": "E0", "E1": "E1", "E2": "E2", "E3-CPAR (neutral prior)": "E3_CPAR", "LG-CPAR": "LG_CPAR"}
    for kind, fn in (("noise", "Fig11D_01_noise_robustness.csv"), ("dropout", "Fig11D_02_dropout_robustness.csv"),
                     ("density", "Fig11D_03_density_robustness.csv"), ("occlusion", "Fig11D_04_occlusion_robustness.csv")):
        for r in rd(fn, R11 / "figures/data"):
            if fl(r["x"]) in (None, 0.0):
                continue
            key = (r["panel"], kind, f"{fl(r['x']):g}", lab2m.get(r["series"], r["series"]))
            if key in d3:
                checks.append((fn[:9] + " vs T11D_03", r["panel"], f"{kind} {r['x']} {r['series']}", fl(r["y"]), 100 * d3[key]))
    res = [{"figure": c[0], "panel": c[1], "item": c[2], "plotted": c[3], "source": c[4],
            "abs_diff": abs(c[3] - c[4]), "ok": abs(c[3] - c[4]) <= 1e-3} for c in checks]
    out = {"created": now(), "n_checks": len(res), "n_failed": sum(1 for r in res if not r["ok"]),
           "tolerance": "absolute 1e-3 in plotted units (pp, %, s or thousand points): source CSV tables store 6 "
                        "significant digits, so re-derived values differ by up to ~1e-4",
           "max_abs_diff": max([r["abs_diff"] for r in res] or [0.0]), "checks": res}
    (R11 / "audits").mkdir(exist_ok=True)
    (R11 / "audits/FIGURE_VALUE_CHECK.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return made, out


# ------------------------------------------------------------------ main entry
def build(log=print, comp=None):
    d = load()
    prev = t_previous_work(d)
    hist, hist_dyn = t_historical(d)
    per_seed = t_cross_per_seed(d)
    compact = t_cross_compact(per_seed)
    llm = t_llm(d, per_seed)
    cls_rows, cls_summ = t_llm_classwise(d)
    rt = t_runtime(d)
    sel = t_selective()
    rob = t_robust(d)
    errs = t_errors(d)
    audit = t_run_audit(d)
    vfail = t_verification_fail(d)
    figs, fchk = figures_all(per_seed, [{**r, "_lg": r["_lg"]} for r in cls_rows], rt, errs, prev, d)
    log(f"consolidation: {len(figs)} figures, figure-value checks {fchk['n_checks']} ({fchk['n_failed']} failed)")
    C = dict(d=d, prev=prev, hist=hist, hist_dyn=hist_dyn, per_seed=per_seed, compact=compact, llm=llm,
             cls_rows=cls_rows, cls_summ=cls_summ, rt=rt, sel=sel, rob=rob, errs=errs, audit=audit, vfail=vfail,
             figs=figs, fchk=fchk, comp=comp)
    from src.stage11 import consolidate_text as T
    T.write_all(C, log)
    return C


def sections(C):
    """Extra (title, blocks) sections for report.py (English MD / HTML / combined HTML)."""
    from src.stage11 import consolidate_text as T
    return T.sections_en(C)


if __name__ == "__main__":
    build()
