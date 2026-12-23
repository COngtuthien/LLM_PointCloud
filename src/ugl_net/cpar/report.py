"""Stage 07 Revised reports, tables (T01-T21: CSV/MD/TeX + xlsx) and figures (F01-F15: PNG 300 dpi + PDF) from saved
aggregate artifacts only. No API client, no network, no training. Missing inputs -> N/A with a reason, never invented.
Figures are aggregate or schematic (schematics are labelled as such); no point-cloud geometry is rendered.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from src.ugl_net.common import CFG_DIR, DATASETS_, OUT, PROJECT_ROOT, SEEDS, class_names, load_json, run_dir, save_json  # noqa: E402
from src.ugl_net.cpar.feature_groups import GROUP_IDS, GROUPS  # noqa: E402
from src.ugl_net.stage06_07_report import save_table  # noqa: E402
from src.utils.common import now  # noqa: E402

R = PROJECT_ROOT / "results/ugl_net_stage07_revised"
LOGS = PROJECT_ROOT / "research_logs/ugl_net_stage07_revised"
KNOW = OUT / "cpar_knowledge"
A = OUT / "stage07_revised/analysis"
DSN = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
METHODS = ["E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR"]
MLAB = {"E0": "E0", "E2": "E2", "E3_CPAR": "E3-CPAR", "E4_Rule": "E4-Rule", "E4_LG_CPAR": "E4-LG-CPAR"}
COL = {"E0": "#c9c9c9", "E2": "#555555", "E3_CPAR": "#257de0", "E4_Rule": "#00b894", "E4_LG_CPAR": "#f47230"}
INK, INK2, GRID = "#222222", "#555555", "#ececec"
NA = "N/A"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#8a8a8a", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 9, "axes.titlecolor": INK, "legend.frameon": False})


# ============================================================================ data
def gather():
    g = {"an": load_json(A / "ANALYSIS.json"), "eff": load_json(A / "EFFICIENCY.json"),
         "cmp": load_json(R / "COMPARISONS.json"), "agree": load_json(R / "PRIOR_AGREEMENT.json"),
         "budget": load_json(LOGS / "BUDGET_SUMMARY.json", {}), "kb": load_json(LOGS / "KNOWLEDGE_BANK_STATUS.json", {}),
         "arch": load_json(LOGS / "S10_architecture.json", {}), "reg": load_json(LOGS / "EXPERIMENT_REGISTRY.json", {}),
         "status": load_json(LOGS / "EXECUTION_STATUS.json", {}), "offline": load_json(LOGS / "OFFLINE_INFERENCE_CHECK.json"),
         "proto_sha": load_json(R / "FROZEN_STAGE07_REVISED_PROTOCOL.sha256.json", {}),
         "pregen": load_json(KNOW / "manifests/FROZEN_PREGENERATION.json"), "frozen": load_json(KNOW / "manifests/FROZEN_BANKS.json"),
         "conn": load_json(LOGS / "S05_connectivity.json"), "s00": load_json(LOGS / "S00_inspection.json", {}),
         "tests": load_json(LOGS / "FULL_TEST_SUITE.json", {}), "smoke": load_json(LOGS / "S11_smoke.json", {}),
         "related": load_json(CFG_DIR / "stage07_revised_related_work.json"), "integrity": load_json(LOGS / "S20_integrity_comparison.json")}
    g["schema"] = {ds: load_json(KNOW / "manifests" / f"feature_groups_{ds}.json") for ds in DATASETS_}
    g["banks"] = {k: {ds: load_json(KNOW / k / f"{ds}_bank.json") for ds in DATASETS_} for k in ("neutral", "rule", "llm")}
    g["hist"] = {}
    for m in METHODS:
        for ds in DATASETS_:
            for s in SEEDS:
                p = run_dir(m, ds, s) / "training_history.csv"
                if p.exists():
                    g["hist"][(m, ds, s)] = pd.read_csv(p)
    return g


def avail(g, ds):
    return (g["an"] or {}).get("datasets", {}).get(ds, {}).get("methods", [])


def runs(g, ds):
    return (g["an"] or {}).get("datasets", {}).get(ds, {}).get("runs", {})


def vals(g, ds, m, metric, setting="primary"):
    r = runs(g, ds)
    return [r[f"{m}_seed{s}"][setting][metric] for s in SEEDS if f"{m}_seed{s}" in r]


def ms(v, scale=100, nd=2):
    if not v:
        return NA
    v = np.asarray(v, float) * scale
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else f"{v.mean():.{nd}f}"


def f(x, nd=2, scale=1.0):
    return NA if x is None else f"{x * scale:.{nd}f}"


def lg_ok(g):
    return all("E4_LG_CPAR" in avail(g, ds) for ds in DATASETS_)


# ============================================================================ tables
def tables(g):
    T = {}
    st = lambda df, n, cap: T.__setitem__(n, save_table(R, df, n, cap))  # noqa: E731
    # T01 architecture comparison
    rows = [{"method": "E2 (historical)", "structural branch": "PN2 R2 features (frozen backbone)",
             "context branch input": "z-scored context descriptors", "pair modulation": "none", "prior buffer": "none",
             "trainable modules": "context branch + Top-2 head"}]
    for m, p in (("E3-CPAR", "neutral (all zeros)"), ("E4-Rule", "deterministic rule-based ratings"),
                 ("E4-LG-CPAR", "GPT-6.1 Terra generic pair ratings")):
        rows.append({"method": m, "structural branch": "identical to E2", "context branch input":
                     "z-scored descriptors x exp(0.35 (tanh(a)-mean) + 0.30 prior[top1,top2]) per feature group",
                     "pair modulation": "MLP(32 -> 32 SiLU -> 10) on ordered candidate embeddings, zero-init output",
                     "prior buffer": p, "trainable modules": "E2 modules + pair modulator"})
    st(pd.DataFrame(rows), "T01_architecture_comparison", "Architecture of E2 and the three matched CPAR variants")
    # T02 parameters
    a = g["arch"] or {}
    rows = []
    for ds in DATASETS_:
        e2 = (a.get("e2_trainable_parameters") or {}).get(ds)
        cp = (a.get("trainable_parameters") or {}).get(ds)
        eff = (g["eff"] or {}).get(ds, {})
        for m in METHODS:
            n = e2 if m == "E2" else cp
            rows.append({"dataset": DSN[ds], "method": MLAB[m], "trainable_parameters": n if n is not None else NA,
                         "overhead_vs_E2": (n - e2) if (n is not None and e2 is not None) else NA,
                         "prior_buffer_bytes": eff.get(m, {}).get("prior_buffer_bytes", NA) if m in eff else NA,
                         "identical_common_init_to_E2": "reference" if m == "E2" else
                         ("yes" if a.get("passed") else NA)})
    st(pd.DataFrame(rows), "T02_parameter_counts", "Trainable parameters (refinement head; frozen backbone excluded)")
    # T03 feature groups
    rows = []
    for gr in GROUPS:
        r = {"group": gr["id"], "source": gr["source"], "computation": gr["math"], "physical meaning": gr["physical"]}
        for ds in DATASETS_:
            s = g["schema"][ds]
            r[f"{DSN[ds]} columns"] = (len(next(x for x in s["groups"] if x["id"] == gr["id"])["columns"]) if s else NA)
        rows.append(r)
    r = {"group": "unmodulated (weight 1)", "source": "prediction", "computation": "candidate confidence / margin / entropy",
         "physical meaning": "gate-like uncertainty controls, never modulated"}
    for ds in DATASETS_:
        s = g["schema"][ds]
        r[f"{DSN[ds]} columns"] = len(s["unmodulated"]["columns"]) if s else NA
    rows.append(r)
    st(pd.DataFrame(rows), "T03_feature_groups", "Interpretable feature groups over the existing context descriptors")
    # T04 rule bank, T05 LLM bank coverage
    rows, rows5 = [], []
    for ds in DATASETS_:
        for k in ("neutral", "rule", "llm"):
            b = g["banks"][k][ds]
            if not b:
                rows.append({"dataset": DSN[ds], "bank": k, "pairs": NA, "content_sha256": NA, "note": "not generated"})
                continue
            P = np.array([e["prior"] for e in b["entries"].values()])
            Rt = np.array([e["ratings"] for e in b["entries"].values()])
            rows.append({"dataset": DSN[ds], "bank": k, "pairs": b["n_pairs"], "fallback_pairs": sum(e["fallback"] for e in b["entries"].values()),
                         "non_zero_prior_vectors": int((np.abs(P).max(1) > 0).sum()), "mean_rating": float(Rt.mean()),
                         "mean_abs_prior": float(np.abs(P).mean()), "content_sha256": b["content_sha256"][:16]})
    st(pd.DataFrame(rows), "T04_prior_bank_summary", "Neutral, rule and GPT prior banks (64 unordered pairs)")
    kb = g["kb"] or {}
    res = kb.get("resolution") or {}
    for ds in DATASETS_:
        r = res.get(ds, {})
        so, ve = r.get("sources") or {}, r.get("verdicts") or {}
        rows5.append({"dataset": DSN[ds], "pairs": r.get("pairs", NA), "from_first_generation": so.get("generation", NA),
                      "from_retry": so.get("retry", NA), "regenerated_after_review": so.get("regenerated_after_review", NA),
                      "neutral_fallback": r.get("fallback", NA), "fallback_fraction": r.get("fallback_fraction", NA),
                      "review_consistent": ve.get("CONSISTENT", NA), "review_minor": ve.get("MINOR_ISSUES", NA),
                      "review_major": ve.get("MAJOR_CONTRADICTION", NA), "review_unavailable": ve.get("REVIEW_UNAVAILABLE", NA),
                      "incomplete_bank": r.get("incomplete_bank", NA)})
    st(pd.DataFrame(rows5), "T05_llm_bank_coverage_quality",
       "GPT Knowledge Bank coverage, review verdicts and fallbacks" + ("" if kb else " (N/A: bank not generated)"))
    # T06 agreement
    rows = []
    for ds in DATASETS_:
        v = ((g["agree"] or {}).get("per_dataset") or {}).get(ds) or {}
        rows.append({"dataset": DSN[ds], "mean_pairwise_spearman": v.get("mean_spearman", NA),
                     "pairs_with_defined_spearman": v.get("n_defined_spearman", NA),
                     "identical_rating_vectors": v.get("identical", NA),
                     "nearly_identical_prior(max|diff|<=0.1)": v.get("nearly_identical_prior(max_abs_diff<=0.1)", NA)})
    st(pd.DataFrame(rows), "T06_rule_gpt_agreement", "Agreement between the rule prior and the GPT prior")
    # T07 API cost
    b = g["budget"] or {}
    rows = [{"item": k, "status": e["status"], "mode": e["mode"], "requests": e["n_requests"], "reserved_usd": e["reserved_usd"],
             "actual_usd": e["actual_usd"], "input_tokens": e["input_tokens"], "output_tokens": e["output_tokens"],
             "reasoning_tokens": e["reasoning_tokens"]} for k, e in (b.get("stage07r_entries") or {}).items()]
    rows += [{"item": "Stage 07 Revised total", "actual_usd": b.get("stage07r_spent_usd", NA)},
             {"item": "historical (Stages 06-06D)", "actual_usd": b.get("historical_spend_usd", NA)},
             {"item": "cumulative", "actual_usd": b.get("cumulative_spend_usd", NA)},
             {"item": "remaining safe application budget", "actual_usd": b.get("remaining_safe_application_budget_usd", NA)}]
    st(pd.DataFrame(rows), "T07_api_expenditure", "API expenditure (ledger-reconciled; USD)")
    # T08 training inventory
    rows = []
    for ds in DATASETS_:
        for m in METHODS[1:]:
            for s in SEEDS:
                r = g["reg"].get(f"{m}_{ds}_seed{s}", {})
                rows.append({"dataset": DSN[ds], "method": MLAB[m], "seed": s, "status": r.get("status", "NOT RUN"),
                             "epochs": r.get("epochs", NA), "updates": r.get("updates", NA), "best_epoch": r.get("best_epoch", NA),
                             "best_val_mIoU": r.get("val_mIoU", NA), "best_val_OA": r.get("val_OA", NA),
                             "train_minutes": (r["train_seconds"] / 60) if r.get("train_seconds") else NA,
                             "peak_VRAM_GB": r.get("peak_vram_GB", NA)})
    st(pd.DataFrame(rows), "T08_training_inventory", "Training inventory of the 18 primary runs (50 epochs = 25,000 updates)")
    if not g["an"]:
        return T
    # T09/T11 main comparison with mean ± sd
    rows = []
    for ds in DATASETS_:
        e0 = g["an"]["datasets"][ds]["E0"]
        rows.append({"dataset": DSN[ds], "method": "E0", "mIoU": f"{100 * e0['mIoU']:.2f}", "OA": f"{100 * e0['OA']:.2f}",
                     "mAcc": f"{100 * e0['mAcc']:.2f}", "macro_F1": f"{100 * e0['macro_F1']:.2f}", "seeds": "-"})
        for m in avail(g, ds):
            rows.append({"dataset": DSN[ds], "method": MLAB[m], "mIoU": ms(vals(g, ds, m, "mIoU")), "OA": ms(vals(g, ds, m, "OA")),
                         "mAcc": ms(vals(g, ds, m, "mAcc")), "macro_F1": ms(vals(g, ds, m, "macro_F1")), "seeds": len(SEEDS)})
    st(pd.DataFrame(rows), "T09_main_validation_comparison",
       "Full-resolution validation (%, mean ± sample SD over refinement seeds 42/123/2027; gate 5 %, threshold 0.5)")
    rows = []
    for ds in DATASETS_:
        for m in avail(g, ds):
            for s in SEEDS:
                r = runs(g, ds)[f"{m}_seed{s}"]
                rows.append({"dataset": DSN[ds], "method": MLAB[m], "seed": s, "mIoU": 100 * r["primary"]["mIoU"],
                             "OA": 100 * r["primary"]["OA"], "mAcc": 100 * r["primary"]["mAcc"],
                             "macro_F1": 100 * r["primary"]["macro_F1"], "best_epoch": r["best_epoch"],
                             "recompute_diff_vs_metrics_json": r["recompute_abs_diff_mIoU"]})
    st(pd.DataFrame(rows), "T10_per_seed_results", "Per-seed validation results (%)")
    rows = []
    for ds in DATASETS_:
        for m in avail(g, ds):
            for k in ("mIoU", "OA", "mAcc", "macro_F1"):
                v = 100 * np.array(vals(g, ds, m, k))
                rows.append({"dataset": DSN[ds], "method": MLAB[m], "metric": k, "mean": v.mean(), "sample_sd": v.std(ddof=1),
                             "min": v.min(), "max": v.max(), "n": len(v)})
    st(pd.DataFrame(rows), "T11_mean_and_sample_sd", "Mean and sample standard deviation over three refinement seeds (%)")
    # T12 paired differences
    rows = []
    for ds in DATASETS_:
        for name, c in ((g["cmp"] or {}).get("per_dataset", {}).get(ds, {}).get("comparisons") or {}).items():
            if "mIoU" not in c:
                rows.append({"dataset": DSN[ds], "comparison": name, "mean_dmIoU_pp": NA, "note": c.get("status")})
                continue
            bs = c.get("spatial_block_bootstrap") or {}
            rows.append({"dataset": DSN[ds], "comparison": name,
                         "per_seed_dmIoU_pp": " / ".join(f"{x:+.2f}" for x in c["mIoU"]["per_seed_pp"]),
                         "mean_dmIoU_pp": c["mIoU"]["mean_pp"], "sd_pp": c["mIoU"]["sd_pp"],
                         "W/T/L": f"{c['mIoU']['wins']}/{c['mIoU']['ties']}/{c['mIoU']['losses']}",
                         "mean_dOA_pp": c["OA"]["mean_pp"],
                         "block_bootstrap_95CI_pp": f"[{bs['ci_low_pp']:+.2f}, {bs['ci_high_pp']:+.2f}]" if bs else NA})
    st(pd.DataFrame(rows), "T12_paired_differences",
       "Seed-paired differences (pp); W/T/L with tie |d| <= 0.05 pp; 20 m spatial-block bootstrap CI (spatial uncertainty only)")
    # T13 per-class IoU
    rows = []
    for ds in DATASETS_:
        e0 = g["an"]["datasets"][ds]["E0"]["IoU"]
        for m in ["E0"] + avail(g, ds):
            r = {"dataset": DSN[ds], "method": MLAB[m]}
            for n in class_names(ds):
                r[n] = 100 * (e0[n] if m == "E0" else np.mean([runs(g, ds)[f"{m}_seed{s}"]["primary"]["IoU"][n] for s in SEEDS]))
            rows.append(r)
    st(pd.DataFrame(rows), "T13_per_class_iou", "Per-class IoU (%, seed mean)")
    # T14 Toronto 7-class
    ds = "Toronto3D"
    rows = []
    for m in ["E0"] + avail(g, ds):
        if m == "E0":
            e = g["an"]["datasets"][ds]["E0"]
            rows.append({"method": "E0", "mIoU_8": 100 * e["mIoU"], "mIoU_7_excl_Road_marking": 100 * e["mIoU_7class_excl_Road_marking"],
                         "Road_IoU": 100 * e["IoU"]["Road"], "Road_marking_IoU": 100 * e["IoU"]["Road_marking"], "OA": 100 * e["OA"]})
            continue
        rr = [runs(g, ds)[f"{m}_seed{s}"]["primary"] for s in SEEDS]
        ci = class_names(ds)
        i, j = ci.index("Road"), ci.index("Road_marking")
        net_rm = np.mean([np.array(r["pair_corrected"])[[i, j], [j, i]].sum() - np.array(r["pair_corrupted"])[[i, j], [j, i]].sum()
                          for r in rr])
        rows.append({"method": MLAB[m], "mIoU_8": ms([r["mIoU"] for r in rr]),
                     "mIoU_7_excl_Road_marking": ms([r["mIoU_7class_excl_Road_marking"] for r in rr]),
                     "Road_IoU": ms([r["IoU"]["Road"] for r in rr]), "Road_marking_IoU": ms([r["IoU"]["Road_marking"] for r in rr]),
                     "OA": ms([r["OA"] for r in rr]), "net_points_Road<->Road_marking": int(net_rm),
                     "net_points_all_pairs": int(np.mean([r["net_corrected_points"] for r in rr]))})
    st(pd.DataFrame(rows), "T14_toronto_seven_class", "Toronto-3D diagnostics: 7-class mean excluding Road_marking (%)")
    # T15 candidate-pair corrections
    rows = []
    for ds in DATASETS_:
        ci = class_names(ds)
        net = {}
        for m in avail(g, ds):
            M = np.mean([np.array(runs(g, ds)[f"{m}_seed{s}"]["primary"]["pair_corrected"]) -
                         np.array(runs(g, ds)[f"{m}_seed{s}"]["primary"]["pair_corrupted"]) for s in SEEDS], 0)
            net[m] = M + M.T
        tot = sum(np.abs(v) for v in net.values())
        iu = [(i, j) for i in range(len(ci)) for j in range(i + 1, len(ci))]
        iu.sort(key=lambda p: -tot[p])
        for i, j in iu[:10]:
            r = {"dataset": DSN[ds], "pair": f"{ci[i]}–{ci[j]}"}
            for m in avail(g, ds):
                r[f"net_{MLAB[m]}"] = int(net[m][i, j])
            rows.append(r)
    st(pd.DataFrame(rows), "T15_candidate_pair_corrections",
       "Net corrected raw points per unordered candidate pair (corrected − corrupted, seed mean; 10 most affected pairs)")
    # T16 beneficial / harmful
    rows = []
    for ds in DATASETS_:
        for m in avail(g, ds):
            rr = [runs(g, ds)[f"{m}_seed{s}"]["primary"] for s in SEEDS]
            rows.append({"dataset": DSN[ds], "method": MLAB[m], "switch_rate_voxels_%": 100 * np.mean([r["switch_rate_voxels"] for r in rr]),
                         "corrected_points": int(np.mean([r["corrected"] for r in rr])),
                         "corrupted_points": int(np.mean([r["corrupted"] for r in rr])),
                         "net_points": int(np.mean([r["net_corrected_points"] for r in rr])),
                         "ECR": np.mean([r["ECR"] for r in rr]), "HCR": np.mean([r["HCR"] for r in rr])})
    st(pd.DataFrame(rows), "T16_beneficial_harmful_switches", "Beneficial vs harmful switches at the primary point (seed mean)")
    # T17 operating points
    rows = []
    sec = g["an"]["secondary"]
    for ds in DATASETS_:
        for m in avail(g, ds):
            rows.append({"dataset": DSN[ds], "method": MLAB[m], "primary(5%,0.5)_mIoU": ms(vals(g, ds, m, "mIoU")),
                         "primary_OA": ms(vals(g, ds, m, "OA")),
                         f"secondary({100 * sec[ds]['budget']:.0f}%,{sec[ds]['threshold']})_mIoU": ms(vals(g, ds, m, "mIoU", "secondary")),
                         "secondary_OA": ms(vals(g, ds, m, "OA", "secondary"))})
    st(pd.DataFrame(rows), "T17_fixed_operating_points",
       "Fixed operating points (secondary = Stage 05B calibrated E2 points, identical for all methods; no new search)")
    # T18 modulation
    rows = []
    for ds in DATASETS_:
        for m in avail(g, ds):
            if m == "E2":
                continue
            mm = [runs(g, ds)[f"{m}_seed{s}"]["modulation"] for s in SEEDS]
            r = {"dataset": DSN[ds], "method": MLAB[m]}
            for k in ("mean_abs_learned_log_weight", "mean_abs_prior_log_weight", "mean_abs_total_log_weight"):
                r[k] = np.mean([x[k] for x in mm])
            c = [x["corr_learned_vs_prior"] for x in mm if x["corr_learned_vs_prior"] is not None]
            r["corr_learned_vs_prior"] = np.mean(c) if c else NA
            r["min_weight"] = min(x["min_weight"] for x in mm)
            r["max_weight"] = max(x["max_weight"] for x in mm)
            rows.append(r)
    st(pd.DataFrame(rows), "T18_modulation_statistics",
       "Effective modulation (log-weights over all ordered candidate pairs; seed mean)")
    # T19 interventions
    rows = []
    for ds in DATASETS_:
        if "E4_LG_CPAR" not in avail(g, ds):
            rows.append({"dataset": DSN[ds], "prior at inference": NA, "note": "E4-LG-CPAR not trained"})
            continue
        for bk in ("llm", "neutral", "rule", "shuffled_llm"):
            v = [runs(g, ds)[f"E4_LG_CPAR_seed{s}"]["interventions"][bk] for s in SEEDS]
            base = np.array([x["mIoU"] for x in [runs(g, ds)[f"E4_LG_CPAR_seed{s}"]["interventions"]["llm"] for s in SEEDS]])
            rows.append({"dataset": DSN[ds], "prior at inference": bk, "mIoU": ms([x["mIoU"] for x in v]),
                         "OA": ms([x["OA"] for x in v]),
                         "dmIoU_vs_trained_prior_pp": float(100 * np.mean(np.array([x["mIoU"] for x in v]) - base)),
                         "net_points": int(np.mean([x["net_corrected_points"] for x in v]))})
    st(pd.DataFrame(rows), "T19_prior_interventions",
       "Inference-only prior replacement in trained E4-LG-CPAR models (no retraining; diagnostic)")
    # T20 efficiency
    rows = []
    for ds in DATASETS_:
        for m, e in ((g["eff"] or {}).get(ds) or {}).items():
            if m == "voxels":
                continue
            rows.append({"dataset": DSN[ds], "method": MLAB[m], "trainable_parameters": e["trainable_parameters"],
                         "MACs_per_voxel(est.)": e["macs_per_voxel_estimate"], "head_latency_s": e["head_seconds_median"],
                         "head_Mvoxel_per_s": e["head_voxels_per_second"] / 1e6, "end_to_end_s(est.)": e["end_to_end_seconds_estimate"],
                         "train_min_seed42": (e["training_seconds_seed42"] or 0) / 60, "peak_VRAM_GB_seed42": e["training_peak_vram_GB_seed42"]})
    st(pd.DataFrame(rows), "T20_computational_efficiency",
       "Efficiency on the full validation split (RTX 3090, shared server; head = cached refinement only)")
    # T21 decision matrix
    c = g["cmp"] or {}
    rows = []
    for ds in DATASETS_:
        P = (c.get("per_dataset") or {}).get(ds, {})
        cm = P.get("comparisons", {})
        get = lambda n: (cm.get(n, {}).get("mIoU") or {}).get("mean_pp")  # noqa: E731
        rows.append({"dataset": DSN[ds], "E3−E2 (pp)": f(get("A_E3_minus_E2")), "Rule−E3 (pp)": f(get("B_Rule_minus_E3")),
                     "LG−E3 (pp)": f(get("C_LG_minus_E3")), "LG−Rule (pp)": f(get("D_LG_minus_Rule")),
                     "LG strong evidence": P.get("LG_strong", NA)})
    rows.append({"dataset": "decision", "E3−E2 (pp)": f"outcome {c.get('outcome', NA)}", "Rule−E3 (pp)": c.get("outcome_label", NA),
                 "LG−E3 (pp)": f"selected {MLAB.get(c.get('selected_method'), NA)}", "LG−Rule (pp)": c.get("stage08_readiness", NA),
                 "LG strong evidence": f"acceptable improvement: {c.get('acceptable_improvement', NA)}"})
    st(pd.DataFrame(rows), "T21_decision_matrix", "Final scientific decision matrix (frozen rules; validation only)")
    return T


def excel(T):
    try:
        with pd.ExcelWriter(R / "tables/STAGE07_REVISED_TABLES.xlsx") as w:
            for k, df in T.items():
                df.to_excel(w, sheet_name=k[:31], index=False)
        return True
    except Exception:  # noqa: BLE001 (openpyxl missing -> CSV/MD/TeX remain)
        return False


# ============================================================================ figures
def _clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
        ax.set_axisbelow(True)


def _save(fig, name):
    d = R / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(d / f"{name}.png", dpi=300)
    fig.savefig(d / f"{name}.pdf")
    plt.close(fig)
    return name


def _box(ax, x, y, w, h, text, fc="#f5f5f5", ec="#8a8a8a", fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)


def _arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=INK2, lw=0.8))


def _schematic(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def _save_fixed(fig, name):
    d = R / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", dpi=300)
    fig.savefig(d / f"{name}.pdf")
    plt.close(fig)
    return name


def fig_architecture():
    fig, ax = _schematic(7.2, 3.4)
    fs = 6
    B = [(0.01, 0.55, 0.12, 0.20, "XYZ point cloud"), (0.16, 0.55, 0.13, 0.20, "frozen\nPointNet++ (R2)"),
         (0.33, 0.70, 0.15, 0.13, "structural\nfeatures (128-D)"), (0.33, 0.47, 0.15, 0.15, "context descriptors\n66 / 68-D, z-scored"),
         (0.33, 0.24, 0.15, 0.15, "Top-2 candidates\n(top1, top2)")]
    for x, y, w, h, t in B:
        _box(ax, x, y, w, h, t, fs=fs)
    _box(ax, 0.53, 0.47, 0.16, 0.15, "x group weights w\n(10 groups; 6 cols = 1)", fc="#dbe9fb", ec="#257de0", fs=fs)
    _box(ax, 0.53, 0.24, 0.16, 0.15, "pair modulator\nMLP(e1 || e2) -> a", fc="#dbe9fb", ec="#257de0", fs=fs)
    _box(ax, 0.53, 0.03, 0.16, 0.15, "frozen pair prior\nP[top1, top2] (CxCx10)", fc="#fde3d6", ec="#f47230", fs=fs)
    _box(ax, 0.75, 0.55, 0.22, 0.15, "E2 context branch\n+ Top-2 head", fs=fs)
    _box(ax, 0.75, 0.32, 0.22, 0.14, "uncertainty gate (5 %, thr 0.5)", fs=fs)
    _box(ax, 0.75, 0.10, 0.22, 0.14, "KEEP top1 / SWITCH to top2", fs=fs)
    for a_, b_ in (((0.13, 0.65), (0.16, 0.65)), ((0.29, 0.70), (0.33, 0.76)), ((0.29, 0.62), (0.33, 0.55)),
                   ((0.29, 0.58), (0.33, 0.31)), ((0.48, 0.545), (0.53, 0.545)), ((0.48, 0.315), (0.53, 0.315)),
                   ((0.61, 0.39), (0.61, 0.47)), ((0.61, 0.18), (0.61, 0.24)), ((0.69, 0.56), (0.75, 0.60)),
                   ((0.48, 0.77), (0.75, 0.68)), ((0.86, 0.55), (0.86, 0.46)), ((0.86, 0.32), (0.86, 0.24))):
        _arrow(ax, a_, b_)
    ax.text(0.01, 0.95, "SCHEMATIC (not measured data)", fontsize=7, color=INK2, weight="bold")
    ax.text(0.01, 0.89, "blue = new in CPAR (trainable, +1,386 parameters);  orange = offline prior buffer: "
            "neutral (E3) / rule (E4-Rule) / GPT (E4-LG), generated once and frozen", fontsize=6, color=INK2)
    return _save_fixed(fig, "F01_lgcpar_architecture")


def fig_mechanism():
    fig, ax = _schematic(7.2, 2.6)
    ax.text(0.01, 0.92, "SCHEMATIC (not measured data)", fontsize=7, color=INK2, weight="bold")
    txt = [(0.01, "1. ordered pair code\na = MLP([emb1(top1) ||\n           emb2(top2)])\nzero-initialised output: a = 0"),
           (0.26, "2. two log-weight terms\nlearned: 0.35 (tanh(a) - mean)\nprior: 0.30 P[top1, top2]"),
           (0.51, "3. group weights\nlog w_g = learned_g + prior_g\nw_g in [e^-1, e^1] (bounded)"),
           (0.76, "4. modulate descriptors\nc'_j = c_j * w[group(j)]\n6 confidence columns: weight 1")]
    for x, t in txt:
        _box(ax, x + 0.01, 0.32, 0.20, 0.48, t, fc="#f5f5f5", fs=6)
    for a_ in (0.24, 0.49, 0.74):
        _arrow(ax, (a_ - 0.005, 0.56), (a_ + 0.025, 0.56))
    ax.text(0.01, 0.16, "Identity: neutral prior (P = 0) + zero-initialised modulator => w = 1 => E3-CPAR(init) = E2(init) "
            "(verified: max |logit difference| = 0).", fontsize=6, color=INK2)
    ax.text(0.01, 0.07, "P is symmetric in the class pair; the ordered embeddings keep the KEEP/SWITCH direction.",
            fontsize=6, color=INK2)
    return _save_fixed(fig, "F02_modulation_mechanism")


def fig_prior_comparison(g):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, ds in zip(axs, DATASETS_):
        x = np.arange(len(GROUP_IDS))
        for i, k in enumerate(("neutral", "rule", "llm")):
            b = g["banks"][k][ds]
            if not b:
                continue
            P = np.array([e["prior"] for e in b["entries"].values()])
            col = {"neutral": COL["E3_CPAR"], "rule": COL["E4_Rule"], "llm": COL["E4_LG_CPAR"]}[k]
            ax.bar(x + (i - 1) * 0.27, P.mean(0), 0.25, color=col, label={"neutral": "neutral (E3)", "rule": "rule (E4-Rule)",
                                                                          "llm": "GPT (E4-LG)"}[k])
            ax.errorbar(x + (i - 1) * 0.27, P.mean(0), yerr=P.std(0), fmt="none", ecolor=INK2, lw=0.5, capsize=0)
        ax.axhline(0, color="#8a8a8a", lw=0.6)
        ax.set_xticks(x, GROUP_IDS, rotation=60, ha="right", fontsize=6)
        ax.set_title(DSN[ds])
        _clean(ax)
    axs[0].set_ylabel("prior value\n(mean ± SD over pairs)")
    axs[0].legend(fontsize=6, loc="lower left")
    fig.text(0.01, 0.01, "neutral prior is identically 0 (no visible bar)", fontsize=6, color=INK2)
    return _save(fig, "F03_prior_bank_comparison")


def fig_prior_heatmaps(g):
    kinds = [k for k in ("rule", "llm") if all(g["banks"][k][ds] for ds in DATASETS_)]
    fig, axs = plt.subplots(len(kinds), 2, figsize=(7.2, 4.4 * len(kinds)), squeeze=False)
    fig.subplots_adjust(hspace=0.5, wspace=0.75)
    for r, k in enumerate(kinds):
        for c, ds in enumerate(DATASETS_):
            b = g["banks"][k][ds]
            pairs = list(b["entries"])
            P = np.array([b["entries"][p]["prior"] for p in pairs])
            ax = axs[r, c]
            im = ax.imshow(P, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            ax.set_yticks(range(len(pairs)), [p.replace("__", "–") for p in pairs], fontsize=4)
            ax.set_xticks(range(len(GROUP_IDS)), GROUP_IDS, rotation=60, ha="right", fontsize=5)
            ax.set_title(f"{DSN[ds]} — {'rule' if k == 'rule' else 'GPT'} prior")
    fig.colorbar(im, ax=axs, shrink=0.6, label="prior (−1 de-emphasise … +1 emphasise)")
    fig.savefig(R / "figures/F04_pair_prior_heatmaps.png", dpi=300, bbox_inches="tight")
    fig.savefig(R / "figures/F04_pair_prior_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)
    return "F04_pair_prior_heatmaps"


def fig_agreement(g):
    if not all(g["banks"]["llm"][ds] for ds in DATASETS_):
        return None
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    rng = np.random.default_rng(0)
    for ax, ds in zip(axs, DATASETS_):
        r, l = g["banks"]["rule"][ds], g["banks"]["llm"][ds]
        a = np.array([r["entries"][p]["ratings"] for p in r["entries"]]).ravel()
        b = np.array([l["entries"][p]["ratings"] for p in r["entries"]]).ravel()
        M = np.zeros((5, 5))
        for x, y in zip(a, b):
            M[x, y] += 1
        ax.imshow(M.T, origin="lower", cmap="Blues")
        for x in range(5):
            for y in range(5):
                if M[x, y]:
                    ax.text(x, y, int(M[x, y]), ha="center", va="center", fontsize=6,
                            color="white" if M[x, y] > M.max() * 0.6 else INK)
        rho = ((g["agree"] or {}).get("per_dataset", {}).get(ds) or {}).get("mean_spearman")
        ax.set_xlabel("rule rating")
        ax.set_ylabel("GPT rating")
        ax.set_title(f"{DSN[ds]} (pair × group cells; mean per-pair Spearman {rho})", fontsize=7)
    _ = rng
    return _save(fig, "F05_rule_gpt_agreement")


def fig_effective_modulation(g):
    ms_ = [m for m in ("E3_CPAR", "E4_Rule", "E4_LG_CPAR") if all(m in avail(g, ds) for ds in DATASETS_)]
    if not ms_:
        return None
    fig, axs = plt.subplots(len(DATASETS_), len(ms_), figsize=(7.2, 8.4), squeeze=False)
    fig.subplots_adjust(hspace=0.42, wspace=0.12)
    for r, ds in enumerate(DATASETS_):
        ci = class_names(ds)
        for c, m in enumerate(ms_):
            Ls = [np.load(A / f"modulation_{ds}_{m}_seed{s}.npz") for s in SEEDS]
            pairs = Ls[0]["pairs"]
            W = np.mean([x["total_log_weight"] for x in Ls], 0)
            ax = axs[r, c]
            im = ax.imshow(W, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            lab = [f"{ci[i]}→{ci[j]}" for i, j in pairs]
            ax.set_yticks(range(len(lab)), lab if c == 0 else [""] * len(lab), fontsize=3)
            ax.set_xticks(range(len(GROUP_IDS)), GROUP_IDS, rotation=60, ha="right", fontsize=5)
            ax.set_title(f"{DSN[ds]} — {MLAB[m]}", fontsize=7)
    fig.colorbar(im, ax=axs, shrink=0.5, label="effective log-weight (seed mean)")
    fig.savefig(R / "figures/F06_effective_modulation.png", dpi=300, bbox_inches="tight")
    fig.savefig(R / "figures/F06_effective_modulation.pdf", bbox_inches="tight")
    plt.close(fig)
    return "F06_effective_modulation"


def fig_curves(g):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, ds in zip(axs, DATASETS_):
        for m in METHODS:
            hs = [g["hist"][(m, ds, s)] for s in SEEDS if (m, ds, s) in g["hist"]]
            if len(hs) != len(SEEDS):
                continue
            n = min(len(h) for h in hs)
            y = np.mean([h["val_mIoU"].values[:n] for h in hs], 0) * 100
            ax.plot(np.arange(1, n + 1), y, color=COL[m], lw=1.2 if m != "E2" else 1.0, label=MLAB[m],
                    ls="--" if m == "E2" else "-")
        ax.set_title(DSN[ds])
        ax.set_xlabel("epoch (500 updates each)")
        _clean(ax, "both")
    axs[0].set_ylabel("validation mIoU (%) — seed mean")
    axs[0].legend(fontsize=6)
    return _save(fig, "F07_training_curves")


def fig_multiseed(g):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, ds in zip(axs, DATASETS_):
        ms_ = avail(g, ds)
        for i, m in enumerate(ms_):
            v = 100 * np.array(vals(g, ds, m, "mIoU"))
            ax.bar(i, v.mean(), 0.6, color=COL[m], alpha=0.35)
            ax.scatter(np.full(len(v), i) + np.array([-0.12, 0, 0.12]), v, s=14, color=COL[m], edgecolor="white", lw=0.6, zorder=3)
            ax.annotate(f"{v.mean():.2f}", (i, max(v.max(), v.mean())), xytext=(0, 5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6, color=INK)
        e0 = 100 * g["an"]["datasets"][ds]["E0"]["mIoU"]
        ax.axhline(e0, color="#8a8a8a", lw=0.8, ls=":")
        ax.text(len(ms_) - 0.5, e0, "E0", fontsize=6, color=INK2, va="bottom")
        lo = min(e0, min(100 * min(vals(g, ds, m, "mIoU")) for m in ms_)) - 0.3
        hi = max(100 * max(vals(g, ds, m, "mIoU")) for m in ms_) + 0.3
        ax.set_ylim(lo, hi)
        ax.set_xticks(range(len(ms_)), [MLAB[m] for m in ms_], fontsize=6)
        ax.set_title(DSN[ds])
        _clean(ax)
    axs[0].set_ylabel("validation mIoU (%)")
    fig.text(0.01, 0.005, "bars: seed mean; dots: seeds 42 / 123 / 2027; dotted line: E0", fontsize=6, color=INK2)
    return _save(fig, "F08_multiseed_miou")


def fig_tradeoff(g):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, ds in zip(axs, DATASETS_):
        e0 = g["an"]["datasets"][ds]["E0"]
        ax.scatter(100 * e0["OA"], 100 * e0["mIoU"], marker="s", s=24, color=COL["E0"], edgecolor=INK2, lw=0.5)
        ax.annotate("E0", (100 * e0["OA"], 100 * e0["mIoU"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
        for m in avail(g, ds):
            x, y = 100 * np.array(vals(g, ds, m, "OA")), 100 * np.array(vals(g, ds, m, "mIoU"))
            ax.scatter(x, y, s=12, color=COL[m], alpha=0.5, lw=0)
            ax.scatter(x.mean(), y.mean(), s=30, color=COL[m], edgecolor="white", lw=0.8, zorder=3, label=MLAB[m])
        ax.set_xlabel("OA (%)")
        ax.set_title(DSN[ds])
        _clean(ax, "both")
    axs[0].set_ylabel("mIoU (%)")
    axs[0].legend(fontsize=6, loc="center", title="seed mean (small dots: seeds)", title_fontsize=6)
    return _save(fig, "F09_oa_miou_tradeoff")


def fig_perclass(g):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [8, 9]})
    for ax, ds in zip(axs, DATASETS_):
        ci = class_names(ds)
        ms_ = [m for m in avail(g, ds) if m != "E2"]
        e2 = np.array([np.mean([runs(g, ds)[f"E2_seed{s}"]["primary"]["IoU"][n] for s in SEEDS]) for n in ci])
        M = np.array([[np.mean([runs(g, ds)[f"{m}_seed{s}"]["primary"]["IoU"][n] for s in SEEDS]) for n in ci] for m in ms_]) - e2
        M *= 100
        lim = max(0.5, np.abs(M).max())
        ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=5,
                        color="white" if abs(M[i, j]) > 0.6 * lim else INK)
        ax.set_yticks(range(len(ms_)), [MLAB[m] for m in ms_], fontsize=6)
        ax.set_xticks(range(len(ci)), ci, rotation=45, ha="right", fontsize=6)
        ax.set_title(f"{DSN[ds]}: IoU − E2 (pp, seed mean)")
    return _save(fig, "F10_per_class_iou_delta")


def fig_corrections(g):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, ds in zip(axs, DATASETS_):
        ms_ = avail(g, ds)
        for i, m in enumerate(ms_):
            rr = [runs(g, ds)[f"{m}_seed{s}"]["primary"] for s in SEEDS]
            cor = np.mean([r["corrected"] for r in rr]) / 1e3
            bad = np.mean([r["corrupted"] for r in rr]) / 1e3
            ax.bar(i - 0.18, cor, 0.34, color=COL[m])
            ax.bar(i + 0.18, bad, 0.34, color=COL[m], alpha=0.35, hatch="////", edgecolor=COL[m], lw=0)
            ax.text(i, max(cor, bad), f"net {cor - bad:+.0f}k", ha="center", va="bottom", fontsize=6)
        ax.set_xticks(range(len(ms_)), [MLAB[m] for m in ms_], fontsize=6)
        ax.set_title(f"{DSN[ds]}\nsolid = corrected, hatched = corrupted", fontsize=7)
        _clean(ax)
    axs[0].set_ylabel("raw points (thousands, seed mean)")
    return _save(fig, "F11_beneficial_harmful")


def fig_pairs(g):
    T = pd.read_csv(R / "tables/T15_candidate_pair_corrections.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, ds in zip(axs, DATASETS_):
        d = T[T["dataset"] == DSN[ds]].head(8)
        ms_ = [m for m in avail(g, ds)]
        y = np.arange(len(d))
        for k, m in enumerate(ms_):
            ax.barh(y + (k - (len(ms_) - 1) / 2) * 0.2, d[f"net_{MLAB[m]}"].values / 1e3, 0.18, color=COL[m], label=MLAB[m])
        ax.set_yticks(y, d["pair"].values, fontsize=6)
        ax.invert_yaxis()
        ax.axvline(0, color="#8a8a8a", lw=0.6)
        ax.set_xlabel("net corrected raw points (thousands)")
        ax.set_title(DSN[ds])
        _clean(ax, "x")
    axs[0].legend(fontsize=6, loc="lower right")
    return _save(fig, "F12_candidate_pair_performance")


def fig_interventions(g):
    if not lg_ok(g):
        return None
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, ds in zip(axs, DATASETS_):
        bks = ["llm", "neutral", "rule", "shuffled_llm"]
        base = np.array([runs(g, ds)[f"E4_LG_CPAR_seed{s}"]["interventions"]["llm"]["mIoU"] for s in SEEDS])
        for i, bk in enumerate(bks):
            v = 100 * (np.array([runs(g, ds)[f"E4_LG_CPAR_seed{s}"]["interventions"][bk]["mIoU"] for s in SEEDS]) - base)
            ax.bar(i, v.mean(), 0.6, color=COL["E4_LG_CPAR"], alpha=0.35 if i else 0.8)
            ax.scatter([i] * 3, v, s=10, color=COL["E4_LG_CPAR"], zorder=3)
            ax.annotate(f"{v.mean():+.3f}", (i + 0.32, v.mean()), xytext=(2, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=6)
        ax.axhline(0, color="#8a8a8a", lw=0.6)
        ax.set_xticks(range(4), ["trained GPT", "neutral", "rule", "shuffled GPT"], fontsize=6)
        ax.set_title(f"{DSN[ds]}\nE4-LG-CPAR, prior swapped at inference", fontsize=7)
        ax.set_xlim(-0.5, 3.95)
        _clean(ax)
    axs[0].set_ylabel("ΔmIoU vs trained prior (pp)")
    return _save(fig, "F13_prior_intervention")


def fig_efficiency(g):
    if not g["eff"]:
        return None
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
    ds = "Toronto3D"
    e = g["eff"][ds]
    ms_ = [m for m in METHODS if m in e]
    axs[0].bar(range(len(ms_)), [e[m]["trainable_parameters"] / 1e3 for m in ms_], 0.6, color=[COL[m] for m in ms_])
    for i, m in enumerate(ms_):
        axs[0].text(i, e[m]["trainable_parameters"] / 1e3, f"{e[m]['trainable_parameters'] / 1e3:.1f}k", ha="center",
                    va="bottom", fontsize=6)
    axs[0].set_ylabel("trainable parameters (thousands)")
    axs[1].bar(range(len(ms_)), [e[m]["head_seconds_median"] for m in ms_], 0.6, color=[COL[m] for m in ms_])
    for i, m in enumerate(ms_):
        axs[1].text(i, e[m]["head_seconds_median"], f"{e[m]['head_seconds_median']:.2f}s", ha="center", va="bottom", fontsize=6)
    axs[1].set_ylabel(f"refinement-head latency (s)\n{e['voxels'] / 1e6:.1f} M validation voxels")
    for ax in axs:
        ax.set_xticks(range(len(ms_)), [MLAB[m] for m in ms_], fontsize=6)
        _clean(ax)
    axs[0].set_title(f"{DSN[ds]} (Paris in T20)")
    return _save(fig, "F14_parameters_latency")


def fig_api(g):
    b = g["budget"] or {}
    ent = b.get("stage07r_entries") or {}
    if not ent:
        return None
    fig, ax = plt.subplots(figsize=(4.8, 2.4))
    ks = list(ent)
    v = [ent[k]["actual_usd"] for k in ks]
    ax.barh(range(len(ks)), v, 0.6, color=COL["E4_LG_CPAR"])
    for i, x in enumerate(v):
        ax.text(x, i, f" {x:.4f}", va="center", fontsize=6)
    ax.set_yticks(range(len(ks)), [k.replace("s07r_", "") for k in ks], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("USD (reconciled)")
    ax.set_title(f"Stage 07 Revised API spend {b.get('stage07r_spent_usd', 0):.4f} USD of the 2.00 USD stage cap")
    _clean(ax, "x")
    return _save(fig, "F15_api_expenditure")


def figures(g):
    out = [fig_architecture(), fig_mechanism(), fig_prior_comparison(g), fig_prior_heatmaps(g), fig_agreement(g)]
    if g["an"]:
        out += [fig_effective_modulation(g), fig_curves(g), fig_multiseed(g), fig_tradeoff(g), fig_perclass(g),
                fig_corrections(g), fig_pairs(g), fig_interventions(g)]
    out += [fig_efficiency(g), fig_api(g)]
    return [x for x in out if x]


# ============================================================================ reports
def _w(name, lines):
    (R / name).write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _mdt(name):
    p = R / "tables" / f"{name}.md"
    return p.read_text(encoding="utf-8").split("\n", 2)[2] if p.exists() else f"_{name}: N/A (not generated)_\n"


def answers(g):
    """Answers to the 17 scientific questions, computed from the aggregate results only."""
    c = g["cmp"] or {}
    P = c.get("per_dataset") or {}
    def cmp(ds, n):
        x = (P.get(ds, {}).get("comparisons", {}).get(n) or {}).get("mIoU")
        return x
    def say(n, label):
        parts = []
        for ds in DATASETS_:
            x = cmp(ds, n)
            if not x:
                parts.append(f"{DSN[ds]}: N/A")
            else:
                parts.append(f"{DSN[ds]} {x['mean_pp']:+.2f} pp (W/T/L {x['wins']}/{x['ties']}/{x['losses']})")
        return f"{label}: " + "; ".join(parts)
    q = {}
    q[1] = say("A_E3_minus_E2", "E3-CPAR − E2")
    q[2] = say("B_Rule_minus_E3", "E4-Rule − E3-CPAR")
    q[3] = say("C_LG_minus_E3", "E4-LG-CPAR − E3-CPAR")
    q[4] = say("D_LG_minus_Rule", "E4-LG-CPAR − E4-Rule (primary language-prior comparison)")
    cons = []
    for ds in DATASETS_:
        for n in ("A_E3_minus_E2", "B_Rule_minus_E3", "C_LG_minus_E3", "D_LG_minus_Rule"):
            x = cmp(ds, n)
            if x:
                cons.append(f"{DSN[ds]} {n.split('_', 1)[1]}: per-seed {', '.join(f'{v:+.2f}' for v in x['per_seed_pp'])}")
    q[5] = "; ".join(cons) or NA
    t = P.get("Toronto3D", {}).get("delta_vs_E2_pp", {})
    q[6] = "Toronto OA vs E2: " + ", ".join(f"{MLAB[m]} {v['OA']:+.2f} pp" for m, v in t.items()) if t else NA
    tt = P.get("Toronto3D", {}).get("comparisons", {}).get("A_E3_minus_E2", {})
    q[7] = ("Toronto 7-class mean (excl. Road_marking) differences: " + "; ".join(
        f"{n.split('_', 1)[1]} {(P['Toronto3D']['comparisons'][n].get('mIoU_7class') or {}).get('mean_pp', float('nan')):+.2f} pp"
        for n in ("A_E3_minus_E2", "B_Rule_minus_E3", "C_LG_minus_E3", "D_LG_minus_Rule")
        if "mIoU_7class" in P["Toronto3D"]["comparisons"].get(n, {}))) if tt else NA
    p15 = R / "tables/T15_candidate_pair_corrections.csv"
    if p15.exists():
        T = pd.read_csv(p15)
        best, worst = [], []
        for ds in DATASETS_:
            d = T[T["dataset"] == DSN[ds]]
            for m in ("E3_CPAR", "E4_Rule", "E4_LG_CPAR"):
                col = f"net_{MLAB[m]}"
                if col in d and "net_E2" in d:
                    diff = d[col] - d["net_E2"]
                    best.append(f"{DSN[ds]} {MLAB[m]}: {d['pair'].values[int(diff.argmax())]} ({diff.max():+.0f} pts vs E2)")
                    worst.append(f"{DSN[ds]} {MLAB[m]}: {d['pair'].values[int(diff.argmin())]} ({diff.min():+.0f} pts vs E2)")
        q[8], q[9] = "; ".join(best), "; ".join(worst)
    else:
        q[8] = q[9] = NA
    mod = []
    for ds in DATASETS_:
        for m in ("E4_Rule", "E4_LG_CPAR"):
            if m in avail(g, ds):
                mm = [runs(g, ds)[f"{m}_seed{s}"]["modulation"] for s in SEEDS]
                cc = [x["corr_learned_vs_prior"] for x in mm if x["corr_learned_vs_prior"] is not None]
                mod.append(f"{DSN[ds]} {MLAB[m]}: |learned| {np.mean([x['mean_abs_learned_log_weight'] for x in mm]):.3f} vs "
                           f"|prior| {np.mean([x['mean_abs_prior_log_weight'] for x in mm]):.3f}, corr(learned, prior) "
                           f"{np.mean(cc):+.2f}" if cc else f"{DSN[ds]} {MLAB[m]}: corr undefined")
    q[10] = "; ".join(mod) + (" (corr > 0: learned part reinforces the prior; < 0: compensates; ≈ 0: independent)" if mod else "") or NA
    if lg_ok(g):
        iv = []
        for ds in DATASETS_:
            base = np.array([runs(g, ds)[f"E4_LG_CPAR_seed{s}"]["interventions"]["llm"]["mIoU"] for s in SEEDS])
            iv.append(f"{DSN[ds]}: " + ", ".join(
                f"{bk} {100 * np.mean(np.array([runs(g, ds)[f'E4_LG_CPAR_seed{s}']['interventions'][bk]['mIoU'] for s in SEEDS]) - base):+.3f} pp"
                for bk in ("neutral", "rule", "shuffled_llm")))
        q[11] = "Inference-only prior swaps in trained E4-LG-CPAR: " + "; ".join(iv)
    else:
        q[11] = "N/A: E4-LG-CPAR not trained"
    q[12] = ("Capacity control: all three variants have identical trainable parameters and differ only in the frozen prior. "
             "Gains common to E3/Rule/LG are attributable to the modulation architecture; only LG − Rule and LG − E3 "
             "isolate the GPT prior (see Q3/Q4).")
    o = g["offline"] or {}
    q[13] = (f"Offline inference check passed={o.get('passed')}: openai imported={o.get('openai_imported')}, API key env "
             f"present={o.get('api_key_env_present')}, network attempts={len(o.get('network_connect_attempts', []))}" if o else NA)
    e = (g["eff"] or {}).get("Toronto3D", {})
    if "E2" in e and "E3_CPAR" in e:
        q[14] = (f"Toronto: +{e['E3_CPAR']['trainable_parameters'] - e['E2']['trainable_parameters']} trainable parameters, "
                 f"head latency {e['E2']['head_seconds_median']:.3f}s → {e['E3_CPAR']['head_seconds_median']:.3f}s on "
                 f"{e['voxels'] / 1e6:.1f} M voxels; prior buffer {e['E3_CPAR']['prior_buffer_bytes']} bytes")
    else:
        q[14] = NA
    b = g["budget"] or {}
    q[15] = (f"Stage 07 Revised {b.get('stage07r_spent_usd', 0):.4f} USD; cumulative {b.get('cumulative_spend_usd', 0):.4f} USD; "
             f"remaining safe {b.get('remaining_safe_application_budget_usd', 0):.4f} USD" if b else NA)
    q[16] = ("Suitable as a small-conference contribution only to the extent supported by outcome "
             f"{c.get('outcome', NA)} ({c.get('outcome_label', NA)}); report as validation evidence with three refinement "
             "seeds, a single frozen backbone and no held-out confirmation yet.")
    q[17] = (f"Frozen rule selects {MLAB.get(c.get('selected_method'), NA)}; Stage 08 readiness: {c.get('stage08_readiness', NA)} "
             "(decision for the research owner; Stage 08 is not launched).")
    return q


def reports(g, T, figs):
    c = g["cmp"] or {}
    q = answers(g)
    st = g["status"] or {}
    lim = ["Validation-only evidence; the held-out L002 / Lille2 splits and the official test set were not evaluated.",
           "One frozen PointNet++ backbone; three refinement seeds capture refinement-head variability only.",
           "The spatial block bootstrap captures spatial evaluation uncertainty only (not training variability).",
           "The rule prior was written by the AI agent (deterministic rule-based control with no dedicated "
           "LLM-generated pair-prior responses); it is not an independent human expert prior.",
           "The GPT prior is generic class-pair knowledge produced from class names and definitions only; no sample data, "
           "labels or statistics were sent. Its usefulness is judged only by the matched E4-LG vs E4-Rule / E3 comparison.",
           "The remote Linux account is shared; provider data handling follows the OpenAI terms (store=false requested; "
           "zero data retention is not claimed)."]
    _w("METHOD_ARCHITECTURE_REPORT.md", ["# LG-CPAR method and architecture", "",
        "LG-CPAR inserts one bounded, interpretable modulation step into the historical E2 refiner: the existing z-scored "
        "context descriptors are grouped into 10 feature groups (plus 6 unmodulated confidence controls); for each voxel "
        "the ordered Top-2 candidate pair (top1, top2) produces group weights w = exp(0.35 (tanh(a) − mean) + 0.30 P[top1, top2]) "
        "where a is the output of a small zero-initialised MLP over the two existing candidate embeddings and P is a frozen "
        "symmetric C×C×10 prior buffer. Everything else (backbone, structural branch, context branch, Top-2 head, loss, "
        "gate, optimiser, schedule, 50 epochs / 25,000 updates) is the unchanged E2 configuration.", "",
        "Variants differ only in P: E3-CPAR (all zeros), E4-Rule (deterministic rule ratings), E4-LG-CPAR (GPT-6.1 Terra "
        "generic ratings). All use the same 0–4 → prior transform: v = (r − 2)/2, v −= mean(v), p = v / max(1, max|v|).", "",
        "Figures F01 (architecture) and F02 (mechanism) are schematic.", "", "## Architecture", "", _mdt("T01_architecture_comparison"),
        "", "## Parameters", "", _mdt("T02_parameter_counts"), "", "## Verification (S10)", "",
        f"- passed: {(g['arch'] or {}).get('passed', NA)}; failed checks: {(g['arch'] or {}).get('failed', NA)}",
        f"- identity E3(init) vs E2(init), max |Δlogit| on real validation voxels: {(g['arch'] or {}).get('identity_max_abs_diff', NA)}",
        f"- models whose common initial weights equal historical E2 initial.pth: {(g['arch'] or {}).get('n_checked', NA)}"])
    _w("FEATURE_GROUP_SCHEMA.md", ["# Feature-group schema", "", _mdt("T03_feature_groups"), "",
        "Schema hashes: " + ", ".join(f"{DSN[ds]} {(g['schema'][ds] or {}).get('schema_sha256', NA)[:16]}" for ds in DATASETS_)])
    pg = g["pregen"] or {}
    _w("RULE_KNOWLEDGE_REPORT.md", ["# Rule Knowledge Bank (deterministic rule-based control)", "",
        "Written by the AI agent from coarse per-class geometric archetypes (configs/ugl_net/rule_prior.yaml); no "
        "dedicated LLM-generated pair-prior responses and no data statistics. Rating = 1 + min(|Δ archetype|, 3) per group; "
        "semantic context 3 if the classes' typical zones differ else 1; candidate support constant 2; Road–Road_marking "
        "(XYZ-indistinguishable paint) all 2 (neutral).", "", _mdt("T04_prior_bank_summary"), "",
        f"Frozen before any Stage 07 Revised API request at {pg.get('time', NA)} (private commit {str(pg.get('git_commit', NA))[:12]})."])
    kb = g["kb"] or {}
    _w("LLM_KNOWLEDGE_BANK_REPORT.md", ["# GPT Knowledge Bank", "",
        "Each request contained only: the taxonomy-local class names and generic definitions, the 10 feature-group "
        "definitions, the XYZ-only sensing assumption, the 0–4 rating scale and the JSON schema (store=false, Batch API). "
        "No point samples, descriptors, labels, statistics, coordinates, predictions, validation results or dataset names.",
        "", _mdt("T05_llm_bank_coverage_quality"), "", f"Connectivity test: {json.dumps((g['conn'] or {}).get('generation', NA))[:400]}",
        "", f"Frozen banks: {json.dumps((g['frozen'] or {}).get('bank_content_sha256', NA))}"])
    _w("KNOWLEDGE_QUALITY_REPORT.md", ["# Knowledge quality", "", _mdt("T06_rule_gpt_agreement"), "",
        f"QC flags: {json.dumps(kb.get('qc_flags', NA))}", f"Review verdicts: {json.dumps((kb.get('review') or {}).get('verdicts', NA))}",
        "", "Agreement with the rule prior is descriptive only — it is not evidence of correctness of either prior."])
    _w("MATCHED_TRAINING_REPORT.md", ["# Matched training", "",
        "All 18 runs: historical E2 trainer, same data, sampler stream, loss, optimiser (AdamW 1e-3, wd 1e-4), cosine "
        "horizon 200 epochs, bf16, clipping 1.0, 50 epochs × 500 updates, best-validation-mIoU checkpoint. Common "
        "initial weights equal historical E2 initial.pth of the same dataset/seed; modulator initialised from a private "
        "generator (identical across variants).", "", _mdt("T08_training_inventory"),
        "", f"Protocol sha256 {g['proto_sha'].get('sha256', NA)} (private commit {str(g['proto_sha'].get('remote_private_git_commit', NA))[:12]})."])
    _w("VALIDATION_COMPARISON.md", ["# Validation comparison", "", _mdt("T09_main_validation_comparison"), "",
        _mdt("T12_paired_differences"), "", _mdt("T17_fixed_operating_points"), "", _mdt("T14_toronto_seven_class")])
    _w("MULTI_SEED_ANALYSIS.md", ["# Multi-seed analysis", "", _mdt("T10_per_seed_results"), "", _mdt("T11_mean_and_sample_sd")])
    _w("CLASS_PAIR_ANALYSIS.md", ["# Class-pair analysis", "", _mdt("T13_per_class_iou"), "", _mdt("T15_candidate_pair_corrections"),
        "", _mdt("T16_beneficial_harmful_switches"), "", f"Most improved pairs vs E2: {q[8]}", "", f"Most harmed pairs vs E2: {q[9]}"])
    _w("MODULATION_INTERPRETABILITY.md", ["# Modulation interpretability", "", _mdt("T18_modulation_statistics"), "", q[10], "",
        "Feature-group masking sensitivity (diagnostic, masked group set to the training mean): see ANALYSIS.json "
        "runs.*.masking; summarised in notebook 04 S5."])
    _w("PRIOR_INTERVENTION_REPORT.md", ["# Prior interventions (inference only)", "", _mdt("T19_prior_interventions"), "", q[11], "",
        "Interpretation: a model that uses its prior should lose accuracy when the prior is replaced; similar accuracy "
        "under neutral / rule / shuffled priors indicates the learned modulator does not depend on the GPT prior content."])
    _w("COMPUTATIONAL_EFFICIENCY.md", ["# Computational efficiency", "", _mdt("T20_computational_efficiency"), "", q[13], "", q[14]])
    _w("API_COST_REPORT.md", ["# API cost", "", _mdt("T07_api_expenditure"), "", q[15], "",
        "Every submission checked actual + unresolved reservations + worst-case new cost + safety reserve ≤ authorised "
        "budget and the Stage 07 Revised cap of 2.00 USD (entries prefixed s07r_)."])
    _w("FINAL_MODEL_RECOMMENDATION.md", ["# Final model recommendation (validation only)", "",
        f"Outcome **{c.get('outcome', NA)} — {c.get('outcome_label', NA)}**; selected: **{MLAB.get(c.get('selected_method'), NA)}**; "
        f"Stage 08 readiness: {c.get('stage08_readiness', NA)}.", "", _mdt("T21_decision_matrix"), "",
        "Rules (frozen in FROZEN_STAGE07_REVISED_PROTOCOL.json before the first main run):", "",
        *[f"- {k}: {v}" for k, v in (c.get("rules") or {}).items()], "",
        "Held-out evaluation (Stage 08) is not launched; it requires the research owner's decision."])
    save_json(R / "FINAL_MODEL_RECOMMENDATION.json", {k: c.get(k) for k in ("outcome", "outcome_label", "selected_method",
                                                                           "stage08_readiness", "acceptable_improvement",
                                                                           "dataset_averaged_mean_mIoU", "lg_available")})
    rel = g["related"]
    nov = ["# Novelty positioning (short related-work check)", ""]
    if rel:
        nov += ["| Work | Venue / status | Relevant mechanism | Difference from LG-CPAR |", "|---|---|---|---|"]
        nov += [f"| {r['title']} ({r['authors']}, {r['year']}) [{r['link']}] | {r['venue']} | {r['mechanism']} | {r['difference']} |"
                for r in rel["references"]]
        nov += ["", rel.get("positioning", ""), "", "Checked: " + rel.get("checked", "")]
    else:
        nov += ["N/A — literature check not recorded (configs/ugl_net/stage07_revised_related_work.json missing)."]
    nov += ["", "No claim of being first is made. The potential contribution is the specific combination of "
            "uncertainty-selected Top-2 class-pair refinement, interpretable feature-group modulation and an offline, "
            "frozen language-generated class-pair prior evaluated against matched neutral and rule priors."]
    _w("NOVELTY_POSITIONING.md", nov)
    # English final report
    en = ["# Stage 07 Revised — LG-CPAR final report (English)", "", f"Generated {now()} from saved artifacts. Final status: "
          f"**{st.get('final_status', 'see EXECUTION_STATUS.json')}**.", "", "## Scientific answers", ""]
    en += [f"{i}. {q[i]}" for i in range(1, 18)]
    en += ["", "## Main results", "", _mdt("T09_main_validation_comparison"), "", "## Paired comparisons", "",
           _mdt("T12_paired_differences"), "", "## Decision", "", _mdt("T21_decision_matrix"), "", "## Limitations", ""]
    en += [f"- {x}" for x in lim]
    en += ["", "## Figures", ""] + [f"- figures/{x}.png / .pdf" for x in figs]
    _w("STAGE07_REVISED_FINAL_REPORT_EN.md", en)
    vi = ["# Stage 07 Revised — Báo cáo cuối LG-CPAR (tự động sinh từ artifact đã lưu)", "",
          f"Trạng thái cuối: **{st.get('final_status', 'xem EXECUTION_STATUS.json')}**. Kết cục theo luật đã đóng băng: "
          f"**{c.get('outcome', NA)} — {c.get('outcome_label', NA)}**; phương pháp được chọn: **{MLAB.get(c.get('selected_method'), NA)}**; "
          f"Stage 08: {c.get('stage08_readiness', NA)} (do chủ nghiên cứu quyết định, không tự chạy).", "",
          "## Trả lời các câu hỏi khoa học (số liệu thật, chỉ tập validation)", ""]
    vi += [f"{i}. {q[i]}" for i in range(1, 18)]
    vi += ["", "## Kết quả chính", "", _mdt("T09_main_validation_comparison"), "", "## So sánh ghép cặp theo seed", "",
           _mdt("T12_paired_differences"), "", "## Giới hạn", "", *[f"- {x}" for x in lim]]
    _w("STAGE07_REVISED_FINAL_REPORT.md", vi)
    reg = g["reg"]
    save_json(R / "EXPERIMENT_REGISTRY.json", reg)
    summ = {"stage": "stage07_revised", "method": "LG-CPAR", "generated": now(), "final_status": st.get("final_status"),
            "outcome": c.get("outcome"), "outcome_label": c.get("outcome_label"), "selected_method": c.get("selected_method"),
            "stage08_readiness": c.get("stage08_readiness"), "lg_available": lg_ok(g),
            "protocol_sha256": g["proto_sha"].get("sha256"), "budget": {k: (g["budget"] or {}).get(k) for k in (
                "stage07r_spent_usd", "historical_spend_usd", "cumulative_spend_usd", "outstanding_reservations_usd",
                "remaining_safe_application_budget_usd")},
            "runs_completed": sum(v.get("status") == "COMPLETED" for v in reg.values()),
            "mean_mIoU": {ds: {m: float(np.mean(vals(g, ds, m, "mIoU"))) for m in avail(g, ds)} for ds in DATASETS_} if g["an"] else None,
            "mean_OA": {ds: {m: float(np.mean(vals(g, ds, m, "OA"))) for m in avail(g, ds)} for ds in DATASETS_} if g["an"] else None,
            "E0": {ds: {k: g["an"]["datasets"][ds]["E0"][k] for k in ("mIoU", "OA")} for ds in DATASETS_} if g["an"] else None,
            "answers": q, "tables": list(T), "figures": figs, "integrity": g["integrity"], "heldout_evaluated": False}
    save_json(R / "STAGE07_REVISED_SUMMARY.json", summ)


def main():
    R.mkdir(parents=True, exist_ok=True)
    g = gather()
    T = tables(g)
    xl = excel(T)
    figs = figures(g)
    reports(g, T, figs)
    print(f"tables {len(T)} (xlsx {xl}), figures {len(figs)}")


if __name__ == "__main__":
    main()
