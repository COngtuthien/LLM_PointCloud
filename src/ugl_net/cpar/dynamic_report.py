"""Stage 07B reports, tables (T01-T20: CSV/MD/TeX + xlsx) and figures (F01-F13: PNG 300 dpi + PDF) from saved
aggregate artifacts only. No API client, no network, no training. Missing inputs -> N/A with a reason, never invented.
Figures are aggregate or schematic (schematics are labelled as such); no point-cloud geometry is rendered.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.ugl_net.common import DATASETS_, OUT, PROJECT_ROOT, SEEDS, load_json, run_dir, save_json  # noqa: E402
from src.ugl_net.cpar.dynamic_analysis import COMPARISONS  # noqa: E402
from src.ugl_net.cpar.feature_groups import GROUP_IDS  # noqa: E402
from src.ugl_net.cpar.report import _arrow, _box, _clean, _schematic  # noqa: E402
from src.ugl_net.stage06_07_report import save_table  # noqa: E402
from src.utils.common import now  # noqa: E402

R = PROJECT_ROOT / "results/ugl_net_stage07b"
LOGS = PROJECT_ROOT / "research_logs/ugl_net_stage07b"
A = OUT / "stage07b/analysis"
DSN = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
HIST = ["E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR"]
DYN = ["E5_Dynamic", "E6_Dynamic_Rule", "E6_Dynamic_LG"]
ALL = HIST + DYN
MLAB = {"E0": "E0", "E1": "E1", "E2": "E2", "E3_CPAR": "E3-CPAR", "E4_Rule": "E4-Rule", "E4_LG_CPAR": "E4-LG",
        "E5_Dynamic": "E5-Dynamic", "E6_Dynamic_Rule": "E6-Dyn-Rule", "E6_Dynamic_LG": "E6-Dyn-LG"}
# fixed categorical order (identity follows the method, never its rank); static = lighter tint of the same hue
COL = {"E0": "#c9c9c9", "E1": "#9a9a9a", "E2": "#555555", "E3_CPAR": "#9cc3ef", "E4_Rule": "#8fdcc8",
       "E4_LG_CPAR": "#f8b98f", "E5_Dynamic": "#257de0", "E6_Dynamic_Rule": "#00a383", "E6_Dynamic_LG": "#e2621b"}
INK, INK2, GRID = "#222222", "#555555", "#ececec"
NA = "N/A"
CMPLAB = {"A_Dyn_minus_E2": "A: E5-Dyn − E2", "B1_Dyn_minus_E3CPAR": "B: E5-Dyn − E3-CPAR",
          "B2_DynRule_minus_E4Rule": "B: E6-Dyn-Rule − E4-Rule", "B3_DynLG_minus_E4LG": "B: E6-Dyn-LG − E4-LG",
          "C_DynRule_minus_Dyn": "C: E6-Dyn-Rule − E5-Dyn", "D_DynLG_minus_Dyn": "D: E6-Dyn-LG − E5-Dyn",
          "E_DynLG_minus_DynRule": "E: E6-Dyn-LG − E6-Dyn-Rule (primary LG test)",
          "X_DynRule_minus_E2": "E6-Dyn-Rule − E2", "X_DynLG_minus_E2": "E6-Dyn-LG − E2"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#8a8a8a", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 9, "axes.titlecolor": INK, "legend.frameon": False})


# ============================================================================ data
def gather():
    g = {"an": load_json(A / "ANALYSIS.json"), "eff": load_json(A / "EFFICIENCY.json"),
         "cmp": load_json(R / "COMPARISONS.json"), "arch": load_json(LOGS / "S02_architecture.json", {}),
         "reg": load_json(LOGS / "EXPERIMENT_REGISTRY.json", {}), "status": load_json(LOGS / "EXECUTION_STATUS.json", {}),
         "offline": load_json(LOGS / "OFFLINE_INFERENCE_CHECK.json"), "s00": load_json(LOGS / "S00_inspection.json", {}),
         "proto_sha": load_json(R / "FROZEN_STAGE07B_PROTOCOL.sha256.json", {}),
         "tests": load_json(LOGS / "FULL_TEST_SUITE.json", {}), "smoke": load_json(LOGS / "S04_smoke.json", {}),
         "integrity": load_json(LOGS / "S14_integrity_comparison.json"), "dry": load_json(LOGS / "S04_analysis_dryrun.json", {})}
    g["hist"] = {}
    for m in ALL:
        for ds in DATASETS_:
            for s in SEEDS:
                p = run_dir(m, ds, s) / "training_history.csv"
                if p.exists():
                    g["hist"][(m, ds, s)] = pd.read_csv(p)
    return g


def D_(g, ds):
    return (g["an"] or {}).get("datasets", {}).get(ds, {})


def avail(g, ds):
    D = D_(g, ds)
    return HIST + [m for m in DYN if m in D.get("methods", [])] if D else []


def rec(g, ds, m, s, table="A"):
    """Evaluation record (primary/secondary) of one run; historical methods identical in both tables."""
    D = D_(g, ds)
    if m in HIST:
        return D["historical_runs"][f"{m}_seed{s}"]
    r = D["runs"][f"{m}_seed{s}"]
    return r[table] if "primary" in r.get(table, {}) else r["A"]


def vals(g, ds, m, key, table="A", setting="primary"):
    return np.array([rec(g, ds, m, s, table)[setting].get(key, np.nan) for s in SEEDS], float)


def ms(v, scale=100, nd=2):
    v = np.asarray(v, float) * scale
    if not len(v) or np.isnan(v).all():
        return NA
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else f"{v.mean():.{nd}f}"


def f(x, nd=2, scale=1.0):
    return NA if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * scale:.{nd}f}"


def e1_row(g, ds):
    e = ((g["s00"] or {}).get("exact") or {}).get(ds, {}).get("E1")
    return e


# ============================================================================ tables
def tables(g):
    T = {}
    st = lambda df, n, cap: T.__setitem__(n, save_table(R, df, n, cap))  # noqa: E731
    a = g["arch"] or {}
    pdx = a.get("per_dataset", {})
    # T01 architecture
    rows = [{"method": "E2 (historical)", "context modulation": "none", "conditioning": "—", "prior buffer": "none",
             "added modules": "—"},
            {"method": "Static CPAR (E3/E4, historical)", "context modulation":
             "w = exp(0.35 (tanh a(c1,c2) − mean) + 0.30 P[c1,c2]) — one weight vector per ordered candidate pair",
             "conditioning": "candidate embeddings only", "prior buffer": "neutral / rule / GPT",
             "added modules": "pair MLP 32 → 32 → G"},
            {"method": "Dynamic CPAR (E5/E6, this stage)", "context modulation":
             "w = exp(0.35 centre(g ⊙ tanh a(u)) + 0.30 centre(g ⊙ P[c1,c2])) — per voxel",
             "conditioning": "u = [z-scored context x | e1(top1) | e2(top2)]",
             "prior buffer": "E5 neutral / E6 rule / E6 GPT (Stage 07R banks, reused)",
             "added modules": "encoder (D+32) → 64 → 32 (SiLU); mod head 32 → G (zero init); gate head 32 → G (σ, init 0.5)"}]
    st(pd.DataFrame(rows), "T01_architecture_comparison", "E2, static CPAR and Dynamic CPAR (identical E2 backbone, loss and head)")
    # T02 parameters
    rows = []
    for ds in DATASETS_:
        p = pdx.get(ds, {})
        eff = (g["eff"] or {}).get(ds, {})
        st_n = eff.get("E3_CPAR", {}).get("trainable_parameters", NA)
        rows.append({"dataset": DSN[ds], "E2": p.get("e2_trainable_parameters", NA), "static CPAR": st_n,
                     "Dynamic (each variant)": p.get("dynamic_trainable_parameters", NA),
                     "added vs E2": p.get("overhead_vs_E2", NA), "added %": f(p.get("overhead_pct_vs_E2")),
                     "encoder": p.get("dynamic_encoder_parameters", NA), "modulation head": p.get("modulation_head_parameters", NA),
                     "gating head": p.get("gating_head_parameters", NA),
                     "identical across E5/E6 variants": (a.get("checks", {}).get(
                         f"{ds}: equal trainable parameter count across variants and seeds", {}).get("ok", NA)),
                     "initial prior strength vs static, Rule / GPT": " / ".join(
                         f((p.get(e) or {}).get("ratio_dynamic_init_to_static"), 2) for e in ("E6_Dynamic_Rule", "E6_Dynamic_LG"))})
    st(pd.DataFrame(rows), "T02_parameter_counts", "Trainable parameters (refinement head only; frozen backbone excluded)")
    if not g["an"]:
        return T
    # T03 adaptive training (Table B details)
    rows = []
    for ds in DATASETS_:
        for m in [x for x in DYN if x in D_(g, ds).get("methods", [])]:
            for s in SEEDS:
                t = D_(g, ds)["runs"][f"{m}_seed{s}"]["training"]
                rows.append({"dataset": DSN[ds], "method": MLAB[m], "seed": s, "epochs": t["epochs_trained"],
                             "updates": t["optimizer_updates"], "best epoch (≤50)": t["best_epoch_within_50"],
                             "best epoch (overall)": t["best_epoch_overall"], "stop reason": t["stop_reason"],
                             "extended >100": t["extended_beyond_100"], "final LR": f"{t['final_lr']:.2e}",
                             "ES counter": t["early_stopping_counter_final"],
                             "train min": f((t["train_seconds"] or 0) / 60, 1)})
    st(pd.DataFrame(rows), "T03_adaptive_training_summary", "Adaptive training of the 18 Dynamic runs (historical E2 protocol)")
    # T04 / T05 matched tables
    for name, table, cap in (("T04_tableA_matched_50_epochs", "A", "Table A (primary): best checkpoint within epochs 1–50; "
                              "historical methods are 50-epoch runs"),
                             ("T05_tableB_adaptive", "B", "Table B: best checkpoint over the complete adaptive run")):
        rows = []
        for ds in DATASETS_:
            E0 = D_(g, ds)["E0"]
            rows.append({"dataset": DSN[ds], "method": "E0", "mIoU (%)": f(E0["mIoU"], 2, 100), "OA (%)": f(E0["OA"], 2, 100),
                         "mAcc (%)": f(E0.get("mAcc"), 2, 100), "macro F1 (%)": f(E0.get("macro_F1"), 2, 100),
                         "ΔmIoU vs E2 (pp)": NA, "net corrected points": NA, "epochs": "—"})
            e1 = e1_row(g, ds)
            if e1:
                rows.append({"dataset": DSN[ds], "method": "E1", "mIoU (%)": f(e1["mIoU"], 2, 100), "OA (%)": f(e1["OA"], 2, 100),
                             "mAcc (%)": NA, "macro F1 (%)": NA, "ΔmIoU vs E2 (pp)": NA, "net corrected points": NA,
                             "epochs": "historical"})
            e2 = vals(g, ds, "E2", "mIoU")
            for m in avail(g, ds):
                v = vals(g, ds, m, "mIoU", table)
                if m in HIST:
                    ep = "50"
                else:
                    tr = [D_(g, ds)["runs"][f"{m}_seed{s}"]["training"] for s in SEEDS]
                    ep = "/".join(str(t["best_epoch_within_50"] if table == "A" else t["best_epoch_overall"]) for t in tr)
                    ep = f"best ep {ep}"
                rows.append({"dataset": DSN[ds], "method": MLAB[m], "mIoU (%)": ms(v), "OA (%)": ms(vals(g, ds, m, "OA", table)),
                             "mAcc (%)": ms(vals(g, ds, m, "mAcc", table)), "macro F1 (%)": ms(vals(g, ds, m, "macro_F1", table)),
                             "ΔmIoU vs E2 (pp)": NA if m == "E2" else f"{100 * (v - e2).mean():+.2f}",
                             "net corrected points": f"{vals(g, ds, m, 'net_corrected_points', table).mean():+,.0f}",
                             "epochs": ep})
        st(pd.DataFrame(rows), name, cap)
    # T06 per-seed (Table A)
    rows = []
    for ds in DATASETS_:
        for m in avail(g, ds):
            for s in SEEDS:
                p = rec(g, ds, m, s)["primary"]
                rows.append({"dataset": DSN[ds], "method": MLAB[m], "seed": s, "mIoU (%)": f(p["mIoU"], 2, 100),
                             "OA (%)": f(p["OA"], 2, 100), "mAcc (%)": f(p["mAcc"], 2, 100),
                             "macro F1 (%)": f(p["macro_F1"], 2, 100), "net corrected": f"{p['net_corrected_points']:+,.0f}"})
    st(pd.DataFrame(rows), "T06_per_seed_results", "Per-seed validation results (Table A)")
    # T07 / T08 comparisons
    c = g["cmp"] or {}
    for name, key, cap in (("T07_comparisons_tableA", "comparisons", "Seed-paired comparisons, Table A (primary)"),
                           ("T08_comparisons_tableB", "comparisons_B", "Seed-paired comparisons, Table B (adaptive)")):
        rows = []
        for ds in DATASETS_:
            P = (c.get("per_dataset") or {}).get(ds, {}).get(key, {})
            for n in COMPARISONS:
                x = P.get(n, {})
                if "mIoU" not in x:
                    rows.append({"dataset": DSN[ds], "comparison": CMPLAB[n], "per-seed ΔmIoU (pp)": NA})
                    continue
                mi, oa, bs = x["mIoU"], x["OA"], x.get("spatial_block_bootstrap") or {}
                rows.append({"dataset": DSN[ds], "comparison": CMPLAB[n],
                             "per-seed ΔmIoU (pp)": " / ".join(f"{v:+.2f}" for v in mi["per_seed"]),
                             "mean ΔmIoU (pp)": f"{mi['mean']:+.3f}", "SD": f(mi['sd'], 3),
                             "W/T/L": f"{mi['wins']}/{mi['ties']}/{mi['losses']}",
                             "block-bootstrap 95% CI (pp)": f"[{bs['ci_low_pp']:+.3f}, {bs['ci_high_pp']:+.3f}]" if bs else NA,
                             "mean ΔOA (pp)": f"{oa['mean']:+.3f}",
                             "Δ net corrected points": f"{x['net_corrected_points']['mean']:+,.0f}",
                             "Δ 7-class mIoU (pp)": f"{x['mIoU_7class']['mean']:+.3f}" if "mIoU_7class" in x else "—"})
        st(pd.DataFrame(rows), name, cap)
    # T09 common budget
    rows = []
    for ds in DATASETS_:
        for sk, v in (D_(g, ds).get("common_budget") or {}).items():
            r = {"dataset": DSN[ds], "seed": sk.replace("seed", ""), "common epochs": v["common_epochs"],
                 "common updates": v["common_updates"]}
            for m, x in v["best_val_mIoU_within_common"].items():
                r[f"{MLAB[m]} best val mIoU (%)"] = f(x, 2, 100)
            rows.append(r)
    st(pd.DataFrame(rows), "T09_common_budget_comparison",
       "Matched Dynamic triplets at the largest common completed budget (training-time validation score, primary setting)")
    # T10 per-class IoU
    rows = []
    for ds in DATASETS_:
        names = D_(g, ds)["classes"]
        for n in names:
            r = {"dataset": DSN[ds], "class": n}
            e2 = np.mean([rec(g, ds, "E2", s)["primary"]["IoU"][n] for s in SEEDS])
            for m in avail(g, ds):
                v = np.mean([rec(g, ds, m, s)["primary"]["IoU"][n] for s in SEEDS])
                r[MLAB[m]] = f"{100 * v:.2f}" if m == "E2" else f"{100 * v:.2f} ({100 * (v - e2):+.2f})"
            rows.append(r)
    st(pd.DataFrame(rows), "T10_per_class_iou", "Per-class IoU (%), seed mean, Table A; (Δ vs E2 in pp)")
    # T11 precision / recall
    rows = []
    for ds in DATASETS_:
        for n in D_(g, ds)["classes"]:
            r = {"dataset": DSN[ds], "class": n}
            for m in ["E2"] + [x for x in DYN if x in avail(g, ds)]:
                pc = [rec(g, ds, m, s)["primary"]["per_class"][n] for s in SEEDS]
                r[f"{MLAB[m]} P"] = f"{100 * np.mean([x['precision'] for x in pc]):.2f}"
                r[f"{MLAB[m]} R"] = f"{100 * np.mean([x['recall'] for x in pc]):.2f}"
            rows.append(r)
    st(pd.DataFrame(rows), "T11_per_class_precision_recall", "Per-class precision / recall (%), seed mean, Table A")
    # T12 corrections
    rows = []
    for ds in DATASETS_:
        for m in avail(g, ds):
            rows.append({"dataset": DSN[ds], "method": MLAB[m],
                         "beneficial (raw pts)": f"{vals(g, ds, m, 'corrected').mean():,.0f}",
                         "harmful (raw pts)": f"{vals(g, ds, m, 'corrupted').mean():,.0f}",
                         "net corrected": f"{vals(g, ds, m, 'net_corrected_points').mean():+,.0f}",
                         "switch rate (voxels, %)": f(vals(g, ds, m, "switch_rate_voxels").mean(), 3, 100)})
    st(pd.DataFrame(rows), "T12_corrections", "Beneficial / harmful switches (raw points, seed mean, Table A)")
    # T13 candidate pairs
    rows = []
    for ds in DATASETS_:
        names = D_(g, ds)["classes"]
        C = len(names)
        net = {m: np.mean([np.array(rec(g, ds, m, s)["primary"]["pair_corrected"]) -
                           np.array(rec(g, ds, m, s)["primary"]["pair_corrupted"]) for s in SEEDS], 0) for m in avail(g, ds)}
        sw = np.mean([np.array(rec(g, ds, "E2", s)["primary"]["pair_switched_voxels"]) for s in SEEDS], 0)
        tot = sum(np.abs(v) for v in net.values()) + sw
        order = np.dstack(np.unravel_index(np.argsort(-tot.ravel()), (C, C)))[0][:10]
        for i, j in order:
            r = {"dataset": DSN[ds], "pair (top1 → top2)": f"{names[i]} → {names[j]}"}
            for m in avail(g, ds):
                r[f"net {MLAB[m]}"] = f"{net[m][i, j]:+,.0f}"
            rows.append(r)
    st(pd.DataFrame(rows), "T13_candidate_pair_corrections", "Net corrected raw points per ordered candidate pair (top 10)")
    # T14 Toronto 7-class / Road_marking
    rows = []
    ds = "Toronto3D"
    if D_(g, ds):
        for m in avail(g, ds):
            rows.append({"method": MLAB[m], "8-class mIoU (%)": ms(vals(g, ds, m, "mIoU")),
                         "7-class mIoU excl. Road_marking (%)": ms(vals(g, ds, m, "mIoU_7class_excl_Road_marking")),
                         "Road_marking IoU (%)": ms([rec(g, ds, m, s)["primary"]["IoU"]["Road_marking"] for s in SEEDS]),
                         "Road IoU (%)": ms([rec(g, ds, m, s)["primary"]["IoU"]["Road"] for s in SEEDS])})
    st(pd.DataFrame(rows), "T14_toronto_7class_road_marking", "Toronto-3D diagnostic without Road_marking (Table A)")
    # T15 secondary operating points
    rows = []
    for ds in DATASETS_:
        sec = (g["an"]["secondary"] or {}).get(ds, {})
        for m in avail(g, ds):
            rows.append({"dataset": DSN[ds], "operating point": f"{100 * sec.get('budget', 0):.0f}% / {sec.get('threshold')}",
                         "method": MLAB[m], "mIoU (%)": ms(vals(g, ds, m, "mIoU", "A", "secondary")),
                         "OA (%)": ms(vals(g, ds, m, "OA", "A", "secondary"))})
    st(pd.DataFrame(rows), "T15_secondary_operating_points", "Secondary operating points from Stage 05B (Table A)")
    # T16 dynamic modulation statistics
    rows = []
    for ds in DATASETS_:
        for m in [x for x in DYN if x in avail(g, ds)]:
            for s in SEEDS:
                b = D_(g, ds)["runs"][f"{m}_seed{s}"].get("dynamic_behaviour") or {}
                rows.append({"dataset": DSN[ds], "method": MLAB[m], "seed": s, "gate mean": f(b.get("gate_mean"), 3),
                             "gate SD": f(b.get("gate_sd"), 3), "gate saturation (<0.05 or >0.95)": f(b.get("gate_saturation_fraction"), 3),
                             "within-pair share of log-w variance": f(b.get("within_pair_variance_fraction"), 3),
                             "within-pair SD (mean)": f(b.get("within_pair_sd_mean"), 4),
                             "between-pair SD of means": f(b.get("between_pair_sd_of_means"), 4),
                             "|learned| term": f(b.get("learned_mean_abs"), 4),
                             "|effective prior| term": f(b.get("effective_prior_mean_abs"), 4),
                             "weight range": f"{f(b.get('min_weight'), 3)}–{f(b.get('max_weight'), 3)}"})
    st(pd.DataFrame(rows), "T16_dynamic_modulation_statistics",
       "Per-voxel modulation on the primary-gate voxels (best checkpoint ≤50 epochs); descriptive, not causal")
    # T17 gate relationships
    rows = []
    for ds in DATASETS_:
        for m in [x for x in DYN if x in avail(g, ds)]:
            bs = [D_(g, ds)["runs"][f"{m}_seed{s}"].get("dynamic_behaviour") or {} for s in SEEDS]
            r = {"dataset": DSN[ds], "method": MLAB[m]}
            for k in ("uncertainty_margin", "column_height(mean z)", "local_vertical_offset(mean z)",
                      "linearity(mean z)", "planarity(mean z)", "candidate_support(mean z)"):
                v = [b.get("spearman_gate_mean_vs", {}).get(k) for b in bs]
                v = [x for x in v if x is not None]
                r[f"ρ(gate, {k.replace('(mean z)', '')})"] = f(np.mean(v), 3) if v else NA
            for k in ("E2_correct", "E2_wrong"):
                v = [((b.get("gate_by_E2_correctness(diagnostic)") or {}).get(k) or {}).get("gate_mean") for b in bs]
                v = [x for x in v if x is not None]
                r[f"gate given {k}"] = f(np.mean(v), 3) if v else NA
            for k in ("gt_is_top1(keep_correct)", "gt_is_top2(switch_correct)", "gt_neither"):
                v = [((b.get("gate_by_gt_category(diagnostic)") or {}).get(k) or {}).get("gate_mean") for b in bs]
                v = [x for x in v if x is not None]
                r[f"gate given {k.split('(')[0]}"] = f(np.mean(v), 3) if v else NA
            rows.append(r)
    st(pd.DataFrame(rows), "T17_gate_relationships",
       "Gate associations (Spearman ρ, seed mean; GT/E2-error categories are local diagnostics only)")
    # T18 interventions
    rows = []
    for ds in DATASETS_:
        rr = [D_(g, ds)["runs"].get(f"E6_Dynamic_LG_seed{s}", {}).get("interventions") for s in SEEDS]
        if not all(rr):
            continue
        for n in rr[0]:
            d = 100 * np.array([x[n]["mIoU"] - x["llm"]["mIoU"] for x in rr])
            rows.append({"dataset": DSN[ds], "intervention": n, "mIoU (%)": ms([x[n]["mIoU"] for x in rr]),
                         "Δ vs trained GPT prior (pp)": f"{d.mean():+.3f}", "per seed (pp)": " / ".join(f"{v:+.3f}" for v in d),
                         "OA (%)": ms([x[n]["OA"] for x in rr]), "net corrected": f"{np.mean([x[n]['net_corrected_points'] for x in rr]):+,.0f}",
                         "mean |Δ log w|": f(np.mean([x[n]["mean_abs_change_log_w"] for x in rr]), 4),
                         "mean gate": f(np.mean([x[n]["mean_gate"] for x in rr]), 3)})
    st(pd.DataFrame(rows), "T18_prior_interventions",
       "Inference-only interventions on trained E6-Dyn-LG models (no retraining; diagnostic)")
    # T19 efficiency
    rows = []
    for ds in DATASETS_:
        for m, e in ((g["eff"] or {}).get(ds) or {}).items():
            if m == "voxels":
                continue
            rows.append({"dataset": DSN[ds], "method": MLAB[m], "trainable parameters": e["trainable_parameters"],
                         "MACs/voxel (est.)": e["macs_per_voxel_estimate"], "head latency (s)": f(e["head_seconds_median"], 3),
                         "head M voxel/s": f(e["head_voxels_per_second"] / 1e6, 1),
                         "end-to-end (s, est.)": f(e["end_to_end_seconds_estimate"], 1),
                         "train s/epoch (seed 42)": f(e["training_seconds_per_epoch_seed42"], 1),
                         "peak VRAM GB (seed 42)": f(e["training_peak_vram_GB_seed42"], 2)})
    st(pd.DataFrame(rows), "T19_computational_efficiency",
       "Efficiency on the full validation split (RTX 3090, shared server; head = cached refinement only)")
    # T20 decision matrix
    rows = []
    for ds in DATASETS_:
        P = (c.get("per_dataset") or {}).get(ds, {})
        mm = P.get("meaningful", {})
        r = {"dataset": DSN[ds]}
        for m in DYN:
            x = mm.get(m)
            r[f"{MLAB[m]} vs E2"] = (f"{x['mean_dmIoU_pp']:+.2f} pp, OA {x['mean_dOA_pp']:+.2f}, {x['positive_seeds']}/3 +, "
                                     f"worst class {x['worst_class_dIoU_pp']:+.2f} → {'meaningful' if x['meaningful'] else 'not meaningful'}"
                                     if x else NA)
        r["LG promising"] = P.get("LG_promising", NA)
        r["LG CI excl. 0"] = P.get("LG_ci_excludes_zero", NA)
        rows.append(r)
    rows.append({"dataset": "decision", f"{MLAB['E5_Dynamic']} vs E2": f"outcome {c.get('outcome', NA)} — {c.get('outcome_label', NA)}",
                 f"{MLAB['E6_Dynamic_Rule']} vs E2": f"selected {MLAB.get(c.get('selected_method'), NA)}",
                 f"{MLAB['E6_Dynamic_LG']} vs E2": c.get("final_evaluation_readiness", NA), "LG promising": c.get("status", NA),
                 "LG CI excl. 0": f"LG strong: {c.get('LG_strong', NA)}"})
    st(pd.DataFrame(rows), "T20_decision_matrix", "Frozen decision rules applied to Table A (validation only)")
    return T


def excel(T):
    try:
        with pd.ExcelWriter(R / "tables/STAGE07B_TABLES.xlsx") as w:
            for k, df in T.items():
                df.to_excel(w, sheet_name=k[:31], index=False)
        return True
    except Exception:  # noqa: BLE001 (openpyxl missing -> CSV/MD/TeX remain)
        return False


# ============================================================================ figures
def _save(fig, name):
    d = R / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.05 if fig.texts else 0, 1, 1))   # keep footnotes clear of tick labels
    fig.savefig(d / f"{name}.png", dpi=300)
    fig.savefig(d / f"{name}.pdf")
    plt.close(fig)
    return name


def _save_fixed(fig, name):
    d = R / "figures"     # this stage's results folder (never the Stage 07R one)
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", dpi=300)
    fig.savefig(d / f"{name}.pdf")
    plt.close(fig)
    return name


def fig_architecture():
    fig, ax = _schematic(7.2, 3.3)
    fs = 6
    dyn = "#eaf2fc"
    B = [(0.01, 0.70, 0.11, 0.16, "XYZ point cloud", None), (0.15, 0.70, 0.12, 0.16, "frozen\nPointNet++ (R2)", None),
         (0.31, 0.80, 0.14, 0.12, "structural\nfeatures (128-D)", None),
         (0.31, 0.47, 0.14, 0.14, "context x\n(z-scored, D columns)", None),
         (0.31, 0.20, 0.14, 0.14, "Top-2 candidates\nc1, c2 → e1, e2", None),
         (0.50, 0.20, 0.15, 0.15, "encoder u = [x | e1 | e2]\n(D+32) → 64 → 32, SiLU", dyn),
         (0.69, 0.20, 0.14, 0.15, "mod head a (zero init)\ngate g = σ(·), init 0.5", dyn),
         (0.86, 0.20, 0.13, 0.15, "prior P[c1, c2]\nneutral / rule / GPT\n(frozen buffer)", None),
         (0.50, 0.47, 0.15, 0.14, "x ⊙ exp(log w)\nprotected columns = 1", dyn),
         (0.69, 0.47, 0.13, 0.14, "context branch\n(E2, unchanged)", None),
         (0.86, 0.62, 0.13, 0.16, "E2 Top-2 head\nP(SWITCH)", None)]
    for x, y, w, h, t, fc in B:
        _box(ax, x, y, w, h, t, fs=fs, fc=fc or "#f5f5f5")
    for a_, b_ in [((0.12, 0.78), (0.15, 0.78)), ((0.27, 0.82), (0.31, 0.86)), ((0.27, 0.74), (0.31, 0.56)),
                   ((0.45, 0.86), (0.86, 0.74)), ((0.45, 0.54), (0.50, 0.54)), ((0.65, 0.54), (0.69, 0.54)),
                   ((0.82, 0.58), (0.86, 0.66)), ((0.45, 0.27), (0.50, 0.27)), ((0.40, 0.47), (0.53, 0.35)),
                   ((0.65, 0.27), (0.69, 0.27)), ((0.74, 0.35), (0.62, 0.47)), ((0.92, 0.35), (0.645, 0.47))]:
        _arrow(ax, a_, b_)
    ax.text(0.50, 0.09, "log w = 0.35 · centre(g ⊙ tanh a) + 0.30 · centre(g ⊙ P[c1, c2]),   w = exp(log w)   "
            "(blue: added Dynamic modules)", fontsize=6.5, color=INK, ha="center", va="center")
    ax.text(0.01, 0.97, "Schematic (not to scale): Dynamic CPAR inserted between E2 normalisation and the context branch",
            fontsize=7, color=INK2, va="top")
    return _save_fixed(fig, "F01_dynamic_architecture")


def _means(g, ds, m, key, table="A"):
    return 100 * vals(g, ds, m, key, table)


def fig_curves(g):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, ds in zip(axs, DATASETS_):
        for m in ["E2", "E3_CPAR", "E4_LG_CPAR"] + DYN:
            hs = [g["hist"][(m, ds, s)] for s in SEEDS if (m, ds, s) in g["hist"]]
            if len(hs) != len(SEEDS):
                continue
            n = min(len(h) for h in hs)
            y = np.mean([h["val_mIoU"].values[:n] for h in hs], 0) * 100
            ax.plot(np.arange(1, n + 1), y, color=COL[m], lw=1.3 if m in DYN else 0.9, label=MLAB[m],
                    ls="-" if m in DYN else "--")
        ax.axvline(50, color="#8a8a8a", lw=0.6, ls=":")
        ax.set_title(DSN[ds])
        ax.set_xlabel("epoch (500 updates each)")
        _clean(ax, "both")
    axs[0].set_ylabel("validation mIoU (%) — seed mean\n(common completed epochs)")
    axs[1].legend(fontsize=6, ncol=2, loc="lower right")
    return _save(fig, "F02_training_curves")


def fig_multiseed(g):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, ds in zip(axs, DATASETS_):
        ms_ = avail(g, ds)
        for i, m in enumerate(ms_):
            v = _means(g, ds, m, "mIoU")
            ax.bar(i, v.mean(), 0.62, color=COL[m], alpha=0.45)
            ax.scatter(i + np.linspace(-0.13, 0.13, len(v)), v, s=12, color=COL[m], edgecolor="white", lw=0.6, zorder=3)
            ax.annotate(f"{v.mean():.2f}", (i, v.max()), xytext=(0, 4), textcoords="offset points", ha="center",
                        va="bottom", fontsize=5.5, color=INK)
        e2 = _means(g, ds, "E2", "mIoU").mean()
        ax.axhline(e2, color=COL["E2"], lw=0.7, ls=":")
        lo = min(_means(g, ds, m, "mIoU").min() for m in ms_) - 0.25
        hi = max(_means(g, ds, m, "mIoU").max() for m in ms_) + 0.3
        ax.set_ylim(lo, hi)
        ax.set_xticks(range(len(ms_)), [MLAB[m] for m in ms_], fontsize=5.5, rotation=35, ha="right")
        ax.set_title(DSN[ds])
        _clean(ax)
    axs[0].set_ylabel("validation mIoU (%) — Table A")
    fig.text(0.01, 0.005, "bars: seed mean; dots: seeds 42 / 123 / 2027; dotted line: E2 mean", fontsize=6, color=INK2)
    return _save(fig, "F03_multiseed_tableA")


def fig_tableAB(g):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, ds in zip(axs, DATASETS_):
        ms_ = [m for m in DYN if m in avail(g, ds)]
        for i, m in enumerate(ms_):
            a, b = _means(g, ds, m, "mIoU", "A"), _means(g, ds, m, "mIoU", "B")
            for k in range(len(SEEDS)):
                ax.plot([i - 0.15, i + 0.15], [a[k], b[k]], color=COL[m], lw=0.8, marker="o", ms=3)
        ax.axhline(_means(g, ds, "E2", "mIoU").mean(), color=COL["E2"], lw=0.7, ls=":")
        ax.set_xticks(range(len(ms_)), [MLAB[m] for m in ms_], fontsize=6)
        ax.set_title(f"{DSN[ds]}: Table A (left) → Table B (right)", fontsize=7)
        _clean(ax)
    axs[0].set_ylabel("validation mIoU (%)")
    fig.text(0.01, 0.005, "each line = one seed; dotted: E2 mean (50 epochs)", fontsize=6, color=INK2)
    return _save(fig, "F04_tableA_vs_tableB")


def fig_forest(g):
    c = g["cmp"] or {}
    names = list(COMPARISONS)[:7]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, ds in zip(axs, DATASETS_):
        P = (c.get("per_dataset") or {}).get(ds, {}).get("comparisons", {})
        for i, n in enumerate(names):
            x = P.get(n, {})
            if "mIoU" not in x:
                continue
            bs = x.get("spatial_block_bootstrap") or {}
            if bs:
                ax.plot([bs["ci_low_pp"], bs["ci_high_pp"]], [i, i], color=INK2, lw=1.0)
            ax.scatter(x["mIoU"]["per_seed"], [i] * len(x["mIoU"]["per_seed"]), s=8, color="#9a9a9a", zorder=2)
            ax.scatter([x["mIoU"]["mean"]], [i], s=22, color=INK, zorder=3, marker="D")
        ax.axvline(0, color="#8a8a8a", lw=0.6)
        ax.set_yticks(range(len(names)), [CMPLAB[n] for n in names], fontsize=6)
        ax.invert_yaxis()
        ax.set_xlabel("ΔmIoU (pp), Table A")
        ax.set_title(DSN[ds])
        _clean(ax, "x")
    fig.text(0.01, 0.005, "◆ seed mean; grey dots: seeds; line: paired 20 m spatial-block bootstrap 95% CI (spatial only)",
             fontsize=6, color=INK2)
    return _save(fig, "F05_comparisons_forest")


def fig_perclass(g):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [8, 9]})
    for ax, ds in zip(axs, DATASETS_):
        names = D_(g, ds)["classes"]
        ms_ = [m for m in avail(g, ds) if m != "E2"]
        M = np.array([[100 * np.mean([rec(g, ds, m, s)["primary"]["IoU"][n] - rec(g, ds, "E2", s)["primary"]["IoU"][n]
                                      for s in SEEDS]) for n in names] for m in ms_])
        lim = max(0.5, np.abs(M).max())
        im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=4.5,
                        color="white" if abs(M[i, j]) > 0.6 * lim else INK)
        ax.set_xticks(range(len(names)), [n.replace("_", " ") for n in names], rotation=45, ha="right", fontsize=5.5)
        ax.set_yticks(range(len(ms_)), [MLAB[m] for m in ms_], fontsize=6)
        ax.set_title(DSN[ds])
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("ΔIoU vs E2 (pp)", fontsize=6)
    return _save(fig, "F06_per_class_delta_iou")


def fig_corrections(g):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, ds in zip(axs, DATASETS_):
        ms_ = avail(g, ds)
        for i, m in enumerate(ms_):
            v = vals(g, ds, m, "net_corrected_points") / 1e3
            ax.bar(i, v.mean(), 0.62, color=COL[m], alpha=0.8)
            ax.scatter(i + np.linspace(-0.13, 0.13, len(v)), v, s=8, color=INK, zorder=3)
        ax.axhline(0, color="#8a8a8a", lw=0.6)
        ax.set_xticks(range(len(ms_)), [MLAB[m] for m in ms_], fontsize=5.5, rotation=35, ha="right")
        ax.set_title(DSN[ds])
        _clean(ax)
    axs[0].set_ylabel("net corrected raw points (thousands)")
    return _save(fig, "F07_net_corrected_points")


def fig_gate_hist(g):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    x = np.linspace(0.01, 0.99, 50)
    for ax, ds in zip(axs, DATASETS_):
        for m in [y for y in DYN if y in avail(g, ds)]:
            hs = []
            for s in SEEDS:
                p = A / f"dynamic_{ds}_{m}_seed{s}.npz"
                if p.exists():
                    h = np.load(p)["gate_hist"].astype(float)
                    hs.append(h / h.sum())
            if hs:
                ax.plot(x, np.mean(hs, 0), color=COL[m], lw=1.2, label=MLAB[m])
        ax.axvline(0.5, color="#8a8a8a", lw=0.6, ls=":")
        ax.set_xlabel("gate value g (all groups, selected voxels)")
        ax.set_title(DSN[ds])
        _clean(ax, "both")
    axs[0].set_ylabel("fraction (seed mean)")
    axs[0].legend(fontsize=6)
    fig.text(0.01, 0.005, "dotted: initial gate 0.5", fontsize=6, color=INK2)
    return _save(fig, "F08_gate_distribution")


def _beh(g, ds, m, key):
    v = [(D_(g, ds)["runs"][f"{m}_seed{s}"].get("dynamic_behaviour") or {}).get(key) for s in SEEDS]
    return np.array([np.nan if x is None else x for x in v], float)


def fig_within_between(g):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, ds in zip(axs, DATASETS_):
        ms_ = [m for m in DYN if m in avail(g, ds)]
        w = 0.36
        for i, m in enumerate(ms_):
            a, b = _beh(g, ds, m, "within_pair_sd_mean"), _beh(g, ds, m, "between_pair_sd_of_means")
            ax.bar(i - w / 2, np.nanmean(a), w, color=COL[m], alpha=0.9)
            ax.bar(i + w / 2, np.nanmean(b), w, color=COL[m], alpha=0.35, hatch="///", edgecolor="white")
            ax.scatter([i - w / 2] * len(a), a, s=6, color=INK, zorder=3)
            ax.scatter([i + w / 2] * len(b), b, s=6, color=INK, zorder=3)
        ax.set_xticks(range(len(ms_)), [MLAB[m] for m in ms_], fontsize=6)
        ax.set_title(DSN[ds])
        _clean(ax)
    axs[0].set_ylabel("SD of log-weight (mean over groups)")
    fig.text(0.01, 0.005, "solid: within-pair SD (sample adaptation); hatched: between-pair SD of pair means",
             fontsize=6, color=INK2)
    return _save(fig, "F09_within_vs_between_pair")


def fig_magnitudes(g):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, ds in zip(axs, DATASETS_):
        ms_ = [m for m in DYN if m in avail(g, ds)]
        w = 0.36
        for i, m in enumerate(ms_):
            a, b = _beh(g, ds, m, "learned_mean_abs"), _beh(g, ds, m, "effective_prior_mean_abs")
            ax.bar(i - w / 2, np.nanmean(a), w, color=COL[m], alpha=0.9)
            ax.bar(i + w / 2, np.nanmean(b), w, color=COL[m], alpha=0.35, hatch="///", edgecolor="white")
        ax.set_xticks(range(len(ms_)), [MLAB[m] for m in ms_], fontsize=6)
        ax.set_title(DSN[ds])
        _clean(ax)
    axs[0].set_ylabel("mean |term| in log w")
    fig.text(0.01, 0.005, "solid: learned term 0.35·centre(g⊙tanh a); hatched: effective prior 0.30·centre(g⊙P) "
             "(0 for the neutral bank)", fontsize=6, color=INK2)
    return _save(fig, "F10_learned_vs_prior_magnitude")


def fig_gate_relations(g):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    cats = [("gate_by_E2_correctness(diagnostic)", "E2_correct", "E2 correct"),
            ("gate_by_E2_correctness(diagnostic)", "E2_wrong", "E2 wrong"),
            ("gate_by_gt_category(diagnostic)", "gt_is_top1(keep_correct)", "GT = top1"),
            ("gate_by_gt_category(diagnostic)", "gt_is_top2(switch_correct)", "GT = top2"),
            ("gate_by_gt_category(diagnostic)", "gt_neither", "GT neither")]
    for ax, ds in zip(axs, DATASETS_):
        ms_ = [m for m in DYN if m in avail(g, ds)]
        w = 0.8 / max(1, len(ms_))
        for k, m in enumerate(ms_):
            y = []
            for grp, key, _ in cats:
                v = [(((D_(g, ds)["runs"][f"{m}_seed{s}"].get("dynamic_behaviour") or {}).get(grp) or {}).get(key) or {})
                     .get("gate_mean") for s in SEEDS]
                v = [x for x in v if x is not None]
                y.append(np.mean(v) if v else np.nan)
            ax.bar(np.arange(len(cats)) + (k - (len(ms_) - 1) / 2) * w, y, w * 0.9, color=COL[m], label=MLAB[m])
        ax.set_xticks(range(len(cats)), [c[2] for c in cats], fontsize=6)
        ax.set_title(DSN[ds])
        lo = np.nanmin([b.get_height() for b in ax.patches]) if ax.patches else 0
        hi = np.nanmax([b.get_height() for b in ax.patches]) if ax.patches else 1
        ax.set_ylim(max(0, lo - 0.03), min(1, hi + 0.03))
        _clean(ax)
    axs[0].set_ylabel("mean gate (selected voxels)")
    axs[0].legend(fontsize=6)
    fig.text(0.01, 0.005, "descriptive association only (ground truth used for local diagnostics); not causal importance",
             fontsize=6, color=INK2)
    return _save(fig, "F11_gate_relationships")


def fig_interventions(g):
    rr = {ds: [D_(g, ds)["runs"].get(f"E6_Dynamic_LG_seed{s}", {}).get("interventions") for s in SEEDS] for ds in DATASETS_}
    if not all(all(v) for v in rr.values()):
        return None
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, ds in zip(axs, DATASETS_):
        names = [n for n in rr[ds][0] if n != "llm"]
        for i, n in enumerate(names):
            v = 100 * np.array([x[n]["mIoU"] - x["llm"]["mIoU"] for x in rr[ds]])
            ax.bar(i, v.mean(), 0.6, color=COL["E6_Dynamic_LG"], alpha=0.5)
            ax.scatter([i] * len(v), v, s=8, color=INK, zorder=3)
            ax.annotate(f"{v.mean():+.3f}", (i + 0.31, v.mean()), xytext=(2, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=5.5)
        ax.axhline(0, color="#8a8a8a", lw=0.6)
        lab = {"neutral": "neutral", "rule": "rule", "shuffled_llm": "shuffled\nGPT",
               "llm_magnitude_matched_to_rule": "GPT, rule\nmagnitude", "llm_gate_fixed_0.5": "gate\n= 0.5",
               "llm_gate_fixed_1": "gate\n= 1"}
        ax.set_xticks(range(len(names)), [lab.get(n, n) for n in names], fontsize=5.5)
        ax.set_xlim(-0.5, len(names) - 0.05)
        ax.set_title(f"{DSN[ds]}: E6-Dyn-LG, changed at inference", fontsize=7)
        _clean(ax)
    axs[0].set_ylabel("ΔmIoU vs trained GPT model (pp)")
    return _save(fig, "F12_prior_interventions")


def fig_efficiency(g):
    if not g["eff"]:
        return None
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, ds in zip(axs, DATASETS_):
        e = {m: v for m, v in g["eff"][ds].items() if m != "voxels"}
        ms_ = list(e)
        ax.bar(range(len(ms_)), [e[m]["head_seconds_median"] for m in ms_], 0.6, color=[COL[m] for m in ms_])
        for i, m in enumerate(ms_):
            ax.annotate(f"{e[m]['head_seconds_median']:.2f}s\n{e[m]['trainable_parameters'] / 1e3:.1f}k",
                        (i, e[m]["head_seconds_median"]), xytext=(0, 2), textcoords="offset points", ha="center",
                        va="bottom", fontsize=5.5)
        ax.set_xticks(range(len(ms_)), [MLAB[m] for m in ms_], fontsize=6)
        ax.set_ylim(0, 1.3 * max(e[m]["head_seconds_median"] for m in ms_))
        ax.set_title(DSN[ds])
        _clean(ax)
    axs[0].set_ylabel("cached head latency, full validation (s)")
    return _save(fig, "F13_efficiency")


def figures(g):
    out = [fig_architecture()]
    if g["an"]:
        out += [fig_curves(g), fig_multiseed(g), fig_tableAB(g), fig_forest(g), fig_perclass(g), fig_corrections(g),
                fig_gate_hist(g), fig_within_between(g), fig_magnitudes(g), fig_gate_relations(g), fig_interventions(g)]
    out += [fig_efficiency(g)]
    return [x for x in out if x]


# ============================================================================ reports
def _w(name, lines):
    (R / name).write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _mdt(name):
    p = R / "tables" / f"{name}.md"
    return p.read_text(encoding="utf-8").split("\n", 2)[2] if p.exists() else f"_{name}: N/A (not generated)_\n"


HEAD = ("Validation split only (the held-out scenes were never evaluated). No API request was made in Stage 07B "
        "(USD 0.00). Practical screening thresholds, not significance tests; the spatial-block bootstrap captures "
        "spatial evaluation uncertainty only, not seed variability.")


def reports(g, figs):
    c = g["cmp"] or {}
    a = g["arch"] or {}
    _w("DYNAMIC_ARCHITECTURE_REPORT.md", [
        "# Dynamic CPAR — architecture report", "", HEAD, "",
        "Dynamic CPAR keeps the E2 refinement model unchanged (frozen PointNet++ R2 features, context normalisation, "
        "context branch, Top-2 KEEP/SWITCH head, loss) and inserts a per-voxel modulator between the normalised context "
        "x and the context branch. Conditioning u = [x | e1(top1) | e2(top2)] uses the E2 candidate embeddings; "
        "an encoder (D+32 → 64 → 32, SiLU) feeds a modulation head (zero-initialised) and a gating head "
        "(σ, initial value 0.5). Both the learned and the prior term are multiplied by the gate and centred across "
        "feature groups; protected confidence columns keep weight 1 (they remain inputs of the conditioning).", "",
        "At initialisation the modulation head is zero, so E5 (neutral prior) reproduces E2 exactly "
        f"(max |Δ logit| = {a.get('identity_max_abs_diff', NA)}); E6 variants differ from E5 only in the frozen prior "
        "buffer. The gate at 0.5 halves the initial semantic contribution relative to static CPAR — an intentional, "
        "documented difference; the gate can move towards 0 or 1 during training.", "",
        f"Verification: {len(a.get('checks', {}))} checks, passed = {a.get('passed', NA)}.", "",
        _mdt("T01_architecture_comparison"), _mdt("T02_parameter_counts"),
        "Dynamic vs static CPAR differs both in sample adaptation and in added capacity (≈9k parameters); this stage "
        "does not isolate the two."])
    _w("ADAPTIVE_TRAINING_REPORT.md", [
        "# Adaptive training report", "", HEAD, "",
        "Historical E2 adaptive protocol: minimum 50 epochs, initial maximum 100, absolute maximum 200, patience 20, "
        "min_delta 0.001, extension at epoch 100 only if the best epoch lies in 91–100 with a gain ≥ 0.001 over the "
        "best through epoch 90, no early stop, finite training and (historical criterion d) no sustained "
        "deterioration over the last 10 epochs; cosine horizon 200 epochs, no learning-rate restart; resume from "
        "last.pth. Milestone checkpoints: best_upto_e050.pth (Table A), best_upto_e100.pth, epoch050/100/200.pth, "
        "best.pth (Table B).", "",
        "Note on the controller (historical, unchanged): the best checkpoint follows any strict improvement, whereas the "
        "early-stopping counter is reset only by gains of at least min_delta = 0.001 over the patience reference. A run "
        "can therefore record a late best epoch (e.g. 45) and still stop at epoch 50; the final counter (ES counter) "
        "counts epochs since the last improvement of at least 0.001.", "",
        _mdt("T03_adaptive_training_summary"), _mdt("T09_common_budget_comparison")])
    _w("MATCHED_VALIDATION_COMPARISON.md", [
        "# Matched validation comparison", "", HEAD, "", "## Table A — primary (best checkpoint within 50 epochs)", "",
        _mdt("T04_tableA_matched_50_epochs"), "## Table B — adaptive (best checkpoint over the complete run)", "",
        _mdt("T05_tableB_adaptive"), "Table B is reported alongside and never changes the frozen decision.",
        "", _mdt("T15_secondary_operating_points")])
    _w("MULTI_SEED_ANALYSIS.md", ["# Multi-seed analysis", "", HEAD, "", _mdt("T06_per_seed_results"),
                                  _mdt("T07_comparisons_tableA"), _mdt("T08_comparisons_tableB")])
    _w("DYNAMIC_MODULATION_ANALYSIS.md", [
        "# Dynamic modulation analysis", "", HEAD, "",
        "Population: validation voxels selected by the primary uncertainty gate (5 % per scene). Gate values are "
        "descriptive; they are not evidence of causal feature importance.", "", _mdt("T16_dynamic_modulation_statistics"),
        _mdt("T17_gate_relationships")])
    _w("CLASS_PAIR_ERROR_ANALYSIS.md", ["# Class and candidate-pair error analysis", "", HEAD, "",
                                        _mdt("T10_per_class_iou"), _mdt("T11_per_class_precision_recall"),
                                        _mdt("T12_corrections"), _mdt("T13_candidate_pair_corrections"),
                                        _mdt("T14_toronto_7class_road_marking")])
    _w("PRIOR_INTERVENTION_REPORT.md", [
        "# Prior intervention report", "", HEAD, "",
        "Inference-only changes applied to the trained E6-Dyn-LG models (best ≤ 50 epochs): prior buffer replaced by "
        "the neutral, rule, shuffled-GPT or magnitude-matched GPT prior, or the gates fixed to a constant. No "
        "retraining; these probe the dependence of the trained model on its inputs, not the value of the prior "
        "during training.", "", _mdt("T18_prior_interventions")])
    _w("COMPUTATIONAL_EFFICIENCY.md", ["# Computational efficiency", "", HEAD, "", _mdt("T19_computational_efficiency"),
                                       f"Offline inference check: {(g['offline'] or {}).get('passed', NA)} "
                                       "(no OpenAI import, no key, outbound network refused)."])
    _w("FINAL_METHOD_RECOMMENDATION.md", [
        "# Final method recommendation", "", HEAD, "", _mdt("T20_decision_matrix"),
        f"Outcome **{c.get('outcome', NA)}** ({c.get('outcome_label', NA)}); selected method "
        f"**{MLAB.get(c.get('selected_method'), NA)}**; final-evaluation readiness: {c.get('final_evaluation_readiness', NA)}.",
        "", "Stage 08 is not executed automatically; any further step is a decision for the research owner."])
    summ = {"created": now(), "stage": "stage07b", "final_status": (g["status"] or {}).get("final_status"),
            "outcome": c.get("outcome"), "outcome_label": c.get("outcome_label"), "selected_method": c.get("selected_method"),
            "decision_status": c.get("status"), "LG_strong": c.get("LG_strong"),
            "final_evaluation_readiness": c.get("final_evaluation_readiness"),
            "protocol_sha256": (g["proto_sha"] or {}).get("sha256"),
            "completed_runs": sum(1 for v in (g["reg"] or {}).values() if v.get("status") == "COMPLETED"),
            "api_spend_usd": 0.0, "heldout_evaluated": False, "integrity": g["integrity"], "figures": figs,
            "tableA_mean_mIoU": {ds: {m: float(vals(g, ds, m, "mIoU").mean()) for m in avail(g, ds)} for ds in DATASETS_}
            if g["an"] else None,
            "tableA_mean_OA": {ds: {m: float(vals(g, ds, m, "OA").mean()) for m in avail(g, ds)} for ds in DATASETS_}
            if g["an"] else None,
            "tableB_mean_mIoU": {ds: {m: float(vals(g, ds, m, "mIoU", "B").mean()) for m in avail(g, ds)} for ds in DATASETS_}
            if g["an"] else None}
    save_json(R / "STAGE07B_SUMMARY.json", summ)
    save_json(R / "EXPERIMENT_REGISTRY.json", g["reg"] or {})


def main():
    R.mkdir(parents=True, exist_ok=True)
    g = gather()
    T = tables(g)
    xl = excel(T)
    figs = figures(g)
    reports(g, figs)
    print(f"tables {len(T)} (xlsx {xl}), figures {len(figs)}")


if __name__ == "__main__":
    main()
