"""S13-S16/S18 — builds every Stage 08 table (CSV/Markdown/LaTeX) and STAGE08_SUMMARY.json from the saved job results.

All numbers come from outputs/stage08/<ds>/metrics/*.json written by the evaluation jobs. Percent-valued metrics are
stored as fractions in the CSVs and shown in percent (pp for differences) in the Markdown/LaTeX tables.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.stage08 import aggregate as A
from src.datasets.dataset_info import DATASETS
from src.stage08.common import (DATASETS_, DS_LABEL, LABEL, LOG8, MAIN_ORDER, OPS, OUT8, R8, REFINERS, class_names,
                                load_json, now, save_json)

PCT = 100.0


def _p(x, nd=2):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(PCT * float(x), nd)


def build_all():
    df, missing = A.checkpoint_long()
    df = A.derive_groups(df)
    (R8 / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(R8 / "tables" / "ALL_CHECKPOINT_RESULTS_LONG.csv", index=False)
    cv = A.with_validation(df)
    refs = {ds: A.job(ds, f"REFS|{ds}") for ds in DATASETS_}
    rows, states = A.load_inventory()
    out = {"df": df, "cv": cv, "refs": refs, "missing": missing}
    T = {}
    names = {ds: class_names(ds) for ds in DATASETS_}

    # T01 datasets / splits
    t = []
    for ds in DATASETS_:
        for sp in ("validation", "heldout"):
            r = refs[ds]["splits"][sp]
            t.append({"dataset": DS_LABEL[ds], "split": sp, "scenes": ", ".join(r["scenes"]), "voxels_0.06m": r["voxels"],
                      "labelled_raw_points": int(r["raw_points_labelled"]), "spatial_tiles_25m": r["tiles"],
                      "classes": len(names[ds]),
                      "classes_absent_from_ground_truth": ", ".join(k for k, v in r["class_support_raw"].items() if v == 0) or "none"})
        t.append({"dataset": DS_LABEL[ds], "split": "train pool (not evaluated)", "scenes": ", ".join(DATASETS[ds]["train_pool"]), "voxels_0.06m": None, "labelled_raw_points": None,
                  "spatial_tiles_25m": None, "classes": len(names[ds]), "classes_absent_from_ground_truth": ""})
    T["T01_dataset_split_summary"] = A.write_table(pd.DataFrame(t), "T01_dataset_split_summary",
                                                   "Datasets, splits and evaluated populations (raw = labelled original points)")

    # T02 model inventory
    inv = pd.DataFrame(rows)
    el = inv[inv.eligible & (inv.kind != "other")]
    t = []
    for m in A.method_order(el.method.unique()):
        g = el[el.method == m]
        t.append({"method": LABEL.get(m, m), "kind": g.kind.iloc[0], "datasets": ", ".join(sorted(g.dataset.unique())),
                  "seeds": ", ".join(str(s) for s in sorted(g.seed.unique())),
                  "training_runs": g.groupby(["dataset", "seed"]).ngroups, "checkpoint_files": len(g),
                  "unique_states": g.state_id.nunique(), "parameters": int(g.n_parameters.dropna().iloc[0])
                  if g.n_parameters.notna().any() else None})
    t.append({"method": "E0 (PointNet++ R2)", "kind": "inference protocol", "datasets": "both", "seeds": "42",
              "training_runs": 0, "checkpoint_files": 0, "unique_states": 0,
              "parameters": None})
    T["T02_model_inventory"] = A.write_table(pd.DataFrame(t), "T02_model_inventory",
                                             "Model inventory (E0 reuses the PointNet++ checkpoints: no extra training run)")

    # T03 checkpoint inventory (lightweight)
    c = inv[["checkpoint_id", "dataset", "method", "seed", "category", "saved_epoch", "optimizer_updates",
             "file_size_bytes", "eligible", "state_id", "exclusion_reason"]].copy()
    T["T03_checkpoint_inventory"] = A.write_table(c, "T03_checkpoint_inventory", "Complete checkpoint inventory")

    # T04 reproduction
    t = []
    for ds in DATASETS_:
        for m in ("PointNet2_MSG", "DGCNN", "RandLANet", "KPConv"):
            r = inv[(inv.dataset == ds) & (inv.method == m) & (inv.category == "validation_best")].iloc[0]
            h = df[(df.checkpoint_id == r.checkpoint_id) & (df.split == "heldout")]
            v = df[(df.checkpoint_id == r.checkpoint_id) & (df.split == "validation")]
            if h.empty:
                continue
            t.append({"dataset": ds, "model": m, "what": "held-out mIoU (best.pth)", "historical": r.get("hist_heldout_mIoU"),
                      "stage08": h.mIoU.iloc[0], "abs_diff": abs(h.mIoU.iloc[0] - (r.get("hist_heldout_mIoU") or np.nan))})
            t.append({"dataset": ds, "model": m, "what": "held-out OA (best.pth)", "historical": r.get("hist_heldout_OA"),
                      "stage08": h.OA.iloc[0], "abs_diff": abs(h.OA.iloc[0] - (r.get("hist_heldout_OA") or np.nan))})
            t.append({"dataset": ds, "model": m, "what": "validation mIoU (best.pth)", "historical": r.get("hist_val_mIoU"),
                      "stage08": v.mIoU.iloc[0], "abs_diff": abs(v.mIoU.iloc[0] - (r.get("hist_val_mIoU") or np.nan))})
        e0h = df[(df.method == "E0") & (df.dataset == ds) & (df.split == "heldout")]
        s03 = load_json(OUT8.parent / f"inference_refinement/PointNet2_MSG/{ds}/multipass_r2/heldout/metrics.json", {})
        if not e0h.empty and s03:
            hv = s03["metrics"]["full_resolution"]
            t.append({"dataset": ds, "model": "E0 (R2)", "what": "held-out mIoU (Stage 03)", "historical": hv["mIoU"],
                      "stage08": e0h.mIoU.iloc[0], "abs_diff": abs(e0h.mIoU.iloc[0] - hv["mIoU"])})
            t.append({"dataset": ds, "model": "E0 (R2)", "what": "held-out OA (Stage 03)", "historical": hv["OA"],
                      "stage08": e0h.OA.iloc[0], "abs_diff": abs(e0h.OA.iloc[0] - hv["OA"])})
        vb = cv[(cv.dataset == ds) & cv.grp_validation_best & cv.method.isin(REFINERS + ["E2_CrossFit"])]
        for _, r in vb.iterrows():
            t.append({"dataset": ds, "model": f"{r.method} s{r.seed}", "what": "validation mIoU (canonical op, best.pth)",
                      "historical": r.hist_val_mIoU, "stage08": r.val_mIoU,
                      "abs_diff": abs((r.val_mIoU or np.nan) - (r.hist_val_mIoU or np.nan))})
    T["T04_reproduction"] = A.write_table(pd.DataFrame(t), "T04_reproduction",
                                          "Reproduction of historical metrics (fractions; abs_diff in fraction units)", 6)

    # Main canonical tables
    vb = cv[cv.grp_validation_best & ~cv.diagnostic_only]
    ms = {g: A.multi_seed_table(cv[~cv.diagnostic_only], g) for g in ("validation_best", "first50_best", "final", "epoch50")}
    out["multi_seed"] = ms
    t = []
    for m in A.method_order([x for x in vb.method.unique()]):
        r = {"method": LABEL.get(m, m)}
        for ds in DATASETS_:
            s = ms["validation_best"]
            s = s[(s.dataset == ds) & (s.method == m)]
            if s.empty:
                r[f"{ds} mIoU"] = r[f"{ds} OA"] = "N/A"
                continue
            s = s.iloc[0]
            r[f"{ds} mIoU"] = A.pm(s.mIoU_mean, s.mIoU_sd if s.n_seeds > 1 else None)
            r[f"{ds} OA"] = A.pm(s.OA_mean, s.OA_sd if s.n_seeds > 1 else None)
            r[f"{ds} n"] = int(s.n_seeds)
        t.append(r)
    T["T05_primary_heldout_comparison"] = A.write_table(pd.DataFrame(t), "T05_primary_heldout_comparison",
                                                        "Held-out results, validation-selected checkpoint per seed, canonical "
                                                        "operating point (mean ± sample SD over refinement seeds; %)")
    # T06 per-seed
    t = vb[["dataset", "method", "seed", "epoch", "hist_val_mIoU", "val_mIoU", "mIoU", "OA", "mAcc", "macro_F1",
            "voxel_mIoU", "voxel_OA"]].copy()
    t["method"] = pd.Categorical(t.method, A.method_order(t.method.unique()))
    t = t.sort_values(["dataset", "method", "seed"])
    T["T06_per_seed_heldout"] = A.write_table(t, "T06_per_seed_heldout",
                                              "Per-seed held-out results (validation-selected checkpoints; fractions)")
    T["T07_mean_sd"] = A.write_table(ms["validation_best"], "T07_mean_sd", "Multi-seed statistics (validation_best)")

    # Tables A / B / C and metric-specific maxima
    ta, tb, tc, toa, tf1 = [], [], [], [], []
    trained = cv[~cv.diagnostic_only]
    for ds in DATASETS_:
        for m in A.method_order(trained[trained.dataset == ds].method.unique()):
            g = vb[(vb.dataset == ds) & (vb.method == m)]
            if g.empty:
                continue
            key = "val_mIoU"
            a = g.loc[g[key].astype(float).idxmax()] if g[key].notna().any() else g.iloc[0]
            ta.append({"dataset": ds, "method": m, "best_val_seed": a.seed, "epoch": a.epoch, "val_mIoU": a.val_mIoU,
                       "heldout_mIoU": a.mIoU, "heldout_OA": a.OA, "heldout_mAcc": a.mAcc, "heldout_macro_F1": a.macro_F1})
            b = g.loc[g.mIoU.idxmax()]
            tb.append({"dataset": ds, "method": m, "best_heldout_seed": b.seed, "epoch": b.epoch, "heldout_mIoU": b.mIoU,
                       "heldout_OA": b.OA, "heldout_mAcc": b.mAcc, "heldout_macro_F1": b.macro_F1, "val_mIoU": b.val_mIoU,
                       "label": "EXPLORATORY (post-hoc held-out maximum)"})
            ga = trained[(trained.dataset == ds) & (trained.method == m)]
            cbest = ga.loc[ga.mIoU.idxmax()]
            tc.append({"dataset": ds, "method": m, "checkpoint_id": cbest.checkpoint_id, "seed": cbest.seed,
                       "epoch": cbest.epoch, "category": cbest.category, "heldout_mIoU": cbest.mIoU, "heldout_OA": cbest.OA,
                       "heldout_mAcc": cbest.mAcc, "heldout_macro_F1": cbest.macro_F1, "val_mIoU": cbest.val_mIoU,
                       "hist_val_mIoU": cbest.hist_val_mIoU, "label": "EXPLORATORY"})
            o = ga.loc[ga.OA.idxmax()]
            toa.append({"dataset": ds, "method": m, "checkpoint_id": o.checkpoint_id, "seed": o.seed, "epoch": o.epoch,
                        "category": o.category, "heldout_OA": o.OA, "heldout_mIoU": o.mIoU, "label": "EXPLORATORY"})
            f = ga.loc[ga.macro_F1.idxmax()]
            tf1.append({"dataset": ds, "method": m, "checkpoint_id": f.checkpoint_id, "seed": f.seed, "epoch": f.epoch,
                        "category": f.category, "heldout_macro_F1": f.macro_F1, "heldout_mIoU": f.mIoU, "heldout_OA": f.OA,
                        "label": "EXPLORATORY"})
    T["T08_tableA_validation_selected"] = A.write_table(pd.DataFrame(ta), "T08_tableA_validation_selected",
                                                        "Table A — seed with the best validation mIoU (prospective choice)")
    T["T09_tableB_best_heldout_seed"] = A.write_table(pd.DataFrame(tb), "T09_tableB_best_heldout_seed",
                                                      "Table B — highest observed held-out seed among validation_best (EXPLORATORY)")
    T["T10_tableC_best_heldout_checkpoint"] = A.write_table(pd.DataFrame(tc), "T10_tableC_best_heldout_checkpoint",
                                                            "Table C — highest observed held-out checkpoint (EXPLORATORY)")
    T["T10b_best_OA_checkpoint"] = A.write_table(pd.DataFrame(toa), "T10b_best_OA_checkpoint", "Highest held-out OA (EXPLORATORY)")
    T["T10c_best_macroF1_checkpoint"] = A.write_table(pd.DataFrame(tf1), "T10c_best_macroF1_checkpoint",
                                                      "Highest held-out macro F1 (EXPLORATORY)")
    # T11 / T12 checkpoint categories
    t = []
    for ds in DATASETS_:
        for m in A.method_order(trained[trained.dataset == ds].method.unique()):
            r = {"dataset": ds, "method": m}
            for gname, s in ms.items():
                s = s[(s.dataset == ds) & (s.method == m)]
                r[f"{gname}_mIoU_mean"] = s.mIoU_mean.iloc[0] if not s.empty else None
                r[f"{gname}_mIoU_sd"] = s.mIoU_sd.iloc[0] if not s.empty else None
                r[f"{gname}_n"] = int(s.n_seeds.iloc[0]) if not s.empty else 0
            if r["validation_best_mIoU_mean"] is not None and r["final_mIoU_mean"] is not None:
                r["final_minus_valbest_pp"] = PCT * (r["final_mIoU_mean"] - r["validation_best_mIoU_mean"])
            t.append(r)
    T["T11_T12_checkpoint_categories"] = A.write_table(pd.DataFrame(t), "T11_T12_checkpoint_categories",
                                                       "Held-out mIoU by predefined checkpoint category (mean/SD over seeds)")
    ep = trained[["dataset", "method", "seed", "category", "epoch", "updates", "val_mIoU", "mIoU", "OA"]].sort_values(
        ["dataset", "method", "seed", "epoch"])
    T["T12b_checkpoint_epoch_detail"] = A.write_table(ep, "T12b_checkpoint_epoch_detail", "Every trained checkpoint: epoch vs metrics")

    # comparisons
    comps = A.comparisons(cv)
    out["comparisons"] = comps
    t = []
    for c in comps:
        b = c.get("bootstrap", {})
        t.append({"dataset": c["dataset"], "comparison": f"{LABEL.get(c['A'], c['A'])} − {LABEL.get(c['B'], c['B'])}",
                  "paired_seeds": c["paired"], "d_mIoU_pp_mean": c["d_mIoU_mean_pp"], "d_mIoU_pp_sd": c["d_mIoU_sd_pp"],
                  "per_seed_d_mIoU_pp": "; ".join(f"{k}:{v:+.3f}" for k, v in c["per_seed_d_mIoU_pp"].items()),
                  "W/T/L (±0.05pp)": f"{c['wins']}/{c['ties']}/{c['losses']}", "d_OA_pp_mean": c["d_OA_mean_pp"],
                  "d_mAcc_pp_mean": c["d_mAcc_mean_pp"], "d_macroF1_pp_mean": c["d_macro_F1_mean_pp"],
                  "boot_CI95_mIoU_pp": f"[{b['ci95_mIoU_pp'][0]:+.3f}, {b['ci95_mIoU_pp'][1]:+.3f}]" if b else "N/A",
                  "boot_CI95_OA_pp": f"[{b['ci95_OA_pp'][0]:+.3f}, {b['ci95_OA_pp'][1]:+.3f}]" if b else "N/A"})
    cdf = pd.DataFrame(t)
    T["T16_paired_differences"] = A.write_table(cdf, "T16_paired_differences",
                                                "Held-out paired differences (pp); CI = 25 m spatial-tile paired bootstrap "
                                                "(B=2000) of the seed-mean difference — spatial uncertainty within ONE scene")
    T["T13_previous_vs_proposed"] = A.write_table(
        cdf[cdf.comparison.str.contains("PointNet|E0")], "T13_previous_vs_proposed", "Previous work / E0 vs refinement")
    T["T14_static_vs_dynamic"] = A.write_table(
        cdf[cdf.comparison.str.contains("E5|E6")], "T14_static_vs_dynamic", "Static vs dynamic CPAR (held-out, pp)")
    # T15 rule vs GPT on held-out AND validation
    t = []
    for ds in DATASETS_:
        for lg, ru in (("E4_LG_CPAR", "E4_Rule"), ("E6_Dynamic_LG", "E6_Dynamic_Rule")):
            a = vb[(vb.dataset == ds) & (vb.method == lg)].set_index("seed")
            b = vb[(vb.dataset == ds) & (vb.method == ru)].set_index("seed")
            nb = vb[(vb.dataset == ds) & (vb.method == ("E3_CPAR" if lg.startswith("E4") else "E5_Dynamic"))].set_index("seed")
            for split, col in (("held-out", "mIoU"), ("validation", "val_mIoU")):
                d = PCT * (a[col] - b[col])
                dn = PCT * (a[col] - nb[col])
                t.append({"dataset": ds, "family": "static" if lg.startswith("E4") else "dynamic", "split": split,
                          "LG_minus_Rule_pp_mean": d.mean(), "LG_minus_Rule_pp_sd": d.std(ddof=1),
                          "per_seed": "; ".join(f"{k}:{v:+.3f}" for k, v in d.items()),
                          "LG_minus_Neutral_pp_mean": dn.mean(), "W/T/L_vs_Rule": f"{(d > 0.05).sum()}/{(d.abs() <= 0.05).sum()}/{(d < -0.05).sum()}"})
    T["T15_rule_vs_gpt"] = A.write_table(pd.DataFrame(t), "T15_rule_vs_gpt", "GPT-derived vs rule vs neutral priors (pp)")

    # T17 generalization
    t = []
    for ds in DATASETS_:
        s = ms["validation_best"][ms["validation_best"].dataset == ds].copy()
        s = s[s.method.isin(MAIN_ORDER)]
        s["val_rank"] = s.val_mIoU_mean.rank(ascending=False)
        s["heldout_rank"] = s.mIoU_mean.rank(ascending=False)
        rho, tau = A.spearman(s.val_mIoU_mean.values.astype(float), s.mIoU_mean.values.astype(float))
        for _, r in s.iterrows():
            t.append({"dataset": ds, "method": r.method, "val_mIoU_mean": r.val_mIoU_mean, "heldout_mIoU_mean": r.mIoU_mean,
                      "gap_pp_mean": r.gap_mIoU_pp_mean, "gap_pp_sd": r.gap_mIoU_pp_sd, "val_rank": r.val_rank,
                      "heldout_rank": r.heldout_rank, "rank_change": r.val_rank - r.heldout_rank,
                      "spearman_methods": rho, "kendall_methods": tau})
        g = trained[(trained.dataset == ds) & trained.is_refiner & trained.method.isin(REFINERS)]
        rho2, tau2 = A.spearman(g.val_mIoU.values.astype(float), g.mIoU.values.astype(float))
        out.setdefault("rank_corr", {})[ds] = {"methods_spearman": rho, "methods_kendall": tau,
                                               "refiner_checkpoints_spearman": rho2, "refiner_checkpoints_kendall": tau2,
                                               "n_refiner_checkpoints": int(len(g)),
                                               "note": "checkpoint-level correlation is descriptive (checkpoints of one run "
                                                       "are not independent)"}
    T["T17_generalization"] = A.write_table(pd.DataFrame(t), "T17_generalization",
                                            "Validation vs held-out (validation_best, canonical op; gap = val − held-out, pp)")
    gc = trained[["dataset", "method", "seed", "category", "epoch", "val_mIoU", "mIoU", "gap_mIoU_pp", "val_OA", "OA",
                  "gap_OA_pp"]]
    T["T17b_generalization_all_checkpoints"] = A.write_table(gc, "T17b_generalization_all_checkpoints",
                                                             "Generalization gap of every trained checkpoint")

    # T18/T19 per-class
    for ds in DATASETS_:
        t, t2 = [], []
        sub = vb[vb.dataset == ds]
        for m in A.method_order(sub.method.unique()):
            g = sub[sub.method == m]
            r = {"method": m}
            r2 = {"method": m}
            for n in names[ds]:
                r[n] = g[f"IoU__{n}"].mean()
                r2[f"P_{n}"] = g[f"precision__{n}"].mean()
                r2[f"R_{n}"] = g[f"recall__{n}"].mean()
                r2[f"F1_{n}"] = g[f"F1__{n}"].mean()
            r["support_raw"] = None
            t.append(r)
            t2.append(r2)
        sup = refs[ds]["splits"]["heldout"]["class_support_raw"]
        t.append({"method": "support (raw pts)", **{n: sup[n] for n in names[ds]}})
        T[f"T18_per_class_IoU_{ds}"] = A.write_table(pd.DataFrame(t).drop(columns="support_raw"), f"T18_per_class_IoU_{ds}",
                                                     f"{DS_LABEL[ds]} held-out per-class IoU (seed mean, validation_best)")
        T[f"T19_per_class_PR_{ds}"] = A.write_table(pd.DataFrame(t2), f"T19_per_class_PR_{ds}",
                                                    f"{DS_LABEL[ds]} held-out per-class precision / recall / F1 (seed mean)")
    # T20 confusion summary
    NAMED = {"Toronto3D": [("Road", "Road_marking"), ("Building", "Fence"), ("Pole", "Natural"), ("Natural", "Building"),
                           ("Utility_line", "Pole"), ("Car", "Road")],
             "ParisLille3D": [("Building", "Barrier"), ("Natural", "Barrier"), ("Pole", "Natural"), ("Bollard", "Ground"),
                              ("Trash_can", "Building"), ("Ground", "Building"), ("Pole", "Building"), ("Car", "Ground")]}
    t = []
    for ds in DATASETS_:
        nm = names[ds]
        e0cm = np.asarray(refs[ds]["splits"]["heldout"]["E0"]["confusion_matrix"], float)
        for a, b in NAMED[ds]:
            i, j = nm.index(a), nm.index(b)
            r = {"dataset": ds, "pair": f"{a}↔{b}", "E0": e0cm[i, j] + e0cm[j, i]}
            for m in ["E1", "E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR", "E5_Dynamic", "E6_Dynamic_Rule", "E6_Dynamic_LG"]:
                v = []
                for _, rr in vb[(vb.dataset == ds) & (vb.method == m)].iterrows():
                    j_ = A.job(ds, rr.job_id)
                    cm = np.asarray(j_["splits"]["heldout"]["settings"][rr.op]["confusion_matrix"], float)
                    v.append(cm[i, j] + cm[j, i])
                r[m] = float(np.mean(v)) if v else None
            t.append(r)
    T["T20_confusion_summary"] = A.write_table(pd.DataFrame(t), "T20_confusion_summary",
                                               "Held-out raw-point confusions (both directions, seed mean)", 0)
    # T21 Toronto 7-class
    s = vb[vb.dataset == "Toronto3D"].groupby("method").agg(mIoU8=("mIoU", "mean"), mIoU7=("mIoU_7class_excl_Road_marking", "mean"),
                                                             IoU_Road=("IoU__Road", "mean"),
                                                             IoU_Road_marking=("IoU__Road_marking", "mean")).reset_index()
    e0r = refs["Toronto3D"]["splits"]["heldout"]["E0"]
    s = pd.concat([pd.DataFrame([{"method": "E0 (reference)", "mIoU8": e0r["mIoU"], "mIoU7": e0r["mIoU_7class_excl_Road_marking"],
                                  "IoU_Road": e0r["per_class"]["Road"]["IoU"],
                                  "IoU_Road_marking": e0r["per_class"]["Road_marking"]["IoU"]}]), s])
    T["T21_toronto_seven_class"] = A.write_table(s, "T21_toronto_seven_class",
                                                 "Toronto-3D held-out: official 8-class mIoU and supplementary 7-class "
                                                 "mean IoU excluding Road_marking (same confusion matrix)")
    # T22 switches, T24 operating points
    t, t24 = [], []
    for ds in DATASETS_:
        for m in A.method_order(df[(df.dataset == ds)].method.unique()):
            if m not in REFINERS + ["E2_CrossFit"]:
                continue
            for op in ("P", "S", "all"):
                g = df[(df.dataset == ds) & (df.method == m) & (df.split == "heldout") & (df.op == op) & df.grp_validation_best]
                if g.empty:
                    continue
                t.append({"dataset": ds, "method": m, "op": op, "switched_voxels": g.switched_voxels.mean(),
                          "beneficial_raw": g.beneficial_raw.mean(), "harmful_raw": g.harmful_raw.mean(),
                          "net_corrected_raw": g.net_corrected_raw.mean(), "net_sd": g.net_corrected_raw.std(ddof=1),
                          "switch_precision": g.switch_precision.mean(), "switch_coverage": g.switch_coverage.mean(),
                          "remaining_candidate_errors_raw": g.remaining_candidate_selection_errors_raw.mean()})
            for op in ("P", "S", "b02", "b10", "all"):
                g = df[(df.dataset == ds) & (df.method == m) & (df.split == "heldout") & (df.op == op) & df.grp_validation_best]
                gv = df[(df.dataset == ds) & (df.method == m) & (df.split == "validation") & (df.op == op) & df.grp_validation_best]
                t24.append({"dataset": ds, "method": m, "op": op, "role": OPS[op]["role"],
                            "heldout_mIoU_mean": g.mIoU.mean(), "heldout_mIoU_sd": g.mIoU.std(ddof=1), "heldout_OA_mean": g.OA.mean(),
                            "val_mIoU_mean": gv.mIoU.mean(), "val_OA_mean": gv.OA.mean()})
    T["T22_switches"] = A.write_table(pd.DataFrame(t), "T22_switches",
                                      "Held-out beneficial / harmful switches (raw points, seed mean; validation_best)", 3)
    T["T24_operating_points"] = A.write_table(pd.DataFrame(t24), "T24_operating_points",
                                              "Primary vs historical secondary / supplementary operating points")
    # T23 candidate pairs (seed-summed / 3) for P
    t = []
    for ds in DATASETS_:
        e0p = {(p["top1"], p["top2"]): p for p in refs[ds]["splits"]["heldout"]["e0_gate_pairs_5pct"]}
        for m in ["E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR", "E5_Dynamic", "E6_Dynamic_Rule", "E6_Dynamic_LG"]:
            acc = {}
            g = vb[(vb.dataset == ds) & (vb.method == m)]
            for _, rr in g.iterrows():
                j_ = A.job(ds, rr.job_id)
                for p in j_["splits"]["heldout"]["settings"]["P"]["pairs"]:
                    k = (p["top1"], p["top2"])
                    a = acc.setdefault(k, {"switched_voxels": 0, "beneficial_raw": 0, "harmful_raw": 0, "gated_voxels": 0})
                    for f in a:
                        a[f] += p[f] / len(g)
            for (p1, p2), a in acc.items():
                e = e0p.get((p1, p2), {})
                t.append({"dataset": ds, "method": m, "top1": p1, "top2": p2, "gated_voxels": a["gated_voxels"],
                          "gated_raw_top2_label(recoverable)": e.get("gated_raw_top2_label"),
                          "gated_raw_top1_label": e.get("gated_raw_top1_label"), "switched_voxels": a["switched_voxels"],
                          "beneficial_raw": a["beneficial_raw"], "harmful_raw": a["harmful_raw"],
                          "net_raw": a["beneficial_raw"] - a["harmful_raw"]})
    pt = pd.DataFrame(t).sort_values(["dataset", "method", "gated_voxels"], ascending=[True, True, False])
    T["T23_candidate_pairs"] = A.write_table(pt, "T23_candidate_pairs",
                                             "Directed candidate pairs inside the 5 % gate (held-out, seed mean)", 1)
    # T25/T26 oracle
    t, t26 = [], []
    for ds in DATASETS_:
        o = refs[ds]["splits"]["heldout"]["oracle"]
        e0 = refs[ds]["splits"]["heldout"]["E0"]
        ov = refs[ds]["splits"]["validation"]["oracle"]
        for key in ("budget_0.05", "budget_0.02", "budget_0.10", "unrestricted"):
            t.append({"dataset": ds, "restriction": key, "E0_mIoU": e0["mIoU"], "E0_top2_coverage": e0["top2_coverage"],
                      "voxel_oracle_mIoU": o[key]["voxel_oracle"]["mIoU"], "voxel_oracle_OA": o[key]["voxel_oracle"]["OA"],
                      "rawpoint_oracle_mIoU": o[key]["rawpoint_oracle"]["mIoU"],
                      "voxel_oracle_gain_pp": PCT * (o[key]["voxel_oracle"]["mIoU"] - e0["mIoU"]),
                      "validation_voxel_oracle_gain_pp": PCT * (ov[key]["voxel_oracle"]["mIoU"] -
                                                                refs[ds]["splits"]["validation"]["E0"]["mIoU"]),
                      "label": "DIAGNOSTIC (ground-truth informed)"})
        for m in [x for x in A.method_order(vb[vb.dataset == ds].method.unique()) if x in REFINERS + ["E1_gated"]]:
            g = vb[(vb.dataset == ds) & (vb.method == m)]
            op = "all" if m == "E1" else "P"
            key = "unrestricted" if op == "all" else "budget_0.05"
            orc = o[key]["voxel_oracle"]["mIoU"]
            den = orc - e0["mIoU"]
            mm = g.mIoU.mean()
            t26.append({"dataset": ds, "method": m, "oracle": key, "method_mIoU": mm, "E0_mIoU": e0["mIoU"],
                        "oracle_mIoU": orc, "oracle_improvement_pp": PCT * den,
                        "remaining_gap_pp": PCT * (orc - mm),
                        "exploited_fraction": (mm - e0["mIoU"]) / den if den > 0.0005 else None})
    T["T25_oracle_potential"] = A.write_table(pd.DataFrame(t), "T25_oracle_potential",
                                              "Held-out Top-2 Oracle diagnostics (not achievable bounds; not real models)")
    T["T26_oracle_gap"] = A.write_table(pd.DataFrame(t26), "T26_oracle_gap",
                                        "Remaining Oracle gap and exploited fraction (seed mean, canonical op)")
    out["T"] = T
    return out


def finish_summary(out, extra):
    cv = out["cv"]
    vb = cv[cv.grp_validation_best & ~cv.diagnostic_only]
    main = {}
    for ds in DATASETS_:
        for m in A.method_order(vb[vb.dataset == ds].method.unique()):
            g = vb[(vb.dataset == ds) & (vb.method == m)]
            main.setdefault(ds, {})[m] = {"n": int(len(g)), "mIoU_mean": float(g.mIoU.mean()),
                                         "mIoU_sd": float(g.mIoU.std(ddof=1)) if len(g) > 1 else None,
                                         "OA_mean": float(g.OA.mean()), "OA_sd": float(g.OA.std(ddof=1)) if len(g) > 1 else None,
                                         "val_mIoU_mean": float(g.val_mIoU.mean()) if g.val_mIoU.notna().any() else None,
                                         "per_seed_mIoU": {int(s): float(v) for s, v in zip(g.seed, g.mIoU)}}
    s = {"stage": "stage08", "created": now(), "main_heldout": main, "rank_correlation": out.get("rank_corr"),
         "comparisons": out.get("comparisons"), "missing_results": out["missing"], **extra}
    save_json(R8 / "STAGE08_SUMMARY.json", s)
    save_json(LOG8 / "STAGE08_SUMMARY.json", s)
    return s
