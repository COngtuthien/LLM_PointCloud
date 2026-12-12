"""Tasks 06/17/18 — tables, figures, inventory and verified summary from the analysis outputs.

Reads only lightweight analysis outputs (results/analysis/**) and per-run metric/history files;
writes results/tables/T*.{csv,md,tex}, results/Previous_Work_Results.xlsx, results/figures/*.{png,pdf},
results/figures/FIGURE_MANIFEST.json, results/tables/TABLE_MANIFEST.json,
results/verified_experiment_inventory.json, results/previous_work_verified_summary.json.
Runs locally as well (set PROJECT_ROOT to the workspace) as long as results/analysis exists.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.analysis.common import (ANA, DATASETS_, DS_LABEL, MODEL_LABEL, MODELS_, RES, RUNS, exp_dir,  # noqa: E402
                                 load_json, save_json)
from src.utils.common import PROJECT_ROOT, now  # noqa: E402

FIG = RES / "figures"
TAB = RES / "tables"
HIST = ANA / "histories"
MODEL_COLOR = {"RandLANet": "#257de0", "PointNet2_MSG": "#f47230", "DGCNN": "#00b894", "KPConv": "#f2a600"}
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY = "#9c9c9c"
BLUES = LinearSegmentedColormap.from_list("seqblue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd",
                                                      "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "lines.linewidth": 1.5, "figure.dpi": 100, "savefig.dpi": 300,
                     "font.family": "DejaVu Sans", "figure.constrained_layout.use": True})
ABBR = {"Road_marking": "RdMark", "Utility_line": "Utility", "Trash_can": "Trash", "Pedestrian": "Pedes.",
        "Building": "Build.", "Natural": "Natural", "Barrier": "Barrier", "Bollard": "Bollard", "Ground": "Ground"}


def short(n):
    return ABBR.get(n, n)
FIGS, TABLES, XL = [], [], {}


def class_colors(names):
    return [GRAY] + SLOTS[:len(names) - 1]


def savefig(fig, fid, name, ds, model, split, desc, finding, sources):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    FIGS.append({"figure_id": fid, "filename": f"figures/{name}.png", "vector": f"figures/{name}.pdf", "dataset": ds,
                 "model": model, "split": split, "description": desc, "finding": finding, "sources": sources})


def table(tid, name, df, caption, float_fmt="{:.4f}"):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{tid}_{name}.csv", index=False)
    fmt = df.copy()
    for c in fmt.columns:
        if fmt[c].dtype.kind == "f":
            fmt[c] = fmt[c].map(lambda x: "n/a" if pd.isna(x) else float_fmt.format(x))
    md = [f"**{tid}. {caption}**", "", "| " + " | ".join(map(str, fmt.columns)) + " |",
          "|" + "---|" * len(fmt.columns)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in fmt.itertuples(index=False)]
    (TAB / f"{tid}_{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    tex = fmt.to_latex(index=False, caption=f"{tid}. {caption}", label=f"tab:{tid.lower()}", escape=True)
    (TAB / f"{tid}_{name}.tex").write_text(tex, encoding="utf-8")
    TABLES.append({"table_id": tid, "name": name, "caption": caption, "files": [f"tables/{tid}_{name}.{e}" for e in
                                                                                ("csv", "md", "tex")],
                   "rows": int(len(df))})
    XL[f"{tid}_{name}"[:31]] = df
    return df


# ----------------------------------------------------------------------------- load

def load_all():
    V, U, S = {}, {}, {}
    for ds, m in RUNS:
        V[ds, m] = load_json(ANA / f"verification/run_{ds}_{m}.json")
        U[ds, m] = load_json(ANA / f"uncertainty/{ds}_{m}.json")
        S[ds, m] = load_json(ANA / f"structure/{ds}_{m}.json")
    P = load_json(ANA / "verification/protocol_checks.json")
    A = load_json(ANA / "verification/architecture_probes.json")
    H = {}
    HIST.mkdir(parents=True, exist_ok=True)
    for ds, m in RUNS:
        src = exp_dir(ds, m) / "training_history.csv"
        dst = HIST / f"{ds}_{m}.csv"
        if src.exists():
            shutil.copy2(src, dst)
        H[ds, m] = pd.read_csv(dst)
    return V, U, S, P, A, H


def curves(ds, m):
    return np.load(ANA / f"uncertainty/{ds}_{m}_curves.npz")


def sel_row(U, ds, m, policy, score, param):
    for r in U[ds, m]["selection"]:
        if r["policy"] == policy and r["score"] == score and (param is None or abs((r["param"] or 0) - param) < 1e-9):
            return r
    raise KeyError((ds, m, policy, score, param))


ARCH_TEXT = {
    "RandLANet": {"preserved": "random sampling (ratios 4,4,4,4,2), LocSE (10-d relative position encoding), attentive "
                               "pooling, dilated residual blocks (2 LFA units), 5-level encoder-decoder, nearest "
                               "upsampling + skip concat, FC head 64-32-dropout-C, k=16",
                  "deviations": "XYZ-only input (Toronto-3D reference used RGB); PyTorch port of the TF code; random "
                                "patch centres instead of possibility-based sampling; patch = 65,536 nearest voxels",
                  "assessment": "ACCEPTABLE_APPROXIMATE_REIMPLEMENTATION"},
    "PointNet2_MSG": {"preserved": "FPS (1024/256/64/16), multi-scale grouping (2 radii per level), shared-MLP PointNet + "
                                   "max pooling, 4 SA levels, 3-NN inverse-distance feature propagation with skips",
                      "deviations": "radii x5 for metric outdoor patches; ball query = nearest-nsample within radius "
                                    "(padded) instead of first-nsample in index order; XYZ-only (3 vs 9 channels); "
                                    "block = 16,384-NN voxels, 4,096 random inputs, NN propagation to the rest at test",
                      "assessment": "ACCEPTABLE_APPROXIMATE_REIMPLEMENTATION"},
    "DGCNN": {"preserved": "dynamic k-NN graph rebuilt in feature space at each EdgeConv (k=20), edge features "
                           "[x_j-x_i, x_i], 3 EdgeConv stages, 1024-d global max-pooled feature, 512-256-C head",
              "deviations": "XYZ-only input (3 vs 9 channels); 16,384-NN block with 4,096 random inputs; fp32 k-NN "
                            "under bf16 autocast",
              "assessment": "ACCEPTABLE_APPROXIMATE_REIMPLEMENTATION"},
    "KPConv": {"preserved": "rigid KPConv, K=15 kernel points (centre fixed, optimised disposition), linear influence "
                            "(sigma = 1.2 dl), radius neighbourhoods 2.5 dl, KPFCNN encoder with bottleneck ResNet "
                            "blocks and strided KPConv, grid subsampling (dl doubling), nearest-upsampling decoder with "
                            "skips, SGD lr 1e-2 momentum 0.98",
               "deviations": "rigid only (no deformable); fixed max_neighbors=40 cap (official: calibrated per layer); "
                             "kernel disposition generated at start-up; patch = 16,384 nearest voxels (~7-12 m) "
                             "instead of a sphere; input [1, x, y, z]",
               "assessment": "ACCEPTABLE_WITH_LIMITATIONS"},
}


# ----------------------------------------------------------------------------- tables

def make_tables(V, U, S, P, A, H):
    # T01 dataset statistics
    rows = []
    for ds in DATASETS_:
        for s, r in P[ds]["scenes"].items():
            rows.append({"dataset": DS_LABEL[ds], "scene": s, "role": r["role"], "raw_points": r["n_raw"],
                         "voxels_0.06m": r["n_sub"], "train_raw": r["split_counts_raw"]["train"],
                         "validation_raw": r["split_counts_raw"]["validation"], "buffer_raw": r["split_counts_raw"]["buffer"],
                         "heldout_raw": r["split_counts_raw"]["heldout"], "unlabelled_test_raw": r["split_counts_raw"]["unlabeled_test"],
                         "ignored_raw": r["ignored_raw"], "points_per_voxel": round(r["points_per_voxel_mean"], 2),
                         "min_train_val_dist_m": r.get("min_train_val_distance_m")})
    table("T01", "dataset_statistics", pd.DataFrame(rows),
          "Dataset statistics and frozen split protocol (raw = original points; 0.06 m voxel grid; validation = "
          "15% window per training scene by voxels + 5 m buffer along the principal axis).")
    rows = []
    for ds in DATASETS_:
        names = P[ds]["class_names"]
        tot = {k: np.zeros(len(names)) for k in ("train", "validation", "heldout")}
        for s, r in P[ds]["scenes"].items():
            for k in tot:
                if r.get("class_counts_by_split_raw") and k in r["class_counts_by_split_raw"]:
                    tot[k] += np.array(r["class_counts_by_split_raw"][k])
        for i, c in enumerate(names):
            rows.append({"dataset": DS_LABEL[ds], "class": c, **{f"{k}_raw": int(v[i]) for k, v in tot.items()},
                         **{f"{k}_share": v[i] / v.sum() for k, v in tot.items()}})
    table("T01b", "class_distribution", pd.DataFrame(rows), "Class distribution (labelled raw points) per split.")
    # T02 verification
    rows = []
    for ds, m in RUNS:
        v = V[ds, m]
        c = v["consistency"]
        rows.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m], "status": v["status_json"]["status"],
                     "epochs": v["history_len"], "history_checks_ok": bool(v["history_checks"]["losses_finite"] and
                                                                         v["history_checks"]["epochs_contiguous"]
                                                                         and v["history_checks"]["val_metrics_in_range"]),
                     "stopping_rule_replayed": bool(c["replay_best_epoch_matches"] and c["replay_stop_epoch_matches"]),
                     "checkpoints_ok": bool(c["checkpoints_readable"] and c["checkpoints_finite"] and
                                            c["best_ckpt_epoch_matches"] and c["last_ckpt_epoch_matches"]),
                     "eval_reproduces_best_score": c["final_eval_reproduces_best_score"],
                     "val_cm_exact": v["validation"]["cm_full_exact_match"],
                     "heldout_cm_exact": v["heldout"]["cm_full_exact_match"],
                     "sklearn_max_abs_diff": max(max(v[s]["diff_sklearn_vs_official_full"].values()) for s in ("validation", "heldout")),
                     "fp16_argmax_agreement": v["validation"]["fp16_argmax_agreement_voxels"],
                     "fp16_dmIoU": v["validation"]["diff_fp16_vs_official_full"]["mIoU"],
                     "all_classes_predicted_val": v["validation"]["all_classes_predicted"],
                     "all_checks_passed": v["all_checks_passed"]})
    table("T02", "experiment_verification", pd.DataFrame(rows), "Experiment verification (all checks recomputed "
          "independently from saved artifacts).", "{:.2e}")
    # T03 architecture
    rows = []
    for m in MODELS_:
        rows.append({"model": MODEL_LABEL[m], "params_Toronto3D": V["Toronto3D", m]["model_summary"]["trainable_parameters"],
                     "params_ParisLille3D": V["ParisLille3D", m]["model_summary"]["trainable_parameters"],
                     "preserved_components": ARCH_TEXT[m]["preserved"], "deviations": ARCH_TEXT[m]["deviations"],
                     "assessment": ARCH_TEXT[m]["assessment"]})
    table("T03", "architecture_reproduction", pd.DataFrame(rows), "Architecture reproduction (approximate "
          "re-implementations; not exact paper reproductions).")
    # T04 training configuration
    rows = []
    for ds, m in RUNS:
        v = V[ds, m]
        mc, tr = v["config"]["model_cfg"], v["config"]["train"]
        rp = v["replay"]
        upd = v["checkpoints"]["last.pth"]["optimizer_updates"]
        rows.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m], "seed": v["config"]["seed"],
                     "patch_M": mc["patch"]["M"], "input_N": mc["patch"]["N"], "batch": mc["batch_size"],
                     "accum": mc.get("accum_steps", 1), "steps_per_epoch": mc["steps_per_epoch"],
                     "optimizer": mc["optimizer"]["name"], "lr": mc["optimizer"]["lr"],
                     "momentum": mc["optimizer"].get("momentum"), "weight_decay": mc["optimizer"].get("weight_decay"),
                     "scheduler": json.dumps(mc["scheduler"]), "epochs_run": v["history_len"],
                     "best_epoch": rp["best_epoch"], "stop": rp["reason"], "extended": rp["extended"],
                     "optimizer_updates": upd, "sampled_points_seen_1e9": upd * mc["batch_size"] * mc["patch"]["N"] / 1e9,
                     "matches_frozen_config": v["config"]["matches_frozen_config"]})
    table("T04", "training_configurations", pd.DataFrame(rows), "Actual training configuration of every run "
          "(XYZ-only, voxel 0.06 m, bf16, weighted CE, min 50 / max 100 (ext. 200) epochs, patience 20, "
          "min delta 0.001).", "{:.4g}")
    # T05/T06 performance
    for tid, split, key, cap in (("T05", "validation", "official_full", "Validation performance (local spatial "
                                  "validation windows, full raw-point resolution). Model selection split."),
                                 ("T06", "heldout", "official_full", "HELD-OUT performance (Toronto-3D L002, "
                                  "Paris-Lille-3D Lille2; local evaluation, NOT official benchmark scores; never "
                                  "used for any decision).")):
        rows = []
        for ds, m in RUNS:
            f = V[ds, m][split][key]
            s = V[ds, m][split]["official_sub"]
            rows.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m], "OA": f["OA"], "mIoU": f["mIoU"],
                         "mAcc": f["mAcc"], "macro_F1": f["macro_F1"], "top2_acc": f["top2_acc"],
                         "top3_acc": f["top3_acc"], "voxel_mIoU": s["mIoU"], "raw_points": f["n_points"]})
        table(tid, f"{split}_performance", pd.DataFrame(rows), cap)
    # T07/T08 per class
    rows, rows8, rowsh = [], [], []
    for ds, m in RUNS:
        names = U[ds, m]["class_names"]
        v = load_json(exp_dir(ds, m) / "metrics/validation_metrics.json")["validation_full_resolution"]["per_class"]
        h = load_json(exp_dir(ds, m) / "metrics/heldout_metrics.json")["heldout_full_resolution"]["per_class"]
        rows.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m], **{c: v[c]["IoU"] for c in names}})
        rowsh.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m], **{c: h[c]["IoU"] for c in names}})
        for c in names:
            rows8.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m], "class": c, "IoU": v[c]["IoU"],
                          "precision": v[c]["precision"], "recall": v[c]["recall"], "F1": v[c]["F1"],
                          "support": v[c]["support"]})
    for ds in DATASETS_:
        df = pd.DataFrame([r for r in rows if r["dataset"] == DS_LABEL[ds]]).dropna(axis=1, how="all")
        table(f"T07{'a' if ds == 'Toronto3D' else 'b'}", f"per_class_IoU_validation_{ds}", df,
              f"Per-class IoU, validation, {DS_LABEL[ds]} (full resolution).")
        dfh = pd.DataFrame([r for r in rowsh if r["dataset"] == DS_LABEL[ds]]).dropna(axis=1, how="all")
        table(f"T06{'a' if ds == 'Toronto3D' else 'b'}", f"per_class_IoU_HELDOUT_{ds}", dfh,
              f"Per-class IoU, HELD-OUT {DS_LABEL[ds]} (local, not official; reporting only).")
    table("T08", "per_class_precision_recall_F1", pd.DataFrame(rows8), "Per-class precision, recall, F1 and IoU "
          "(validation, full resolution).")
    # T09 top-k ; T10 conditional recovery
    rows, rows10 = [], []
    for ds, m in RUNS:
        t = U[ds, m]["topk"]
        tv = U[ds, m]["train_vs_val_topk_voxel_level"]
        rows.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m], "top1": t["top1_acc"], "top2": t["top2_acc"],
                     "top3": t["top3_acc"], "train_voxel_top1": tv["train"]["top1_acc"],
                     "train_voxel_top2": tv["train"]["top2_acc"], "val_voxel_top1": tv["validation"]["top1_acc"],
                     "val_voxel_top2": tv["validation"]["top2_acc"]})
        c = t["conditional_on_error"]
        rows10.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m], "error_rate": t["error_rate"],
                       "errors_raw": t["n_errors"], "gt_rank2": c["gt_rank2"], "gt_rank3": c["gt_rank3"],
                       "gt_within_top2": c["gt_within_top2"], "gt_within_top3": c["gt_within_top3"],
                       "gt_outside_top3": c["gt_outside_top3"]})
    table("T09", "topk_accuracy", pd.DataFrame(rows), "Top-k accuracy (validation, full resolution; train/val "
          "voxel-level columns compare the training region (in-sample) with validation).")
    table("T10", "conditional_error_recovery", pd.DataFrame(rows10), "Where is the true class when the top-1 "
          "prediction is wrong? (fractions of validation errors).")
    # T11 confused pairs
    rows = []
    for ds, m in RUNS:
        for p in U[ds, m]["topk"]["confused_unordered_pairs"][:5]:
            rows.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m], "pair": p["pair"], "raw_points": p["points"],
                         "share_of_errors": p["share_of_all_errors"]})
        for p in U[ds, m]["topk"]["recoverable_top2_pairs"][:3]:
            rows.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m],
                         "pair": f"[recoverable] pred {p['pred_top1']} -> true {p['true_top2']} (rank 2)",
                         "raw_points": p["points"], "share_of_errors": p["share_of_all_errors"]})
    table("T11", "confused_pairs", pd.DataFrame(rows), "Most confused semantic pairs (validation; top-5 unordered "
          "pairs and top-3 rank-2-recoverable directed pairs per run).")
    # T12 error detection
    rows = []
    for ds, m in RUNS:
        u = U[ds, m]["uncertainty"]
        for sc in ("confidence", "margin", "entropy", "combined_rank"):
            rows.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m], "score": sc,
                         "AUROC": u[sc]["AUROC_error_detection"], "AUPRC": u[sc]["AUPRC_error_detection"],
                         "AURC": u[sc]["AURC"], "E_AURC": u[sc]["E_AURC"], "error_rate": u["error_base_rate"]})
    table("T12", "error_detection", pd.DataFrame(rows), "Error detection by uncertainty scores (validation): "
          "confidence = 1-max p, margin = 1-(p1-p2), entropy = H/ln C; AURC = area under risk-coverage.")
    # T13 calibration
    rows = []
    for ds, m in RUNS:
        c = U[ds, m]["calibration"]
        ts = c["temperature_scaling"]
        rows.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m], "ECE15": c["ECE_15"], "MCE15": c["MCE_15"],
                     "NLL": c["NLL"], "Brier": c["Brier"], "mean_conf": c["mean_confidence"], "accuracy": c["accuracy"],
                     "overconf_part_of_ECE": c["ECE_overconfidence_part"], "T_fitted": ts["temperature"],
                     "ECE_eval_before": ts["before"]["ECE_15"], "ECE_eval_after": ts["after"]["ECE_15"],
                     "NLL_eval_before": ts["before"]["NLL"], "NLL_eval_after": ts["after"]["NLL"]})
    table("T13", "calibration", pd.DataFrame(rows), "Calibration (validation; 15 equal-width bins; temperature fitted "
          "on the first half of each validation window, evaluated on the second half).")
    # T14 budgets & thresholds
    rows, rowsb = [], []
    for ds, m in RUNS:
        for r in U[ds, m]["selection"]:
            base = {"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m], "policy": r["policy"], "score": r["score"],
                    "rule": r["rule"], "selected_pct": r["selected_pct"], "errors_captured_pct": r["errors_captured_pct"],
                    "error_rate_in_selection": r["error_rate_selected"],
                    "top2_recovery_sel_errors": r["top2_recovery_among_selected_errors"],
                    "top3_recovery_sel_errors": r["top3_recovery_among_selected_errors"],
                    "recoverable_top2_raw": r["recoverable_errors_top2"], "recoverable_top3_raw": r["recoverable_errors_top3"],
                    "correct_selected_raw": r["correct_points_selected"]}
            (rowsb if r["policy"] == "budget" else rows).append(base)
    table("T14", "uncertainty_selection_budgets", pd.DataFrame(rowsb), "Uncertainty-selection budgets vs matched "
          "random selection (validation).", "{:.4g}")
    table("T14b", "uncertainty_thresholds", pd.DataFrame(rows), "Threshold-based selection policies (validation; "
          "analytical grid, preliminary).", "{:.4g}")
    # T15 oracle
    rows = []
    pols = [("global", "all", 1.0, "global"), ("budget", "margin", 0.05, "margin 5%"), ("budget", "margin", 0.10, "margin 10%"),
            ("budget", "margin", 0.20, "margin 20%"), ("budget", "random", 0.10, "random 10%"),
            ("budget", "entropy", 0.10, "entropy 10%")]
    for ds, m in RUNS:
        b = U[ds, m]["baseline"]
        for pol, sc, pa, lbl in pols:
            r = sel_row(U, ds, m, pol, sc, pa)
            rows.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m], "selection": lbl,
                         "selected_pct": r["selected_pct"], "OA": b["OA"], "mIoU": b["mIoU"],
                         "top2_OA": r["oracle_top2_OA"], "top2_mIoU": r["oracle_top2_mIoU"],
                         "top2_dOA_pp": r["oracle_top2_dOA_pp"], "top2_dmIoU_pp": r["oracle_top2_dmIoU_pp"],
                         "top3_dOA_pp": r["oracle_top3_dOA_pp"], "top3_dmIoU_pp": r["oracle_top3_dmIoU_pp"],
                         "top2_errors_recovered_pct": r["oracle_top2_errors_recovered_pct"],
                         "top3_errors_recovered_pct": r["oracle_top3_errors_recovered_pct"],
                         "top2_dmIoU_pp_excl_RoadMarking": r.get("oracle_top2_dmIoU_pp_excl_nongeom"),
                         "top3_dmIoU_pp_excl_RoadMarking": r.get("oracle_top3_dmIoU_pp_excl_nongeom")})
    table("T15", "oracle_refinement", pd.DataFrame(rows), "THEORETICAL UPPER BOUND - NOT ACTUAL LLM PERFORMANCE. "
          "Ideal candidate oracle (validation): an error is fixed iff the true class is in the top-k of a selected point.",
          "{:.4g}")
    # T16 per-class oracle
    rows = []
    for ds, m in RUNS:
        pc = U[ds, m]["per_class_oracle"]
        for c in U[ds, m]["class_names"]:
            rows.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m], "class": c,
                         "IoU_before": pc["global_top2"][c]["IoU_before"],
                         "d_global_top2_pp": pc["global_top2"][c]["dIoU_pp"],
                         "d_global_top3_pp": pc["global_top3"][c]["dIoU_pp"],
                         "d_margin10_top2_pp": pc["margin_10pct_top2"][c]["dIoU_pp"],
                         "d_margin10_top3_pp": pc["margin_10pct_top3"][c]["dIoU_pp"],
                         "d_random10_top2_pp": pc["random_10pct_top2"][c]["dIoU_pp"]})
    table("T16", "per_class_oracle", pd.DataFrame(rows), "THEORETICAL UPPER BOUND - per-class IoU change (pp) "
          "under oracle candidate correction (validation).", "{:.3f}")
    # T17 efficiency
    rows = []
    for ds, m in RUNS:
        v = V[ds, m]
        tm = v["timings"]
        mc = v["config"]["model_cfg"]
        lat = load_json(exp_dir(ds, m) / "metrics/validation_metrics.json")["inference_latency"]
        upd = v["checkpoints"]["last.pth"]["optimizer_updates"]
        rows.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m],
                     "params_M": v["model_summary"]["trainable_parameters"] / 1e6,
                     "checkpoint_MB": v["checkpoints"]["best.pth"]["size_bytes"] / 1e6,
                     "train_hours": tm["training_wall_hours"], "epochs": v["history_len"],
                     "s_per_epoch": tm["mean_epoch_seconds"], "hours_to_best": tm["hours_to_best_epoch"],
                     "updates": upd, "points_seen_1e9": upd * mc["batch_size"] * mc["patch"]["N"] / 1e9,
                     "peak_GPU_GB": tm["peak_gpu_mem_gb"], "fwd_ms_per_batch": lat["ms_per_batch_mean"],
                     "batch_input_points": lat["input_points_per_batch_mean"], "fwd_Mpts_per_s": lat["points_per_second"] / 1e6,
                     "val_inference_s_end_to_end": tm["mean_val_seconds_per_epoch"],
                     "final_eval_min": tm["final_evaluation_minutes"]})
    table("T17", "computational_efficiency", pd.DataFrame(rows), "Computational efficiency (recorded measurements; "
          "forward latency = GPU forward only, bf16, after warm-up, data loading excluded; val inference = full "
          "coverage inference of the validation split incl. data pipeline; RTX 3090 shared server).", "{:.4g}")
    # T18 structural
    rows = []
    for ds, m in RUNS:
        s = S[ds, m]
        r = s["regions"]
        d = s["density_quintiles"]
        bp = s["pair_separability"][0] if s["pair_separability"] else None
        rows.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m],
                     "error_neighbour_enrichment": s["error_clustering"]["enrichment_ratio"],
                     "boundary_voxel_share": s["boundary"]["share_voxels_at_gt_boundary"],
                     "share_errors_at_boundary": s["boundary"]["share_of_errors_at_boundary"],
                     "err_rate_boundary": s["boundary"]["error_rate_boundary"],
                     "err_rate_interior": s["boundary"]["error_rate_interior"],
                     "err_rate_sparsest_Q1": d[0]["error_rate"], "err_rate_densest_Q5": d[4]["error_rate"],
                     "uncertain_regions": r["n_regions"], "regions_ge10": r["n_regions_ge10"],
                     "share_unc_in_regions_ge10": r["share_voxels_in_regions_ge10"],
                     "request_reduction_x": r["request_reduction_factor_all_regions"],
                     "candidate_pair_consistency": r["candidate_pair_consistency"],
                     "region_oracle_retains": r["region_oracle_retains_share_of_point_oracle_gain"],
                     "top_pair": bp["pair"] if bp else None,
                     "best_descriptor_AUC": (f"{bp['best_descriptors_uncertain'][0][0]} {bp['best_descriptors_uncertain'][0][1]:.2f}"
                                             if bp and bp["best_descriptors_uncertain"] else None),
                     "model_prob_AUC_on_pair": bp["model_prob_AUC_uncertain"] if bp else None})
    table("T18", "structural_ambiguity", pd.DataFrame(rows), "Structural and spatial failure analysis (validation "
          "voxels; uncertain set = 10% smallest top-2 margin; regions = 0.25 m connectivity).", "{:.3f}")
    rows = []
    for ds, m in RUNS:
        for r in U[ds, m]["simulation"]:
            rows.append({"dataset": DS_LABEL[ds], "model": MODEL_LABEL[m], **r})
    table("T19", "simulated_imperfect_reasoning", pd.DataFrame(rows), "HYPOTHETICAL SIMULATION (expected values) of "
          "a candidate-restricted reasoner with assumed success rate s; not measured performance.", "{:.4g}")


# ----------------------------------------------------------------------------- figures

def bar_groups(ax, labels, series, colors, ylab, ylim=None, fmt="{:.3f}", annotate=True):
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(labels))
    for i, (name, vals) in enumerate(series.items()):
        b = ax.bar(x + (i - (n - 1) / 2) * w, vals, w * 0.92, color=colors[i], label=name, edgecolor="white", linewidth=0.6)
        if annotate:
            for rect, v in zip(b, vals):
                ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(), fmt.format(v), ha="center",
                        va="bottom", fontsize=5.5, color="#444")
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylab)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="x", visible=False)


def make_figures(V, U, S, P, A, H):
    best = {ds: max(MODELS_, key=lambda m: V[ds, m]["validation"]["official_full"]["mIoU"]) for ds in DATASETS_}
    # ---------------- A: dataset
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, ds in zip(axes, DATASETS_):
        names = P[ds]["class_names"]
        tot = {k: np.zeros(len(names)) for k in ("train", "validation", "heldout")}
        for s, r in P[ds]["scenes"].items():
            for k in tot:
                if r.get("class_counts_by_split_raw") and k in r["class_counts_by_split_raw"]:
                    tot[k] += np.array(r["class_counts_by_split_raw"][k])
        bar_groups(ax, [n.replace("_", " ") for n in names], {k: v / v.sum() * 100 for k, v in tot.items()},
                   ["#257de0", "#f47230", "#00b894"], "share of labelled points (%)", annotate=False)
        ax.set_yscale("log")
        ax.set_title(DS_LABEL[ds])
        ax.tick_params(axis="x", rotation=40)
    axes[0].legend(frameon=False)
    savefig(fig, "A1", "A1_class_distribution", "both", "-", "train/validation/heldout", "Class distribution per split (log scale).",
            "Strong class imbalance; minority classes <1% (Toronto: Road marking, Utility line, Pole, Fence; "
            "Paris: Pole, Bollard, Trash can, Pedestrian).", ["datasets/processed/*/<scene>/meta.json"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, ds in zip(axes, DATASETS_):
        sc = [s for s, r in P[ds]["scenes"].items()]
        bottom = np.zeros(len(sc))
        for k, col in (("train", "#257de0"), ("validation", "#f47230"), ("buffer", GRAY), ("heldout", "#00b894"),
                       ("unlabeled_test", "#6a4ce2")):
            vals = np.array([P[ds]["scenes"][s]["split_counts_raw"][k] / 1e6 for s in sc])
            ax.bar(sc, vals, bottom=bottom, color=col, label=k, edgecolor="white", linewidth=0.6)
            bottom += vals
        ax.set_ylabel("raw points (millions)")
        ax.set_title(DS_LABEL[ds])
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="x", visible=False)
    axes[1].legend(frameon=False, ncol=1)
    savefig(fig, "A2", "A2_split_point_counts", "both", "-", "all", "Raw point counts per scene and split.",
            "Validation windows hold 6% (Toronto) / 14% (Paris) of the training-pool raw points.",
            ["datasets/processed/*/<scene>/meta.json"])
    for ds in DATASETS_:
        z = np.load(ANA / f"viz/{ds}_overview_{best[ds]}.npz")
        names = P[ds]["class_names"]
        cols = np.array(class_colors(names) + ["#e7e7e7"])
        nsc = int(z["scene"].max()) + 1
        fig, axes = plt.subplots(1, nsc, figsize=(7.2, 2.4))
        for si, ax in enumerate(np.atleast_1d(axes)):
            msk = z["scene"] == si
            g = np.where(z["gt"][msk] == 255, len(names), z["gt"][msk])
            ax.scatter(z["xy"][msk, 0], z["xy"][msk, 1], c=cols[g], s=0.05, linewidths=0, rasterized=True)
            ax.set_aspect("equal")
            ax.set_title(P[ds]["train_pool"][si], fontsize=8)
            ax.set_axis_off()
        handles = [plt.Line2D([], [], marker="s", ls="", color=c, label=n.replace("_", " ")) for n, c in zip(names, cols)]
        fig.legend(handles=handles, loc="lower center", ncol=min(len(names), 9), frameon=False, fontsize=6,
                   bbox_to_anchor=(0.5, -0.06))
        savefig(fig, "A3", f"A3_validation_windows_gt_{ds}", ds, "-", "validation", "Top-down ground truth of the "
                "validation windows (random 300k voxel subsample).", "Validation windows are contiguous street segments.",
                [f"results/analysis/viz/{ds}_overview_*.npz"])
    # ---------------- B: performance
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, met in zip(axes, ("mIoU", "OA", "macro_F1")):
        bar_groups(ax, [DS_LABEL[d] for d in DATASETS_],
                   {MODEL_LABEL[m]: [V[d, m]["validation"]["official_full"][met] for d in DATASETS_] for m in MODELS_},
                   [MODEL_COLOR[m] for m in MODELS_], met.replace("_", "-"),
                   (0.6, 1.0) if met != "OA" else (0.9, 1.0), "{:.3f}")
        ax.set_title(f"Validation {met.replace('_', '-')}")
    axes[0].legend(frameon=False, loc="upper left", fontsize=6)
    savefig(fig, "B1", "B1_validation_overall", "both", "all", "validation", "Validation mIoU / OA / macro-F1 (full "
            "resolution, single seed).", f"Best validation mIoU: {MODEL_LABEL[best['Toronto3D']]} (Toronto), "
            f"{MODEL_LABEL[best['ParisLille3D']]} (Paris); differences on Toronto are small (single seed).",
            ["outputs/previous_work/*/*/metrics/validation_metrics.json"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, met in zip(axes, ("mIoU", "OA")):
        bar_groups(ax, [DS_LABEL[d] for d in DATASETS_],
                   {MODEL_LABEL[m]: [V[d, m]["heldout"]["official_full"][met] for d in DATASETS_] for m in MODELS_},
                   [MODEL_COLOR[m] for m in MODELS_], met, (0.5, 1.0), "{:.3f}")
        ax.set_title(f"HELD-OUT {met} (local, not official)")
    axes[0].legend(frameon=False, fontsize=6, loc="upper left")
    savefig(fig, "B3", "B3_heldout_overall", "both", "all", "HELD-OUT", "Held-out L002 / Lille2 (reporting only; "
            "never used for decisions).", "See T06.", ["outputs/previous_work/*/*/metrics/heldout_metrics.json"])
    for ds in DATASETS_:
        names = U[ds, MODELS_[0]]["class_names"]
        M = np.array([[load_json(exp_dir(ds, m) / "metrics/validation_metrics.json")["validation_full_resolution"]
                       ["per_class"][c]["IoU"] for c in names] for m in MODELS_])
        fig, ax = plt.subplots(figsize=(7.2, 1.9))
        im = ax.imshow(M, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if M[i, j] > 0.6 else "#0b0b0b")
        ax.set_xticks(range(len(names)), [n.replace("_", " ") for n in names], rotation=25)
        ax.set_yticks(range(len(MODELS_)), [MODEL_LABEL[m] for m in MODELS_])
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="IoU")
        ax.set_title(f"Per-class IoU, validation, {DS_LABEL[ds]}")
        worst = names[int(np.argmin(M.mean(0)))]
        savefig(fig, "B2", f"B2_per_class_IoU_{ds}", ds, "all", "validation", "Per-class IoU heatmap.",
                f"Hardest class on average: {worst}.", ["metrics/validation_metrics.json"])
    # ---------------- C: convergence
    for ds in DATASETS_:
        fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0))
        for m in MODELS_:
            h = H[ds, m]
            col = MODEL_COLOR[m]
            axes[0].plot(h["epoch"], h["train_loss"], color=col, label=MODEL_LABEL[m])
            axes[1].plot(h["epoch"], h["val_loss"], color=col)
            axes[2].plot(h["epoch"], h["val_mIoU"], color=col)
            be = int(h["val_mIoU"].idxmax())
            axes[2].plot(h["epoch"][be], h["val_mIoU"][be], "o", color=col, ms=4, mec="white", mew=0.8)
            axes[3].plot(h["epoch"], h["lr"], color=col)
        for ax, t in zip(axes, ("train loss (weighted CE)", "validation loss", "validation mIoU (voxel)", "learning rate")):
            ax.set_title(t, fontsize=7.5)
            ax.set_xlabel("epoch")
        axes[3].set_yscale("log")
        axes[2].set_ylim(0.4 if ds == "Toronto3D" else 0.5, 0.95)
        axes[0].legend(frameon=False, fontsize=5.5)
        savefig(fig, "C1", f"C1_convergence_{ds}", ds, "all", "train/validation", "Training curves (dots = selected "
                "best epoch).", "All losses finite; best epochs: " + ", ".join(
                    f"{MODEL_LABEL[m]} {V[ds, m]['replay']['best_epoch']}/{V[ds, m]['history_len']}" for m in MODELS_),
                ["outputs/previous_work/*/*/training_history.csv"])
    # ---------------- D: errors
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.0))
    for r, ds in enumerate(DATASETS_):
        names = U[ds, MODELS_[0]]["class_names"]
        for c, m in enumerate(MODELS_):
            cm = np.array(V[ds, m]["validation"]["cm_full"], float)
            cmn = cm / cm.sum(1, keepdims=True)
            ax = axes[r, c]
            ax.imshow(cmn, cmap=BLUES, vmin=0, vmax=1)
            for i in range(len(names)):
                for j in range(len(names)):
                    if cmn[i, j] >= 0.05:
                        ax.text(j, i, f"{cmn[i, j] * 100:.0f}", ha="center", va="center", fontsize=4.5,
                                color="white" if cmn[i, j] > 0.6 else "#0b0b0b")
            short_ = [short(n) for n in names]
            ax.set_xticks(range(len(names)), short_, rotation=90, fontsize=5)
            ax.set_yticks(range(len(names)), short_ if c == 0 else [], fontsize=5)
            ax.grid(False)
            ax.set_title(f"{MODEL_LABEL[m]}\n{DS_LABEL[ds]}", fontsize=6.5)
    fig.supxlabel("predicted", fontsize=7)
    fig.supylabel("true", fontsize=7)
    savefig(fig, "D1", "D1_confusion_matrices", "both", "all", "validation", "Row-normalised confusion matrices "
            "(% of true class; full resolution; values <5% hidden).", "Toronto: Road marking is absorbed by Road; "
            "Paris: small street furniture (Bollard, Pole, Barrier, Trash can) confused with Building/Ground.",
            ["verification/run_*.json (cm_full)"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, ds in zip(axes, DATASETS_):
        pairs = {}
        for m in MODELS_:
            for p in U[ds, m]["topk"]["confused_unordered_pairs"]:
                pairs.setdefault(p["pair"], {})[m] = p["share_of_all_errors"] * 100
        topp = sorted(pairs, key=lambda k: -np.mean([pairs[k].get(m, 0) for m in MODELS_]))[:6][::-1]
        y = np.arange(len(topp))
        for i, m in enumerate(MODELS_):
            ax.barh(y + (i - 1.5) * 0.2, [pairs[k].get(m, 0) for k in topp], 0.19, color=MODEL_COLOR[m],
                    label=MODEL_LABEL[m])
        ax.set_yticks(y, [k.replace("_", " ") for k in topp], fontsize=6)
        ax.set_xlabel("share of all validation errors (%)")
        ax.set_title(DS_LABEL[ds])
        ax.grid(axis="y", visible=False)
    axes[1].legend(frameon=False, fontsize=6)
    savefig(fig, "D2", "D2_confused_pairs", "both", "all", "validation", "Most frequently confused class pairs.",
            "A few pairs dominate the errors.", ["uncertainty/*.json (topk.confused_unordered_pairs)"])
    for ds in DATASETS_:
        names = U[ds, MODELS_[0]]["class_names"]
        cols = np.array(class_colors(names) + ["#e7e7e7"])
        for crop in ("representative", "failure"):
            z = np.load(ANA / f"viz/{ds}_{crop}.npz")
            xyz = z["xyz"]
            order = np.argsort(xyz[:, 2])
            panels = [("Ground truth", np.where(z["gt"] == 255, len(names), z["gt"]))] + \
                     [(MODEL_LABEL[m], z[f"pred_{m}"]) for m in MODELS_]
            fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.85))
            for ax, (t, lab) in zip(axes, panels):
                ax.scatter(xyz[order, 0], xyz[order, 1], c=cols[lab[order]], s=0.08, linewidths=0, rasterized=True)
                ax.set_aspect("equal"); ax.set_axis_off()
                ax.set_title(t, fontsize=7)
            handles = [plt.Line2D([], [], marker="s", ls="", color=c, label=n.replace("_", " ")) for n, c in zip(names, cols)]
            fig.legend(handles=handles, loc="lower center", ncol=9, frameon=False, fontsize=5.5, bbox_to_anchor=(0.5, -0.1))
            savefig(fig, "D4", f"D4_gt_vs_pred_{crop}_{ds}", ds, "all", "validation",
                    f"Top-down 30 m x 30 m {crop} crop: ground truth vs predictions (voxels, coloured by class).",
                    "Qualitative only.", [f"results/analysis/viz/{ds}_{crop}.npz"])
            bm = best[ds]
            fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0))
            gt = z["gt"]
            err = (z[f"pred_{bm}"] != gt) & (gt != 255)
            for ax, t in zip(axes, ("Ground truth", f"{MODEL_LABEL[bm]} prediction", "errors (red)", "1 - top-2 margin")):
                ax.set_aspect("equal"); ax.set_axis_off()
                ax.set_title(t, fontsize=7)
            axes[0].scatter(xyz[order, 0], xyz[order, 1], c=cols[np.where(gt == 255, len(names), gt)[order]], s=0.08,
                            linewidths=0, rasterized=True)
            axes[1].scatter(xyz[order, 0], xyz[order, 1], c=cols[z[f"pred_{bm}"][order]], s=0.08, linewidths=0, rasterized=True)
            axes[2].scatter(xyz[:, 0], xyz[:, 1], c=np.where(err, "#ec4647", "#dcdcdc"), s=0.08, linewidths=0, rasterized=True)
            u = 1 - z[f"margin_{bm}"].astype(float)
            o2 = np.argsort(u)
            sc = axes[3].scatter(xyz[o2, 0], xyz[o2, 1], c=u[o2], cmap=BLUES, vmin=0, vmax=1, s=0.08, linewidths=0,
                                 rasterized=True)
            fig.colorbar(sc, ax=axes[3], fraction=0.046, pad=0.02)
            savefig(fig, "D5" if crop == "failure" else "D3", f"{'D5' if crop == 'failure' else 'D3'}_errors_uncertainty_{crop}_{ds}",
                    ds, bm, "validation", f"{crop} crop: correct vs incorrect predictions and top-2 margin uncertainty "
                    f"({MODEL_LABEL[bm]}).", "Errors and uncertainty form spatially coherent patches along object "
                    "boundaries.", [f"results/analysis/viz/{ds}_{crop}.npz"])
    # ---------------- E: uncertainty
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, ds in zip(axes, DATASETS_):
        bar_groups(ax, [MODEL_LABEL[m] for m in MODELS_],
                   {f"Top-{k}": [U[ds, m]["topk"][f"top{k}_acc"] for m in MODELS_] for k in (1, 2, 3)},
                   ["#257de0", "#f47230", "#00b894"], "accuracy", (0.9, 1.005), "{:.3f}")
        ax.set_title(f"Top-k accuracy, validation, {DS_LABEL[ds]}")
        ax.tick_params(axis="x", labelsize=6)
    axes[0].legend(frameon=False, ncol=3, loc="upper left")
    savefig(fig, "E1", "E1_topk_accuracy", "both", "all", "validation", "Top-1/2/3 accuracy (full resolution).",
            "Top-2 accuracy >= 0.99 for every run.", ["uncertainty/*.json"])
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    labels, r2, r3, out = [], [], [], []
    for ds, m in RUNS:
        c = U[ds, m]["topk"]["conditional_on_error"]
        labels.append(f"{MODEL_LABEL[m]}\n{'T3D' if ds == 'Toronto3D' else 'PL3D'}")
        r2.append(c["gt_rank2"] * 100); r3.append(c["gt_rank3"] * 100); out.append(c["gt_outside_top3"] * 100)
    x = np.arange(len(labels))
    ax.bar(x, r2, 0.6, color="#257de0", label="true class ranked 2nd", edgecolor="white", linewidth=0.8)
    ax.bar(x, r3, 0.6, bottom=r2, color="#84b9f3", label="ranked 3rd", edgecolor="white", linewidth=0.8)
    ax.bar(x, out, 0.6, bottom=np.add(r2, r3), color=GRAY, label="outside top-3", edgecolor="white", linewidth=0.8)
    for i, v in enumerate(r2):
        ax.text(i, v / 2, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=6.5)
    ax.set_xticks(x, labels, fontsize=6)
    ax.set_ylabel("% of top-1 errors")
    ax.set_title("Where is the true class when top-1 is wrong? (validation)")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.38))
    ax.grid(axis="x", visible=False)
    savefig(fig, "E2", "E2_conditional_topk_recovery", "both", "all", "validation", "Conditional top-k recovery "
            "among incorrect predictions.", "The true class is ranked 2nd for the large majority of errors.",
            ["uncertainty/*.json"])
    for ds in DATASETS_:
        bm = best[ds]
        cv = curves(ds, bm)
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.0))
        for ax, (k, t) in zip(axes, (("conf", "max softmax probability"), ("margin", "top-2 margin p1-p2"),
                                      ("nentropy", "normalised entropy H/ln C"))):
            e = cv[f"hist_{k}_edges"]
            c = (e[:-1] + e[1:]) / 2
            ax.plot(c, cv[f"hist_{k}_correct"] * 100, color="#257de0", label="correct")
            ax.plot(c, cv[f"hist_{k}_error"] * 100, color="#ec4647", label="incorrect")
            ax.set_xlabel(t); ax.set_ylabel("% of points")
        axes[0].legend(frameon=False)
        fig.suptitle(f"Uncertainty distributions, {MODEL_LABEL[bm]}, {DS_LABEL[ds]} (validation)", fontsize=8)
        savefig(fig, "E3", f"E3_uncertainty_distributions_{ds}", ds, bm, "validation", "Confidence / margin / entropy "
                "distributions of correct vs incorrect predictions (best validation model).",
                "Errors concentrate at low confidence/margin but overlap strongly with correct points.",
                [f"uncertainty/{ds}_{bm}_curves.npz"])
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.8), sharex=True, sharey=True)
    for r, ds in enumerate(DATASETS_):
        for c, m in enumerate(MODELS_):
            rel = curves(ds, m)["reliability"]
            ax = axes[r, c]
            ok = rel[2] > 1e-4
            ax.plot([0, 1], [0, 1], color=GRAY, lw=0.8, ls="--")
            ax.bar(((rel[0] + rel[1]) / 2)[ok], rel[4][ok], width=(rel[1] - rel[0])[ok] * 0.9, color="#257de0",
                   alpha=0.85, edgecolor="white", linewidth=0.5)
            ax.set_title(f"{MODEL_LABEL[m]}, {'T3D' if ds == 'Toronto3D' else 'PL3D'}\n"
                         f"ECE {U[ds, m]['calibration']['ECE_15']:.3f}", fontsize=6.5)
    fig.supxlabel("confidence (bin)", fontsize=7)
    fig.supylabel("accuracy", fontsize=7)
    savefig(fig, "E4", "E4_reliability_diagrams", "both", "all", "validation", "Reliability diagrams (15 bins, "
            "bins with <0.01% of points hidden).", "Models are mostly UNDER-confident (accuracy above the diagonal).",
            ["uncertainty/*_curves.npz"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, ds in zip(axes, DATASETS_):
        for m in MODELS_:
            g = curves(ds, m)["rc_margin"]
            ax.plot(g[0] * 100, g[1] * 100, color=MODEL_COLOR[m], label=MODEL_LABEL[m])
        ax.set_xlabel("coverage (% points kept, most certain first)")
        ax.set_ylabel("selective risk (error %)")
        ax.set_title(f"Risk-coverage (margin), {DS_LABEL[ds]}")
        ax.set_xlim(0, 100)
    axes[0].legend(frameon=False)
    savefig(fig, "E5", "E5_risk_coverage", "both", "all", "validation", "Risk-coverage curves using the top-2 margin.",
            "Abstaining on the most uncertain points reduces risk steeply.", ["uncertainty/*_curves.npz"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, ds in zip(axes, DATASETS_):
        bar_groups(ax, [MODEL_LABEL[m] for m in MODELS_],
                   {s: [U[ds, m]["uncertainty"][k]["AUROC_error_detection"] for m in MODELS_]
                    for s, k in (("1-max p", "confidence"), ("1-margin", "margin"), ("entropy", "entropy"))},
                   ["#257de0", "#f47230", "#00b894"], "AUROC (error detection)", (0.5, 1.0), "{:.2f}")
        ax.set_title(DS_LABEL[ds]); ax.tick_params(axis="x", labelsize=6)
    axes[0].legend(frameon=False, ncol=3, loc="upper left")
    savefig(fig, "E6", "E6_error_detection_auroc", "both", "all", "validation", "Error-detection AUROC by score.",
            "The three scores are nearly equivalent; differences are small.", ["uncertainty/*.json"])
    # ---------------- F: selective reasoning potential
    bud = np.array([1, 2, 5, 10, 15, 20, 30])
    for key, ylab, fid, title, fname in (
            ("errors_captured_pct", "% of all errors captured", "F1", "Error capture vs budget", "F1_error_capture"),
            ("top2_recovery_among_selected_errors", "top-2 recovery among selected errors", "F2", "Candidate recovery "
             "vs budget", "F2_candidate_recovery")):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
        for ax, ds in zip(axes, DATASETS_):
            for m in MODELS_:
                y = [sel_row(U, ds, m, "budget", "margin", b / 100)[key] for b in bud]
                yr = [sel_row(U, ds, m, "budget", "random", b / 100)[key] for b in bud]
                ax.plot(bud, y, "-o", color=MODEL_COLOR[m], ms=3, label=MODEL_LABEL[m])
                ax.plot(bud, yr, ":", color=MODEL_COLOR[m], lw=1)
            ax.set_xlabel("selected points (% most uncertain by margin)")
            ax.set_ylabel(ylab)
            ax.set_title(f"{title}, {DS_LABEL[ds]}")
        axes[0].legend(frameon=False, fontsize=6)
        axes[1].text(0.98, 0.02, "dotted = matched random selection", transform=axes[1].transAxes, ha="right",
                     fontsize=6, color="#555")
        savefig(fig, fid, fname, "both", "all", "validation", f"{title} (solid: margin-ranked; dotted: random).",
                "Uncertainty selection captures errors far above the random baseline.", ["uncertainty/*.json"])
    for met, fid, fname in (("dmIoU_pp", "F3", "F3_oracle_dmIoU_vs_budget"), ("dOA_pp", "F4", "F4_oracle_dOA_vs_budget")):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
        for ax, ds in zip(axes, DATASETS_):
            for m in MODELS_:
                y2 = [sel_row(U, ds, m, "budget", "margin", b / 100)[f"oracle_top2_{met}"] for b in bud]
                yr = [sel_row(U, ds, m, "budget", "random", b / 100)[f"oracle_top2_{met}"] for b in bud]
                ax.plot(bud, y2, "-o", color=MODEL_COLOR[m], ms=3, label=MODEL_LABEL[m])
                ax.plot(bud, yr, ":", color=MODEL_COLOR[m], lw=1)
                if ds == "Toronto3D" and met == "dmIoU_pp":
                    yx = [sel_row(U, ds, m, "budget", "margin", b / 100)["oracle_top2_dmIoU_pp_excl_nongeom"] for b in bud]
                    ax.plot(bud, yx, "--", color=MODEL_COLOR[m], lw=1)
            ax.set_xlabel("selected points (% most uncertain by margin)")
            ax.set_ylabel(f"oracle top-2 {'mIoU' if 'mIoU' in met else 'OA'} gain (pp)")
            ax.set_title(f"{DS_LABEL[ds]}", fontsize=8)
        axes[0].legend(frameon=False, fontsize=6)
        note = "dotted = random; dashed = excl. Road marking" if met == "dmIoU_pp" else "dotted = matched random"
        fig.suptitle(f"THEORETICAL UPPER BOUND - NOT ACTUAL LLM PERFORMANCE ({note})", fontsize=7, color="#a01")
        savefig(fig, fid, fname, "both", "all", "validation (THEORETICAL ORACLE)", f"Oracle top-2 {met} vs budget.",
                "Gains grow with budget; on Toronto most of the gain comes from Road marking (not separable from XYZ).",
                ["uncertainty/*.json"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.2), gridspec_kw={"width_ratios": [8, 9]})
    for ax, ds in zip(axes, DATASETS_):
        names = U[ds, MODELS_[0]]["class_names"]
        M = np.array([[U[ds, m]["per_class_oracle"]["margin_10pct_top2"][c]["dIoU_pp"] for c in names] for m in MODELS_])
        im = ax.imshow(M, cmap=BLUES, vmin=0, vmax=max(M.max(), 1), aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=5.5,
                        color="white" if M[i, j] > 0.6 * M.max() else "#0b0b0b")
        ax.set_xticks(range(len(names)), [short(n) for n in names], rotation=60, fontsize=6)
        ax.set_yticks(range(len(MODELS_)), [MODEL_LABEL[m] for m in MODELS_] if ds == "Toronto3D" else [], fontsize=6)
        ax.grid(False)
        ax.set_title(DS_LABEL[ds], fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    fig.suptitle("Per-class IoU gain (pp), oracle top-2 on 10% most uncertain - THEORETICAL UPPER BOUND", fontsize=7)
    savefig(fig, "F5", "F5_per_class_oracle_gain", "both", "all", "validation (THEORETICAL ORACLE)",
            "Per-class oracle IoU gain at a 10% margin budget.", "Gains concentrate in a few ambiguous minority classes.",
            ["uncertainty/*.json (per_class_oracle)"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, ds in zip(axes, DATASETS_):
        for m in MODELS_:
            rows = [r for r in U[ds, m]["simulation"] if r["selection"] == "margin_10pct" and r["k"] == 2]
            ax.plot([r["success_rate"] for r in rows], [r["dmIoU_pp"] for r in rows], "-o", ms=3, color=MODEL_COLOR[m],
                    label=MODEL_LABEL[m])
        ax.axhline(0, color="#555", lw=0.8)
        ax.set_xlabel("assumed reasoning success rate s")
        ax.set_ylabel("expected mIoU change (pp)")
        ax.set_title(f"{DS_LABEL[ds]}: top-2, 10% most uncertain", fontsize=8)
    axes[0].legend(frameon=False, fontsize=6)
    fig.suptitle("HYPOTHETICAL SIMULATION - assumed success rates, includes damage to correct points", fontsize=7, color="#a01")
    savefig(fig, "F6", "F6_simulated_success_rate", "both", "all", "validation (SIMULATION)", "Expected mIoU change of a "
            "hypothetical candidate-restricted reasoner vs assumed success rate.",
            "Break-even requires a high success rate (see T19).", ["uncertainty/*.json (simulation)"])
    # ---------------- G: structure
    for ds in DATASETS_:
        z = np.load(ANA / f"viz/{ds}_overview_{best[ds]}.npz")
        nsc = int(z["scene"].max()) + 1
        fig, axes = plt.subplots(1, nsc, figsize=(7.2, 2.4))
        for si, ax in enumerate(np.atleast_1d(axes)):
            msk = (z["scene"] == si) & (z["gt"] != 255)
            e = z["err"][msk].astype(bool)
            ax.scatter(z["xy"][msk][~e, 0], z["xy"][msk][~e, 1], c="#dcdcdc", s=0.04, linewidths=0, rasterized=True)
            ax.scatter(z["xy"][msk][e, 0], z["xy"][msk][e, 1], c="#ec4647", s=0.15, linewidths=0, rasterized=True)
            ax.set_aspect("equal"); ax.set_axis_off()
            ax.set_title(f"{P[ds]['train_pool'][si]} (red = error)", fontsize=7)
        savefig(fig, "G1", f"G1_spatial_error_clusters_{ds}", ds, best[ds], "validation", "Spatial distribution of "
                "errors in the validation windows (best validation model).", "Errors form coherent clusters.",
                [f"results/analysis/viz/{ds}_overview_*.npz"])
        hz = np.load(ANA / f"structure/{ds}_descriptor_hist.npz")
        names = U[ds, MODELS_[0]]["class_names"]
        cols = class_colors(names)
        fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.9))
        for ax, k in zip(axes, ("verticality", "linearity", "planarity", "rel_height")):
            e = hz[f"{k}_edges"]
            c = (e[:-1] + e[1:]) / 2
            for i, n in enumerate(names):
                ax.plot(c, hz[f"{k}_{i}"] * 100, color=cols[i], lw=1, label=n.replace("_", " "))
            ax.set_xlabel(k.replace("_", " ") + (" (m)" if k == "rel_height" else ""))
            ax.set_ylabel("% of class voxels")
        axes[-1].legend(frameon=False, fontsize=5, loc="upper right")
        savefig(fig, "G2", f"G2_descriptor_distributions_{ds}", ds, "-", "validation", "Label-free geometric descriptors "
                "per (ground-truth) class.", "Descriptors separate vertical/linear structures from planar ground but "
                "not painted road markings.", [f"structure/{ds}_descriptor_hist.npz"])
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0))
    for r, ds in enumerate(DATASETS_):
        for c, (key, t) in enumerate((("segment_size", "GT segment size (voxels)"), ("density_quintiles", "local density"),
                                      ("relative_height", "height above ground"))):
            ax = axes[r, c]
            for i, m in enumerate(MODELS_):
                rows = S[ds, m][key]
                ax.bar(np.arange(len(rows)) + (i - 1.5) * 0.2, [x["error_rate"] * 100 for x in rows], 0.19,
                       color=MODEL_COLOR[m], label=MODEL_LABEL[m])
            ax.set_xticks(range(len(rows)), [x["bin"].replace(" (sparsest)", "\nsparse").replace(" (densest)", "\ndense")
                                             for x in rows], fontsize=5.5)
            ax.set_title(f"{t}, {'T3D' if ds == 'Toronto3D' else 'PL3D'}", fontsize=7)
            ax.set_ylabel("voxel error rate (%)")
            ax.grid(axis="x", visible=False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=6,
               bbox_to_anchor=(0.5, -0.04))
    savefig(fig, "G3", "G3_error_vs_structure", "both", "all", "validation", "Voxel error rate vs GT segment size, local "
            "density and height above ground.", "Small segments and sparse / low-height (0.3-3 m) structures are hardest.",
            ["structure/*.json"])
    # ---------------- H: efficiency
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1))
    items = (("params (M)", lambda d, m: V[d, m]["model_summary"]["trainable_parameters"] / 1e6),
             ("training time (h)", lambda d, m: V[d, m]["timings"]["training_wall_hours"]),
             ("peak GPU memory (GB)", lambda d, m: V[d, m]["timings"]["peak_gpu_mem_gb"]),
             ("forward Mpts/s", lambda d, m: load_json(exp_dir(d, m) / "metrics/validation_metrics.json")
              ["inference_latency"]["points_per_second"] / 1e6))
    for ax, (t, f) in zip(axes, items):
        bar_groups(ax, ["T3D", "PL3D"], {MODEL_LABEL[m]: [f(d, m) for d in DATASETS_] for m in MODELS_},
                   [MODEL_COLOR[m] for m in MODELS_], "", None, "{:.1f}", annotate=False)
        ax.set_title(t, fontsize=7)
    axes[0].legend(frameon=False, fontsize=5)
    savefig(fig, "H1", "H1_efficiency", "both", "all", "-", "Parameters, training time, peak GPU memory and forward "
            "throughput (recorded).", "KPConv is largest; PointNet++ cheapest; RandLA-Net fastest per point.",
            ["verification/run_*.json", "metrics/validation_metrics.json"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, ds in zip(axes, DATASETS_):
        for m in MODELS_:
            x = V[ds, m]["timings"]["training_wall_hours"]
            y = V[ds, m]["validation"]["official_full"]["mIoU"]
            s = V[ds, m]["model_summary"]["trainable_parameters"] / 1e6
            ax.scatter(x, y, s=20 + 8 * s, color=MODEL_COLOR[m], edgecolor="white", linewidth=1, zorder=3)
            ax.annotate(f"{MODEL_LABEL[m]} ({s:.1f}M)", (x, y), xytext=(4, 3), textcoords="offset points", fontsize=6)
        ax.set_xlabel("training wall time (h)")
        ax.set_ylabel("validation mIoU")
        ax.set_title(DS_LABEL[ds], fontsize=8)
    savefig(fig, "H2", "H2_accuracy_efficiency", "both", "all", "validation", "Accuracy vs training cost (marker area "
            "~ parameters).", "No monotonic relation between model size and accuracy.", ["T17"])
    return best


# ----------------------------------------------------------------------------- inventory / summary / excel

def inventory(V, U, S, best):
    inv = {"created": now(), "note": "Verified by src/analysis/verify_runs.py (independent recomputation). Held-out "
           "metrics are local evaluations, not official benchmark scores.", "runs": []}
    for i, (ds, m) in enumerate(RUNS):
        v = V[ds, m]
        d = exp_dir(ds, m)
        inv["runs"].append({
            "run": i + 1, "dataset": ds, "model": m, "seed": v["config"]["seed"], "status": v["status_json"]["status"],
            "model_validity": ARCH_TEXT[m]["assessment"],
            "config_path": str(d / "config.yaml"), "best_checkpoint": str(d / "checkpoints/best.pth"),
            "last_checkpoint": str(d / "checkpoints/last.pth"), "epochs": v["history_len"],
            "best_epoch": v["replay"]["best_epoch"], "stop_reason": v["replay"]["reason"],
            "best_val_mIoU_voxel": v["status_json"]["best_val_mIoU"],
            "val_full_resolution": v["validation"]["official_full"], "heldout_full_resolution": v["heldout"]["official_full"],
            "final_evaluation_status": "COMPLETE (validation + held-out + train export)",
            "prediction_splits": ["train", "validation", "heldout"],
            "prediction_coverage": {"validation_voxels": v["validation"]["n_voxels"], "heldout_voxels": v["heldout"]["n_voxels"],
                                    "train_voxels": v["train_export"]["n_voxels"], "coverage": "100% of split voxels; "
                                    "raw points via raw_to_sub"},
            "uncertainty_fields": ["logits (fp16)", "top3_idx", "top3_prob", "max_prob", "margin_top2", "entropy", "correct"],
            "evaluation_verification": "PASSED" if v["all_checks_passed"] else "ISSUES",
            "training_hours": v["timings"]["training_wall_hours"], "peak_gpu_mem_gb": v["timings"]["peak_gpu_mem_gb"],
            "artifact_dir": str(d),
            "limitations": ["single seed (42)", "approximate re-implementation", "XYZ-only input"] +
                           (["never predicts Road_marking on validation"] if not v["validation"]["all_classes_predicted"] else []) +
                           (["max-epoch stop with best epoch at the last epoch (possibly under-trained)"]
                            if v["replay"]["reason"] == "max_epochs" and v["replay"]["best_epoch"] == v["history_len"] else [])})
    save_json(RES / "verified_experiment_inventory.json", inv)
    summ = {"created": now(), "status_all_runs": "COMPLETED (8/8), all verification checks passed" if all(
        V[k]["all_checks_passed"] for k in RUNS) else "see inventory",
        "best_validation_model": best, "label_oracle": "THEORETICAL UPPER BOUND - NOT ACTUAL LLM PERFORMANCE", "runs": {}}
    for ds, m in RUNS:
        u = U[ds, m]
        r10 = sel_row(U, ds, m, "budget", "margin", 0.10)
        r10r = sel_row(U, ds, m, "budget", "random", 0.10)
        g = sel_row(U, ds, m, "global", "all", 1.0)
        summ["runs"][f"{ds}/{m}"] = {
            "validation": V[ds, m]["validation"]["official_full"], "heldout": V[ds, m]["heldout"]["official_full"],
            "topk": {k: u["topk"][k] for k in ("top1_acc", "top2_acc", "top3_acc")},
            "conditional_on_error": u["topk"]["conditional_on_error"],
            "AUROC": {k: u["uncertainty"][k]["AUROC_error_detection"] for k in ("confidence", "margin", "entropy")},
            "ECE": u["calibration"]["ECE_15"], "temperature": u["calibration"]["temperature_scaling"]["temperature"],
            "margin10": {k: r10[k] for k in ("errors_captured_pct", "top2_recovery_among_selected_errors",
                                             "oracle_top2_dmIoU_pp", "oracle_top3_dmIoU_pp", "oracle_top2_dOA_pp",
                                             "oracle_top2_dmIoU_pp_excl_nongeom") if k in r10},
            "random10": {k: r10r[k] for k in ("errors_captured_pct", "oracle_top2_dmIoU_pp")},
            "global_oracle": {k: g[k] for k in ("oracle_top2_dmIoU_pp", "oracle_top3_dmIoU_pp", "oracle_top2_dOA_pp",
                                                "oracle_top3_dOA_pp", "oracle_top2_dmIoU_pp_excl_nongeom") if k in g},
            "regions": {k: S[ds, m]["regions"][k] for k in ("n_regions", "request_reduction_factor_all_regions",
                                                             "candidate_pair_consistency",
                                                             "region_oracle_retains_share_of_point_oracle_gain")}}
    save_json(RES / "previous_work_verified_summary.json", summ)


def main():
    V, U, S, P, A, H = load_all()
    make_tables(V, U, S, P, A, H)
    best = make_figures(V, U, S, P, A, H)
    inventory(V, U, S, best)
    save_json(FIG / "FIGURE_MANIFEST.json", {"created": now(), "figures": FIGS})
    with open(FIG / "FIGURE_MANIFEST.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(FIGS[0]))
        w.writeheader()
        for r in FIGS:
            w.writerow({**r, "sources": "; ".join(r["sources"])})
    save_json(TAB / "TABLE_MANIFEST.json", {"created": now(), "tables": TABLES})
    try:
        with pd.ExcelWriter(RES / "Previous_Work_Results.xlsx", engine="openpyxl") as xw:
            pd.DataFrame(TABLES).drop(columns=["files"]).to_excel(xw, sheet_name="README_tables", index=False)
            for name, df in XL.items():
                df.to_excel(xw, sheet_name=name, index=False)
        print("excel ok")
    except Exception as e:  # pragma: no cover
        print("excel skipped:", e)
    print(len(FIGS), "figures,", len(TABLES), "tables")


if __name__ == "__main__":
    main()
