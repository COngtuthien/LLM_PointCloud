"""Stage 03 analysis: single-pass vs multi-pass PointNet++ MSG inference (validation for all decisions;
held-out reported separately). Oracle numbers = THEORETICAL UPPER BOUND - NOT ACTUAL LLM PERFORMANCE.

Outputs: results/inference_refinement/{tables,figures,analysis_<ds>_<protocol>.json,summary.json}
Usage: python -m src.inference.analysis
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.analysis import report_assets as RA  # noqa: E402  (style, palette, helpers)
from src.analysis.common import class_names, metrics_cm, save_json  # noqa: E402
from src.analysis.uncertainty_analysis import SUCCESS, UB, RunAnalysis  # noqa: E402
from src.inference.multipass import MODEL, OUT_ROOT  # noqa: E402
from src.utils.common import PROJECT_ROOT  # noqa: E402

RES = PROJECT_ROOT / "results/inference_refinement"
TAB, FIG = RES / "tables", RES / "figures"
DATASETS = ["Toronto3D", "ParisLille3D"]
DSL = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
PROTOS = ["single_pass", "multipass_r1", "multipass_r2", "propagated_x8"]
PL = {"single_pass": "single-pass + NN propagation (reference)", "multipass_r1": "multi-pass R=1 (4 passes/block)",
      "multipass_r2": "multi-pass R=2 (8 passes/block)",
      "propagated_x8": "control: 8 random subsets + NN propagation (8 passes/block, post hoc)"}
PCOL = {"single_pass": RA.GRAY, "multipass_r1": "#f47230", "multipass_r2": "#6a4ce2", "propagated_x8": "#00b894"}
BUDGETS = [0.02, 0.05, 0.10, 0.20]
TABLES, FIGS = [], []


def table(tid, name, df, caption):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{tid}_{name}.csv", index=False)
    fmt = df.copy()
    for c in fmt.columns:
        if fmt[c].dtype.kind == "f":
            fmt[c] = fmt[c].map(lambda x: "n/a" if pd.isna(x) else f"{x:.4f}")
    md = [f"**{tid}. {caption}**", "", "| " + " | ".join(map(str, fmt.columns)) + " |", "|" + "---|" * len(fmt.columns)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in fmt.itertuples(index=False)]
    (TAB / f"{tid}_{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (TAB / f"{tid}_{name}.tex").write_text(fmt.to_latex(index=False, caption=f"{tid}. {caption}",
                                                        label=f"tab:{tid.lower()}", escape=True), encoding="utf-8")
    TABLES.append({"table_id": tid, "name": name, "caption": caption, "rows": len(df)})
    return df


def savefig(fig, fid, name, desc):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    FIGS.append({"figure_id": fid, "png": f"figures/{name}.png", "pdf": f"figures/{name}.pdf", "description": desc})


def mjson(ds, pr, split):
    p = OUT_ROOT / ds / pr / split / "metrics.json"
    return json.load(open(p)) if p.exists() else None


# ----------------------------------------------------------------------------- per-protocol analysis

def analyse(ds, pr):
    A = RunAnalysis(ds, MODEL, pred_dir=OUT_ROOT / ds / pr / "validation" / "predictions")
    curves = {}
    out = {"dataset": ds, "protocol": pr, "baseline": {k: A.base[k] for k in ("OA", "mIoU", "mAcc", "macro_F1")},
           "topk": A.topk(), "uncertainty": A.uncertainty(curves), "calibration": A.calibration(curves),
           "label": UB + " (oracle and simulation sections)"}
    sel = []
    for key in ("margin", "random"):
        for b in BUDGETS:
            sel.append({"score": key, "budget": b, **A.eval_selection(A.budget_mask(key, b))})
    sel.append({"score": "all", "budget": 1.0, **A.eval_selection(np.ones(len(A.W), bool))})
    out["selection"] = sel
    m10 = A.budget_mask("margin", 0.10)
    mk = metrics_cm(A.oracle_cm(m10, 2))
    out["per_class_oracle_margin10_top2"] = {c: 100 * (mk["IoU"][i] - A.base["IoU"][i]) for i, c in enumerate(A.names)}
    out["simulation_margin10"] = [{"k": k, "s": s, "dmIoU_pp": 100 * (metrics_cm(A.simulated_cm(m10, k, s))["mIoU"] -
                                                                         A.base["mIoU"])} for k in (2, 3) for s in SUCCESS]
    keep = {"xyz": A.R["xyz"], "scene": A.R["scene"], "W": A.W, "pred": A.D["pred"], "margin": A.D["margin"]}
    save_json(RES / f"analysis_{ds}_{pr}.json", out)
    np.savez_compressed(RES / f"curves_{ds}_{pr}.npz", **curves)
    return out, keep


# ----------------------------------------------------------------------------- tables

def overall_rows(ds, pr, split, an=None):
    j = mjson(ds, pr, split)
    if j is None:
        return None
    m, c, cp = j["metrics"], j["metrics"]["coverage"], j["compute"]
    row = {"dataset": DSL[ds], "split": split, "protocol": pr, "OA": m["full_resolution"]["OA"],
           "mIoU": m["full_resolution"]["mIoU"], "mAcc": m["full_resolution"]["mAcc"],
           "macro_F1": m["full_resolution"]["macro_F1"], "top1": m["topk"]["top1_acc"], "top2": m["topk"]["top2_acc"],
           "top3": m["topk"]["top3_acc"], "top2_rec_err": m["topk"]["top2_recovery_among_errors"],
           "top3_rec_err": m["topk"]["top3_recovery_among_errors"], "ECE15": m["calibration"]["ECE_15"],
           "AUROC_margin": m["error_detection_AUROC"]["margin"], "AUROC_conf": m["error_detection_AUROC"]["confidence"],
           "AUROC_entropy": m["error_detection_AUROC"]["entropy"],
           "block_direct_cov": c["block_direct_coverage_mean"], "voxel_direct_cov": c["voxel_direct_coverage"],
           "raw_share_voxel_direct": c["raw_point_share_whose_voxel_was_directly_predicted"],
           "forward_inputs": cp["forward_inputs"], "e2e_s": cp["end_to_end_seconds"],
           "gpu_fwd_s": cp["gpu_forward_seconds_total_after_warmup"], "peak_GPU_GB": cp["peak_gpu_memory_GB"]}
    return row


def delta(rows, ref="single_pass"):
    out = []
    base = {(r["dataset"], r["split"]): r for r in rows if r["protocol"] == ref}
    for r in rows:
        if r["protocol"] == ref:
            continue
        b = base[(r["dataset"], r["split"])]
        d = {"dataset": r["dataset"], "split": r["split"], "protocol": f"{r['protocol']} - {ref}"}
        for k in ("OA", "mIoU", "mAcc", "macro_F1", "top1", "top2", "top3", "top2_rec_err", "top3_rec_err", "ECE15",
                  "AUROC_margin", "voxel_direct_cov"):
            d[f"d_{k}_pp"] = 100 * (r[k] - b[k])
        d["forward_inputs_ratio"] = r["forward_inputs"] / b["forward_inputs"]
        d["e2e_time_ratio"] = r["e2e_s"] / b["e2e_s"]
        out.append(d)
    return out


def main():
    RES.mkdir(parents=True, exist_ok=True)
    frozen = json.load(open(RES / "frozen_protocol.json"))["frozen_protocol"]
    AN, KEEP = {}, {}
    for ds in DATASETS:
        for pr in PROTOS:
            AN[(ds, pr)], KEEP[(ds, pr)] = analyse(ds, pr)
            print("analysed", ds, pr, flush=True)
    # R01 overall validation + delta
    rows = [overall_rows(ds, pr, "validation") for ds in DATASETS for pr in PROTOS]
    table("R01", "overall_validation", pd.DataFrame(rows),
          "PointNet++ MSG validation (full resolution): single-pass reference vs multi-pass coverage inference "
          "(same frozen weights; multi-pass uses 4x / 8x forward passes).")
    table("R02", "delta_validation", pd.DataFrame(delta(rows)),
          "Absolute differences multi-pass minus single-pass on validation (percentage points; ratios for compute). "
          "Single seed: not a significance test.")
    hrows = [r for r in (overall_rows(ds, pr, "heldout") for ds in DATASETS for pr in ("single_pass", frozen)) if r]
    table("R03", "heldout_reporting", pd.DataFrame(hrows + delta(hrows)),
          f"HELD-OUT (L002, Lille2), evaluated once after freezing '{frozen}' on validation; local evaluation, NOT "
          "an official benchmark score; never used for any decision.")
    # R04 per-class IoU
    pc = []
    for ds in DATASETS:
        names = class_names(ds)
        J = {pr: mjson(ds, pr, "validation")["metrics"]["full_resolution"]["IoU"] for pr in PROTOS}
        for c in names:
            pc.append({"dataset": DSL[ds], "class": c, **{f"IoU_{pr}": J[pr][c] for pr in PROTOS},
                       "dIoU_r1_pp": 100 * (J["multipass_r1"][c] - J["single_pass"][c]),
                       "dIoU_r2_pp": 100 * (J["multipass_r2"][c] - J["single_pass"][c]),
                       "dIoU_ctrl_x8_pp": 100 * (J["propagated_x8"][c] - J["single_pass"][c])})
    PC = table("R04", "per_class_iou_validation", pd.DataFrame(pc), "Per-class IoU on validation by inference protocol.")
    # R05 coverage
    cv = []
    for ds in DATASETS:
        for split in ("validation", "heldout"):
            for pr in PROTOS:
                j = mjson(ds, pr, split)
                if j:
                    c = j["metrics"]["coverage"]
                    cv.append({"dataset": DSL[ds], "split": split, "protocol": pr,
                               "block_level_direct_mean": c["block_direct_coverage_mean"],
                               "block_level_direct_min": c["block_direct_coverage_min"],
                               "voxel_level_direct": c["voxel_direct_coverage"],
                               "direct_preds_per_voxel_mean": c["direct_predictions_per_voxel_mean"],
                               "direct_preds_per_voxel_min": c["direct_predictions_per_voxel_min"],
                               "raw_level_share_inheriting_direct_voxel": c["raw_point_share_whose_voxel_was_directly_predicted"],
                               "voxels": c["voxels_in_split"], "raw_labelled_points": c["raw_points_labelled"]})
    table("R05", "coverage", pd.DataFrame(cv),
          "Direct prediction coverage at block, voxel (0.06 m sub-sampled scene) and raw level. Raw points are never "
          "predicted directly: they inherit their voxel's prediction (raw_to_sub reprojection).")
    # R06 efficiency
    ef = []
    for ds in DATASETS:
        for split in ("validation", "heldout"):
            for pr in PROTOS:
                j = mjson(ds, pr, split)
                if j:
                    cp = j["compute"]
                    ef.append({"dataset": DSL[ds], "split": split, "protocol": pr, "blocks": cp["blocks"],
                               "forward_inputs": cp["forward_inputs"], "forward_calls": cp["forward_calls"],
                               "inputs_per_block": cp["forward_inputs_per_block"],
                               "gpu_forward_s": cp["gpu_forward_seconds_total_after_warmup"],
                               "gpu_ms_per_call": cp["gpu_forward_ms_per_call_mean"],
                               "gpu_Mpts_per_s": cp["gpu_forward_points_per_second"] / 1e6,
                               "end_to_end_s": cp["end_to_end_seconds"],
                               "voxels_per_s_e2e": cp["voxels_per_second_end_to_end"], "peak_GPU_GB": cp["peak_gpu_memory_GB"]})
    table("R06", "inference_efficiency", pd.DataFrame(ef),
          "Inference computation (RTX 3090 shared; bf16; forward batch 16 inputs of 4,096 points; end-to-end includes "
          "KNN block extraction and data loading). Multi-pass uses a larger inference budget.")
    # R07 top-k / uncertainty / calibration (analysis-based, validation)
    uq = []
    for ds in DATASETS:
        for pr in PROTOS:
            a = AN[(ds, pr)]
            t, u, c = a["topk"], a["uncertainty"], a["calibration"]
            uq.append({"dataset": DSL[ds], "protocol": pr, "top1": t["top1_acc"], "top2": t["top2_acc"], "top3": t["top3_acc"],
                       "gt_rank2_of_errors": t["conditional_on_error"]["gt_rank2"] if "conditional_on_error" in t else None,
                       "gt_within_top3_of_errors": t["conditional_on_error"]["gt_within_top3"] if "conditional_on_error" in t else None,
                       "AUROC_margin": u["margin"]["AUROC_error_detection"], "AUROC_conf": u["confidence"]["AUROC_error_detection"],
                       "AUROC_entropy": u["entropy"]["AUROC_error_detection"], "AUPRC_margin": u["margin"]["AUPRC_error_detection"],
                       "E_AURC_margin": u["margin"]["E_AURC"], "ECE15": c["ECE_15"], "NLL": c["NLL"], "Brier": c["Brier"],
                       "T_fitted": c["temperature_scaling"]["temperature"],
                       "ECE_eval_after_T": c["temperature_scaling"]["after"]["ECE_15"]})
    table("R07", "topk_uncertainty_calibration", pd.DataFrame(uq),
          "Top-k ambiguity, error detection and calibration on validation (full resolution, from exported fp16 logits).")
    # R08 oracle / selection
    orr = []
    for ds in DATASETS:
        for pr in PROTOS:
            for s in AN[(ds, pr)]["selection"]:
                orr.append({"dataset": DSL[ds], "protocol": pr, "selection": f"{s['score']} {int(round(100 * s['budget']))}%",
                            "errors_captured_pct": s["errors_captured_pct"], "error_rate_sel": s["error_rate_selected"],
                            "top2_rec_sel_err": s["top2_recovery_among_selected_errors"],
                            "top3_rec_sel_err": s["top3_recovery_among_selected_errors"],
                            "oracle_top2_dmIoU_pp": s["oracle_top2_dmIoU_pp"], "oracle_top2_dOA_pp": s["oracle_top2_dOA_pp"],
                            "oracle_top3_dmIoU_pp": s["oracle_top3_dmIoU_pp"], "oracle_top3_dOA_pp": s["oracle_top3_dOA_pp"],
                            "oracle_top2_mIoU": s["oracle_top2_mIoU"],
                            "top2_dmIoU_pp_excl_RoadMarking": s.get("oracle_top2_dmIoU_pp_excl_nongeom")})
    OR = table("R08", "selection_oracle_validation",
               pd.DataFrame(orr), "THEORETICAL UPPER BOUND - NOT ACTUAL LLM PERFORMANCE. Top-2 margin budgets vs "
               "random selection and ideal candidate oracle, validation, by inference protocol.")
    sim = [{"dataset": DSL[ds], "protocol": pr, **r} for ds in DATASETS for pr in PROTOS
           for r in AN[(ds, pr)]["simulation_margin10"]]
    table("R09", "simulation_margin10", pd.DataFrame(sim),
          "HYPOTHETICAL imperfect candidate reasoner (success rate s) at a 10% margin budget; expected dmIoU (pp).")
    make_figures(PC, OR, KEEP, frozen)
    summ = {"frozen_protocol": frozen, "tables": TABLES, "figures": FIGS, "oracle_label": UB}
    save_json(RES / "summary_manifest.json", summ)
    print(len(TABLES), "tables", len(FIGS), "figures")


# ----------------------------------------------------------------------------- figures

def make_figures(PC, OR, KEEP, frozen):
    # RF1 per-class IoU change
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [8, 9]})
    for ax, ds in zip(axes, DATASETS):
        d = PC[PC.dataset == DSL[ds]]
        x = np.arange(len(d))
        for i, (col, pr) in enumerate((("dIoU_r1_pp", "multipass_r1"), ("dIoU_r2_pp", "multipass_r2"))):
            ax.bar(x + (i - 0.5) * 0.38, d[col], 0.36, color=PCOL[pr], label=PL[pr], edgecolor="white", linewidth=0.5)
        ax.axhline(0, color="#444", lw=0.6)
        ax.set_xticks(x, [RA.short(c) for c in d["class"]], rotation=60, ha="right")
        ax.set_title(DSL[ds])
        ax.set_ylabel("ΔIoU vs single-pass (pp)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(frameon=False, fontsize=6, loc="lower left")
    savefig(fig, "RF1", "RF1_per_class_iou_change", "Per-class IoU change (multi-pass minus single-pass), validation.")
    # RF2 direct-prediction coverage histogram (validation)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, ds in zip(axes, DATASETS):
        for pr in PROTOS:
            dc = load_arr(ds, pr, "direct_count")
            bins = np.arange(0, 25) - 0.5
            h = np.histogram(np.minimum(dc, 23), bins)[0] / len(dc)
            ax.step(np.arange(24), h, where="mid", color=PCOL[pr], lw=1.4, label=PL[pr])
        ax.set_xlabel("direct predictions per voxel (23 = 23+)")
        ax.set_ylabel("share of validation voxels")
        ax.set_title(DSL[ds])
        ax.grid(alpha=0.3)
    axes[1].legend(frameon=False, fontsize=6)
    savefig(fig, "RF2", "RF2_direct_coverage", "Distribution of direct (non-propagated) predictions per voxel, validation.")
    # RF3 oracle vs budget
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, ds in zip(axes, DATASETS):
        for pr in PROTOS:
            d = OR[(OR.dataset == DSL[ds]) & (OR.protocol == pr)]
            mg = d[d.selection.str.startswith("margin")]
            rd = d[d.selection.str.startswith("random")]
            b = [int(s.split()[1][:-1]) for s in mg.selection]
            ax.plot(b, mg.oracle_top2_dmIoU_pp, "-o", color=PCOL[pr], ms=3.5, lw=1.4, label=f"{PL[pr]}: margin")
            ax.plot(b, rd.oracle_top2_dmIoU_pp, "--", color=PCOL[pr], lw=1.0, alpha=0.8)
        ax.set_xlabel("selection budget (% of points)")
        ax.set_ylabel("oracle top-2 ΔmIoU (pp)")
        ax.set_title(f"{DSL[ds]} — THEORETICAL UPPER BOUND", fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=5.5, title="solid = margin, dashed = random", title_fontsize=5.5)
    savefig(fig, "RF3", "RF3_oracle_vs_budget", "Theoretical top-2 oracle gain vs budget (margin vs random), validation.")
    # RF4 accuracy vs compute
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, ds in zip(axes, DATASETS):
        for pr in PROTOS:
            j = mjson(ds, pr, "validation")
            ax.scatter(j["compute"]["forward_inputs"], 100 * j["metrics"]["full_resolution"]["mIoU"], s=40, color=PCOL[pr],
                       label=PL[pr], edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("forward passes (4,096-point inputs), log2")
        ax.set_ylabel("validation mIoU (%)")
        ax.set_title(DSL[ds])
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=6)
    savefig(fig, "RF4", "RF4_accuracy_vs_compute", "Validation mIoU vs number of forward passes.")
    # RF5 representative maps (crop = 24 m square at the centre of the largest validation window; no label/prediction
    # information used to choose it)
    for ds in DATASETS:
        names = class_names(ds)
        cols = np.array(RA.class_colors(names))
        K = KEEP[(ds, "single_pass")]
        sc = np.bincount(K["scene"]).argmax()
        m0 = K["scene"] == sc
        ctr = np.median(K["xyz"][m0, :2], 0)
        crop = m0 & (np.abs(K["xyz"][:, 0] - ctr[0]) < 12) & (np.abs(K["xyz"][:, 1] - ctr[1]) < 12)
        xy = K["xyz"][crop, :2]
        order = np.argsort(K["xyz"][crop, 2])
        gt = K["W"][crop].argmax(1)
        ps, pm = KEEP[(ds, "single_pass")]["pred"][crop], KEEP[(ds, frozen)]["pred"][crop]
        dc = load_arr(ds, "single_pass", "direct_count")
        fig, axes = plt.subplots(1, 5, figsize=(11, 2.7))
        panels = [("ground truth\n(voxel majority)", cols[gt]), ("single-pass\n+ NN propagation", cols[ps]),
                  (f"multi-pass\n({frozen})", cols[pm])]
        chg = np.full((crop.sum(), 3), 0.88)
        chg[(ps != pm) & (pm == gt)] = matplotlib.colors.to_rgb("#008a17")
        chg[(ps != pm) & (ps == gt)] = matplotlib.colors.to_rgb("#ec4647")
        chg[(ps != pm) & (ps != gt) & (pm != gt)] = matplotlib.colors.to_rgb("#f2a600")
        panels.append(("changed voxels: green fixed,\nred broken, amber other", chg))
        dsel = _direct_crop(ds, crop, dc)
        panels.append(("single-pass: dark = never\npredicted directly",
                       np.where(dsel[:, None] > 0, np.array([[0.85, 0.85, 0.85]]), np.array([[0.15, 0.15, 0.2]]))))
        for ax, (t, c) in zip(axes, panels):
            ax.scatter(xy[order, 0], xy[order, 1], c=np.asarray(c)[order], s=0.15, linewidths=0, rasterized=True)
            ax.set_title(t, fontsize=6.5)
            ax.set_aspect("equal")
            ax.set_axis_off()
        handles = [plt.Line2D([], [], marker="s", ls="", color=cols[i], label=RA.short(n)) for i, n in enumerate(names)]
        fig.legend(handles=handles, loc="lower center", ncol=len(names), frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.06))
        savefig(fig, "RF5", f"RF5_maps_{ds}", f"{DSL[ds]} validation crop (24 m, chosen geometrically at the centre of "
                                               "the largest validation window): GT / single / multi / changes / direct coverage.")


def load_arr(ds, pr, key, split="validation"):
    """Concatenate an exported per-scene array in manifest scene order (= RunAnalysis order)."""
    d = OUT_ROOT / ds / pr / split / "predictions"
    return np.concatenate([np.load(d / f"{s}_{key}.npy") for s in json.load(open(d / "manifest.json"))["files"]])


def _direct_crop(ds, crop, dc):
    """direct counts aligned with the labelled-voxel arrays used by RunAnalysis (voxels with W.sum() > 0)."""
    from src.analysis.common import voxel_counts
    d = OUT_ROOT / ds / "single_pass/validation/predictions"
    keep = np.concatenate([voxel_counts(ds, "validation", s)["W"].sum(1) > 0
                           for s in json.load(open(d / "manifest.json"))["files"]])
    return dc[keep][crop]


if __name__ == "__main__":
    main()
