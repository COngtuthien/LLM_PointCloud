"""Stage 05 aggregation: tables U01-U13, figures, Excel summary, reports (EN + VI), manifests.

Reads only Stage 05 artifacts (outputs/ugl_net/...) and the frozen caches; validation split only. Missing runs are
reported as PENDING / FAILED, never filled with numbers. Usage: python -m src.ugl_net.analysis
"""
from __future__ import annotations

import csv
import math
import warnings

import numpy as np
import pandas as pd

from src.ugl_net import context_features as cf
from src.ugl_net import feature_cache as fc
from src.ugl_net.common import (CONTEXT_CACHE, DATASETS_, E0_DIR, EXPERIMENTS, LOGS, OUT, RESULTS, SEEDS, SMOKE_DIR,
                                class_names, load_json, run_dir, run_name, save_json, sha256_file)
from src.utils.common import now

warnings.filterwarnings("ignore")
TAB, FIG, MAN = RESULTS / "tables", RESULTS / "figures", RESULTS / "manifests"
DSL = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
BUD = ["0.02", "0.05", "0.10"]
COL = {"E0": "#7f7f7f", "E1": "#1f77b4", "E1_gate": "#9467bd", "E2": "#d62728"}


# ----------------------------------------------------------------------------- loading
def load_runs():
    runs = []
    for e in EXPERIMENTS:
        for d in DATASETS_:
            for s in SEEDS:
                rd = run_dir(e, d, s)
                st = load_json(rd / "status.json") or {}
                m = load_json(rd / "metrics.json")
                r = {"exp": e, "ds": d, "seed": s, "name": run_name(e, d, s), "dir": rd,
                     "status": st.get("status", "PENDING"), "metrics": m}
                if m is not None and st.get("status") == "COMPLETED":
                    r["refine"] = load_json(rd / "evaluation/refinement_metrics.json")
                    r["eff"] = load_json(rd / "evaluation/efficiency_metrics.json")
                    r["unc"] = load_json(rd / "evaluation/uncertainty_metrics.json")
                    r["init"] = load_json(rd / "initialization_manifest.json")
                    p = rd / "training_history.csv"
                    r["hist"] = pd.read_csv(p) if p.exists() else None
                    r["done"] = True
                else:
                    r["done"] = False
                runs.append(r)
    return runs


def done(runs, e=None, d=None):
    return [r for r in runs if r["done"] and (e is None or r["exp"] == e) and (d is None or r["ds"] == d)]


def setting_metric(r, setting, key="mIoU"):
    s = r["metrics"]["settings"].get(setting)
    return None if s is None else s[key]


def stats(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {"n": len(v), "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
            "min": float(np.min(v)), "max": float(np.max(v)), "values": [float(x) for x in v]}


def fmt(x, nd=4, pp=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:+.2f}" if pp else f"{x:.{nd}f}"


def ms(st, nd=4, scale=1.0, pp=False):
    if not st or st["n"] == 0:
        return "pending"
    m = st["mean"] * scale
    s = "" if st["sd"] is None else f" ± {st['sd'] * scale:.{2 if pp else nd}f}"
    return (f"{m:+.2f}" if pp else f"{m:.{nd}f}") + s + (f" (n={st['n']})" if st["n"] < 3 else "")


def save_table(df: pd.DataFrame, name, caption=""):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)
    try:
        md = df.to_markdown(index=False)
    except Exception:
        md = df.to_string(index=False)
    (TAB / f"{name}.md").write_text((f"**{name}** — {caption}\n\n" if caption else "") + md + "\n")
    try:
        tex = df.to_latex(index=False, escape=True, caption=caption, label=f"tab:{name}", na_rep="--")
    except Exception:
        tex = ""
    (TAB / f"{name}.tex").write_text(tex)
    return df


def e0(ds):
    return load_json(E0_DIR / ds / "metrics.json")


# ----------------------------------------------------------------------------- settings helpers
def e1_gate(b):
    return f"E1_gate_{b}"


def e2_b(b):
    return f"E2_budget_{b}"


# ----------------------------------------------------------------------------- tables
def build_tables(runs):
    T = {}
    # U01 configuration
    from src.ugl_net.common import load_cfg
    rows = []
    for e in EXPERIMENTS:
        c = load_cfg(e, "Toronto3D", 42)
        t = c["training"]
        rows.append({"experiment": e, "structural": c["structural_branch"], "context": c["context_branch"],
                     "refinement_head": c["refinement_head"], "selective_gate": c["selective_gate"],
                     "llm_teacher": c["llm_teacher"], "knowledge_distillation": c["knowledge_distillation"],
                     "backbone_frozen": c["backbone_frozen"], "train_pool": c["train_pool"],
                     "checkpoint_selection_setting": c["primary_eval"], "optimizer": t["optimizer"]["name"],
                     "lr": t["optimizer"]["learning_rate"], "weight_decay": t["optimizer"]["weight_decay"],
                     "schedule": f"cosine/{t['scheduler']['horizon_epochs']} ep", "batch_voxels":
                     t["batch_size"] * t["points_per_sample"], "steps_per_epoch": t["steps_per_epoch"],
                     "epochs(min/init/abs)": f"{t['min_epochs']}/{t['initial_max_epochs']}/{t['absolute_max_epochs']}",
                     "patience/min_delta": f"{t['early_stopping']['patience']}/{t['early_stopping']['min_delta']}",
                     "threshold": c["decision_threshold"], "seeds": ",".join(map(str, SEEDS))})
    T["U01"] = save_table(pd.DataFrame(rows), "U01_experiment_configuration", "Stage 05 experiment configuration")
    # U02 individual seeds
    rows = []
    for r in runs:
        row = {"experiment": r["exp"], "dataset": DSL[r["ds"]], "seed": r["seed"], "status": r["status"]}
        if r["done"]:
            m = r["metrics"]
            row.update({"setting": m["primary_setting"], "mIoU": m["primary"]["mIoU"], "OA": m["primary"]["OA"],
                        "mAcc": m["primary"]["mAcc"], "macro_F1": m["primary"]["macro_F1"],
                        "dmIoU_pp": m["delta_vs_E0_pp"]["mIoU"], "dOA_pp": m["delta_vs_E0_pp"]["OA"],
                        "best_epoch": m["best_epoch"], "epochs": m["epochs_trained"], "stop": m["stop_reason"]})
        rows.append(row)
    T["U02"] = save_table(pd.DataFrame(rows), "U02_individual_seed_results",
                          "Validation, full resolution, primary setting (E1: all voxels; E2: 5 % budget)")
    # U03 mean/sd
    rows = []
    for d in DATASETS_:
        z = e0(d)
        if z:
            rows.append({"dataset": DSL[d], "model": "E0 (single checkpoint, seed 42)", "n": 1,
                         "mIoU": fmt(z["full_resolution"]["mIoU"]), "OA": fmt(z["full_resolution"]["OA"]),
                         "mAcc": fmt(z["full_resolution"]["mAcc"]), "macro_F1": fmt(z["full_resolution"]["macro_F1"]),
                         "dmIoU_pp": "ref", "dOA_pp": "ref"})
        for e in EXPERIMENTS:
            rr = done(runs, e, d)
            g = lambda k: stats([x["metrics"]["primary"][k] for x in rr])  # noqa: E731
            gd = lambda k: stats([x["metrics"]["delta_vs_E0_pp"][k] / 100 for x in rr])  # noqa: E731
            rows.append({"dataset": DSL[d], "model": e + (" (5 % gate)" if e == "E2" else " (all voxels)"),
                         "n": len(rr), "mIoU": ms(g("mIoU")), "OA": ms(g("OA")), "mAcc": ms(g("mAcc")),
                         "macro_F1": ms(g("macro_F1")), "dmIoU_pp": ms(gd("mIoU"), scale=100, pp=True),
                         "dOA_pp": ms(gd("OA"), scale=100, pp=True)})
    T["U03"] = save_table(pd.DataFrame(rows), "U03_mean_sd", "Mean ± sample SD over seeds 42/123/2027 "
                          "(E0: fixed single checkpoint, no SD)")
    # U04 E0 vs E1 vs E1+gate vs E2 (5 %)
    rows = []
    for d in DATASETS_:
        z = e0(d)
        if not z:
            continue
        b = "0.05"
        for lab, rr, sett in (("E1", done(runs, "E1", d), "E1"), ("E1 + gate 5 %", done(runs, "E1", d), e1_gate(b)),
                              ("E2 (5 %)", done(runs, "E2", d), e2_b(b))):
            mi = stats([setting_metric(x, sett) for x in rr])
            oa = stats([setting_metric(x, sett, "OA") for x in rr])
            dm = stats([setting_metric(x, sett) - z["full_resolution"]["mIoU"] for x in rr])
            do = stats([setting_metric(x, sett, "OA") - z["full_resolution"]["OA"] for x in rr])
            rows.append({"dataset": DSL[d], "model": lab, "E0_mIoU": fmt(z["full_resolution"]["mIoU"]),
                         "mIoU": ms(mi), "dmIoU_pp": ms(dm, scale=100, pp=True), "E0_OA": fmt(z["full_resolution"]["OA"]),
                         "OA": ms(oa), "dOA_pp": ms(do, scale=100, pp=True),
                         "seeds_improving_mIoU": f"{sum(v > 0 for v in dm.get('values', []))}/{dm['n']}"})
    T["U04"] = save_table(pd.DataFrame(rows), "U04_E0_E1_E2_comparison", "Full-resolution validation")
    # U05 per-class IoU
    rows = []
    for d in DATASETS_:
        z = e0(d)
        if not z:
            continue
        for c in class_names(d):
            row = {"dataset": DSL[d], "class": c, "E0": z["per_class_IoU"][c]}
            for lab, e, sett in (("E1", "E1", "E1"), ("E2_5pct", "E2", e2_b("0.05"))):
                v = stats([x["metrics"]["settings"][sett]["IoU"][c] for x in done(runs, e, d)])
                row[lab] = v["mean"]
                row[f"{lab}_sd"] = v["sd"]
                row[f"d{lab}_pp"] = None if v["mean"] is None else 100 * (v["mean"] - z["per_class_IoU"][c])
            rows.append(row)
    T["U05"] = save_table(pd.DataFrame(rows).round(5), "U05_per_class_IoU", "Mean per-class IoU over seeds")
    # U06 budgets
    rows = []
    for d in DATASETS_:
        z = e0(d)
        if not z:
            continue
        gate = z["structural_uncertainty"]["gate"]
        for b in BUD:
            r2, r1 = done(runs, "E2", d), done(runs, "E1", d)
            rows.append({"dataset": DSL[d], "budget": f"{float(b) * 100:.0f} %",
                         "selected_voxels_%": 100 * gate[b]["selected_voxel_fraction"],
                         "selected_raw_points_%": 100 * gate[b]["selected_raw_point_fraction"],
                         "E0_error_capture_%": 100 * gate[b]["error_capture_rate"],
                         "top2_recoverable_error_capture_%": 100 * gate[b]["top2_recoverable_error_capture"],
                         "E2_mIoU": ms(stats([setting_metric(x, e2_b(b)) for x in r2])),
                         "E2_dmIoU_pp": ms(stats([setting_metric(x, e2_b(b)) - z["full_resolution"]["mIoU"] for x in r2]),
                                           scale=100, pp=True),
                         "E1_gate_mIoU": ms(stats([setting_metric(x, e1_gate(b)) for x in r1])),
                         "E2_OA": ms(stats([setting_metric(x, e2_b(b), "OA") for x in r2]))})
    T["U06"] = save_table(pd.DataFrame(rows).round(3), "U06_selection_budget", "Scene-wise voxel budgets; "
                          "raw-point share = labelled raw points inside selected voxels")
    # U07 corrections
    rows = []
    for d in DATASETS_:
        for e, setts in (("E1", ["E1"] + [e1_gate(b) for b in BUD]), ("E2", [e2_b(b) for b in BUD] + ["E2_nogate_all"])):
            rr = done(runs, e, d)
            for s in setts:
                R = [x["refine"]["settings"][s] for x in rr if x["refine"] and s in x["refine"]["settings"]]
                if not R:
                    continue
                g = lambda k: stats([q[k] for q in R])  # noqa: E731
                rows.append({"dataset": DSL[d], "setting": s, "n": len(R),
                             "switched_voxels": g("switched_voxels")["mean"], "switch_rate_raw_%": 100 * g("switch_rate_raw")["mean"],
                             "corrected": g("corrected")["mean"], "corrupted": g("corrupted")["mean"],
                             "net_corrected": g("net_corrected_points")["mean"],
                             "net_corrected_sd": g("net_corrected_points")["sd"],
                             "ECR_%": 100 * g("ECR")["mean"], "HCR_%": 100 * g("HCR")["mean"],
                             "harmful_share_of_switches_%": None if g("harmful_share_of_switches")["mean"] is None else
                             100 * g("harmful_share_of_switches")["mean"],
                             "E0_errors": g("E0_errors")["mean"],
                             "errors_outside_top2_%": 100 * g("errors_outside_top2_fraction")["mean"],
                             "class_balanced_mean_ECR_%": None if g("class_balanced_mean_ECR")["mean"] is None else
                             100 * g("class_balanced_mean_ECR")["mean"],
                             "head_AUROC": g("head_AUROC_switch_vs_keep")["mean"]})
    T["U07"] = save_table(pd.DataFrame(rows).round(4), "U07_correction_metrics",
                          "Raw-point weighted; ECR = corrected / E0 errors; HCR = corrupted / E0-correct points")
    # U08 training efficiency
    rows = []
    for r in done(runs):
        t = r["eff"]["training"]
        rows.append({"run": r["name"], "epochs": t["epochs"], "optimizer_updates": t["optimizer_updates"],
                     "train_seconds": t["total_train_seconds"], "s_per_epoch_train": t["mean_epoch_train_seconds"],
                     "s_per_epoch_val": t["mean_epoch_val_seconds"], "peak_gpu_GB": t["peak_gpu_memory_GB"]})
    T["U08"] = save_table(pd.DataFrame(rows).round(2), "U08_training_efficiency", "Shared RTX 3090; cached features")
    # U09 inference
    rows = []
    for d in DATASETS_:
        rr = done(runs, d=d)
        if not rr:
            continue
        inf = [x["eff"]["inference_validation_split"] for x in rr]
        f = inf[0]
        rows.append({"dataset": DSL[d], "validation_voxels": f["voxels"], "backbone_R2_s": f["backbone_r2_seconds"],
                     "context_features_s": f["context_features_seconds"],
                     "refinement_head_s_mean": float(np.mean([q["refinement_head_seconds"] for q in inf])),
                     "end_to_end_s_mean": float(np.mean([q["end_to_end_seconds"] for q in inf])),
                     "head_voxels_per_s": float(np.mean([q["refinement_head_voxels_per_second"] for q in inf])),
                     "end_to_end_voxels_per_s": float(np.mean([q["end_to_end_voxels_per_second"] for q in inf]))})
    T["U09"] = save_table(pd.DataFrame(rows).round(3), "U09_inference_efficiency",
                          "Validation split; end-to-end = backbone R2 + context descriptors + head")
    # U10 parameters
    rows = []
    for d in DATASETS_:
        rr = done(runs, d=d)
        if rr:
            p = rr[0]["eff"]["parameters"]
            rows.append({"dataset": DSL[d], "backbone_frozen": p["backbone_frozen"],
                         "trainable_refinement": p["refinement_trainable"], "total": p["total"],
                         **{f"module_{k}": v for k, v in p["per_module"].items()}})
    T["U10"] = save_table(pd.DataFrame(rows), "U10_parameter_counts", "Trainable = Context Branch + Refinement Head")
    # U11 early stopping
    rows = []
    for r in done(runs):
        m = r["metrics"]
        ex = m.get("extension_record") or {}
        rows.append({"run": r["name"], "epochs": m["epochs_trained"], "best_epoch": m["best_epoch"],
                     "stop_reason": m["stop_reason"], "extended": m["extended"],
                     "extension_reason": ex.get("reason", "not reached (stopped before epoch 100)")})
    T["U11"] = save_table(pd.DataFrame(rows), "U11_early_stopping_extension", "Validation-mIoU early stopping")
    # U12 paired seed differences
    rows = []
    for d in DATASETS_:
        for b in BUD:
            for s in SEEDS:
                r1 = next((x for x in done(runs, "E1", d) if x["seed"] == s), None)
                r2 = next((x for x in done(runs, "E2", d) if x["seed"] == s), None)
                if not (r1 and r2):
                    continue
                e1v, e1g, e2v = setting_metric(r1, "E1"), setting_metric(r1, e1_gate(b)), setting_metric(r2, e2_b(b))
                rows.append({"dataset": DSL[d], "budget": b, "seed": s, "E2_minus_E1_pp": 100 * (e2v - e1v),
                             "E1gate_minus_E1_pp": 100 * (e1g - e1v), "E2_minus_E1gate_pp": 100 * (e2v - e1g)})
    df12 = pd.DataFrame(rows)
    T["U12"] = save_table(df12.round(3), "U12_paired_seed_differences", "Paired by seed (same initial state)")
    # U13 E1 gate diagnostic (means)
    rows = []
    if len(df12):
        for (d, b), g in df12.groupby(["dataset", "budget"]):
            rows.append({"dataset": d, "budget": b, "n_pairs": len(g),
                         "gate_effect_E1gate_minus_E1_pp": f"{g.E1gate_minus_E1_pp.mean():+.3f} ± {g.E1gate_minus_E1_pp.std(ddof=1):.3f}"
                         if len(g) > 1 else f"{g.E1gate_minus_E1_pp.mean():+.3f}",
                         "uncertain_training_effect_E2_minus_E1gate_pp": f"{g.E2_minus_E1gate_pp.mean():+.3f} ± "
                         f"{g.E2_minus_E1gate_pp.std(ddof=1):.3f}" if len(g) > 1 else f"{g.E2_minus_E1gate_pp.mean():+.3f}",
                         "total_E2_minus_E1_pp": f"{g.E2_minus_E1_pp.mean():+.3f} ± {g.E2_minus_E1_pp.std(ddof=1):.3f}"
                         if len(g) > 1 else f"{g.E2_minus_E1_pp.mean():+.3f}"})
    T["U13"] = save_table(pd.DataFrame(rows), "U13_E1_inference_gate_diagnostic",
                          "E2 - E1 = (E1+gate - E1) [inference gate] + (E2 - E1+gate) [training on uncertain voxels]")
    return T, df12


# ----------------------------------------------------------------------------- diagnostics from caches
def cache_diagnostics(runs):
    """Probability-only baseline AUROC, top-2 oracle upper bound, residual error pairs (validation)."""
    import torch
    from src.analysis.uncertainty_analysis import weighted_auc_ap
    from src.ugl_net.dataset import CachedSplit
    from src.ugl_net.evaluation import metrics_from_pred
    from src.ugl_net.uncertainty_gate import select
    out = {}
    for d in DATASETS_:
        if not fc.is_complete(d, "validation"):
            continue
        names = class_names(d)
        C = len(names)
        va = CachedSplit(d, "validation", torch.device("cpu"), pool="all", with_counts=True)
        W = va.W
        ar = np.arange(len(W))
        t1, t2 = va.top3_np[:, 0], va.top3_np[:, 1]
        c1, c2 = W[ar, t1].astype(np.float64), W[ar, t2].astype(np.float64)
        n_tot = W.sum(1).astype(np.float64)
        fd = fc.cache_dir(d, "validation")
        man = load_json(fd / "manifest.json")
        p2 = np.concatenate([np.load(fd / f"{s}_top3_prob.npy")[:, 1] for s in man["scenes"]])
        res = {"probability_only_AUROC_switch_vs_keep": {}, "oracle_top2": {}, "residual_pairs": {}}
        res["probability_only_AUROC_switch_vs_keep"]["all"] = weighted_auc_ap(p2.astype(np.float64), c2, c1)[0]
        z = e0(d)
        for b in BUD:
            sel = select(va.rank, va.offsets_full, float(b))
            res["probability_only_AUROC_switch_vs_keep"][b] = weighted_auc_ap(p2[sel].astype(np.float64), c2[sel], c1[sel])[0]
            orc = np.where(sel & (c2 > c1), t2, t1)
            m, _ = metrics_from_pred(W, orc, C, names)
            res["oracle_top2"][b] = {"mIoU": m["mIoU"], "OA": m["OA"],
                                     "dmIoU_pp": 100 * (m["mIoU"] - z["full_resolution"]["mIoU"]) if z else None,
                                     "note": "THEORETICAL UPPER BOUND of any Top-2 decision inside the budget "
                                             "(ground-truth oracle); NOT an achievable or LLM result"}
        orc = np.where(c2 > c1, t2, t1)
        m, _ = metrics_from_pred(W, orc, C, names)
        res["oracle_top2"]["all"] = {"mIoU": m["mIoU"], "OA": m["OA"],
                                     "dmIoU_pp": 100 * (m["mIoU"] - z["full_resolution"]["mIoU"]) if z else None}
        # residual errors of E2 (5 %) seed-pooled: pairs (true, predicted), inside / outside the selection
        sel5 = select(va.rank, va.offsets_full, 0.05)
        E = float((n_tot - c1).sum())
        pairs_in, pairs_out = {}, {}
        rr = done(runs, "E2", d)
        for r in rr:
            prob = np.concatenate([np.load(r["dir"] / "predictions/validation" / f"{s}_switch_prob.npy")
                                   for s in va.scenes]).astype(np.float32)
            fin = np.where((prob > 0.5) & sel5, t2, t1)
            for c in range(C):
                wrong = fin != c
                for inside, store in ((True, pairs_in), (False, pairs_out)):
                    msk = wrong & (sel5 == inside)
                    cnt = np.bincount(fin[msk], weights=W[msk, c], minlength=C)
                    for p in np.flatnonzero(cnt):
                        k = f"{names[c]}->{names[p]}"
                        store[k] = store.get(k, 0.0) + cnt[p] / len(rr)
        if rr:
            top_in = sorted(pairs_in.items(), key=lambda kv: -kv[1])[:10]
            top_out = sorted(pairs_out.items(), key=lambda kv: -kv[1])[:10]
            res["residual_pairs"] = {"inside_5pct_selection": [(k, v, v / E) for k, v in top_in],
                                     "outside_selection": [(k, v, v / E) for k, v in top_out],
                                     "note": "mean over E2 seeds of raw points; share relative to E0 errors"}
        # recoverable-but-unrecovered errors in the 5 % selection (headroom for a teacher)
        if rr:
            unrec = []
            for r in rr:
                prob = np.concatenate([np.load(r["dir"] / "predictions/validation" / f"{s}_switch_prob.npy")
                                       for s in va.scenes]).astype(np.float32)
                fin = np.where((prob > 0.5) & sel5, t2, t1)
                still = sel5 & (fin == t1) & (c2 > 0)
                unrec.append(float(c2[still].sum()) / E)
            res["headroom_top2_recoverable_unrecovered_in_5pct_share_of_E0_errors"] = stats(unrec)
        # margin distributions (for figure)
        mg = np.concatenate([np.load(fd / f"{s}_margin.npy") for s in man["scenes"]])
        hb = np.linspace(0, 1, 51)
        res["margin_hist"] = {"bins": hb.tolist(),
                              "errors": np.histogram(mg, hb, weights=n_tot - c1)[0].tolist(),
                              "correct": np.histogram(mg, hb, weights=c1)[0].tolist()}
        out[d] = res
    return out


# ----------------------------------------------------------------------------- figures
def figures(runs, diag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    made = []

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(FIG / f"{name}.png", dpi=300)
        fig.savefig(FIG / f"{name}.pdf")
        plt.close(fig)
        made.append(name)

    # learning curves
    for key, lab, fn in (("train_loss", "training loss (masked weighted BCE)", "UF01_training_loss"),
                         ("val_mIoU", "validation mIoU (primary setting)", "UF02_validation_mIoU"),
                         ("val_OA", "validation OA (primary setting)", "UF03_validation_OA")):
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for ax, d in zip(axs, DATASETS_):
            for r in done(runs, d=d):
                h = r["hist"]
                if h is None:
                    continue
                ax.plot(h["epoch"], h[key], color=COL[r["exp"]], alpha=0.8,
                        ls={42: "-", 123: "--", 2027: ":"}[r["seed"]], label=f"{r['exp']} s{r['seed']}")
            z = e0(d)
            if z and key != "train_loss":
                ax.axhline(z["full_resolution"]["mIoU" if "mIoU" in key else "OA"], color=COL["E0"], lw=1,
                           label="E0 (frozen)")
            ax.set_title(DSL[d])
            ax.set_xlabel("epoch")
            ax.set_ylabel(lab)
            ax.legend(fontsize=7, ncol=2)
        save(fig, fn)
    # mean/sd comparison
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, d in zip(axs, DATASETS_):
        z = e0(d)
        if not z:
            continue
        labs, means, sds, cols = ["E0"], [z["full_resolution"]["mIoU"]], [0], [COL["E0"]]
        for lab, e, s, c in (("E1", "E1", "E1", COL["E1"]), ("E1+gate5%", "E1", e1_gate("0.05"), COL["E1_gate"]),
                             ("E2 (5%)", "E2", e2_b("0.05"), COL["E2"])):
            st = stats([setting_metric(x, s) for x in done(runs, e, d)])
            if st["n"]:
                labs.append(lab)
                means.append(st["mean"])
                sds.append(st["sd"] or 0)
                cols.append(c)
        ax.bar(labs, means, yerr=sds, color=cols, capsize=4)
        lo = min(means) - 0.01
        ax.set_ylim(lo, max(means) + 0.01)
        ax.set_title(f"{DSL[d]} (mean ± SD over seeds; E0 single checkpoint)", fontsize=9)
        ax.set_ylabel("validation mIoU")
    save(fig, "UF04_mean_sd_comparison")
    # per-class delta heatmap
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, d in zip(axs, DATASETS_):
        z = e0(d)
        if not z:
            continue
        names = class_names(d)
        M, rl = [], []
        for lab, e, s in (("E1-E0", "E1", "E1"), ("E1gate5-E0", "E1", e1_gate("0.05")), ("E2(5%)-E0", "E2", e2_b("0.05"))):
            rr = done(runs, e, d)
            if not rr:
                continue
            M.append([100 * (np.mean([x["metrics"]["settings"][s]["IoU"][c] for x in rr]) - z["per_class_IoU"][c])
                      for c in names])
            rl.append(lab)
        if not M:
            continue
        M = np.array(M)
        v = max(np.abs(M).max(), 0.1)
        im = ax.imshow(M, cmap="RdBu", vmin=-v, vmax=v, aspect="auto")
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(rl)), rl, fontsize=8)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=6)
        ax.set_title(f"{DSL[d]}: per-class IoU change (pp)", fontsize=9)
        fig.colorbar(im, ax=ax)
    save(fig, "UF05_per_class_IoU_delta")
    # confusion matrices E0 vs E2 seed-mean (row-normalised)
    fig, axs = plt.subplots(2, 2, figsize=(11, 10))
    for row, d in enumerate(DATASETS_):
        names = class_names(d)
        cm0 = pd.read_csv(E0_DIR / d / "confusion_matrix.csv", index_col=0).values.astype(float)
        rr = done(runs, "E2", d)
        if not rr:
            continue
        cm2 = np.mean([pd.read_csv(x["dir"] / "evaluation/confusion_matrix.csv", index_col=0).values.astype(float)
                       for x in rr], 0)
        for col, (cm, t) in enumerate(((cm0, "E0"), (cm2, "E2 (5 %), seed mean"))):
            ax = axs[row, col]
            cn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(cn, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(len(names)), names, fontsize=7)
            for i in range(len(names)):
                for j in range(len(names)):
                    if cn[i, j] >= 0.005:
                        ax.text(j, i, f"{100 * cn[i, j]:.1f}", ha="center", va="center", fontsize=5,
                                color="white" if cn[i, j] > 0.5 else "black")
            ax.set_title(f"{DSL[d]} — {t} (row %)", fontsize=9)
    save(fig, "UF06_confusion_matrices")
    # budget curves
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, d in zip(axs, DATASETS_):
        z = e0(d)
        if not z:
            continue
        xb = [float(b) * 100 for b in BUD]
        for lab, e, f, c in (("E2", "E2", e2_b, COL["E2"]), ("E1 + gate", "E1", e1_gate, COL["E1_gate"])):
            st = [stats([setting_metric(x, f(b)) for x in done(runs, e, d)]) for b in BUD]
            if st[0]["n"]:
                ax.errorbar(xb, [s["mean"] for s in st], yerr=[s["sd"] or 0 for s in st], marker="o", color=c,
                            capsize=3, label=lab)
        st1 = stats([setting_metric(x, "E1") for x in done(runs, "E1", d)])
        if st1["n"]:
            ax.axhline(st1["mean"], color=COL["E1"], ls="--", label="E1 (all voxels)")
        ax.axhline(z["full_resolution"]["mIoU"], color=COL["E0"], ls=":", label="E0")
        if d in diag:
            ax.plot(xb, [diag[d]["oracle_top2"][b]["mIoU"] for b in BUD], color="k", ls="-.", lw=0.8,
                    label="Top-2 oracle (upper bound)")
        ax.set_xlabel("selection budget (% voxels per scene)")
        ax.set_ylabel("validation mIoU")
        ax.set_title(DSL[d])
        ax.legend(fontsize=7)
    save(fig, "UF07_budget_vs_mIoU")
    # corrected vs corrupted
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, d in zip(axs, DATASETS_):
        labs, cor, bad = [], [], []
        for e, setts in (("E1", ["E1"] + [e1_gate(b) for b in BUD]), ("E2", [e2_b(b) for b in BUD])):
            for s in setts:
                R = [x["refine"]["settings"][s] for x in done(runs, e, d) if x["refine"]]
                if R:
                    labs.append(s.replace("_budget_", " ").replace("_gate_", "+g "))
                    cor.append(np.mean([q["corrected"] for q in R]))
                    bad.append(np.mean([q["corrupted"] for q in R]))
        if not labs:
            continue
        x = np.arange(len(labs))
        ax.bar(x - 0.2, cor, 0.4, color="#2ca02c", label="corrected (E0 wrong -> right)")
        ax.bar(x + 0.2, bad, 0.4, color="#d62728", label="corrupted (E0 right -> wrong)")
        ax.set_xticks(x, labs, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("raw points (seed mean)")
        ax.set_title(DSL[d])
        ax.legend(fontsize=7)
    save(fig, "UF08_correction_vs_harm")
    # margin distributions
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, d in zip(axs, DATASETS_):
        if d not in diag:
            continue
        h = diag[d]["margin_hist"]
        b = np.array(h["bins"])
        c = (b[1:] + b[:-1]) / 2
        e_ = np.array(h["errors"]) / max(sum(h["errors"]), 1)
        k_ = np.array(h["correct"]) / max(sum(h["correct"]), 1)
        ax.bar(c, k_, width=0.02, alpha=0.6, label="E0 correct", color="#1f77b4")
        ax.bar(c, e_, width=0.02, alpha=0.6, label="E0 errors", color="#d62728")
        ax.set_yscale("log")
        ax.set_xlabel("top-1 minus top-2 probability margin")
        ax.set_ylabel("share of raw points")
        ax.set_title(DSL[d])
        ax.legend(fontsize=8)
    save(fig, "UF09_uncertainty_distribution")
    # efficiency
    fig, ax = plt.subplots(figsize=(7, 4))
    labs, bb, cc, hh = [], [], [], []
    for d in DATASETS_:
        rr = done(runs, d=d)
        if rr:
            f = rr[0]["eff"]["inference_validation_split"]
            labs.append(DSL[d])
            bb.append(f["backbone_r2_seconds"])
            cc.append(f["context_features_seconds"])
            hh.append(np.mean([x["eff"]["inference_validation_split"]["refinement_head_seconds"] for x in rr]))
    if labs:
        ax.bar(labs, bb, label="frozen backbone (R2)")
        ax.bar(labs, cc, bottom=bb, label="context descriptors")
        ax.bar(labs, hh, bottom=np.array(bb) + np.array(cc), label="refinement head")
        ax.set_ylabel("seconds (validation split)")
        ax.legend(fontsize=8)
        save(fig, "UF11_inference_time_breakdown")
    else:
        plt.close(fig)
    made += qualitative(runs)
    return made


def qualitative(runs):
    """Top-down views of a 30 m window with the largest net correction by E2 seed 42 (validation; private)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.analysis.common import voxel_counts
    from src.ugl_net.uncertainty_gate import select
    made = []
    for d in DATASETS_:
        r = next((x for x in done(runs, "E2", d) if x["seed"] == 42), None)
        if r is None:
            continue
        fd = fc.cache_dir(d, "validation")
        man = load_json(fd / "manifest.json")
        s = man["scenes"][0]
        vc = voxel_counts(d, "validation", s)
        xyz, lab = vc["xyz"], vc["sub_labels"].astype(np.int64)
        t3 = np.load(fd / f"{s}_top3_idx.npy").astype(np.int64)
        prob = np.load(r["dir"] / "predictions/validation" / f"{s}_switch_prob.npy").astype(np.float32)
        rank = np.load(r["dir"] / "predictions/validation" / f"{s}_uncertainty_rank.npy")
        sel = select(rank, np.array([0, len(rank)]), 0.05)
        fin = np.where((prob > 0.5) & sel, t3[:, 1], t3[:, 0])
        gain = ((fin == lab) & (t3[:, 0] != lab)).astype(int) - ((fin != lab) & (t3[:, 0] == lab)).astype(int)
        cell = np.floor(xyz[:, :2] / 30).astype(np.int64)
        key = cell[:, 0] * 100000 + cell[:, 1]
        u, inv = np.unique(key, return_inverse=True)
        g = np.bincount(inv, weights=gain)
        bi = int(np.argmax(g))
        m = inv == bi
        if m.sum() > 60000:
            m &= np.random.default_rng(0).random(len(m)) < 60000 / m.sum()
        names = class_names(d)
        cmap = plt.get_cmap("tab10")
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))
        for ax, (title, col) in zip(axs, (("ground truth (majority)", lab), ("E0 prediction", t3[:, 0]),
                                          ("E2 5 % (seed 42)", fin))):
            cc = np.where(col[m] == 255, 9, col[m])
            ax.scatter(xyz[m, 0], xyz[m, 1], c=cmap(cc % 10), s=0.3)
            ax.set_title(title, fontsize=9)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        ch = m & (fin != t3[:, 0])
        good = ch & (fin == lab)
        bad = ch & (t3[:, 0] == lab)
        axs[2].scatter(xyz[good, 0], xyz[good, 1], s=6, facecolors="none", edgecolors="lime", lw=0.6, label="corrected")
        axs[2].scatter(xyz[bad, 0], xyz[bad, 1], s=6, facecolors="none", edgecolors="red", lw=0.6, label="corrupted")
        axs[2].legend(fontsize=7, loc="lower right")
        handles = [plt.Line2D([], [], marker="o", ls="", color=cmap(i % 10), label=n) for i, n in enumerate(names)]
        fig.legend(handles=handles, loc="lower center", ncol=len(names), fontsize=7)
        fig.suptitle(f"{DSL[d]} validation scene {s}: 30 m window with the largest net correction "
                     f"(PRIVATE — dataset licence restricts redistribution)", fontsize=9)
        fig.tight_layout(rect=(0, 0.06, 1, 0.95))
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / f"UF10_qualitative_{d}.png", dpi=300)
        plt.close(fig)
        made.append(f"UF10_qualitative_{d}")
    return made


# ----------------------------------------------------------------------------- summary / reports
def summarize(runs, df12, diag):
    S = {"created": now(), "stage": "stage05", "validation_only": True, "heldout_used": False, "llm_calls": 0,
         "runs": {r["name"]: {"status": r["status"], "done": r["done"]} for r in runs},
         "n_completed": len(done(runs)), "datasets": {}}
    for d in DATASETS_:
        z = e0(d)
        if not z:
            continue
        D = {"E0": {"mIoU": z["full_resolution"]["mIoU"], "OA": z["full_resolution"]["OA"],
                    "stage03_stored": z["stage03_stored"], "difference_vs_stage03": z["difference_vs_stage03"],
                    "pred_mismatch_vs_stage03": z["stage03_prediction_consistency"]["pred_mismatch"],
                    "structural_uncertainty": z["structural_uncertainty"]}}
        for e, s in (("E1", "E1"), ("E1_gate_0.05", e1_gate("0.05")), ("E2_0.05", e2_b("0.05")),
                     ("E1_gate_0.02", e1_gate("0.02")), ("E1_gate_0.10", e1_gate("0.10")),
                     ("E2_0.02", e2_b("0.02")), ("E2_0.10", e2_b("0.10")), ("E2_nogate_all", "E2_nogate_all")):
            rr = done(runs, e[:2], d)
            D[e] = {"mIoU": stats([setting_metric(x, s) for x in rr]), "OA": stats([setting_metric(x, s, "OA") for x in rr]),
                    "dmIoU_pp": stats([100 * (setting_metric(x, s) - z["full_resolution"]["mIoU"]) for x in rr]),
                    "dOA_pp": stats([100 * (setting_metric(x, s, "OA") - z["full_resolution"]["OA"]) for x in rr])}
            R = [x["refine"]["settings"][s] for x in rr if x.get("refine") and s in x["refine"]["settings"]]
            if R:
                D[e]["refinement"] = {k: stats([q[k] for q in R]) for k in
                                      ("corrected", "corrupted", "net_corrected_points", "ECR", "HCR",
                                       "switch_rate_raw", "switched_voxels", "head_AUROC_switch_vs_keep",
                                       "errors_outside_top2_fraction", "E0_errors")}
            # per-class mean delta
            if rr:
                D[e]["per_class_dIoU_pp"] = {c: float(np.mean([100 * (x["metrics"]["settings"][s]["IoU"][c] -
                                                                       z["per_class_IoU"][c]) for x in rr]))
                                             for c in class_names(d)}
        if len(df12):
            g = df12[df12.dataset == DSL[d]]
            D["paired"] = {b: {k: stats(list(g[g.budget == b][k])) for k in
                               ("E2_minus_E1_pp", "E1gate_minus_E1_pp", "E2_minus_E1gate_pp")} for b in BUD}
        D["diagnostics"] = {k: v for k, v in (diag.get(d) or {}).items() if k != "margin_hist"}
        rr = done(runs, d=d)
        if rr:
            D["efficiency"] = {"parameters": rr[0]["eff"]["parameters"],
                               "inference": rr[0]["eff"]["inference_validation_split"],
                               "mean_train_seconds": float(np.mean([x["eff"]["training"]["total_train_seconds"] for x in rr]))}
            D["stopping"] = {x["name"]: {"epochs": x["metrics"]["epochs_trained"], "best_epoch": x["metrics"]["best_epoch"],
                                         "stop_reason": x["metrics"]["stop_reason"], "extended": x["metrics"]["extended"]}
                             for x in rr}
        S["datasets"][d] = D
    save_json(RESULTS / "EXPERIMENT_SUMMARY.json", S)
    return S


def _verdict(st):
    """Rule-based wording for a set of per-seed deltas (pp)."""
    if not st or st["n"] == 0:
        return "pending", "chưa có kết quả"
    v = st["values"]
    pos = sum(x > 0 for x in v)
    if st["mean"] > 0 and pos == len(v):
        return (f"yes — consistent improvement in {pos}/{len(v)} seeds", f"có — cải thiện nhất quán ở {pos}/{len(v)} seed")
    if st["mean"] > 0:
        return (f"mixed — positive on average but only {pos}/{len(v)} seeds improve",
                f"không nhất quán — trung bình dương nhưng chỉ {pos}/{len(v)} seed cải thiện")
    if pos == 0:
        return (f"no — no seed improves ({len(v)} seeds)", f"không — không seed nào cải thiện ({len(v)} seed)")
    return (f"no — negative on average ({pos}/{len(v)} seeds positive)",
            f"không — trung bình âm ({pos}/{len(v)} seed dương)")


def _tradeoff(D, key):
    """Caveat when mIoU and OA / net corrections disagree."""
    oa = (D[key].get("dOA_pp") or {}).get("mean")
    net = ((D[key].get("refinement") or {}).get("net_corrected_points") or {}).get("mean")
    if oa is None or oa >= 0:
        return "", ""
    return (f" CAVEAT: OA decreases ({oa:+.2f} pp) and the net number of corrected raw points is "
            f"{fmt(net, 0)} — the mIoU gain comes from rare-class recall at the cost of more corrupted points.",
            f" LƯU Ý: OA giảm ({oa:+.2f} pp), số điểm sửa ròng {fmt(net, 0)} — mIoU tăng nhờ recall lớp hiếm nhưng "
            f"làm sai nhiều điểm đúng hơn.")


def reports(S, runs, T):
    RESULTS.mkdir(parents=True, exist_ok=True)
    nd = S["n_completed"]
    pend = [r["name"] for r in runs if not r["done"]]
    status_line = (f"{nd}/12 runs completed" + (f"; NOT completed: {', '.join(pend)}" if pend else ""))
    en, vi = [], []
    en += ["# Stage 05 — UGL-Net E1 / E2 final report (validation only)", "",
           f"Generated automatically by `src/ugl_net/analysis.py` on {S['created']}. {status_line}.", "",
           "Scope: E1 (Structural + Context refinement) and E2 (+ uncertainty-gated selective refinement) on top of the "
           "frozen previous-work PointNet++ MSG (seed 42, multipass_r2 protocol). Three refinement-training seeds "
           "(42, 123, 2027) with ONE fixed pretrained backbone: seed variation measures the refinement module only, "
           "not independently trained backbones. No held-out scene, no LLM call, no E3.", ""]
    vi += ["# Giai đoạn 05 — Báo cáo cuối UGL-Net E1 / E2 (chỉ tập validation)", "",
           f"Tạo tự động bởi `src/ugl_net/analysis.py` lúc {S['created']}. "
           f"{nd}/12 lần chạy hoàn tất" + (f"; CHƯA hoàn tất: {', '.join(pend)}" if pend else "") + ".", "",
           "Phạm vi: E1 (nhánh Cấu trúc + Ngữ cảnh) và E2 (+ cổng bất định chọn lọc) trên PointNet++ MSG đã huấn "
           "luyện trước và được đóng băng (seed 42, giao thức multipass_r2). Ba seed huấn luyện module tinh chỉnh "
           "(42, 123, 2027) với MỘT backbone cố định: dao động giữa các seed chỉ phản ánh module tinh chỉnh, không phải "
           "ba backbone huấn luyện độc lập. Không dùng tập held-out, không gọi LLM, không huấn luyện E3.", ""]
    en += ["## Main results (full-resolution validation, mean ± sample SD over seeds)", "",
           (TAB / "U04_E0_E1_E2_comparison.md").read_text() if (TAB / "U04_E0_E1_E2_comparison.md").exists() else "", ""]
    vi += ["## Kết quả chính (validation, độ phân giải đầy đủ, trung bình ± độ lệch chuẩn mẫu)", "",
           (TAB / "U04_E0_E1_E2_comparison.md").read_text() if (TAB / "U04_E0_E1_E2_comparison.md").exists() else "", ""]
    en += ["## Answers to the Stage 05 questions", ""]
    vi += ["## Trả lời các câu hỏi khoa học", ""]
    for d in DATASETS_:
        D = S["datasets"].get(d)
        if not D:
            continue
        L = DSL[d]
        q1 = _verdict(D["E1"]["dmIoU_pp"])
        q2 = _verdict(D["E2_0.05"]["dmIoU_pp"])
        t1, t2 = _tradeoff(D, "E1"), _tradeoff(D, "E2_0.05")
        p = D.get("paired", {}).get("0.05", {})
        q3 = _verdict(p.get("E2_minus_E1_pp"))
        g = p.get("E1gate_minus_E1_pp")
        u = p.get("E2_minus_E1gate_pp")
        pc = D["E2_0.05"].get("per_class_dIoU_pp") or {}
        best_c = sorted(pc.items(), key=lambda kv: -kv[1])[:3]
        worst_c = sorted(pc.items(), key=lambda kv: kv[1])[:3]
        ref = D["E2_0.05"].get("refinement", {})
        bud = {b: D[f"E2_{b}"]["mIoU"]["mean"] for b in BUD if D[f"E2_{b}"]["mIoU"]["n"]}
        best_b = max(bud, key=bud.get) if bud else None
        dg = D.get("diagnostics", {})
        pa = dg.get("probability_only_AUROC_switch_vs_keep", {})
        hd = ref.get("head_AUROC_switch_vs_keep", {})
        orc = dg.get("oracle_top2", {})
        hr = dg.get("headroom_top2_recoverable_unrecovered_in_5pct_share_of_E0_errors", {})
        eff = D.get("efficiency", {})
        f = lambda st, sc=1: ms(st, scale=sc, pp=True) if st else "pending"  # noqa: E731
        en += [f"### {L}", "",
               f"1. **E1 vs E0**: ΔmIoU {f(D['E1']['dmIoU_pp'])} pp, ΔOA {f(D['E1']['dOA_pp'])} pp — {q1[0]}.{t1[0]}",
               f"2. **E2 (5 %) vs E0**: ΔmIoU {f(D['E2_0.05']['dmIoU_pp'])} pp, ΔOA {f(D['E2_0.05']['dOA_pp'])} pp — {q2[0]}.{t2[0]}",
               f"3. **E2 vs E1** (paired by seed, 5 %): {f(p.get('E2_minus_E1_pp'))} pp — {q3[0]}.",
               f"4. **Inference gate alone** (E1+gate 5 % − E1): {f(g)} pp; additional effect of training on "
               f"uncertain voxels (E2 − E1+gate): {f(u)} pp.",
               f"5. **Classes benefiting most** (E2 5 %, mean ΔIoU pp): " + ", ".join(f"{c} {v:+.2f}" for c, v in best_c),
               f"6. **Classes degrading most**: " + ", ".join(f"{c} {v:+.2f}" for c, v in worst_c),
               f"7. **Corrected E0 errors** (raw points, seed mean, E2 5 %): {fmt((ref.get('corrected') or {}).get('mean'), 0)} "
               f"of {fmt((ref.get('E0_errors') or {}).get('mean'), 0)} E0 errors (ECR {fmt(100 * ((ref.get('ECR') or {}).get('mean') or float('nan')), 2)} %).",
               f"8. **Corrupted E0-correct points**: {fmt((ref.get('corrupted') or {}).get('mean'), 0)} "
               f"(HCR {fmt(100 * ((ref.get('HCR') or {}).get('mean') or float('nan')), 4)} %); net "
               f"{fmt((ref.get('net_corrected_points') or {}).get('mean'), 0)} points.",
               f"9. **Best budget** (validation mean mIoU, E2): {best_b} "
               + ", ".join(f"{b}: {fmt(v)}" for b, v in bud.items()) + " — recommended deployment budget = "
               f"{best_b} (chosen on validation; held-out untouched).",
               f"10. **Seed stability**: SD of E1 mIoU {fmt(D['E1']['mIoU']['sd'], 5)}, E2 (5 %) "
               f"{fmt(D['E2_0.05']['mIoU']['sd'], 5)}; range E2 {fmt(D['E2_0.05']['mIoU']['min'])}–{fmt(D['E2_0.05']['mIoU']['max'])}. "
               "Three seeds characterise reproducibility; they do not establish statistical significance.",
               f"11. **Information beyond the original probabilities**: raw-weighted AUROC for SWITCH vs KEEP inside "
               f"the 5 % selection — learned head {fmt((hd or {}).get('mean'))} vs probability-only score (p_top2) "
               f"{fmt(pa.get('0.05'))}; over all voxels the probability-only AUROC is {fmt(pa.get('all'))}. "
               "A higher head AUROC indicates that structural + context features add information; structural and "
               "context contributions are not separated (no ablation was run in this stage).",
               f"12. **Extra computation**: {eff.get('parameters', {}).get('refinement_trainable', 'n/a')} trainable "
               f"parameters vs {eff.get('parameters', {}).get('backbone_frozen', 'n/a')} frozen; validation-split "
               f"end-to-end {fmt(eff.get('inference', {}).get('end_to_end_seconds'), 1)} s of which context descriptors "
               f"{fmt(eff.get('inference', {}).get('context_features_seconds'), 1)} s and head "
               f"{fmt(eff.get('inference', {}).get('refinement_head_seconds'), 3)} s (see U08/U09).",
               f"13. **E2 as non-LLM control for E3**: E2 uses the same student, budget and supervision a future E3 would "
               f"use, with ΔmIoU {f(D['E2_0.05']['dmIoU_pp'])} pp over E0; it is the matched control (same initial "
               "states, update counts recorded per run).",
               f"14. **Errors suited to language reasoning**: top residual confusion pairs inside the 5 % selection: "
               + ", ".join(f"{k} ({100 * s:.1f} % of E0 errors)" for k, v, s in (dg.get('residual_pairs', {}).get('inside_5pct_selection') or [])[:5]),
               f"15. **Fundamentally hard with XYZ only**: errors outside the top-2 candidates "
               f"{fmt(100 * ((ref.get('errors_outside_top2_fraction') or {}).get('mean') or float('nan')), 1)} % of E0 errors "
               "(unreachable by a Top-2 head); top residual pairs outside the selection: "
               + ", ".join(f"{k} ({100 * s:.1f} %)" for k, v, s in (dg.get('residual_pairs', {}).get('outside_selection') or [])[:4])
               + (". Road↔Road_marking is a colour/intensity distinction, not separable from geometry." if d == "Toronto3D" else "."),
               f"16. **Room for an LLM teacher**: top-2-recoverable errors still unrecovered inside the 5 % selection = "
               f"{fmt(100 * ((hr or {}).get('mean') or float('nan')), 2)} % of E0 errors; ground-truth Top-2 oracle at 5 % "
               f"(THEORETICAL UPPER BOUND, not an LLM result): mIoU {fmt((orc.get('0.05') or {}).get('mIoU'))} "
               f"(ΔmIoU {fmt((orc.get('0.05') or {}).get('dmIoU_pp'), pp=True)} pp vs E0).", ""]
        vi += [f"### {L}", "",
               f"1. **E1 so với E0**: ΔmIoU {f(D['E1']['dmIoU_pp'])} pp, ΔOA {f(D['E1']['dOA_pp'])} pp — {q1[1]}.{t1[1]}",
               f"2. **E2 (5 %) so với E0**: ΔmIoU {f(D['E2_0.05']['dmIoU_pp'])} pp, ΔOA {f(D['E2_0.05']['dOA_pp'])} pp — {q2[1]}.{t2[1]}",
               f"3. **E2 so với E1** (ghép cặp theo seed, 5 %): {f(p.get('E2_minus_E1_pp'))} pp — {q3[1]}.",
               f"4. **Riêng cổng suy luận** (E1+cổng 5 % − E1): {f(g)} pp; hiệu ứng thêm của việc huấn luyện trên điểm bất "
               f"định (E2 − E1+cổng): {f(u)} pp.",
               "5. **Lớp được lợi nhiều nhất** (E2 5 %, ΔIoU pp trung bình): " + ", ".join(f"{c} {v:+.2f}" for c, v in best_c),
               "6. **Lớp suy giảm nhiều nhất**: " + ", ".join(f"{c} {v:+.2f}" for c, v in worst_c),
               f"7. **Lỗi E0 được sửa** (điểm gốc, trung bình seed, E2 5 %): {fmt((ref.get('corrected') or {}).get('mean'), 0)} / "
               f"{fmt((ref.get('E0_errors') or {}).get('mean'), 0)} lỗi E0 (ECR {fmt(100 * ((ref.get('ECR') or {}).get('mean') or float('nan')), 2)} %).",
               f"8. **Điểm đúng bị làm sai**: {fmt((ref.get('corrupted') or {}).get('mean'), 0)} (HCR "
               f"{fmt(100 * ((ref.get('HCR') or {}).get('mean') or float('nan')), 4)} %); ròng "
               f"{fmt((ref.get('net_corrected_points') or {}).get('mean'), 0)} điểm.",
               f"9. **Ngân sách tốt nhất** (mIoU trung bình validation, E2): {best_b} — "
               + ", ".join(f"{b}: {fmt(v)}" for b, v in bud.items()) + "; ngân sách khuyến nghị chọn trên validation.",
               f"10. **Độ ổn định giữa seed**: SD mIoU E1 {fmt(D['E1']['mIoU']['sd'], 5)}, E2 (5 %) "
               f"{fmt(D['E2_0.05']['mIoU']['sd'], 5)}. Ba seed cho biết độ tái lập, không chứng minh ý nghĩa thống kê.",
               f"11. **Thông tin vượt xác suất gốc**: AUROC (SWITCH vs KEEP, trong vùng chọn 5 %) của head "
               f"{fmt((hd or {}).get('mean'))} so với điểm chỉ dùng xác suất (p_top2) {fmt(pa.get('0.05'))}. "
               "Chưa tách riêng đóng góp của nhánh cấu trúc và nhánh ngữ cảnh (không chạy ablation trong giai đoạn này).",
               f"12. **Chi phí tính toán**: {eff.get('parameters', {}).get('refinement_trainable', 'n/a')} tham số huấn luyện; "
               f"end-to-end trên validation {fmt(eff.get('inference', {}).get('end_to_end_seconds'), 1)} s (U08/U09).",
               f"13. **E2 làm đối chứng không-LLM cho E3**: cùng mô hình học trò, cùng ngân sách và trạng thái khởi tạo; "
               f"ΔmIoU {f(D['E2_0.05']['dmIoU_pp'])} pp so với E0.",
               "14. **Lỗi phù hợp cho suy luận ngôn ngữ** (cặp nhầm lẫn còn lại trong vùng chọn 5 %): "
               + ", ".join(f"{k} ({100 * s:.1f} %)" for k, v, s in (dg.get('residual_pairs', {}).get('inside_5pct_selection') or [])[:5]),
               f"15. **Khó về bản chất với chỉ XYZ**: lỗi nằm ngoài top-2 chiếm "
               f"{fmt(100 * ((ref.get('errors_outside_top2_fraction') or {}).get('mean') or float('nan')), 1)} % lỗi E0"
               + ("; Road↔Road_marking phụ thuộc màu/cường độ, không tách được bằng hình học." if d == "Toronto3D" else "."),
               f"16. **Dư địa cho giáo viên LLM**: lỗi top-2 còn chưa sửa trong vùng 5 % = "
               f"{fmt(100 * ((hr or {}).get('mean') or float('nan')), 2)} % lỗi E0; oracle top-2 ở 5 % (CẬN TRÊN LÝ "
               f"THUYẾT, không phải kết quả LLM): mIoU {fmt((orc.get('0.05') or {}).get('mIoU'))}.", ""]
    lim_en = ["## Limitations", "",
              "- Single pretrained backbone (seed 42); seeds vary only the refinement modules.",
              "- Refinement training uses the backbone's in-sample predictions on the training split (it was trained "
              "there): training-split error rates are lower than validation error rates, so the error distribution "
              "seen in training differs from deployment.",
              "- Voxel-level supervision (majority label); evaluation is exact raw-point (full resolution).",
              "- No ablation separating structural vs context inputs; context descriptors are hand-crafted.",
              "- Fixed decision threshold 0.5 (not tuned); three seeds do not give statistical significance.",
              "- Validation-only; the held-out comparison of E0–E3 is deferred until the full protocol is frozen.", ""]
    lim_vi = ["## Hạn chế", "",
              "- Một backbone duy nhất (seed 42); các seed chỉ thay đổi module tinh chỉnh.",
              "- Module tinh chỉnh học từ dự đoán in-sample của backbone trên tập train (tỉ lệ lỗi thấp hơn validation).",
              "- Giám sát ở mức voxel (nhãn đa số); đánh giá ở mức điểm gốc.",
              "- Chưa có ablation tách nhánh cấu trúc và ngữ cảnh; đặc trưng ngữ cảnh được thiết kế thủ công.",
              "- Ngưỡng quyết định cố định 0.5; ba seed không đủ cho kiểm định thống kê.",
              "- Chỉ dùng validation; so sánh held-out E0–E3 để sau khi giao thức hoàn chỉnh được đóng băng.", ""]
    (RESULTS / "STAGE05_FINAL_REPORT_EN.md").write_text("\n".join(en + lim_en))
    (RESULTS / "STAGE05_FINAL_REPORT.md").write_text("\n".join(vi + lim_vi))
    # architecture report
    p = (S["datasets"].get("Toronto3D") or {}).get("efficiency", {}).get("parameters", {})
    cman = load_json(cf.cache_dir("Toronto3D", "train") / "manifest.json") or {}
    arch = ["# Architecture report — UGL-Net student (E1/E2)", "",
            "```", "XYZ -> frozen PointNet++ MSG (multipass_r2) -> 128-D fp1 features + R2 logits (cached)",
            "        context descriptors (split-restricted KNN k=16/32, columns 2/5 m, neighbour probabilities)",
            "        -> standardise (training statistics) -> ContextBranch MLP (D->128->64, LayerNorm, ReLU)",
            "[struct 128 | context 64] + embeddings(top-1, top-2) 2x16 -> MLP 224->256->128 -> 1 logit (SWITCH)",
            "final = top-2 if sigmoid(logit) > 0.5 [and voxel selected by the margin gate, E2] else top-1", "```", "",
            f"- Trainable parameters: {p.get('refinement_trainable', 'n/a')} (per module {p.get('per_module', 'n/a')}); "
            f"frozen backbone {p.get('backbone_frozen', 'n/a')}.",
            f"- Context descriptor dimension: {len(cman.get('feature_names', []))} "
            f"({cman.get('n_geometric', '?')} geometric, {cman.get('n_semantic', '?')} semantic).",
            "- Loss: masked class-weighted BCE over KEEP/SWITCH targets; ground truth outside the top-2 is masked.",
            "- Initialisation: output bias -2 (P(SWITCH)=0.12), near-zero output weights -> starts as E0.",
            "- E1 and E2 share architecture, initial state per seed, optimizer, schedule, limits; they differ in the "
            "training pool (all vs 10 % most uncertain) and the inference gate.", "",
            "Feature names: " + ", ".join(cman.get("feature_names", []))]
    (RESULTS / "ARCHITECTURE_REPORT.md").write_text("\n".join(arch) + "\n")
    # multi-seed
    ms_ = ["# Multi-seed analysis (seeds 42, 123, 2027; fixed backbone)", "",
           (TAB / "U02_individual_seed_results.md").read_text() if (TAB / "U02_individual_seed_results.md").exists() else "",
           "", (TAB / "U03_mean_sd.md").read_text() if (TAB / "U03_mean_sd.md").exists() else "", "",
           (TAB / "U12_paired_seed_differences.md").read_text() if (TAB / "U12_paired_seed_differences.md").exists() else "",
           "", "E0 is a single fixed checkpoint: no standard deviation is reported for it (its uncertainty is unknown, "
               "not zero). Sample SD uses ddof = 1."]
    (RESULTS / "MULTI_SEED_ANALYSIS.md").write_text("\n".join(ms_) + "\n")
    ctx = ["# Context Branch analysis", "",
           "Evidence available in Stage 05 (no ablation was run, by design of the authorised matrix):", ""]
    for d in DATASETS_:
        D = S["datasets"].get(d)
        if not D:
            continue
        dg = D.get("diagnostics", {})
        pa = dg.get("probability_only_AUROC_switch_vs_keep", {})
        ctx += [f"## {DSL[d]}", "",
                f"- E1 (structural + context head on all voxels) ΔmIoU vs E0: {ms(D['E1']['dmIoU_pp'], pp=True)} pp.",
                f"- Head AUROC SWITCH vs KEEP (all voxels): {fmt(((D['E1'].get('refinement') or {}).get('head_AUROC_switch_vs_keep') or {}).get('mean'))}"
                f" vs probability-only {fmt(pa.get('all'))}.", ""]
    cs = load_json(CONTEXT_CACHE / "Toronto3D" / "context_feature_stats.json")
    ctx += ["Context-feature statistics: outputs/ugl_net/context_cache/<ds>/context_feature_stats.json "
            "(training and validation mean/std/percentiles; non-finite replacements per scene).",
            f"Non-finite values replaced (Toronto-3D train): {cs['train']['nonfinite_replaced'] if cs else 'n/a'}"]
    (RESULTS / "CONTEXT_BRANCH_ANALYSIS.md").write_text("\n".join(ctx) + "\n")
    sel = ["# Selective refinement analysis", "",
           (TAB / "U06_selection_budget.md").read_text() if (TAB / "U06_selection_budget.md").exists() else "", "",
           (TAB / "U13_E1_inference_gate_diagnostic.md").read_text() if (TAB / "U13_E1_inference_gate_diagnostic.md").exists() else "",
           "", (TAB / "U07_correction_metrics.md").read_text() if (TAB / "U07_correction_metrics.md").exists() else ""]
    (RESULTS / "SELECTIVE_REFINEMENT_ANALYSIS.md").write_text("\n".join(sel) + "\n")
    e3 = ["# Evidence-based recommendations for E3 (not implemented in Stage 05)", "",
          "Decision inputs computed on validation only:", ""]
    for d in DATASETS_:
        D = S["datasets"].get(d)
        if not D:
            continue
        dg = D.get("diagnostics", {})
        orc = dg.get("oracle_top2", {})
        hr = dg.get("headroom_top2_recoverable_unrecovered_in_5pct_share_of_E0_errors", {})
        e3 += [f"## {DSL[d]}",
               f"- E2 (5 %) ΔmIoU vs E0: {ms(D['E2_0.05']['dmIoU_pp'], pp=True)} pp (non-LLM matched control).",
               f"- Top-2 oracle inside the 5 % selection (theoretical upper bound): mIoU {fmt((orc.get('0.05') or {}).get('mIoU'))}; "
               f"inside 10 %: {fmt((orc.get('0.10') or {}).get('mIoU'))}.",
               f"- Unrecovered top-2-recoverable errors inside 5 %: {fmt(100 * ((hr or {}).get('mean') or float('nan')), 2)} % of E0 errors.",
               "- Candidate class pairs for teacher queries (inside 5 %): "
               + ", ".join(k for k, v, s in (dg.get('residual_pairs', {}).get('inside_5pct_selection') or [])[:6]), ""]
    e3 += ["Recommendations:",
           "1. Use the E2 student, its recorded initial states (initialization_manifest.json) and the same number of "
           "optimizer updates as the matched E2 run for the budget-matched E3 comparison; report early-stopped E3 "
           "separately.",
           "2. Restrict teacher queries to the selected training voxels of the recommended budget and to the class "
           "pairs listed above; ask for Top-2 disambiguation only (the head cannot use other classes).",
           "3. Exclude pairs that are not resolvable from geometric context (e.g. Toronto-3D Road↔Road_marking) or "
           "report them separately; a language teacher sees only derived XYZ descriptors.",
           "4. If the oracle headroom inside the budget is small relative to the E2 gain, E3 cannot be expected to add "
           "much; state this before spending the API budget (max 5 USD).",
           "5. Review dataset licences (CC BY-NC-ND / CC BY-NC) before sending ANY derived information to an external API."]
    (RESULTS / "E3_RESEARCH_RECOMMENDATIONS.md").write_text("\n".join(e3) + "\n")


def excel():
    try:
        with pd.ExcelWriter(RESULTS / "STAGE05_SUMMARY.xlsx") as w:
            for p in sorted(TAB.glob("U*.csv")):
                try:
                    df = pd.read_csv(p)
                except pd.errors.EmptyDataError:
                    df = pd.DataFrame({"status": ["PENDING (no completed runs for this table)"]})
                df.to_excel(w, sheet_name=p.stem[:31], index=False)
        return True
    except Exception as e:  # pragma: no cover
        print("excel failed:", e)
        return False


def manifests(runs, figs):
    MAN.mkdir(parents=True, exist_ok=True)
    inv = []
    for r in runs:
        rd = r["dir"]
        ck = rd / "checkpoints/best.pth"
        inv.append({"run": r["name"], "status": r["status"], "dir": str(rd),
                    "best_sha256": sha256_file(ck) if ck.exists() else None,
                    "config_hash": (r["metrics"] or {}).get("config_hash"),
                    "protocol_code_hash": (r["metrics"] or {}).get("protocol_code_hash"),
                    "initial_state_sha256": (r.get("init") or {}).get("initial_state_sha256")})
    save_json(MAN / "run_inventory.json", inv)
    files = sorted(str(p.relative_to(RESULTS)) for p in RESULTS.rglob("*") if p.is_file())
    save_json(MAN / "results_files.json", {"files": files, "figures": figs, "created": now()})
    hashes = {r["protocol_code_hash"] for r in inv if r["protocol_code_hash"]}
    save_json(MAN / "protocol_consistency.json", {"distinct_protocol_code_hashes": sorted(hashes),
                                                  "consistent": len(hashes) <= 1,
                                                  "smoke_report": load_json(SMOKE_DIR / "smoke_report.json"),
                                                  "tests": load_json(OUT / "tests/test_report.json"),
                                                  "baseline_hashes": load_json(LOGS / "baseline_hashes.json")})


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    T, df12 = build_tables(runs)
    diag = cache_diagnostics(runs)
    S = summarize(runs, df12, diag)
    figs = figures(runs, diag)
    reports(S, runs, T)
    excel()
    manifests(runs, figs)
    print(f"ANALYSIS_DONE: {S['n_completed']}/12 runs, {len(figs)} figures -> {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
