"""Stage 07 validation analysis (existing protocol; validation split only; held-out never read).

Methods E0, E1, E2 (historical), E2_Smooth, E3 (if completed). For every completed run the SWITCH scores are
re-computed with the exact Stage 05 routine (evaluation.predict_switch_prob) from checkpoints/best.pth, then
evaluated with the Stage 05B exact raw-resolution evaluator (mixed-label voxels via the W matrix) at
  primary     5 % gate, threshold 0.50, rule '>' (Stage 05 trainer rule; identical to '>=' without exact ties)
  calibrated  Stage 05B fixed secondary points (Toronto 2 %/0.30, Paris 2 %/0.75), rule '>='
on the full validation split (descriptive) and on the Stage 05B calibration / assessment subsets.
Paired seed-wise differences: E3-E2, E3-E2_Smooth, E2_Smooth-E2 (same seed = same initial state and sample stream).
Self-check: the E2 primary full-split mIoU of every seed must equal its historical metrics.json value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import yaml

from src.ugl_net import calibration as cal
from src.ugl_net.common import DATASETS_, OUT, PROJECT_ROOT, SEEDS, load_json, run_dir, save_json, sha256_file

R7 = PROJECT_ROOT / "results/ugl_net_stage07"
METHODS = ["E1", "E2", "E2_Smooth", "E3"]


def completed(exp, ds):
    return [s for s in SEEDS if load_json(run_dir(exp, ds, s) / "status.json", {}).get("status") == "COMPLETED"
            and (run_dir(exp, ds, s) / "checkpoints/best.pth").exists()]


def scores(ds, exp, seeds, device):
    if exp in ("E1", "E2"):
        out = {}
        for s in seeds:
            z = np.load(OUT / "stage05b" / "scores" / ds / f"{exp}_seed{s}.npz")
            out[s] = z["prob_stage05_routine"].astype(np.float32)
        return out
    from src.models.ugl_net import build_refiner
    from src.ugl_net.dataset import CachedSplit
    from src.ugl_net.evaluation import predict_switch_prob
    d = OUT / "stage07" / "scores" / ds
    d.mkdir(parents=True, exist_ok=True)
    out, data = {}, None
    for s in seeds:
        ck = run_dir(exp, ds, s) / "checkpoints/best.pth"
        sha = sha256_file(ck)
        f = d / f"{exp}_seed{s}.npz"
        if f.exists() and str(np.load(f)["checkpoint_sha256"]) == sha:
            out[s] = np.load(f)["prob"]
            continue
        if data is None:
            data = CachedSplit(ds, "validation", torch.device(device), pool="all")
        st = torch.load(ck, map_location=device, weights_only=False)  # project-own checkpoint
        m = build_refiner(data.C, st["ctx_dim"], st["config"]["model"]).to(device)
        m.load_state_dict(st["model"])
        m.eval()
        amp = st["config"]["training"].get("mixed_precision") == "bf16" and torch.device(device).type == "cuda"
        p, _ = predict_switch_prob(m, data, amp=amp)
        out[s] = p.cpu().numpy().astype(np.float32)
        np.savez(f, prob=out[s], checkpoint_sha256=np.array(sha), best_epoch=np.array(int(st["epoch"])))
    return out


def evaluate(ds, device="cuda"):
    from src.ugl_net.stage05b import load_vd
    cfg05b = yaml.safe_load(open(PROJECT_ROOT / "configs/ugl_net/stage05b.yaml"))
    vd = load_vd(ds, cfg05b)
    ev = cal.Evaluator(vd, vd.masks)
    sel = load_json(PROJECT_ROOT / "results/ugl_net_stage05b/SELECTED_E2_PROTOCOL.json")["datasets"][ds]["calibrated"]
    points = {"primary": (0.05, 0.5, ">"), "calibrated": (float(sel["budget"]), float(sel["threshold"]), ">=")}
    rows = []
    for sub in ("full", "assessment", "calibration"):
        r, _ = ev.evaluate(np.zeros(vd.n, bool), sub)
        rows.append({"dataset": ds, "method": "E0", "seed": -1, "point": "none", "subset": sub, **r})
    for exp in METHODS:
        seeds = completed(exp, ds)
        if not seeds:
            continue
        sc = scores(ds, exp, seeds, device)
        for s in seeds:
            for pname, (b, t, rule) in points.items():
                if exp == "E1" and pname == "primary":
                    b = "all"
                selm = vd.sel[b]
                S = ((sc[s] > t) if rule == ">" else (sc[s] >= t)) & selm
                for sub in ("full", "assessment", "calibration"):
                    r, _ = ev.evaluate(S, sub, selm)
                    rows.append({"dataset": ds, "method": exp, "seed": s, "point": pname, "subset": sub, **r})
    df = pd.DataFrame(rows)
    names = vd.names
    if "Road_marking" in names:
        df["mean_IoU_excl_Road_marking"] = df[[f"IoU_{n}" for n in names if n != "Road_marking"]].mean(1)
    return df


def paired(df):
    out = []
    pairs = [("E3", "E2"), ("E3", "E2_Smooth"), ("E2_Smooth", "E2")]
    for (ds, pt, sub), g in df[df.method != "E0"].groupby(["dataset", "point", "subset"]):
        for a, b in pairs:
            A, B = g[g.method == a].set_index("seed"), g[g.method == b].set_index("seed")
            common = sorted(set(A.index) & set(B.index))
            if not common:
                continue
            for k in ("mIoU", "OA", "mAcc", "macro_F1", "mean_IoU_excl_Road_marking", "corrected", "corrupted",
                      "net_corrected", "HCR"):
                if k not in A.columns or A[k].isna().all():
                    continue
                pct = k not in ("corrected", "corrupted", "net_corrected")
                d = (A.loc[common, k] - B.loc[common, k]).astype(float) * (100 if pct else 1)
                out.append({"dataset": ds, "point": pt, "subset": sub, "comparison": f"{a} - {b}", "metric": k,
                            "unit": "pp" if pct else "raw points", "n_seeds": len(common),
                            "mean": float(d.mean()), "sd": float(d.std(ddof=1)) if len(common) > 1 else None,
                            "per_seed": dict(zip(common, d.round(4).tolist())),
                            "all_seeds_same_sign": bool((d > 0).all() or (d < 0).all())})
    return pd.DataFrame(out)


def main(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    (R7 / "tables").mkdir(parents=True, exist_ok=True)
    dfs = [evaluate(ds, device) for ds in DATASETS_]
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(R7 / "tables" / "S7_all_runs_operating_points.csv", index=False)
    pr = paired(df)
    pr.to_csv(R7 / "tables" / "S7_paired_seed_differences.csv", index=False)
    chk = {}
    for ds in DATASETS_:
        for s in completed("E2", ds):
            m = load_json(run_dir("E2", ds, s) / "metrics.json")["primary"]
            got = df[(df.dataset == ds) & (df.method == "E2") & (df.seed == s) & (df.point == "primary")
                     & (df.subset == "full")].iloc[0]
            chk[f"{ds}_seed{s}"] = {"historical_mIoU": m["mIoU"], "recomputed_mIoU": float(got.mIoU),
                                    "abs_diff": abs(m["mIoU"] - float(got.mIoU)),
                                    "abs_diff_OA": abs(m["OA"] - float(got.OA))}
    mx = max(v["abs_diff"] for v in chk.values())
    save_json(R7 / "tables" / "S7_E2_reproduction_selfcheck.json", {"max_abs_diff_mIoU": mx, "per_run": chk})
    if mx > 1e-6:
        raise RuntimeError(f"E2 reproduction self-check failed ({mx})")
    return df, pr, chk


AGG = ["mIoU", "OA", "mAcc", "macro_F1", "mean_IoU_excl_Road_marking", "corrected", "corrupted", "net_corrected",
       "HCR", "switch_rate_raw"]


def aggregate(df):
    rows = []
    for (ds, m, pt, sub), g in df.groupby(["dataset", "method", "point", "subset"]):
        r = {"dataset": ds, "method": m, "point": pt, "subset": sub, "n_seeds": int((g.seed >= 0).sum())}
        for k in AGG:
            if k in g and g[k].notna().any():
                r[f"{k}_mean"] = float(g[k].mean())
                r[f"{k}_sd"] = float(g[k].std(ddof=1)) if len(g) > 1 else float("nan")
        rows.append(r)
    return pd.DataFrame(rows)


def coverage():
    """Teacher-target coverage actually seen in training (from the per-epoch histories)."""
    rows = []
    for exp in ("E3", "E2_Smooth"):
        for ds in DATASETS_:
            for s in completed(exp, ds):
                h = pd.read_csv(run_dir(exp, ds, s) / "training_history.csv")
                im = load_json(run_dir(exp, ds, s) / "distillation_manifest.json", {})
                rows.append({"experiment": exp, "dataset": ds, "seed": s,
                             "cache_targets": (im.get("join_report") or {}).get("joined"),
                             "kd_hits_per_step_mean": float(h["kd_hits_per_step"].mean()),
                             "kd_switch_hits_share": float(h["kd_hits_switch"].sum() / max(h["kd_hits"].sum(), 1)),
                             "unique_targets_seen": int(h["kd_unique_targets_seen_cumulative"].iloc[-1]),
                             "kd_weighted_loss_share_mean": float(h["kd_weighted_share"].mean()),
                             "epochs": int(len(h))})
    return pd.DataFrame(rows)


def efficiency(device):
    """Training cost from run status; inference latency of the refinement head on the validation split (same
    routine for every method, one seed, 1 warm-up + 3 timed passes). Teacher calls are offline: 0 at inference."""
    import time
    from src.models.ugl_net import build_refiner
    from src.ugl_net.dataset import CachedSplit
    from src.ugl_net.evaluation import predict_switch_prob
    rows = []
    for ds in DATASETS_:
        data = None
        for exp in ("E2", "E2_Smooth", "E3"):
            seeds = completed(exp, ds)
            for s in seeds:
                st = load_json(run_dir(exp, ds, s) / "status.json", {})
                im = load_json(run_dir(exp, ds, s) / "initialization_manifest.json", {})
                rows.append({"dataset": ds, "method": exp, "seed": s, "train_seconds": st.get("train_seconds"),
                             "optimizer_updates": st.get("optimizer_updates"), "best_epoch": st.get("best_epoch"),
                             "gpu_peak_mem_GB": st.get("gpu_peak_mem_GB"),
                             "trainable_parameters": im.get("trainable_parameters"), "inference_s": None})
            if not seeds or not torch.cuda.is_available():
                continue
            if data is None:
                data = CachedSplit(ds, "validation", torch.device(device), pool="all")
            ck = torch.load(run_dir(exp, ds, seeds[0]) / "checkpoints/best.pth", map_location=device, weights_only=False)
            m = build_refiner(data.C, ck["ctx_dim"], ck["config"]["model"]).to(device)
            m.load_state_dict(ck["model"])
            m.eval()
            amp = ck["config"]["training"].get("mixed_precision") == "bf16"
            predict_switch_prob(m, data, amp=amp)
            ts = []
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                predict_switch_prob(m, data, amp=amp)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            rows[-len(seeds)]["inference_s"] = float(np.median(ts))
            rows[-len(seeds)]["validation_voxels"] = int(data.n) if hasattr(data, "n") else None
    return pd.DataFrame(rows)


def figure(agg):
    """Primary point, full validation: mIoU per method, seeds as dots, mean as a bar-free tick (one axis)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(R7 / "tables" / "S7_all_runs_operating_points.csv")
    f = df[(df.subset == "full") & (df.point.isin(["primary", "none"]))]
    order = ["E0", "E1", "E2", "E2_Smooth", "E3"]
    (R7 / "figures").mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, ds in zip(axes, DATASETS_):
        q = f[f.dataset == ds]
        meths = [m for m in order if (q.method == m).any()]
        for i, m in enumerate(meths):
            v = q[q.method == m].mIoU.values * 100
            ax.scatter(np.full(len(v), i), v, s=22, color="#4a6fa5" if m in ("E3", "E2_Smooth") else "#888888",
                       zorder=3)
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color="#222222", lw=2, zorder=4)
        ax.set_xticks(range(len(meths)))
        ax.set_xticklabels(meths, fontsize=8)
        ax.set_title({"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}[ds], fontsize=10)
        ax.set_ylabel("validation mIoU (%)", fontsize=8)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("Validation mIoU at the primary point (dots: seeds, tick: mean)", fontsize=10)
    fig.tight_layout()
    fig.savefig(R7 / "figures" / "F7_01_validation_mIoU_primary.png", dpi=200)
    plt.close(fig)


def analyses(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(R7 / "tables" / "S7_all_runs_operating_points.csv")
    agg = aggregate(df)
    agg.to_csv(R7 / "tables" / "S7_aggregate_mean_sd.csv", index=False)
    ious = [c for c in df.columns if c.startswith("IoU_")]
    pc = df[(df.subset == "full")].groupby(["dataset", "method", "point"])[ious].mean().reset_index()
    pc.to_csv(R7 / "tables" / "S7_per_class_IoU_mean.csv", index=False)
    cov = coverage()
    cov.to_csv(R7 / "tables" / "S7_teacher_target_coverage.csv", index=False)
    eff = efficiency(device)
    eff.to_csv(R7 / "tables" / "S7_efficiency.csv", index=False)
    figure(agg)
    return agg, cov, eff


if __name__ == "__main__":
    main()
    analyses()
