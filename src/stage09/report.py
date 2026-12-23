"""Stage 09 training report (called automatically by the controller when all runs are terminal; can also be run
manually: python -m src.stage09.report). Reads only Stage 09 training artifacts. Every metric is DEVELOPMENT
VALIDATION; nothing here is a held-out or test result and no comparison claim is made.

Writes results/stage09/: TRAINING_SUMMARY.csv, CHECKPOINT_MANIFEST.csv, STAGE09_FINAL_REPORT.md,
figures/S09_training_curves_<dataset>.png|pdf, figures/S09_curves_<run>.png, TRAINING_STATUS.json (final_status).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os

import numpy as np

from src.stage09.controller import MANIFEST, RES, STATUS, run_dir
from src.utils.common import PROJECT_ROOT, atomic_write_json, atomic_write_text, now, read_json

FIG = RES / "figures"
COLORS = {"PTv3": "#ee7fac", "LitePT": "#6a4ce2"}  # unused by the four previous baselines' palette slots


def _history(d):
    p = d / "training_history.csv"
    if not p.exists():
        return []
    with open(p) as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _f(x, nd=4):
    return "N/A" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _sha256_head(path, n=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(n))
    return h.hexdigest()[:16]


def collect():
    man = read_json(MANIFEST, {"runs": []})
    rows, ckrows = [], []
    for r in man["runs"]:
        d = run_dir(r["run"])
        st = read_json(d / "status.json", {})
        summ = read_json(d / "model_summary.json", {})
        val = read_json(d / "metrics/validation_metrics.json", {})
        env = read_json(d / "environment.json", {})
        h = _history(d)
        best = next((x for x in h if int(x["epoch"]) == st.get("best_epoch")), None)
        vf, vs = val.get("validation_full_resolution", {}), val.get("validation_subsampled", {})
        rows.append({
            "run_id": r["id"], "run_name": r["run_name"], "experiment": r["experiment"], "model": r["model"],
            "dataset": r["dataset"], "seed": r["seed"], "status": r["status"], "failure": r.get("failure", ""),
            "metric_scope": "DEVELOPMENT VALIDATION",
            "trainable_parameters": summ.get("trainable_parameters"), "total_parameters": summ.get("total_parameters"),
            "epochs_trained": st.get("epoch"), "max_epochs": st.get("max_epochs"),
            "best_epoch": st.get("best_epoch"), "best_val_mIoU_subsampled": st.get("best_val_mIoU"),
            "val_OA_subsampled_at_best_epoch": best["val_OA"] if best else None,
            "val_loss_at_best_epoch": best["val_loss"] if best else None,
            "final_val_mIoU_full_resolution": vf.get("mIoU"), "final_val_OA_full_resolution": vf.get("OA"),
            "final_val_mAcc_full_resolution": vf.get("mAcc"), "final_val_mIoU_subsampled": vs.get("mIoU"),
            "final_val_OA_subsampled": vs.get("OA"),
            "training_hours": (sum(x["epoch_seconds"] for x in h) / 3600) if h else None,
            "mean_epoch_seconds": (float(np.mean([x["epoch_seconds"] for x in h])) if h else None),
            "peak_gpu_mem_gb": max((x["gpu_peak_mem_gb"] for x in h), default=None),
            "optimizer_updates": h[-1]["optimizer_updates"] if h else None,
            "crash_retries": r["crash_retries"], "oom_reductions": r["oom_reductions"],
            "overrides": ";".join(r["overrides"]), "started": r["started"], "finished": r["finished"],
            "torch": env.get("torch"), "spconv": env.get("spconv"), "gpu": env.get("gpu"),
            "out_dir": r["out_dir"]})
        cdir = d / "checkpoints"
        if cdir.exists():
            for p in sorted(cdir.glob("*.pth")):
                role = {"best.pth": f"best development-validation mIoU (epoch {st.get('best_epoch')})",
                        "last.pth": f"latest resumable (epoch {st.get('epoch')})",
                        "final.pth": f"final epoch {st.get('epoch')} (hard link of last.pth at training end)"}.get(
                    p.name, f"periodic snapshot (epoch {p.stem.split('_')[-1].lstrip('0')})")
                ckrows.append({"run_name": r["run_name"], "file": p.name, "role": role,
                               "path": str(p.relative_to(PROJECT_ROOT)), "bytes": p.stat().st_size,
                               "inode": p.stat().st_ino, "mtime": p.stat().st_mtime,
                               "sha256_first_MiB": _sha256_head(p),
                               "selected_by": "development validation only" if p.name == "best.pth" else ""})
    return man, rows, ckrows


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        atomic_write_text(path, "")
        return
    keys = list(rows[0].keys())
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def figures(man):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e7e7e7", "grid.linewidth": 0.6, "lines.linewidth": 1.5,
                         "savefig.dpi": 300, "figure.constrained_layout.use": True})
    FIG.mkdir(parents=True, exist_ok=True)
    out = []
    for ds in ("Toronto3D", "ParisLille3D"):
        runs = [r for r in man["runs"] if r["dataset"] == ds]
        fig, ax = plt.subplots(1, 3, figsize=(10, 3))
        any_h = False
        for r in runs:
            h = _history(run_dir(r["run"]))
            if not h:
                continue
            any_h = True
            e = [x["epoch"] for x in h]
            c = COLORS.get(r["model"], "#9c9c9c")
            mk = "o" if r["model"] == "PTv3" else "s"
            ax[0].plot(e, [x["train_loss"] for x in h], color=c, label=f"{r['experiment']} train")
            ax[0].plot(e, [x["val_loss"] for x in h], color=c, ls="--", label=f"{r['experiment']} val")
            ax[1].plot(e, [x["val_mIoU"] for x in h], color=c, label=r["experiment"])
            ax[2].plot(e, [x["val_OA"] for x in h], color=c, label=r["experiment"])
            st = read_json(run_dir(r["run"]) / "status.json", {})
            if st.get("best_epoch", -1) > 0:
                ax[1].plot([st["best_epoch"]], [st["best_val_mIoU"]], marker=mk, color=c, ms=6, ls="none")
        if not any_h:
            plt.close(fig)
            continue
        ax[0].set_title(f"{ds}: weighted CE loss"); ax[0].set_xlabel("epoch")
        ax[1].set_title(f"{ds}: DEV-VALIDATION mIoU (marker = best)"); ax[1].set_xlabel("epoch")
        ax[2].set_title(f"{ds}: DEV-VALIDATION OA"); ax[2].set_xlabel("epoch")
        for a in ax:
            a.legend(frameon=False)
        name = f"S09_training_curves_{ds}"
        fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
        fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        out.append(f"figures/{name}.png")
    return out


STATIC = """
## Architecture and protocol notes (summary; details in IMPLEMENTATION_REPORT.md)

- **ptv3_approx** - official architecture adapted to the project: Pointcept PT-v3m1 (CVPR 2024), outdoor base
  configuration (46.15 M parameters; 4 serialization orders z / z-trans / Hilbert / Hilbert-trans, patch 1024,
  xCPE, serialized pooling, U-Net decoder with depth 2 per stage). Simplifications: FlashAttention replaced by
  PyTorch SDPA (same block-diagonal patch attention); in_channels 3 (XYZ only); linear segmentation head
  (Pointcept DefaultSegmentorV2); no Lovasz loss.
- **litept_approx** - official architecture adapted to the project: LitePT-S (CVPR 2026) standalone model
  (12.70 M parameters; conv-only stages 0-2, PointROPE attention stages 3-4, decoder without blocks).
  Simplifications: FlashAttention replaced by PyTorch SDPA; pure-PyTorch PointROPE (authors' fallback) with a
  bounded cos/sin cache; in_channels 3; linear head; no Lovasz loss.
- Engineering workaround (both): spconv submanifold convolutions always use spconv's training-mode kernel path
  (the inference-mode fp16 tuner of spconv 2.3.6 finds no kernel on sm_86); outputs are bit-identical in fp32.
- Shared protocol identical to the four previous baselines: datasets / splits / 0.06 m preprocessing / buffers,
  XYZ relative to the patch centre, augmentation, class-weighted CE (ignore 255), 500 steps per epoch, validation
  every epoch, min 50 / max 100 epochs (+ validation-only extension to 200), early stopping patience 20
  (min_delta 0.001), best checkpoint = max development-validation mIoU, seed 42, single run per model and dataset.
- Model-specific settings (official recipes, minimally adapted): AdamW lr 0.002 (0.0002 for "block" parameters),
  weight decay 0.005, per-epoch OneCycle (4 % cosine warm-up, cosine decay to lr/1000 at epoch 100), fp16 autocast
  + GradScaler, grid 0.05 m, KNN patch of 32,768 points, batch 4 (about 115k voxels per step), drop path 0.3.
- Differences to the previous baselines (by design, documented): optimizer / schedule / AMP mode follow each
  architecture's official recipe, as for the four previous baselines; patch size 32,768 (RandLA-Net 65,536,
  KPConv 16,384, PointNet++/DGCNN 16,384 with 4,096 sampled points); per-patch voxelization at 0.05 m
  (about 11-17 % of the input points share a voxel and copy its prediction).
"""


def generate():
    man, rows, ckrows = collect()
    _write_csv(RES / "TRAINING_SUMMARY.csv", rows)
    _write_csv(RES / "CHECKPOINT_MANIFEST.csv", ckrows)
    figs = []
    try:
        figs = figures(man)
    except Exception as e:  # pragma: no cover
        figs = [f"figure generation failed: {e}"]
    final = man.get("final_status") or "IN_PROGRESS"
    L = ["# Stage 09 - modern point-cloud baselines (PTv3, LitePT): training report", "",
         f"Generated {now()} by src/stage09/report.py (automatic, controller-side).", "",
         f"**Final training status: `{final}`**", "",
         "Scope: TRAINING ONLY. Every metric below is **DEVELOPMENT VALIDATION** (the validation part of the "
         "training pool, Toronto-3D L001/L003/L004 and Paris-Lille-3D Lille1_1/Lille1_2/Paris). No held-out "
         "(L002 / Lille2) or test data was loaded, no held-out metric exists, no evaluation stage was started, no "
         "LLM API was called. Single seed (42); not a statistically significant comparison and not an official "
         "benchmark score.", "", "## Runs", "",
         "| # | Run | Status | Params (trainable) | Epochs | Best epoch | Best dev-val mIoU (sub) | dev-val OA (sub) @best "
         "| Final dev-val mIoU / OA (full res.) | Train h | Peak GPU GB |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['run_id']} | {r['run_name']} | {r['status']}{' (' + r['failure'] + ')' if r['failure'] else ''} | "
                 f"{r['trainable_parameters']:,} | {r['epochs_trained']}/{r['max_epochs']} | {r['best_epoch']} | "
                 f"{_f(r['best_val_mIoU_subsampled'])} | {_f(r['val_OA_subsampled_at_best_epoch'])} | "
                 f"{_f(r['final_val_mIoU_full_resolution'])} / {_f(r['final_val_OA_full_resolution'])} | "
                 f"{_f(r['training_hours'], 2)} | {_f(r['peak_gpu_mem_gb'], 1)} |"
                 if r["trainable_parameters"] else
                 f"| {r['run_id']} | {r['run_name']} | {r['status']} | N/A - not started | | | | | | | |")
    L += ["", "## Effective configurations, checkpoints, logs", ""]
    for r, man_r in zip(rows, man["runs"]):
        d = run_dir(man_r["run"])
        st = read_json(d / "status.json", {})
        L += [f"### {r['run_name']} ({r['experiment']}, {r['model']}, {r['dataset']})", "",
              f"- Effective configuration: `{r['out_dir']}/config.yaml`; overrides: {r['overrides'] or 'none'}",
              f"- Stop reason: {st.get('stop_reason', 'N/A')}; started {r['started']}, finished {r['finished']}",
              f"- Checkpoints: `{r['out_dir']}/checkpoints/` (best.pth = epoch {r['best_epoch']}, selected on "
              "development validation only; last.pth; final.pth; epoch_XXX.pth every 50 epochs)",
              f"- Metrics: `{r['out_dir']}/metrics/` (validation_metrics.json, per_class_metrics.csv, "
              "confusion_matrix.csv/.npy, validation_subsampled_*); history `training_history.csv`; log "
              "`training.log`, `train_stdout.log`; resources `resource_usage.csv`",
              f"- Crash retries {r['crash_retries']}, OOM reductions {r['oom_reductions']}; attempts: "
              f"{[(a['attempt'], a.get('exit_code'), 'resume' if a.get('resumed') else 'fresh') for a in man_r['attempts']]}",
              f"- Preserved failed attempts: {man_r['preserved_failed_attempts'] or 'none'}", ""]
        val = read_json(d / "metrics/validation_metrics.json", {})
        vf = val.get("validation_full_resolution", {})
        if vf.get("per_class"):
            L += ["| Class | dev-val IoU (full res.) |", "|---|---|"]
            L += [f"| {c} | {_f(v.get('IoU'))} |" for c, v in vf["per_class"].items()]
            L.append("")
    L += [STATIC, "## Errors and recovery actions", ""]
    ctl = PROJECT_ROOT / "research_logs/stage09/CONTROLLER.log"
    errs = [ln.strip() for ln in open(ctl)] if ctl.exists() else []
    errs = [e for e in errs if any(w in e for w in ("crash", "OOM", "FAILED", "failed", "halt", "busy", "retry"))]
    L += [f"- {e}" for e in errs[-30:]] or ["- none recorded by the controller"]
    L += ["", "## Figures", ""] + [f"- `{f}`" for f in figs]
    L += ["", "## Reproducibility", "",
          "- Code: src/stage09/ (models adapted from Pointcept commit 77f87abe and LitePT commit 436d0480, MIT); "
          "configs/stage09/*.yaml; controller src/stage09/controller.py; launcher scripts/run_stage09.sh.",
          "- Environment: environments/stage09-ptv3 (venv layered on the frozen lidar-pt24 env: Python 3.10, "
          f"torch {rows[0]['torch'] if rows else 'N/A'}, spconv-cu120 {rows[0]['spconv'] if rows else 'N/A'}, "
          "torch-scatter 2.1.2, addict 2.4.0); see ENVIRONMENT_REPORT.md.",
          "- Data: datasets/processed/<dataset>/ (read-only, unchanged); seed 42.",
          "- Next step (NOT started): a separate evaluation stage, see EVALUATION_HANDOVER.md."]
    atomic_write_text(RES / "STAGE09_FINAL_REPORT.md", "\n".join(L) + "\n")
    st = read_json(STATUS, {})
    st.update(final_status=man.get("final_status"), report="results/stage09/STAGE09_FINAL_REPORT.md",
              report_generated=now())
    atomic_write_json(STATUS, st)
    return final


if __name__ == "__main__":
    print(generate())
