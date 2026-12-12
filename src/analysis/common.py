"""Shared helpers for the previous-work analysis (CPU only, read-only on training artifacts).

Full-resolution representation used everywhere
------------------------------------------------
Every exported prediction is defined on a 0.06 m voxel (sub-sampled point). All original (raw)
points of a voxel receive that voxel's prediction (raw_to_sub reprojection, exactly as in
Experiment.full_resolution_eval). Therefore every raw-point statistic can be computed exactly
from a per-voxel *raw-label count matrix* W[v, c] = number of labelled raw points of class c
inside voxel v (restricted to the raw points whose voxel belongs to the split). A raw-point metric
is then a W-weighted voxel metric; this is exact (not an approximation) and ~5x cheaper than
expanding to raw points.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.datasets.dataset_info import DATASETS, IGNORE, SPLIT_HELDOUT, SPLIT_VAL
from src.utils.common import PROJECT_ROOT, atomic_write_json, now  # noqa: F401

RUNS = [("Toronto3D", "RandLANet"), ("Toronto3D", "PointNet2_MSG"), ("Toronto3D", "DGCNN"),
        ("Toronto3D", "KPConv"), ("ParisLille3D", "RandLANet"), ("ParisLille3D", "PointNet2_MSG"),
        ("ParisLille3D", "DGCNN"), ("ParisLille3D", "KPConv")]
DATASETS_ = ["Toronto3D", "ParisLille3D"]
MODELS_ = ["RandLANet", "PointNet2_MSG", "DGCNN", "KPConv"]
MODEL_LABEL = {"RandLANet": "RandLA-Net", "PointNet2_MSG": "PointNet++ MSG", "DGCNN": "DGCNN",
               "KPConv": "KPConv (rigid)"}
DS_LABEL = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
SPLIT_CODE = {"validation": SPLIT_VAL, "heldout": SPLIT_HELDOUT}

OUT_ROOT = PROJECT_ROOT / "outputs/previous_work"
CACHE = PROJECT_ROOT / "outputs/analysis_cache"
RES = PROJECT_ROOT / "results"
ANA = RES / "analysis"


def exp_dir(ds, m) -> Path:
    return OUT_ROOT / ds / m


def class_names(ds):
    return DATASETS[ds]["class_names"]


def split_scenes(ds, split):
    spec = DATASETS[ds]
    return spec["heldout"] if split == "heldout" else spec["train_pool"]


def load_json(p):
    with open(p) as f:
        return json.load(f)


# ----------------------------------------------------------------------------- raw-count matrices

def voxel_counts(ds: str, split: str, scene: str) -> dict:
    """Per-voxel raw-label counts for the voxels of `split` in `scene` (cached on the HDD).

    Returns dict(index=sorted voxel ids of the split, W=(n, C) int32 raw-label counts,
    xyz=(n,3) float32 voxel barycentres (local coords), sub_labels=(n,) uint8 majority label,
    n_raw_split=int raw points in split (incl. ignored), n_raw_ignored=int)."""
    C = len(class_names(ds))
    cdir = CACHE / ds / split
    cdir.mkdir(parents=True, exist_ok=True)
    f = cdir / f"{scene}_counts.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files} | {"n_raw_split": int(z["meta"][0]), "n_raw_ignored": int(z["meta"][1])}
    root = PROJECT_ROOT / "datasets/processed" / ds / scene
    sp = np.load(root / "split.npy")
    code = SPLIT_CODE[split]
    index = np.flatnonzero(sp == code)
    pos = np.full(len(sp), -1, np.int64)
    pos[index] = np.arange(len(index))
    r2s = np.load(root / "raw_to_sub.npy", mmap_mode="r")
    rl = np.load(root / "raw_labels.npy", mmap_mode="r")
    W = np.zeros(len(index) * C, np.int64)
    n_split = n_ign = 0
    for s in range(0, len(r2s), 5_000_000):
        rs = np.asarray(r2s[s:s + 5_000_000])
        lab = np.asarray(rl[s:s + 5_000_000])
        p = pos[rs]
        m = p >= 0
        n_split += int(m.sum())
        lab = lab[m]
        p = p[m]
        ok = lab != IGNORE
        n_ign += int((~ok).sum())
        W += np.bincount(p[ok] * C + lab[ok].astype(np.int64), minlength=len(index) * C)
    W = W.reshape(len(index), C).astype(np.int32)
    xyz = np.load(root / "sub_xyz.npy", mmap_mode="r")[index].astype(np.float32)
    sl = np.load(root / "sub_labels.npy", mmap_mode="r")[index]
    np.savez(f, index=index, W=W, xyz=xyz, sub_labels=sl, meta=np.array([n_split, n_ign]))
    return {"index": index, "W": W, "xyz": xyz, "sub_labels": sl, "n_raw_split": n_split, "n_raw_ignored": n_ign}


# ----------------------------------------------------------------------------- predictions

def softmax_np(logits: np.ndarray, chunk=1_000_000) -> np.ndarray:
    out = np.empty(logits.shape, np.float32)
    for s in range(0, len(logits), chunk):
        z = logits[s:s + chunk].astype(np.float32)
        z = z - z.max(1, keepdims=True)
        np.exp(z, out=z)
        z /= z.sum(1, keepdims=True)
        out[s:s + chunk] = z
    return out


def load_run_split(ds, m, split="validation", with_logits=False, pred_dir=None):
    """Concatenate the exported per-scene predictions of one run/split with the raw-count matrices.

    Probabilities are recomputed from the exported fp16 logits (softmax in fp32). `pred_dir` overrides the
    prediction directory (e.g. Stage-03 inference-refinement exports; same file format + top3_idx ranking)."""
    d = Path(pred_dir) if pred_dir else exp_dir(ds, m) / "predictions" / split
    man = load_json(d / "manifest.json")
    parts = {k: [] for k in ("P", "W", "xyz", "scene", "sub_labels", "pred_saved", "sub_index")}
    logit_parts = []
    for si, scene in enumerate(man["files"]):
        vc = voxel_counts(ds, split, scene)
        idx = np.load(d / f"{scene}_sub_index.npy")
        if not np.array_equal(idx.astype(np.int64), vc["index"]):
            raise RuntimeError(f"{ds}/{m}/{split}/{scene}: sub_index differs from split voxels")
        lg = np.load(d / f"{scene}_logits.npy")
        parts["P"].append(softmax_np(lg))
        if with_logits:
            logit_parts.append(lg)
        parts["W"].append(vc["W"])
        parts["xyz"].append(vc["xyz"])
        parts["scene"].append(np.full(len(idx), si, np.int8))
        parts["sub_labels"].append(vc["sub_labels"])
        parts["pred_saved"].append(np.load(d / f"{scene}_pred.npy"))
        if pred_dir:
            parts.setdefault("top3_saved", []).append(np.load(d / f"{scene}_top3_idx.npy").astype(np.int64))
        parts["sub_index"].append(idx)
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["scenes"] = list(man["files"])
    if with_logits:
        out["logits"] = np.concatenate(logit_parts)
    return out


def derive(P: np.ndarray, W: np.ndarray, order=None) -> dict:
    """Uncertainty scores and weighted correctness for every voxel.

    `order` (n, 3): optional class ranking (e.g. from fp32 logits, the official evaluation convention, which
    avoids ties created by fp32 softmax saturation); default = ranking of P."""
    n, C = P.shape
    if order is None:
        order = np.argsort(-P, axis=1, kind="stable")[:, :3]
    ar = np.arange(n)
    p1, p2, p3 = P[ar, order[:, 0]], P[ar, order[:, 1]], P[ar, order[:, 2]]
    ent = -(P * np.log(np.clip(P, 1e-12, None))).sum(1)
    n_tot = W.sum(1).astype(np.int64)
    n_c1 = W[ar, order[:, 0]].astype(np.int64)
    n_c2 = W[ar, order[:, 1]].astype(np.int64)
    n_c3 = W[ar, order[:, 2]].astype(np.int64)
    return {"top3": order, "pred": order[:, 0], "conf": p1, "p2": p2, "p3": p3, "margin": p1 - p2,
            "entropy": ent, "nentropy": ent / np.log(C), "n_tot": n_tot, "n_cor": n_c1,
            "n_err": n_tot - n_c1, "n_rank2": n_c2, "n_rank3": n_c3}


def confusion_w(W: np.ndarray, pred: np.ndarray, C: int) -> np.ndarray:
    """Weighted confusion matrix cm[true, pred] from raw-count matrix and voxel predictions."""
    cm = np.zeros((C, C), np.int64)
    for c in range(C):
        cm[c] = np.bincount(pred, weights=W[:, c], minlength=C).astype(np.int64)
    return cm


def metrics_cm(cm: np.ndarray) -> dict:
    """Independent metric implementation (same conventions as src/evaluation/metrics.py)."""
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    gt, pr = cm.sum(1), cm.sum(0)
    union = gt + pr - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, tp / union, np.nan)
        rec = np.where(gt > 0, tp / gt, np.nan)
        prec = np.where(pr > 0, tp / pr, np.where(gt > 0, 0.0, np.nan))
        f1 = np.where((np.nan_to_num(prec) + np.nan_to_num(rec)) > 0,
                      2 * np.nan_to_num(prec) * np.nan_to_num(rec) / (np.nan_to_num(prec) + np.nan_to_num(rec)),
                      np.where(gt > 0, 0.0, np.nan))
    return {"OA": float(tp.sum() / cm.sum()), "mIoU": float(np.nanmean(iou)), "mAcc": float(np.nanmean(rec)),
            "macro_F1": float(np.nanmean(np.where(gt > 0, f1, np.nan))), "IoU": iou, "precision": prec,
            "recall": rec, "F1": f1, "support": gt, "n": float(cm.sum())}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, jsonable(obj))
