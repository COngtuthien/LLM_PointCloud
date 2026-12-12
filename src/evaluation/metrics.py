"""Consistent segmentation metrics for all baselines (ignore label excluded everywhere).

All metrics derive from a confusion matrix `cm[true, pred]` over labelled points:
  OA = trace / sum;  IoU_c = TP / (TP + FP + FN);  mIoU = mean over classes present in GT
  or predictions (classes with TP+FP+FN == 0 are reported as NaN and excluded from the mean);
  class accuracy (recall) = TP / (TP + FN); precision = TP / (TP + FP); F1 = 2PR / (P + R);
  mAcc / macro-F1 = mean over classes with ground-truth support.
Top-k accuracy = fraction of labelled points whose true class is among the k highest logits.
"""
from __future__ import annotations

import numpy as np
import torch

from src.datasets.dataset_info import IGNORE


def confusion(labels: np.ndarray, preds: np.ndarray, n: int) -> np.ndarray:
    m = labels != IGNORE
    return np.bincount(labels[m].astype(np.int64) * n + preds[m].astype(np.int64),
                       minlength=n * n).reshape(n, n)


def metrics_from_cm(cm: np.ndarray, class_names, topk_hits=None, n_eval=None) -> dict:
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    gt = cm.sum(1)
    pr = cm.sum(0)
    union = gt + pr - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, tp / union, np.nan)
        rec = np.where(gt > 0, tp / gt, np.nan)
        prec = np.where(pr > 0, tp / pr, np.where(gt > 0, 0.0, np.nan))
        f1 = np.where((np.nan_to_num(prec) + np.nan_to_num(rec)) > 0,
                      2 * np.nan_to_num(prec) * np.nan_to_num(rec) / (np.nan_to_num(prec) + np.nan_to_num(rec)),
                      np.where(gt > 0, 0.0, np.nan))
    total = cm.sum()
    out = {
        "OA": float(tp.sum() / total) if total > 0 else float("nan"),
        "mIoU": float(np.nanmean(iou)) if np.isfinite(iou).any() else float("nan"),
        "mAcc": float(np.nanmean(rec)) if np.isfinite(rec).any() else float("nan"),
        "macro_F1": float(np.nanmean(np.where(gt > 0, f1, np.nan))) if (gt > 0).any() else float("nan"),
        "n_points": int(total),
        "per_class": {c: {"IoU": _f(iou[i]), "precision": _f(prec[i]), "recall": _f(rec[i]),
                          "F1": _f(f1[i]), "support": int(gt[i]), "predicted": int(pr[i])}
                      for i, c in enumerate(class_names)},
    }
    if topk_hits is not None:
        for k, h in topk_hits.items():
            out[f"top{k}_acc"] = float(h / max(n_eval, 1))
    return out


def _f(x):
    return None if not np.isfinite(x) else float(x)


def topk_hits(labels: np.ndarray, topk_idx: np.ndarray, ks=(1, 2, 3)):
    m = labels != IGNORE
    lab = labels[m].astype(np.int64)
    tk = topk_idx[m]
    return {k: int((tk[:, :k] == lab[:, None]).any(1).sum()) for k in ks}, int(m.sum())


def uncertainty_from_logits(logits: torch.Tensor, k=3):
    """logits (n,C) float -> dict of top-k classes/probs, max prob, top-2 margin, entropy."""
    p = torch.softmax(logits.float(), -1)
    tp, ti = p.topk(k, -1)
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)
    return {"pred": ti[:, 0], "topk_idx": ti, "topk_prob": tp, "max_prob": tp[:, 0],
            "margin": tp[:, 0] - tp[:, 1], "entropy": ent}
