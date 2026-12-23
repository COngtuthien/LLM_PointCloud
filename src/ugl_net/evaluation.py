"""Stage 05 evaluation — exact full-resolution (raw-point) metrics from voxel predictions.

Every raw point inherits the prediction of its 0.06 m voxel (raw_to_sub), so all raw-point statistics are
W-weighted voxel statistics with W[v, c] = number of labelled raw points of class c in voxel v (ignored raw
points excluded), exactly as in the previous-work and Stage 03 analyses (src/analysis/common.py).
Voxel-level metrics use the voxel majority label (sub_labels; 255 ignored).

Refinement metric definitions (raw-point weighted unless prefixed voxel_):
  E0 errors          E   = sum_v (n_tot(v) - W[v, t1(v)])           (labelled raw points misclassified by E0)
  E0 correct         K   = sum_v W[v, t1(v)]
  switched set       S   = voxels whose final class = t2 (only possible when selected, for gated settings)
  corrected          = sum_{v in S} W[v, t2]          (E0 wrong -> refined right)
  corrupted          = sum_{v in S} W[v, t1]          (E0 right -> refined wrong)
  wrong_to_wrong     = sum_{v in S} (n_tot - W[v,t1] - W[v,t2])
  remaining_errors   = E - corrected + corrupted       (= errors of the refined prediction)
  ECR  (error correction rate)   = corrected / E
  HCR  (harmful correction rate) = corrupted / K
  harmful_share_of_switches      = corrupted / sum_{v in S} n_tot
  net_corrected_points           = corrected - corrupted
  errors_outside_top2_fraction   = sum_v (n_tot - W[v,t1] - W[v,t2]) / E   (unrecoverable by a Top-2 head)
  selected_voxel_fraction        = |selected| / |voxels in split|
  selected_raw_point_fraction    = sum_{selected} n_tot / sum n_tot       (labelled raw points)
  error_capture_rate(gate)       = sum_{selected} (n_tot - W[v,t1]) / E
  switch_rate_voxels             = |S| / |voxels|;  switch_rate_raw = sum_S n_tot / sum n_tot
"""
from __future__ import annotations

import csv
import time

import numpy as np
import torch

from src.analysis.common import confusion_w, metrics_cm
from src.analysis.uncertainty_analysis import calibration, weighted_auc_ap
from src.ugl_net.uncertainty_gate import BUDGETS, select


def metrics_from_pred(W, pred, C, names, sub_labels=None):
    cm = confusion_w(W, pred, C)
    m = metrics_cm(cm)
    out = {"mIoU": m["mIoU"], "OA": m["OA"], "mAcc": m["mAcc"], "macro_F1": m["macro_F1"],
           "per_class": {n: {"IoU": m["IoU"][i], "precision": m["precision"][i], "recall": m["recall"][i],
                             "F1": m["F1"][i], "support": m["support"][i]} for i, n in enumerate(names)},
           "n_points": m["n"]}
    if sub_labels is not None:
        lab = sub_labels.astype(np.int64)
        ok = lab != 255
        cmv = np.bincount(lab[ok] * C + pred[ok], minlength=C * C).reshape(C, C)
        mv = metrics_cm(cmv)
        out["voxel_level"] = {"mIoU": mv["mIoU"], "OA": mv["OA"], "mAcc": mv["mAcc"], "macro_F1": mv["macro_F1"],
                              "IoU": dict(zip(names, mv["IoU"]))}
    return out, cm


class FastMIoU:
    """GPU confusion for per-epoch validation (same definition as confusion_w)."""

    def __init__(self, W: np.ndarray, device):
        self.Wt = torch.from_numpy(W.T.astype(np.float64)).to(device)  # C, n
        self.C = W.shape[1]

    def __call__(self, pred: torch.Tensor):
        cm = torch.zeros(self.C, self.C, dtype=torch.float64, device=self.Wt.device)
        cm.index_add_(1, pred, self.Wt)
        tp = cm.diag()
        gt, pr = cm.sum(1), cm.sum(0)
        union = gt + pr - tp
        iou = torch.where(union > 0, tp / union.clamp_min(1e-12), torch.full_like(tp, float("nan")))
        return float(torch.nanmean(iou)), float(tp.sum() / cm.sum())


def refinement_metrics(W, top1, top2, final, selected=None, sub_labels=None, names=None):
    ar = np.arange(len(W))
    n_tot = W.sum(1).astype(np.float64)
    c1 = W[ar, top1].astype(np.float64)
    c2 = W[ar, top2].astype(np.float64)
    S = final != top1
    E = float((n_tot - c1).sum())
    K = float(c1.sum())
    T = float(n_tot.sum())
    corrected = float(c2[S].sum())
    corrupted = float(c1[S].sum())
    w2w = float((n_tot - c1 - c2)[S].sum())
    out = {"raw_points_labelled": T, "E0_errors": E, "E0_correct": K,
           "switched_voxels": int(S.sum()), "switch_rate_voxels": float(S.mean()),
           "switch_rate_raw": float(n_tot[S].sum() / T), "corrected": corrected, "corrupted": corrupted,
           "wrong_to_wrong": w2w, "remaining_errors": E - corrected + corrupted,
           "E0_errors_left_unswitched": float((n_tot - c1)[~S].sum()),
           "ECR": corrected / E if E else None, "HCR": corrupted / K if K else None,
           "harmful_share_of_switches": corrupted / float(n_tot[S].sum()) if S.any() else None,
           "net_corrected_points": corrected - corrupted,
           "errors_outside_top2_fraction": float((n_tot - c1 - c2).sum() / E) if E else None}
    if selected is not None:
        out.update(selected_voxels=int(selected.sum()), selected_voxel_fraction=float(selected.mean()),
                   selected_raw_point_fraction=float(n_tot[selected].sum() / T),
                   error_capture_rate=float((n_tot - c1)[selected].sum() / E) if E else None,
                   top2_recoverable_error_capture=float(c2[selected].sum() / c2.sum()) if c2.sum() else None,
                   switch_rate_among_selected_voxels=float(S[selected].mean()) if selected.any() else None)
    else:
        out.update(selected_voxels=int(len(W)), selected_voxel_fraction=1.0, selected_raw_point_fraction=1.0,
                   error_capture_rate=1.0, top2_recoverable_error_capture=1.0,
                   switch_rate_among_selected_voxels=float(S.mean()))
    if sub_labels is not None:
        lab = sub_labels.astype(np.int64)
        ok = lab != 255
        e0w = ok & (top1 != lab)
        out["voxel_level"] = {"E0_errors": int(e0w.sum()), "corrected": int((ok & S & (top2 == lab)).sum()),
                              "corrupted": int((ok & S & (top1 == lab)).sum()),
                              "errors_outside_top2_fraction": float((e0w & (top2 != lab)).sum() / max(e0w.sum(), 1))}
        v = out["voxel_level"]
        v["ECR"] = v["corrected"] / max(v["E0_errors"], 1)
        v["HCR"] = v["corrupted"] / max(int((ok & (top1 == lab)).sum()), 1)
    if names is not None:  # class-balanced view: per ground-truth class
        pc = {}
        for c, n in enumerate(names):
            Wc = W[:, c].astype(np.float64)
            err_c = float(Wc[top1 != c].sum())
            cor_c = float(Wc[S & (top2 == c)].sum())
            bad_c = float(Wc[S & (top1 == c)].sum())
            pc[n] = {"E0_errors": err_c, "corrected": cor_c, "corrupted": bad_c, "net": cor_c - bad_c,
                     "ECR": cor_c / err_c if err_c else None}
        out["per_class"] = pc
        valid = [v["ECR"] for v in pc.values() if v["ECR"] is not None]
        out["class_balanced_mean_ECR"] = float(np.mean(valid)) if valid else None
    return out


def structural_uncertainty(W, top3, P_top1, margin, entropy_norm, offsets, C):
    """E0 (Structural Branch) uncertainty metrics; independent of any refinement."""
    ar = np.arange(len(W))
    n_tot = W.sum(1).astype(np.float64)
    c = [W[ar, top3[:, k]].astype(np.float64) for k in range(3)]
    T = n_tot.sum()
    E = (n_tot - c[0]).sum()
    cal = calibration(P_top1, n_tot, c[0])
    auc = {k: weighted_auc_ap(s, n_tot - c[0], c[0])[0] for k, s in
           (("margin", -margin), ("confidence", -P_top1), ("entropy", entropy_norm))}
    out = {"top1_acc": float(c[0].sum() / T), "top2_acc": float((c[0] + c[1]).sum() / T),
           "top3_acc": float((c[0] + c[1] + c[2]).sum() / T), "error_rate": float(E / T),
           "conditional_top2_recovery": float(c[1].sum() / E), "conditional_top3_recovery": float((c[1] + c[2]).sum() / E),
           "error_detection_AUROC": auc, "ECE_15": cal["ECE"], "MCE_15": cal["MCE"]}
    rank = np.empty(len(W), np.int64)
    for s, e in zip(offsets[:-1], offsets[1:]):
        o = np.argsort(margin[s:e], kind="stable")
        rank[s + o] = np.arange(e - s)
    ecr = {}
    for b in BUDGETS:
        sel = select(rank, offsets, b)
        ecr[f"{b:.2f}"] = {"selected_voxel_fraction": float(sel.mean()),
                           "selected_raw_point_fraction": float(n_tot[sel].sum() / T),
                           "error_capture_rate": float((n_tot - c[0])[sel].sum() / E),
                           "top2_recoverable_error_capture": float(c[1][sel].sum() / c[1].sum()),
                           "error_rate_inside_selection": float((n_tot - c[0])[sel].sum() / max(n_tot[sel].sum(), 1))}
    out["gate"] = ecr
    return out


def head_auroc(W, top1, top2, prob, mask=None):
    """Raw-weighted AUROC of P(SWITCH) for separating SWITCH-correct (label=t2) from KEEP-correct (label=t1)."""
    ar = np.arange(len(W))
    pos = W[ar, top2].astype(np.float64)
    neg = W[ar, top1].astype(np.float64)
    if mask is not None:
        pos, neg, prob = pos[mask], neg[mask], prob[mask]
    if pos.sum() == 0 or neg.sum() == 0:
        return None
    return weighted_auc_ap(prob.astype(np.float64), pos, neg)[0]


@torch.no_grad()
def predict_switch_prob(model, data, batch=1_000_000, amp=True):
    """P(SWITCH) for every voxel of a CachedSplit; returns (prob np.float32, seconds)."""
    model.eval()
    dev = next(model.parameters()).device
    out = torch.empty(data.n, dtype=torch.float32, device=dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for a in range(0, data.n, batch):
        b = min(a + batch, data.n)
        xs = [x[a:b].to(dev, non_blocking=True) for x in (data.struct, data.ctx, data.top1, data.top2)]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            z = model(*xs)
        out[a:b] = torch.sigmoid(z.float())
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return out, time.perf_counter() - t


def write_cm(path, cm, names):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + list(names))
        for n, row in zip(names, cm):
            w.writerow([n] + [int(x) for x in row])


def write_per_class(path, met, names):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "IoU", "precision", "recall", "F1", "support_raw_points"])
        for n in names:
            p = met["per_class"][n]
            w.writerow([n] + [None if p[k] is None or not np.isfinite(p[k]) else round(float(p[k]), 6)
                              for k in ("IoU", "precision", "recall", "F1")] + [int(p["support"])])
