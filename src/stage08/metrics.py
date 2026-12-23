"""Stage 08 metric definitions (one implementation for every model).

Raw-point (primary, full resolution): every labelled raw point inherits the prediction of its 0.06 m voxel through the
saved raw_to_sub mapping; with W[v, c] = number of labelled raw points of class c in voxel v (ignored label 255
excluded), the raw-point confusion matrix is cm[t, p] = sum_{v: pred(v)=p} W[v, t]  (exact, src.analysis.common).
Mixed-label voxels are therefore counted point by point. Voxel level (secondary): voxel majority label (sub_labels,
255 ignored) vs voxel prediction. Metric conventions = src.analysis.common.metrics_cm (historical):
  IoU_c = TP/(TP+FP+FN), NaN if the class is neither present nor predicted; mIoU = nanmean over classes.
  A class absent from the ground truth but predicted gets IoU 0 (counted); classes absent and never predicted are
  excluded - the per-scene support table reports where this happens.
  mAcc = mean recall over classes present; macro_F1 = mean F1 over classes present; macro precision = mean precision
  over classes present (0 if never predicted); weighted_F1 = support-weighted F1.
Refinement accounting (raw-point, per switched voxel S = final != top1):
  beneficial (corrected) = sum_S W[v, t2]   harmful (corrupted) = sum_S W[v, t1]   wrong_to_wrong = rest of S
  net corrected raw points = beneficial - harmful
  switch precision = beneficial / labelled raw points in switched voxels
  switch coverage  = beneficial / sum_v W[v, t2]   (all raw points recoverable by a Top-2 switch)
  remaining candidate-selection errors = sum_v W[v, t2] - beneficial  (points whose label is the unchosen Top-2)
  errors outside Top-2 = sum_v (n_tot - W[v,t1] - W[v,t2])          (unrecoverable by any Top-2 decision)
"""
from __future__ import annotations

import numpy as np

from src.analysis.common import confusion_w, metrics_cm

TILE_M = 25.0


def full_metrics(W, pred, names, sub_labels=None):
    C = len(names)
    cm = confusion_w(W, pred, C)
    m = metrics_cm(cm)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    sup = cm.sum(1).astype(np.float64)
    present = sup > 0
    f1 = np.nan_to_num(m["F1"])
    out = {"mIoU": m["mIoU"], "OA": m["OA"], "mAcc": m["mAcc"], "macro_F1": m["macro_F1"],
           "macro_precision": float(np.mean(np.nan_to_num(m["precision"])[present])),
           "macro_recall": m["mAcc"], "weighted_F1": float((f1 * sup)[present].sum() / sup[present].sum()),
           "n_points": float(cm.sum()), "n_classes_in_mIoU": int(np.isfinite(m["IoU"]).sum()),
           "classes_absent_from_ground_truth": [names[i] for i in range(C) if not present[i]],
           "per_class": {n: {"IoU": m["IoU"][i], "precision": m["precision"][i], "recall": m["recall"][i],
                             "F1": m["F1"][i], "TP": tp[i], "FP": fp[i], "FN": fn[i], "support": sup[i]}
                         for i, n in enumerate(names)}}
    if sub_labels is not None:
        lab = sub_labels.astype(np.int64)
        ok = lab != 255
        cmv = np.bincount(lab[ok] * C + pred[ok].astype(np.int64), minlength=C * C).reshape(C, C)
        mv = metrics_cm(cmv)
        out["voxel_level"] = {"mIoU": mv["mIoU"], "OA": mv["OA"], "mAcc": mv["mAcc"], "macro_F1": mv["macro_F1"],
                              "n_voxels": float(cmv.sum()), "IoU": dict(zip(names, mv["IoU"]))}
    return out, cm


def miou_excluding(cm, exclude_idx):
    """Supplementary diagnostic: mean IoU of the remaining classes of the SAME confusion matrix."""
    m = metrics_cm(cm)
    iou = np.delete(m["IoU"], exclude_idx)
    return float(np.nanmean(iou))


def tile_ids(xyz, tile=TILE_M):
    """Compact ids of a fixed xy grid (label-independent, predeclared tile size)."""
    k = np.floor(xyz[:, :2] / tile).astype(np.int64)
    k -= k.min(0)
    key = k[:, 0] * (k[:, 1].max() + 1) + k[:, 1]
    _, inv = np.unique(key, return_inverse=True)
    return inv.ravel().astype(np.int64)


def tile_confusions(W, pred, tid, C):
    """(T, C, C) raw-point confusion per tile."""
    T = int(tid.max()) + 1
    out = np.zeros((T, C, C), np.int64)
    key = tid * C + pred.astype(np.int64)
    for c in range(C):
        out[:, c, :] = np.bincount(key, weights=W[:, c], minlength=T * C).reshape(T, C).astype(np.int64)
    return out


def miou_from_cms(cms):
    """cms (..., C, C) -> mIoU (...) with the historical nan convention."""
    tp = np.diagonal(cms, axis1=-2, axis2=-1).astype(np.float64)
    gt = cms.sum(-1)
    pr = cms.sum(-2)
    un = gt + pr - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(un > 0, tp / un, np.nan)
    return np.nanmean(iou, -1)


def oa_from_cms(cms):
    tp = np.diagonal(cms, axis1=-2, axis2=-1).sum(-1).astype(np.float64)
    return tp / cms.sum((-1, -2))


def refinement_stats(W, top1, top2, final, selected=None):
    ar = np.arange(len(W))
    n_tot = W.sum(1).astype(np.float64)
    c1 = W[ar, top1].astype(np.float64)
    c2 = W[ar, top2].astype(np.float64)
    S = final != top1
    ben, harm = float(c2[S].sum()), float(c1[S].sum())
    in_s = float(n_tot[S].sum())
    rec = float(c2.sum())
    out = {"switched_voxels": int(S.sum()), "switch_rate_voxels": float(S.mean()),
           "switch_rate_raw": in_s / float(n_tot.sum()),
           "beneficial_raw": ben, "harmful_raw": harm, "wrong_to_wrong_raw": in_s - ben - harm,
           "net_corrected_raw": ben - harm,
           "switch_precision": ben / in_s if in_s else None, "switch_coverage": ben / rec if rec else None,
           "remaining_candidate_selection_errors_raw": rec - ben,
           "errors_outside_top2_raw": float((n_tot - c1 - c2).sum()),
           "E0_errors_raw": float((n_tot - c1).sum())}
    if selected is not None:
        out.update(selected_voxels=int(selected.sum()), selected_voxel_fraction=float(selected.mean()),
                   switch_rate_among_selected=float(S[selected].mean()) if selected.any() else None)
    return out


def pair_table(W, top1, top2, final, names, selected=None):
    """Directed candidate pairs (top1 -> top2) of switched voxels (and of gated voxels when `selected` is given)."""
    ar = np.arange(len(W))
    C = len(names)
    n_tot = W.sum(1).astype(np.float64)
    c1 = W[ar, top1].astype(np.float64)
    c2 = W[ar, top2].astype(np.float64)
    S = final != top1
    key = top1.astype(np.int64) * C + top2.astype(np.int64)
    rows = []
    agg = lambda m, w: np.bincount(key[m], weights=w[m], minlength=C * C)  # noqa: E731
    sel = selected if selected is not None else np.ones(len(W), bool)
    nv_s = np.bincount(key[S], minlength=C * C)
    nv_g = np.bincount(key[sel], minlength=C * C)
    ben, harm, w2w = agg(S, c2), agg(S, c1), agg(S, n_tot - c1 - c2)
    g_c1, g_c2, g_tot = agg(sel, c1), agg(sel, c2), agg(sel, n_tot)
    for k in np.flatnonzero((nv_s > 0) | (nv_g > 0)):
        a, b = divmod(int(k), C)
        rows.append({"top1": names[a], "top2": names[b], "gated_voxels": int(nv_g[k]), "switched_voxels": int(nv_s[k]),
                     "gated_raw_top1_label": g_c1[k], "gated_raw_top2_label": g_c2[k],
                     "gated_raw_other_label": g_tot[k] - g_c1[k] - g_c2[k],
                     "beneficial_raw": ben[k], "harmful_raw": harm[k], "wrong_to_wrong_raw": w2w[k],
                     "net_raw": ben[k] - harm[k]})
    return rows


def oracle(W, top1, top2, selected, names):
    """Top-2 Oracle restricted to `selected` (None = unrestricted). Voxel-consistent Oracle: switch iff more of the
    voxel's labelled raw points carry the Top-2 label than the Top-1 label (Stage 05B definition). Raw-point Oracle
    (diagnostic, NOT implementable by one prediction per voxel): every raw point labelled t1 or t2 inside the selection
    is counted correct."""
    C = len(names)
    ar = np.arange(len(W))
    c1 = W[ar, top1].astype(np.int64)
    c2 = W[ar, top2].astype(np.int64)
    sel = np.ones(len(W), bool) if selected is None else selected
    Sv = sel & (c2 > c1)
    pred = np.where(Sv, top2, top1)
    mv, cm = full_metrics(W, pred, names)
    cmr = cm.copy()
    keep1 = sel & ~Sv
    sw = sel & Sv
    np.add.at(cmr, (top2[keep1], top1[keep1]), -c2[keep1])
    np.add.at(cmr, (top2[keep1], top2[keep1]), c2[keep1])
    np.add.at(cmr, (top1[sw], top2[sw]), -c1[sw])
    np.add.at(cmr, (top1[sw], top1[sw]), c1[sw])
    mr = metrics_cm(cmr)
    return {"voxel_oracle": {"mIoU": mv["mIoU"], "OA": mv["OA"], "mAcc": mv["mAcc"], "macro_F1": mv["macro_F1"],
                             "switched_voxels": int(Sv.sum()),
                             "IoU": {n: mv["per_class"][n]["IoU"] for n in names}},
            "rawpoint_oracle": {"mIoU": mr["mIoU"], "OA": mr["OA"], "mAcc": mr["mAcc"], "macro_F1": mr["macro_F1"],
                                "IoU": dict(zip(names, mr["IoU"]))}}, pred


def top_k_coverage(W, top3):
    ar = np.arange(len(W))
    n = W.sum(1).astype(np.float64)
    c = [W[ar, top3[:, k]].astype(np.float64) for k in range(top3.shape[1])]
    T = n.sum()
    return {"top1_acc": float(c[0].sum() / T), "top2_coverage": float((c[0] + c[1]).sum() / T),
            "top3_coverage": float(sum(c).sum() / T) if len(c) > 2 else None}
