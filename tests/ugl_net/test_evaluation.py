"""Evaluation: weighted confusion = raw-point confusion, ignored labels, refinement accounting, fast GPU metric."""
from __future__ import annotations

import numpy as np
import torch

from src.analysis.common import metrics_cm
from src.evaluation.metrics import confusion
from src.ugl_net.evaluation import FastMIoU, metrics_from_pred, refinement_metrics

NAMES = ["a", "b", "c"]


def _toy(seed=0, n=200):
    rng = np.random.default_rng(seed)
    raw_vox = rng.integers(0, n, 3000)
    raw_lab = rng.integers(0, 3, 3000)
    raw_lab[rng.random(3000) < 0.05] = 255
    W = np.zeros((n, 3), np.int64)
    ok = raw_lab != 255
    np.add.at(W, (raw_vox[ok], raw_lab[ok]), 1)
    return rng, raw_vox, raw_lab, W


def test_weighted_confusion_equals_raw_point_confusion():
    rng, rv, rl, W = _toy()
    pred = rng.integers(0, 3, len(W))
    met, cm = metrics_from_pred(W, pred, 3, NAMES)
    cm_raw = confusion(rl, pred[rv], 3)  # ignored raw labels excluded
    assert np.array_equal(cm, cm_raw)
    ref = metrics_cm(cm_raw)
    assert abs(met["mIoU"] - ref["mIoU"]) < 1e-12 and abs(met["OA"] - ref["OA"]) < 1e-12
    f = FastMIoU(W, torch.device("cpu"))
    mi, oa = f(torch.from_numpy(pred))
    assert abs(mi - ref["mIoU"]) < 1e-12 and abs(oa - ref["OA"]) < 1e-12


def test_refinement_accounting():
    W = np.array([[5, 0, 0], [1, 4, 0], [3, 1, 1], [0, 0, 2], [2, 2, 0]])
    t1 = np.array([0, 0, 1, 2, 0])
    t2 = np.array([1, 1, 0, 0, 1])
    final = np.array([0, 1, 0, 2, 1])  # switch voxels 1, 2, 4
    r = refinement_metrics(W, t1, t2, final, names=NAMES)
    # E0 errors: v0 0, v1 4, v2 4, v3 0, v4 2 -> 10 ; correct: 5+1+1+2+2 = 11
    assert r["E0_errors"] == 10 and r["E0_correct"] == 11
    assert r["corrected"] == 4 + 3 + 2 and r["corrupted"] == 1 + 1 + 2
    assert r["wrong_to_wrong"] == 1
    assert r["net_corrected_points"] == 5
    assert r["remaining_errors"] == 10 - 9 + 4
    met, cm = metrics_from_pred(W, final, 3, NAMES)
    assert cm.sum() - np.trace(cm) == r["remaining_errors"]
    assert abs(r["ECR"] - 0.9) < 1e-12 and abs(r["HCR"] - 4 / 11) < 1e-12
    assert r["per_class"]["b"]["corrected"] == 4 + 2 and r["per_class"]["a"]["corrupted"] == 1 + 2


def test_e0_comparison_zero_when_no_switch():
    rng, rv, rl, W = _toy(1)
    t1 = rng.integers(0, 3, len(W))
    t2 = (t1 + 1) % 3
    r = refinement_metrics(W, t1, t2, t1.copy(), names=NAMES)
    assert r["switched_voxels"] == 0 and r["corrected"] == 0 and r["corrupted"] == 0
    assert r["remaining_errors"] == r["E0_errors"]
