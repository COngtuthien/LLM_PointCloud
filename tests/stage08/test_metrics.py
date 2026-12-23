"""Synthetic metric tests: confusion matrix, mIoU, OA, per-class, ignored labels, full-resolution reconstruction,
beneficial/harmful accounting, Oracle candidate restriction, tile bootstrap."""
from __future__ import annotations

import numpy as np

from src.stage08 import metrics as M
from src.stage08.aggregate import bootstrap_diff

NAMES = ["a", "b", "c"]


def _W(rows):
    return np.asarray(rows, np.int64)


def test_confusion_miou_oa_per_class():
    # 4 voxels; W[v, c] raw-label counts
    W = _W([[5, 0, 0], [1, 3, 0], [0, 0, 2], [0, 4, 0]])
    pred = np.array([0, 1, 2, 2])
    m, cm = M.full_metrics(W, pred, NAMES)
    exp = np.array([[5, 1, 0], [0, 3, 4], [0, 0, 2]])
    assert np.array_equal(cm, exp), cm
    assert abs(m["OA"] - 10 / 15) < 1e-12
    iou = [5 / 6, 3 / 8, 2 / 6]
    assert abs(m["mIoU"] - np.mean(iou)) < 1e-12
    pc = m["per_class"]
    assert pc["b"]["TP"] == 3 and pc["b"]["FN"] == 4 and pc["b"]["FP"] == 1 and pc["b"]["support"] == 7
    assert abs(pc["c"]["precision"] - 2 / 6) < 1e-12 and abs(pc["c"]["recall"] - 1.0) < 1e-12
    assert abs(m["mAcc"] - np.mean([5 / 6, 3 / 7, 1.0])) < 1e-12
    f1 = [2 * p * r / (p + r) for p, r in ((5 / 5, 5 / 6), (3 / 4, 3 / 7), (2 / 6, 1.0))]
    assert abs(m["macro_F1"] - np.mean(f1)) < 1e-12
    assert abs(m["weighted_F1"] - np.dot(f1, [6, 7, 2]) / 15) < 1e-12


def test_absent_class_conventions():
    W = _W([[3, 0, 0], [0, 2, 0]])
    m, _ = M.full_metrics(W, np.array([0, 1]), NAMES)          # class c absent and never predicted -> excluded
    assert m["n_classes_in_mIoU"] == 2 and abs(m["mIoU"] - 1.0) < 1e-12
    m2, _ = M.full_metrics(W, np.array([0, 2]), NAMES)         # c absent but predicted -> IoU 0 counted
    assert m2["n_classes_in_mIoU"] == 3 and m2["per_class"]["c"]["IoU"] == 0.0
    assert m2["classes_absent_from_ground_truth"] == ["c"]


def test_ignored_label_and_voxel_level():
    W = _W([[2, 0, 0], [0, 1, 0], [0, 0, 0]])                 # voxel 2 holds only ignored raw points
    sub = np.array([0, 1, 255], np.uint8)
    m, cm = M.full_metrics(W, np.array([0, 1, 2]), NAMES, sub)
    assert cm.sum() == 3 and m["voxel_level"]["n_voxels"] == 2
    assert abs(m["voxel_level"]["OA"] - 1.0) < 1e-12


def test_full_resolution_reconstruction_matches_pointwise():
    rng = np.random.default_rng(0)
    n_vox, n_raw, C = 50, 1000, 3
    r2s = rng.integers(0, n_vox, n_raw)
    lab = rng.integers(0, C, n_raw)
    lab[rng.random(n_raw) < 0.1] = 255
    ok = lab != 255
    W = np.zeros((n_vox, C), np.int64)
    np.add.at(W, (r2s[ok], lab[ok]), 1)
    pred_v = rng.integers(0, C, n_vox)
    _, cm = M.full_metrics(W, pred_v, NAMES)
    cm_pt = np.zeros((C, C), np.int64)
    np.add.at(cm_pt, (lab[ok], pred_v[r2s[ok]]), 1)
    assert np.array_equal(cm, cm_pt)


def test_beneficial_harmful_counts():
    W = _W([[1, 4, 0], [5, 1, 0], [0, 1, 3], [2, 0, 0]])
    top1 = np.array([0, 0, 2, 0])
    top2 = np.array([1, 1, 1, 1])
    final = np.array([1, 1, 2, 0])                            # voxels 0,1 switched
    s = M.refinement_stats(W, top1, top2, final)
    assert s["switched_voxels"] == 2
    assert s["beneficial_raw"] == 4 + 1 and s["harmful_raw"] == 1 + 5 and s["net_corrected_raw"] == -1
    assert s["wrong_to_wrong_raw"] == 0
    assert abs(s["switch_precision"] - 5 / 11) < 1e-12
    assert s["remaining_candidate_selection_errors_raw"] == (4 + 1 + 1 + 0) - 5
    pairs = M.pair_table(W, top1, top2, final, NAMES)
    ab = [p for p in pairs if p["top1"] == "a" and p["top2"] == "b"][0]
    assert ab["switched_voxels"] == 2 and ab["net_raw"] == -1


def test_oracle_restricted_to_candidates_and_selection():
    W = _W([[1, 4, 0], [5, 1, 0], [0, 0, 3], [0, 0, 7]])
    top1 = np.array([0, 0, 0, 1])
    top2 = np.array([1, 1, 1, 0])          # voxels 2,3: true label c is outside Top-2 -> never recoverable
    sel = np.array([True, True, True, False])
    o, pred = M.oracle(W, top1, top2, sel, NAMES)
    assert list(pred) == [1, 0, 0, 1]      # only voxel 0 switched (c2 > c1), voxel 3 outside selection
    assert o["voxel_oracle"]["switched_voxels"] == 1
    assert not np.any(pred == 2)
    ou, predu = M.oracle(W, top1, top2, None, NAMES)
    assert ou["voxel_oracle"]["switched_voxels"] == 1 and predu[3] == 1
    # raw-point oracle >= voxel oracle (counts every t1/t2-labelled point as correct inside the selection)
    assert o["rawpoint_oracle"]["OA"] >= o["voxel_oracle"]["OA"]


def test_topk_coverage():
    W = _W([[3, 1, 0], [0, 2, 2]])
    top3 = np.array([[0, 1, 2], [2, 0, 1]])
    c = M.top_k_coverage(W, top3)
    assert abs(c["top1_acc"] - 5 / 8) < 1e-12 and abs(c["top2_coverage"] - 6 / 8) < 1e-12
    assert abs(c["top3_coverage"] - 1.0) < 1e-12


def test_tiles_and_bootstrap():
    rng = np.random.default_rng(1)
    xyz = rng.uniform(0, 100, (500, 3))
    tid = M.tile_ids(xyz, 25.0)
    assert tid.max() + 1 == 16
    W = rng.integers(0, 3, (500, 3))
    p1 = W.argmax(1)
    p2 = rng.integers(0, 3, 500)
    T1 = M.tile_confusions(W, p1, tid, 3)[None]
    T2 = M.tile_confusions(W, p2, tid, 3)[None]
    _, cm1 = M.full_metrics(W, p1, NAMES)
    assert np.array_equal(T1[0].sum(0), cm1)
    a = bootstrap_diff(T1, T2, B=200)
    b = bootstrap_diff(T1, T2, B=200)
    assert a == b                                  # fixed seed -> deterministic
    assert a["diff_mIoU_pp"] > 0 and a["ci95_mIoU_pp"][0] <= a["diff_mIoU_pp"] <= a["ci95_mIoU_pp"][1]
    z = bootstrap_diff(T1, T1, B=50)
    assert z["diff_mIoU_pp"] == 0 and z["ci95_mIoU_pp"] == [0.0, 0.0]


def test_miou_excluding_same_cm():
    cm = np.array([[5, 1, 0], [0, 3, 4], [0, 0, 2]])
    assert abs(M.miou_excluding(cm, 1) - np.mean([5 / 6, 2 / 6])) < 1e-12
