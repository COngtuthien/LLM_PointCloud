"""Stage 05B: threshold rule, KEEP_ALL, gate masking, exact W-weighted confusion with mixed-label voxels,
correction accounting, spatial partition separation, teacher manifest alignment and payload ground-truth exclusion."""
from __future__ import annotations

import numpy as np

from src.analysis.common import confusion_w, metrics_cm
from src.ugl_net.calibration import Evaluator, make_partition, masks_from_partition, pareto_mask
from src.ugl_net.teacher_sample_preparation import (FORBIDDEN_PAYLOAD_KEYS, assign_roles, build_payload,
                                                    payload_violations, sqrt_allocation)
from src.ugl_net.uncertainty_gate import scene_ranks, select


class _VD:
    """Tiny synthetic validation split with mixed-label voxels."""

    def __init__(self, n=400, C=4, seed=0):
        rng = np.random.default_rng(seed)
        self.n, self.C = n, C
        self.names = [f"c{i}" for i in range(C)]
        self.W = rng.integers(0, 4, size=(n, C)).astype(np.int64)
        self.W[rng.random((n, C)) < 0.5] = 0                    # many mixed and some empty voxels
        p = rng.random((n, C))
        o = np.argsort(-p, 1)
        self.top1, self.top2 = o[:, 0].copy(), o[:, 1].copy()
        self.sub_labels = np.where(self.W.sum(1) > 0, self.W.argmax(1), 255).astype(np.uint8)
        self.n_tot = self.W.sum(1).astype(np.float64)
        ar = np.arange(n)
        self.c1 = self.W[ar, self.top1].astype(np.float64)
        self.c2 = self.W[ar, self.top2].astype(np.float64)
        self.offsets = np.array([0, 150, n])
        self.margin = rng.random(n)
        self.rank = scene_ranks(self.margin, self.offsets)
        self.sel = {b: select(self.rank, self.offsets, b) for b in (0.02, 0.05, 0.10)}
        self.sel["all"] = np.ones(n, bool)
        self.xyz = np.column_stack([rng.random(n) * 100, rng.random(n) * 10, rng.random(n)]).astype(np.float32)
        sub, _, _ = make_partition(self.xyz, self.offsets, 4, 1.0)
        self.masks = masks_from_partition(sub)
        self.part = sub


def _ev():
    vd = _VD()
    return vd, Evaluator(vd, vd.masks)


def test_threshold_rule_and_keep_all():
    vd, ev = _ev()
    score = np.random.default_rng(1).random(vd.n)
    r0, cm0 = ev.evaluate(np.zeros(vd.n, bool), "full", vd.sel["all"])
    assert np.array_equal(cm0, confusion_w(vd.W, vd.top1, vd.C))   # KEEP_ALL == E0
    assert r0["switched_voxels"] == 0 and r0["corrected"] == 0 and r0["corrupted"] == 0
    S = score >= 0.5
    final = np.where(S, vd.top2, vd.top1)
    _, cm = ev.evaluate(S, "full", vd.sel["all"])
    assert np.allclose(cm, confusion_w(vd.W, final, vd.C))
    # score exactly at the threshold switches under ">=" and not under ">"
    sc = np.full(vd.n, 0.5)
    assert ((sc >= 0.5) & vd.sel["all"]).all() and not (sc > 0.5).any()


def test_gate_masking_preserves_unselected():
    vd, ev = _ev()
    S = np.ones(vd.n, bool) & vd.sel[0.10]
    final = np.where(S, vd.top2, vd.top1)
    assert np.array_equal(final[~vd.sel[0.10]], vd.top1[~vd.sel[0.10]])
    _, cm = ev.evaluate(S, "full", vd.sel[0.10])
    assert np.allclose(cm, confusion_w(vd.W, final, vd.C))


def test_subset_confusion_and_mixed_labels():
    vd, ev = _ev()
    S = np.random.default_rng(2).random(vd.n) < 0.3
    final = np.where(S, vd.top2, vd.top1)
    for sub in ("calibration", "assessment"):
        m = vd.masks[sub]
        _, cm = ev.evaluate(S, sub)
        assert np.allclose(cm, confusion_w(vd.W[m], final[m], vd.C))
    # mixed voxel: 3 points of class 0, 2 of class 1, predicted 1 -> 2 correct, 3 wrong (not 5 wrong / 5 right)
    W = np.array([[3, 2, 0]])
    cm = confusion_w(W, np.array([1]), 3)
    assert cm[0, 1] == 3 and cm[1, 1] == 2 and metrics_cm(cm)["OA"] == 0.4


def test_correction_accounting():
    vd, ev = _ev()
    S = np.random.default_rng(3).random(vd.n) < 0.4
    r, cm = ev.evaluate(S, "full")
    final = np.where(S, vd.top2, vd.top1)
    ar = np.arange(vd.n)
    right0 = vd.W[ar, vd.top1].sum()
    right1 = vd.W[ar, final].sum()
    assert np.isclose(right1 - right0, r["corrected"] - r["corrupted"])        # net = C - H
    assert np.isclose(r["C2C"] + r["C2I"], r["E0_correct"]) and np.isclose(r["I2C"] + r["I2I"], r["E0_errors"])
    assert np.isclose(r["corrected"], vd.c2[S].sum()) and np.isclose(r["corrupted"], vd.c1[S].sum())
    sw_raw = vd.n_tot[S].sum()
    assert np.isclose(r["switch_precision"], vd.c2[S].sum() / sw_raw)
    r0, _ = ev.evaluate(np.zeros(vd.n, bool), "full")
    assert r0["switch_precision"] is None                                      # zero denominator reported as None


def test_spatial_partition_separation_and_determinism():
    rng = np.random.default_rng(5)
    xyz = np.column_stack([rng.random(20000) * 120, rng.random(20000) * 20, rng.random(20000)])
    off = np.array([0, 20000])
    s1, k1, _ = make_partition(xyz, off, 6, 1.0)
    s2, _, _ = make_partition(xyz.copy(), off, 6, 1.0)
    assert np.array_equal(s1, s2)
    a, b = xyz[s1 == 0, :2], xyz[s1 == 1, :2]
    from scipy.spatial import cKDTree
    assert cKDTree(a).query(b)[0].min() >= 2.0 - 1e-6                         # 2 x 1 m buffer
    share = (s1 == 0).sum() / max((s1 >= 0).sum(), 1)
    assert 0.4 < share < 0.6
    assert set(np.unique(k1[s1 == 0]) % 2) == {0} and set(np.unique(k1[s1 == 1]) % 2) == {1}


def test_stable_teacher_selection_and_roles():
    keys = np.array([[0, i, j] for i in range(10) for j in range(10)])
    fr = {"prompt_development": 0.1, "pilot_assessment": 0.2, "teacher_generation": 0.7}
    r1, r2 = assign_roles(keys, fr, 7), assign_roles(keys, fr, 7)
    assert np.array_equal(r1, r2) and np.bincount(r1, minlength=3).tolist() == [10, 20, 70]
    al = sqrt_allocation({"a": 100, "b": 4, "c": 1}, 10)
    assert sum(al.values()) == 10 and al["c"] <= 1 and al["b"] <= 4 and al["a"] >= al["b"]


def test_payload_excludes_ground_truth_and_paths():
    from src.ugl_net.context_features import feature_names
    names = ["Road", "Road_marking", "Natural"]
    g, s = feature_names(3, names)
    fidx = {n: i for i, n in enumerate(g + s)}
    row = np.random.default_rng(0).random(len(fidx))
    P = build_payload(row, fidx, names, 0, 1, 2, np.array([0.5, 0.4, 0.1]), 0.1, 0.7, "sabc")
    assert payload_violations(P) == []
    flat = str(P).lower()
    for k in ("ground_truth", "label", "scene", "xyz", "correct", "/media", "sub_index"):
        assert k not in flat
    assert set(P["candidates"].values()) == {"Road", "Road_marking"}
    assert payload_violations({**P, "ground_truth": "Road"}) == ["ground_truth"]
    assert payload_violations({**P, "note": "/media/x"}) != []
    assert "ground_truth" in FORBIDDEN_PAYLOAD_KEYS


def test_candidate_manifest_alignment():
    """Payload and evaluation manifests written by the pipeline share ids in the same order and the payload never
    carries ground truth (runs only after the Stage 05B teacher step)."""
    import json
    from tests.ugl_net._util import skip
    from src.ugl_net.calibration import OUT_B
    for ds in ("Toronto3D", "ParisLille3D"):
        d = OUT_B / "teacher_candidates" / ds
        if not (d / "payload_candidates.jsonl").exists():
            skip("teacher candidates not prepared yet")
        P = [json.loads(x) for x in open(d / "payload_candidates.jsonl")]
        E = [json.loads(x) for x in open(d / "evaluation_manifest_PRIVATE.jsonl")]
        assert [p["sample_id"] for p in P] == [e["sample_id"] for e in E]
        assert len({p["sample_id"] for p in P}) == len(P)
        assert all(payload_violations(p) == [] for p in P)
        assert all(e["pair"] == f"{p['candidates']['top1']}->{p['candidates']['top2']}" for p, e in zip(P, E))


def test_pareto_mask():
    import pandas as pd
    df = pd.DataFrame({"mIoU_mean": [1, 2, 2, 0], "OA_mean": [1, 1, 2, 0], "HCR_mean": [0, 0, 0, 1],
                       "budget_f": [0.05] * 4})
    assert pareto_mask(df).tolist() == [False, False, True, False]
