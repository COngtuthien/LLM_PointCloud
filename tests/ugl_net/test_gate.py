"""Uncertainty gate: determinism, budget accounting, tie-breaking, nesting, unchanged unselected predictions."""
from __future__ import annotations

import numpy as np

from src.ugl_net.uncertainty_gate import apply_gate, budget_count, scene_ranks, select


def test_budget_counts_and_nesting():
    rng = np.random.default_rng(0)
    off = np.array([0, 1000, 1001, 5000])
    m = rng.random(5000).astype(np.float32)
    r = scene_ranks(m, off)
    s2, s5, s10 = (select(r, off, b) for b in (0.02, 0.05, 0.10))
    for s, b in ((s2, 0.02), (s5, 0.05), (s10, 0.10)):
        for a, e in zip(off[:-1], off[1:]):
            assert s[a:e].sum() == budget_count(e - a, b)
    assert budget_count(1, 0.02) == 1 and budget_count(1000, 0.05) == 50 and budget_count(100, 0.07) == 7
    assert np.all(s2 <= s5) and np.all(s5 <= s10)
    # selected are the lowest margins within each scene
    for a, e in zip(off[:-1], off[1:]):
        sel = s5[a:e]
        if sel.any() and (~sel).any():
            assert m[a:e][sel].max() <= m[a:e][~sel].min()


def test_deterministic_tie_breaking():
    off = np.array([0, 10])
    m = np.array([0.5, 0.1, 0.1, 0.1, 0.9, 0.1, 0.3, 0.3, 0.2, 0.0], np.float32)
    r1 = scene_ranks(m, off)
    r2 = scene_ranks(m.copy(), off)
    assert np.array_equal(r1, r2)
    # ties (0.1 at positions 1,2,3,5) ordered by position
    assert list(np.argsort(r1)[:5]) == [9, 1, 2, 3, 5]
    sel = select(r1, off, 0.3)  # 3 voxels
    assert list(np.flatnonzero(sel)) == [1, 2, 9]


def test_unselected_unchanged_and_no_forced_switch():
    t1 = np.array([0, 1, 2, 3])
    t2 = np.array([1, 2, 3, 0])
    sw = np.array([True, False, True, False])
    sel = np.array([False, True, True, True])
    out = apply_gate(t1, t2, sw, sel)
    assert list(out) == [0, 1, 3, 3]  # unselected keeps t1; selected but not switching keeps t1
    assert list(apply_gate(t1, t2, sw, None)) == [1, 1, 3, 3]
