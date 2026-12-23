"""Label-independent uncertainty gate (E2).

uncertainty score = margin = p_top1 - p_top2 of the frozen Structural Branch (fp32 probabilities of the R2 mean
logits); smaller = more ambiguous.

Selection unit: SCENE-WISE voxel budget. Within every scene of a split, voxels are ranked by ascending margin
with a stable sort (ties broken by ascending voxel position in the split = ascending sub_index), and the first
k_s(b) = ceil(b * n_s) voxels are selected for budget b. Budgets are therefore nested (2 % subset of 5 % subset of
10 %) and deterministic. Unselected voxels keep the original E0 class exactly. Selection does not force a label
change: a selected voxel may keep its original class.
"""
from __future__ import annotations

import math

import numpy as np

BUDGETS = (0.02, 0.05, 0.10)


def budget_count(n: int, b: float) -> int:
    return min(n, int(math.ceil(round(b * n, 9))))


def scene_ranks(margin: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """rank (int64) of every voxel inside its scene; 0 = most uncertain. offsets = scene boundaries."""
    rank = np.empty(len(margin), np.int64)
    for s, e in zip(offsets[:-1], offsets[1:]):
        o = np.argsort(margin[s:e], kind="stable")
        r = np.empty(e - s, np.int64)
        r[o] = np.arange(e - s)
        rank[s:e] = r
    return rank


def select(rank: np.ndarray, offsets: np.ndarray, budget: float) -> np.ndarray:
    mask = np.zeros(len(rank), bool)
    for s, e in zip(offsets[:-1], offsets[1:]):
        mask[s:e] = rank[s:e] < budget_count(int(e - s), budget)
    return mask


def apply_gate(top1: np.ndarray, top2: np.ndarray, switch: np.ndarray, selected) -> np.ndarray:
    """Final class: top2 where (selected and switch) else top1. selected=None means every voxel (E1)."""
    sw = switch if selected is None else (switch & selected)
    return np.where(sw, top2, top1)
