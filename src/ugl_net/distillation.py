"""E3 / E2-Smooth auxiliary soft-target loss and teacher-target joins (training only).

L_E3 = L_supervised (historical E2 weighted BCE, unchanged) + w * L_KD,
L_KD = mean over accepted teacher-cache hits in the batch of BCEWithLogits(z_i, q_i)   (unweighted; w = 0.30).
Empty KD batches give an exact, differentiable zero (no NaN). E2-Smooth uses the same mask with q_i replaced by the
GT-conditioned control target (llm_teacher.teacher_cache.smooth_targets).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def kd_loss(z: torch.Tensor, q: torch.Tensor, mask: torch.Tensor):
    """z: logits; q: soft targets (NaN where no target); mask: bool hits. Returns (loss, n_hits) without host sync."""
    m = mask & ~torch.isnan(q)
    qq = torch.where(m, q, torch.zeros_like(q)).float()
    bce = F.binary_cross_entropy_with_logits(z.float(), qq, reduction="none")
    n = m.float().sum()
    return (bce * m.float()).sum() / n.clamp_min(1.0), n


def pool_target_vector(pool_index: np.ndarray, offsets: np.ndarray, scene_id: np.ndarray, voxel_local: np.ndarray,
                       values: np.ndarray):
    """Teacher targets aligned to CachedSplit pool rows (NaN = no target). Returns (vector, join report)."""
    g = offsets[scene_id] + voxel_local
    pos = np.searchsorted(pool_index, g)
    pos_c = np.clip(pos, 0, len(pool_index) - 1)
    hit = pool_index[pos_c] == g
    vec = np.full(len(pool_index), np.nan, np.float32)
    vec[pos_c[hit]] = values[hit]
    rep = {"targets": int(len(g)), "joined": int(hit.sum()), "not_in_training_pool": int((~hit).sum()),
           "duplicate_rows": int(len(g[hit]) - len(np.unique(g[hit])))}
    return vec, rep
