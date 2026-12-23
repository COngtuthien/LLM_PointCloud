"""Binary Top-2 candidate loss.

target = KEEP (0) if ground truth == original top-1, SWITCH (1) if ground truth == original top-2;
ground truth outside the top-2 candidates or ignored (255) -> masked (no binary target is invented).
Per-point weight = the existing training-split class weight (1/sqrt class frequency, normalised; computed by the
previous-work preprocessing on the TRAINING split only) of the ground-truth class, identical for E1 and E2.
Loss = sum_i w_i * BCEWithLogits(z_i, t_i) / sum_i w_i over unmasked points.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE = 255


def candidate_targets(labels: torch.Tensor, top1: torch.Tensor, top2: torch.Tensor):
    """Returns (target float {0,1}, valid bool). valid = label in {top1, top2} and not ignored."""
    lab = labels.long()
    keep = lab == top1.long()
    switch = lab == top2.long()
    valid = (keep | switch) & (lab != IGNORE)
    return switch.float(), valid


def candidate_loss(logit: torch.Tensor, labels, top1, top2, class_weights: torch.Tensor | None = None):
    t, valid = candidate_targets(labels, top1, top2)
    if class_weights is None:
        w = valid.float()
    else:
        w = torch.where(valid, class_weights[labels.long().clamp(max=len(class_weights) - 1)],
                        torch.zeros_like(t))
    bce = F.binary_cross_entropy_with_logits(logit.float(), t, reduction="none")
    denom = w.sum()
    loss = (bce * w).sum() / denom.clamp_min(1e-12)
    return loss, t, valid  # tensors (no host sync)
