"""Class-pair-aware feature-group modulation (frozen operation, identical for E3-CPAR / E4-Rule / E4-LG-CPAR).

    a        = PairModulator([e1 | e2])               ordered candidate embeddings -> G logits (last layer zero-init)
    learned  = tanh(a) - mean_g tanh(a)
    log_w    = learned_coef * learned + prior_coef * prior[c1, c2]     (prior: frozen, symmetric, centred, |p| <= 1)
    w        = exp(log_w)                                               positive, in [e^-(0.35*2+0.30*2)...] bounds
    x_mod[:, j] = x_norm[:, j] * w[:, group(j)]      for modulated columns; unmodulated control columns: weight 1

At initialisation (a == 0) and with the neutral prior, w == 1 exactly, so the model computes E2 exactly.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PairModulator(nn.Module):
    def __init__(self, emb_dim: int, n_groups: int, hidden: int = 32):
        super().__init__()
        self.fc1 = nn.Linear(2 * emb_dim, hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden, n_groups)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, e1, e2):
        return self.fc2(self.act(self.fc1(torch.cat([e1, e2], -1))))


def group_log_weights(a: torch.Tensor, prior: torch.Tensor, learned_coef: float, prior_coef: float) -> torch.Tensor:
    learned = torch.tanh(a.float())
    learned = learned - learned.mean(-1, keepdim=True)
    return learned_coef * learned + prior_coef * prior.float()


def expand(weights: torch.Tensor, column_group: torch.Tensor) -> torch.Tensor:
    """(B, G) group weights -> (B, D) column weights; column_group == G marks unmodulated columns (weight 1)."""
    ones = torch.ones(weights.shape[0], 1, dtype=weights.dtype, device=weights.device)
    return torch.cat([weights, ones], 1).index_select(1, column_group)
