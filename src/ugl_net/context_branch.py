"""Context Branch: standardised context descriptors (geometric + semantic, see context_features.py) -> 64-D.

Lightweight 2-layer MLP; the neighbourhood aggregation is done by the (fixed, label-free) context descriptors
themselves, so no second point-cloud backbone is introduced.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ContextBranch(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, out_dim: int = 64, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(inplace=True),
                                 nn.Dropout(dropout), nn.Linear(hidden, out_dim), nn.LayerNorm(out_dim),
                                 nn.ReLU(inplace=True))

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        return self.net(ctx)
