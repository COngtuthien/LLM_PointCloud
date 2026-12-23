"""Candidate-aware Top-2 refinement head (KEEP original top-1 vs SWITCH to original top-2).

Input: fused vector [structural 128 | context 64] (= 192-D) plus a candidate conditioning vector made of learned
embeddings of the original top-1 and top-2 class identities (2 x emb_dim). Output: one logit z; P(SWITCH) =
sigmoid(z). The head can only choose between the two original candidates, never an unrelated class.

Conservative initialisation: the last layer has near-zero weights and bias `init_bias` (default -2.0, i.e.
P(SWITCH) ~= 0.12 < 0.5 for every point), so the untrained model reproduces the original prediction exactly.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Top2RefinementHead(nn.Module):
    def __init__(self, num_classes: int, in_dim: int = 192, emb_dim: int = 16, hidden=(256, 128),
                 dropout: float = 0.1, init_bias: float = -2.0, init_std: float = 1e-3):
        super().__init__()
        self.emb1 = nn.Embedding(num_classes, emb_dim)
        self.emb2 = nn.Embedding(num_classes, emb_dim)
        layers, last = [], in_dim + 2 * emb_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.LayerNorm(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            last = h
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(last, 1)
        nn.init.normal_(self.out.weight, std=init_std)
        nn.init.constant_(self.out.bias, init_bias)

    def forward(self, fused: torch.Tensor, top1: torch.Tensor, top2: torch.Tensor) -> torch.Tensor:
        x = torch.cat([fused, self.emb1(top1), self.emb2(top2)], -1)
        return self.out(self.mlp(x)).squeeze(-1)  # switch logit
