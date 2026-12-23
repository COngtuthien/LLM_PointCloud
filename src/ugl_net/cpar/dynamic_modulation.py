"""Stage 07B — sample-adaptive (dynamic) class-pair-aware feature-group modulation.

Frozen operation, identical for E5-Dynamic / E6-Dynamic-Rule / E6-Dynamic-LG (only the prior buffer differs):

    u        = [x_norm (all D z-scored context columns, incl. the 6 protected ones) | e1(top1) | e2(top2)]
    h        = SiLU(L2(SiLU(L1(u))))                                   shared dynamic encoder (64 -> 32)
    a        = mod_head(h)        (G logits; weight and bias zero-initialised)
    g        = sigmoid(gate_head(h))  (G gates in (0, 1); weight zero, bias logit(gate_init) -> g = 0.5 at init)
    learned  = g * tanh(a);           learned  -= mean_G(learned)
    semantic = g * prior[c1, c2];     semantic -= mean_G(semantic)
    log_w    = learned_coef * learned + prior_coef * semantic          (0.35 / 0.30, predeclared, never tuned)
    w        = exp(log_w)  ->  x_mod[:, j] = x_norm[:, j] * w[:, group(j)];  protected columns keep weight 1

The gate multiplies BOTH terms, so it is active in the neutral control (prior == 0). With a == 0 and a neutral prior,
w == 1 exactly and the model computes E2. |log_w| <= 0.35*2 + 0.30*2 = 1.3, i.e. w in [e^-1.3, e^1.3].
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class DynamicModulator(nn.Module):
    def __init__(self, ctx_dim: int, emb_dim: int, n_groups: int, hidden=(64, 32), gate_init: float = 0.5):
        super().__init__()
        h1, h2 = int(hidden[0]), int(hidden[1])
        self.enc1 = nn.Linear(ctx_dim + 2 * emb_dim, h1)
        self.enc2 = nn.Linear(h1, h2)
        self.act = nn.SiLU()
        self.mod_head = nn.Linear(h2, n_groups)
        self.gate_head = nn.Linear(h2, n_groups)
        nn.init.zeros_(self.mod_head.weight)
        nn.init.zeros_(self.mod_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, math.log(gate_init / (1.0 - gate_init)))

    def encode(self, x, e1, e2):
        return self.act(self.enc2(self.act(self.enc1(torch.cat([x, e1, e2], -1)))))

    def forward(self, x, e1, e2):
        h = self.encode(x, e1, e2)
        return self.mod_head(h), torch.sigmoid(self.gate_head(h).float())


def dynamic_log_weights(a, g, prior, learned_coef: float, prior_coef: float):
    """Returns (log_w, learned_centred, semantic_centred), all float32 (B, G)."""
    g = g.float()
    learned = g * torch.tanh(a.float())
    learned = learned - learned.mean(-1, keepdim=True)
    semantic = g * prior.float()
    semantic = semantic - semantic.mean(-1, keepdim=True)
    return learned_coef * learned + prior_coef * semantic, learned, semantic
