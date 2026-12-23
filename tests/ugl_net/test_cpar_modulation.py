"""Stage 07 Revised: modulation operation (identity at init, bounds, broadcasting, gradients)."""
from __future__ import annotations

import math

import torch

from src.ugl_net.cpar.modulation import PairModulator, expand, group_log_weights


def test_zero_init_identity_weights():
    m = PairModulator(16, 10)
    e1, e2 = torch.randn(50, 16), torch.randn(50, 16)
    a = m(e1, e2)
    assert torch.equal(a, torch.zeros_like(a))
    w = torch.exp(group_log_weights(a, torch.zeros(50, 10), 0.35, 0.30))
    assert torch.equal(w, torch.ones_like(w))


def test_bounds_and_centering():
    a = torch.randn(1000, 10) * 50
    p = torch.rand(1000, 10) * 2 - 1
    p = p - p.mean(-1, keepdim=True)
    p = p / p.abs().max(-1, keepdim=True).values.clamp_min(1)
    lw = group_log_weights(a, p, 0.35, 0.30)
    assert torch.all(torch.isfinite(lw)) and float(lw.abs().max()) <= 0.35 * 2 + 0.30 + 1e-5
    assert float(group_log_weights(a, torch.zeros_like(p), 0.35, 0.3).mean(-1).abs().max()) < 1e-5
    assert float(torch.exp(lw).min()) >= math.exp(-1.0) - 1e-6


def test_expand_broadcast_and_unmodulated():
    cg = torch.tensor([0, 0, 1, 2, 3, 3])          # 3 groups, value 3 = unmodulated
    w = torch.tensor([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])
    e = expand(w, cg)
    assert torch.equal(e, torch.tensor([[2, 2, 3, 4, 1, 1], [5, 5, 6, 7, 1, 1]], dtype=torch.float32))


def test_gradients_reach_modulator():
    m = PairModulator(4, 3)
    e1 = torch.randn(8, 4, requires_grad=True)
    e2 = torch.randn(8, 4)
    w = torch.exp(group_log_weights(m(e1, e2), torch.zeros(8, 3), 0.35, 0.3))
    (w * torch.randn(8, 3)).sum().backward()
    assert float(m.fc2.weight.grad.abs().sum()) > 0
