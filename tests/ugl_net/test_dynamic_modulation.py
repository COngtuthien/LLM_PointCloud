"""Stage 07B: dynamic modulation operation (shapes, bounds, centring, gate semantics, sample dependence)."""
from __future__ import annotations

import math

import torch

from src.ugl_net.cpar.dynamic_modulation import DynamicModulator, dynamic_log_weights
from src.ugl_net.cpar.modulation import expand

D, E, G = 12, 16, 4


def _mod(perturb=False):
    torch.manual_seed(0)
    m = DynamicModulator(D, E, G, (64, 32), 0.5)
    if perturb:
        with torch.no_grad():
            m.mod_head.weight.normal_(0, 0.5)
            m.gate_head.weight.normal_(0, 0.5)
    return m


def _x(n=64):
    g = torch.Generator().manual_seed(1)
    return torch.randn(n, D, generator=g), torch.randn(n, E, generator=g), torch.randn(n, E, generator=g)


def test_shapes_and_initial_values():
    m = _mod()
    a, g = m(*_x())
    assert a.shape == (64, G) and g.shape == (64, G)
    assert float(a.abs().max()) == 0.0, "modulation head is zero-initialised"
    assert torch.allclose(g, torch.full_like(g, 0.5)), "gate initialised to sigmoid(0) = 0.5"


def test_parameter_count_is_compact():
    n = sum(p.numel() for p in _mod().parameters())
    assert n == (D + 2 * E) * 64 + 64 + 64 * 32 + 32 + 2 * (32 * G + G)
    assert n < 15000


def test_log_weights_centred_and_bounded():
    a = torch.randn(100, G) * 5
    g = torch.rand(100, G)
    p = torch.rand(100, G) * 2 - 1
    lw, learned, sem = dynamic_log_weights(a, g, p, 0.35, 0.30)
    assert torch.allclose(learned.mean(-1), torch.zeros(100), atol=1e-6)
    assert torch.allclose(sem.mean(-1), torch.zeros(100), atol=1e-6)
    assert float(lw.abs().max()) <= 0.35 * 2 + 0.30 * 2 + 1e-6
    assert torch.allclose(lw, 0.35 * learned + 0.30 * sem)


def test_neutral_zero_logits_give_unit_weights():
    lw, _, _ = dynamic_log_weights(torch.zeros(10, G), torch.full((10, G), 0.5), torch.zeros(10, G), 0.35, 0.30)
    assert torch.equal(torch.exp(lw), torch.ones(10, G))


def test_gate_scales_both_terms():
    a, p = torch.randn(5, G), torch.rand(5, G) - 0.5
    lw1, l1, s1 = dynamic_log_weights(a, torch.ones(5, G), p, 0.35, 0.30)
    lw0, l0, s0 = dynamic_log_weights(a, torch.zeros(5, G), p, 0.35, 0.30)
    assert float(lw0.abs().max()) == 0.0 and float(lw1.abs().max()) > 0
    lwh, lh, sh = dynamic_log_weights(a, torch.full((5, G), 0.5), p, 0.35, 0.30)
    assert torch.allclose(lh, 0.5 * l1, atol=1e-6) and torch.allclose(sh, 0.5 * s1, atol=1e-6)


def test_protected_columns_keep_weight_one():
    cg = torch.tensor([0, 1, 2, 3, G, G, 0, 1])
    w = torch.rand(7, G) + 0.5
    W = expand(w, cg)
    assert torch.equal(W[:, 4:6], torch.ones(7, 2))
    assert torch.equal(W[:, 0], w[:, 0]) and torch.equal(W[:, 7], w[:, 1])


def test_sample_dependence_same_pair():
    """Different voxel descriptors with the SAME ordered candidate pair produce different weights and gates."""
    m = _mod(perturb=True)
    x, e1, e2 = _x(32)
    e1 = e1[:1].expand(32, -1)
    e2 = e2[:1].expand(32, -1)
    a, g = m(x, e1, e2)
    lw, _, _ = dynamic_log_weights(a, g, torch.zeros(32, G), 0.35, 0.30)
    assert float(lw.std(0).mean()) > 0 and float(g.std(0).mean()) > 0


def test_gate_bounds_finite():
    m = _mod(perturb=True)
    x, e1, e2 = _x(256)
    _, g = m(x * 1e3, e1, e2)
    assert torch.isfinite(g).all() and float(g.min()) >= 0 and float(g.max()) <= 1
    assert math.isclose(float(torch.sigmoid(m.gate_head.bias.detach()).mean()), 0.5, abs_tol=1e-6)
