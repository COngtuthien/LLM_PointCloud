"""Refinement targets, masking, loss stability, gradients and conservative initialisation."""
from __future__ import annotations

import torch

from src.models.ugl_net import UGLNetRefiner
from src.ugl_net.losses import candidate_loss, candidate_targets


def test_keep_switch_targets_and_masking():
    lab = torch.tensor([0, 1, 2, 255, 3])
    t1 = torch.tensor([0, 0, 0, 0, 3])
    t2 = torch.tensor([1, 1, 1, 1, 2])
    t, v = candidate_targets(lab, t1, t2)
    assert t.tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]
    assert v.tolist() == [True, True, False, False, True]  # outside top-2 and ignored are masked


def test_loss_finite_and_masked_points_have_no_effect():
    torch.manual_seed(0)
    z = torch.randn(6, requires_grad=True)
    lab = torch.tensor([0, 1, 5, 255, 2, 1])
    t1 = torch.tensor([0, 0, 0, 0, 2, 2])
    t2 = torch.tensor([1, 1, 1, 1, 1, 1])
    cw = torch.tensor([1.0, 2.0, 0.5, 1, 1, 3])
    loss, _, valid = candidate_loss(z, lab, t1, t2, cw)
    assert torch.isfinite(loss)
    loss.backward()
    assert z.grad[2] == 0 and z.grad[3] == 0 and (z.grad[valid] != 0).all()
    # all masked -> zero loss, no NaN
    l0, _, _ = candidate_loss(torch.zeros(2), torch.tensor([7, 255]), torch.tensor([0, 0]), torch.tensor([1, 1]))
    assert torch.isfinite(l0) and float(l0) == 0.0


def test_gradients_reach_trainable_modules_only():
    torch.manual_seed(0)
    m = UGLNetRefiner(8, 30)
    n = 512
    s, c = torch.randn(n, 128), torch.randn(n, 30)
    t1 = torch.randint(0, 8, (n,))
    t2 = (t1 + 1) % 8
    lab = torch.where(torch.rand(n) < 0.3, t2, t1)
    z = m(s, c, t1, t2)
    loss, _, _ = candidate_loss(z, lab, t1, t2)
    loss.backward()
    named = dict(m.named_parameters())
    assert all(p.grad is not None for p in named.values())
    assert all(not b.requires_grad for b in m.buffers())
    n_tr = sum(p.numel() for p in m.trainable_parameters())
    assert n_tr < 500_000, n_tr


def test_conservative_init_keeps_original_prediction():
    torch.manual_seed(1)
    m = UGLNetRefiner(9, 32).eval()
    with torch.no_grad():
        z = m(torch.randn(10000, 128) * 3, torch.randn(10000, 32) * 3, torch.randint(0, 9, (10000,)),
              torch.randint(0, 9, (10000,)))
    p = torch.sigmoid(z)
    assert (p < 0.5).all() and abs(float(p.mean()) - 0.119) < 0.02


def test_identical_init_for_same_seed():
    from src.ugl_net.common import state_hash
    torch.manual_seed(42)
    a = UGLNetRefiner(8, 30)
    torch.manual_seed(42)
    b = UGLNetRefiner(8, 30)
    torch.manual_seed(123)
    c = UGLNetRefiner(8, 30)
    assert state_hash(a.state_dict()) == state_hash(b.state_dict()) != state_hash(c.state_dict())
