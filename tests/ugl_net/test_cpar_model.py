"""Stage 07 Revised: CPARRefiner vs E2 (identity, init matching, parameter parity, buffers, order behaviour)."""
from __future__ import annotations

import numpy as np
import torch

from src.models.ugl_net import UGLNetRefiner
from src.ugl_net.cpar.model import CPARRefiner

C, D, G = 5, 12, 3
CG = [0, 0, 1, 1, 2, 2, 2, 3, 3, 0, 1, 3]


def _prior(kind):
    if kind == "zero":
        return np.zeros((C, C, G), np.float32)
    rng = np.random.default_rng(1)
    P = rng.uniform(-1, 1, (C, C, G)).astype(np.float32)
    P = (P + P.transpose(1, 0, 2)) / 2
    P -= P.mean(-1, keepdims=True)
    P[np.arange(C), np.arange(C)] = 0
    return P


def _cpar(prior, seed=42):
    torch.manual_seed(seed)
    return CPARRefiner(C, D, CG, G, prior, seed=seed)


def _data(n=300):
    g = torch.Generator().manual_seed(3)
    t1 = torch.randint(0, C, (n,), generator=g)
    t2 = (t1 + torch.randint(1, C, (n,), generator=g)) % C
    return torch.randn(n, 128, generator=g), torch.randn(n, D, generator=g), t1, t2


def test_common_init_equals_e2_and_rng_untouched():
    torch.manual_seed(42)
    e2 = UGLNetRefiner(C, D)
    after_e2 = torch.rand(3)
    m = _cpar(_prior("zero"))
    after_cpar = torch.rand(3)
    com = m.common_state()
    assert set(com) == set(e2.state_dict()) and all(torch.equal(com[k], e2.state_dict()[k]) for k in com)
    assert torch.equal(after_e2, after_cpar), "modulator init must not consume the global RNG"


def test_identity_neutral_prior():
    torch.manual_seed(42)
    e2 = UGLNetRefiner(C, D).eval()
    m = _cpar(_prior("zero")).eval()
    with torch.no_grad():
        for p in m.head.parameters():               # perturb common weights identically
            p.add_(0.01)
        for (k, p) in e2.head.named_parameters():
            p.add_(0.01)
        x = _data()
        assert float((m(*x) - e2(*x)).abs().max()) <= 1e-6


def test_parameter_parity_and_prior_not_trainable():
    a, b = _cpar(_prior("zero")), _cpar(_prior("rand"))
    na = sum(p.numel() for p in a.trainable_parameters())
    assert na == sum(p.numel() for p in b.trainable_parameters())
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters())), "only the prior buffer differs"
    assert "pair_prior" in dict(a.named_buffers()) and all(p is not a.pair_prior for p in a.parameters())
    x = _data()
    b.train()
    b(*x).sum().backward()
    assert b.pair_prior.grad is None and float(b.modulator.fc2.weight.grad.abs().sum()) > 0


def test_prior_symmetric_but_direction_kept():
    m = _cpar(_prior("rand"))
    t1, t2 = torch.tensor([1, 2]), torch.tensor([2, 1])
    assert torch.equal(m.pair_prior[t1, t2][0], m.pair_prior[t1, t2][1])
    with torch.no_grad():
        m.modulator.fc2.weight.normal_()
        w, _ = m.group_weights(t1, t2)
    assert not torch.allclose(w[0], w[1]), "ordered embeddings keep the KEEP/SWITCH direction"


def test_state_dict_roundtrip_and_shapes():
    m = _cpar(_prior("rand"))
    n = _cpar(_prior("zero"))
    n.load_state_dict(m.state_dict(), strict=True)
    assert torch.equal(n.pair_prior, m.pair_prior)
    try:
        CPARRefiner(C, D, CG, G, np.zeros((C, C, G + 1), np.float32), seed=1)
        raise AssertionError("bad prior shape accepted")
    except ValueError:
        pass
