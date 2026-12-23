"""Stage 07B: DynamicCPARRefiner vs E2 (identity, init matching, RNG isolation, parity, ordering, buffers)."""
from __future__ import annotations

import numpy as np
import torch

from src.models.ugl_net import UGLNetRefiner
from src.ugl_net.cpar.dynamic_model import DynamicCPARRefiner
from src.ugl_net.cpar.model import CPARRefiner

C, D, G = 5, 12, 3
CG = [0, 0, 1, 1, 2, 2, 2, 3, 3, 0, 1, 3]


def _prior(kind):
    if kind == "zero":
        return np.zeros((C, C, G), np.float32)
    rng = np.random.default_rng(1 if kind == "a" else 2)
    P = rng.uniform(-1, 1, (C, C, G)).astype(np.float32)
    P = (P + P.transpose(1, 0, 2)) / 2
    P -= P.mean(-1, keepdims=True)
    P[np.arange(C), np.arange(C)] = 0
    return P


def _dyn(prior, seed=42):
    torch.manual_seed(seed)
    return DynamicCPARRefiner(C, D, CG, G, prior, seed=seed)


def _data(n=300):
    g = torch.Generator().manual_seed(3)
    t1 = torch.randint(0, C, (n,), generator=g)
    t2 = (t1 + torch.randint(1, C, (n,), generator=g)) % C
    return torch.randn(n, 128, generator=g), torch.randn(n, D, generator=g), t1, t2


def test_common_init_equals_e2_and_rng_untouched():
    torch.manual_seed(42)
    e2 = UGLNetRefiner(C, D)
    after_e2 = torch.rand(3)
    m = _dyn(_prior("zero"))
    after = torch.rand(3)
    com = m.common_state()
    assert set(com) == set(e2.state_dict()) and all(torch.equal(com[k], e2.state_dict()[k]) for k in com)
    assert torch.equal(after_e2, after), "modulator init must not consume the global RNG"


def test_identity_neutral_prior_exact():
    torch.manual_seed(42)
    e2 = UGLNetRefiner(C, D).eval()
    m = _dyn(_prior("zero")).eval()
    with torch.no_grad():
        for p in m.head.parameters():
            p.add_(0.01)
        for p in e2.head.parameters():
            p.add_(0.01)
        x = _data()
        assert float((m(*x) - e2(*x)).abs().max()) == 0.0


def test_variants_identical_except_prior():
    a, b, c = _dyn(_prior("zero")), _dyn(_prior("a")), _dyn(_prior("b"))
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    for k in sa:
        if k == "pair_prior":
            continue
        assert torch.equal(sa[k], sb[k]) and torch.equal(sa[k], sc[k]), k
    pa = sum(p.numel() for p in a.trainable_parameters())
    assert pa == sum(p.numel() for p in b.trainable_parameters()) == sum(p.numel() for p in c.trainable_parameters())


def test_prior_is_buffer_without_gradient():
    m = _dyn(_prior("a")).train()
    loss = m(*_data()).sum()
    loss.backward()
    assert "pair_prior" not in dict(m.named_parameters()) and m.pair_prior.grad is None


def test_unordered_prior_lookup_and_ordered_embeddings():
    m = _dyn(_prior("a")).eval()
    s, c, t1, t2 = _data(50)
    assert torch.equal(m.pair_prior[t1, t2], m.pair_prior[t2, t1]), "prior symmetric under class-order reversal"
    with torch.no_grad():
        for p in m.modulator.mod_head.parameters():
            p.normal_(0, 0.5)
        z12, z21 = m(s, c, t1, t2), m(s, c, t2, t1)
    assert not torch.allclose(z12, z21), "ordered embeddings keep the KEEP/SWITCH direction"


def test_initial_prior_strength_half_of_static():
    P = _prior("a")
    m = _dyn(P).eval()
    st = CPARRefiner(C, D, CG, G, P, seed=42).eval()
    s, c, t1, t2 = _data()
    with torch.no_grad():
        _, cn = m.normalize(s, c)
        t = m.terms(cn, t1, t2)
        w_static, _ = st.group_weights(t1, t2)
    dyn = (0.30 * t["semantic"]).abs().mean()
    stat = torch.log(w_static).abs().mean()
    assert torch.allclose(dyn, 0.5 * stat, atol=1e-6), "gate 0.5 halves the initial prior contribution"


def test_gate_override_diagnostic():
    m = _dyn(_prior("a")).eval()
    s, c, t1, t2 = _data(40)
    _, cn = m.normalize(s, c)
    m.gate_override = 1.0
    t = m.terms(cn, t1, t2)
    assert torch.equal(t["gate"], torch.ones_like(t["gate"]))
    m.gate_override = None
