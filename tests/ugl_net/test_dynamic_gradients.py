"""Stage 07B: gradient flow (modulation head first, gate + encoder after the modulation becomes non-zero)."""
from __future__ import annotations

import numpy as np
import torch

from src.ugl_net.cpar.dynamic_model import DynamicCPARRefiner
from src.ugl_net.losses import candidate_loss

C, D, G = 5, 12, 3
CG = [0, 0, 1, 1, 2, 2, 2, 3, 3, 0, 1, 3]


def _data(n=2048):
    g = torch.Generator().manual_seed(5)
    t1 = torch.randint(0, C, (n,), generator=g)
    t2 = (t1 + torch.randint(1, C, (n,), generator=g)) % C
    x = torch.randn(n, D, generator=g)
    lab = torch.where(x[:, 0] > 0, t2, t1)          # target depends on the descriptor -> nontrivial signal
    return torch.randn(n, 128, generator=g), x, t1, t2, lab


def _grads(prior, steps=5):
    torch.manual_seed(42)
    m = DynamicCPARRefiner(C, D, CG, G, prior, seed=42).train()
    opt = torch.optim.AdamW(m.trainable_parameters(), lr=1e-2)
    s, x, t1, t2, lab = _data()
    out = []
    for _ in range(steps):
        opt.zero_grad()
        loss, _, _ = candidate_loss(m(s, x, t1, t2), lab, t1, t2)
        loss.backward()
        md = m.modulator
        out.append({k: float(getattr(md, k).weight.grad.abs().sum()) for k in ("mod_head", "gate_head", "enc1")})
        opt.step()
    return out


def test_neutral_gate_gradient_appears_after_first_step():
    g = _grads(np.zeros((C, C, G), np.float32))
    assert g[0]["mod_head"] > 0
    assert g[0]["gate_head"] == 0.0 and g[0]["enc1"] == 0.0, "expected: zero at the very first step (a == 0, P == 0)"
    assert g[-1]["gate_head"] > 0 and g[-1]["enc1"] > 0, "gate must not be structurally unused in the neutral control"


def test_nonzero_prior_gate_gradient_immediately():
    rng = np.random.default_rng(1)
    P = rng.uniform(-1, 1, (C, C, G)).astype(np.float32)
    P = (P + P.transpose(1, 0, 2)) / 2
    P -= P.mean(-1, keepdims=True)
    P[np.arange(C), np.arange(C)] = 0
    g = _grads(P, steps=2)
    assert g[0]["gate_head"] > 0


def test_bf16_forward_finite():
    torch.manual_seed(42)
    m = DynamicCPARRefiner(C, D, CG, G, np.zeros((C, C, G), np.float32), seed=42).eval()
    s, x, t1, t2, _ = _data(256)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        z = m(s, x, t1, t2)
    assert torch.isfinite(z.float()).all()
