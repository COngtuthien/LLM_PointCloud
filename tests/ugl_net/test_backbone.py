"""Frozen Structural Branch: strict loading, unchanged logits, 128-D features, frozen params/BN, no gradients."""
from __future__ import annotations

import torch

from src.ugl_net.structural_branch import FrozenStructuralBranch, load_backbone
from tests.ugl_net._util import skip

DS = "Toronto3D"


def _model():
    try:
        return load_backbone(DS, "cpu")
    except FileNotFoundError:
        skip("backbone checkpoint not available on this machine")


def test_strict_load_and_logits_unchanged():
    _, m, info = _model()
    torch.manual_seed(0)
    x = {"xyz": torch.randn(2, 4096, 3) * 3}
    with torch.no_grad():
        a = m(x)
        b, f = m(x, return_features=True)
    assert torch.equal(a, b), "return_features changed the logits"
    assert a.shape == (2, 4096, 8) and f.shape == (2, 4096, 128)
    # logits must equal head(features)
    with torch.no_grad():
        h = m.head(f.transpose(1, 2)).transpose(1, 2)
    assert torch.allclose(h, a, atol=1e-5)
    assert info["n_params"] > 1_000_000


def test_frozen_parameters_bn_dropout():
    _, m, _ = _model()
    fb = FrozenStructuralBranch(m)
    assert all(not p.requires_grad for p in fb.parameters())
    fb.train()  # must stay in eval mode
    assert not fb.training and not m.training
    assert all(not mod.training for mod in m.modules())
    bn = [mod for mod in m.modules() if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))]
    before = [b.running_mean.clone() for b in bn]
    x = {"xyz": torch.randn(1, 4096, 3)}
    out1, _ = fb(x)
    out2, _ = fb(x)
    assert torch.equal(out1, out2), "dropout or stochastic layers active"
    assert all(torch.equal(a, b.running_mean) for a, b in zip(before, bn)), "BN running statistics changed"
    assert not out1.requires_grad


def test_no_backbone_gradients_in_optimizer():
    from src.models.ugl_net import UGLNetRefiner
    _, m, _ = _model()
    ref = UGLNetRefiner(8, 20)
    opt = torch.optim.AdamW(ref.trainable_parameters(), lr=1e-3)
    ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert not ids & {id(p) for p in m.parameters()}
    assert not any(p.requires_grad for p in m.parameters())
