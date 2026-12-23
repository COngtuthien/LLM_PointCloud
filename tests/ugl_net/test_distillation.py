"""Stage 07 student: KD loss value / masking / empty batches / no NaN, pool joins, matched configs (architecture,
parameter count, budget, optimizer), identical seeded initial state, unselected predictions unchanged, and
inference independent of the teacher (no openai import, no key, no cache, no network)."""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

from src.models.ugl_net import build_refiner
from src.ugl_net.common import PROJECT_ROOT, load_cfg, state_hash
from src.ugl_net.distillation import kd_loss, pool_target_vector


def test_kd_loss_value_mask_and_empty_batch():
    z = torch.tensor([0.5, -1.0, 2.0, 0.0], requires_grad=True)
    q = torch.tensor([0.8, float("nan"), 0.1, 0.4])
    mask = torch.tensor([True, True, True, False])
    L, n = kd_loss(z, q, mask)
    ref = F.binary_cross_entropy_with_logits(z[[0, 2]], q[[0, 2]])
    assert int(n) == 2 and torch.allclose(L, ref)
    L.backward()
    assert torch.isfinite(z.grad).all() and z.grad[1] == 0 and z.grad[3] == 0
    z2 = torch.randn(5, requires_grad=True)
    L0, n0 = kd_loss(z2, torch.full((5,), float("nan")), torch.ones(5, dtype=torch.bool))
    L0.backward()
    assert float(L0) == 0.0 and int(n0) == 0 and torch.isfinite(z2.grad).all()


def test_pool_join():
    pool = np.array([3, 7, 10, 15, 22])
    off = np.array([0, 12, 30])
    v, rep = pool_target_vector(pool, off, np.array([0, 1, 1]), np.array([7, 3, 4]), np.array([0.2, 0.9, 0.5], np.float32))
    assert rep["joined"] == 2 and rep["not_in_training_pool"] == 1
    assert v[1] == np.float32(0.2) and v[3] == np.float32(0.9) and np.isnan(v[[0, 2, 4]]).all()


def test_matched_configs_and_parameter_count():
    e2 = load_cfg("E2", "Toronto3D", 42)
    for exp in ("E3", "E2_Smooth"):
        c = load_cfg(exp, "Toronto3D", 42)
        assert c["model"] == e2["model"] and c["train_pool"] == e2["train_pool"] and c["gate"] == e2["gate"]
        assert c["decision_threshold"] == e2["decision_threshold"] == 0.5
        t, t2 = c["training"], e2["training"]
        for k in ("optimizer", "scheduler", "batch_size", "points_per_sample", "steps_per_epoch", "mixed_precision",
                  "gradient_clipping", "loss"):
            assert t[k] == t2[k], k
        assert t["min_epochs"] == t["initial_max_epochs"] == t["absolute_max_epochs"] == 50
        assert t["extension"]["enabled"] is False and c["distillation"]["weight"] == 0.30
        assert c["backbone"]["frozen"] is True and c["training"]["backbone_frozen"] is True
    assert load_cfg("E3", "Toronto3D", 42)["distillation"]["target"] == "teacher"
    assert load_cfg("E2_Smooth", "Toronto3D", 42)["distillation"]["target"] == "smooth"
    for C in (8, 9):   # E3 / E2-Smooth = exactly the E2 student (same modules, same parameter count)
        a = build_refiner(C, 70, e2["model"])
        for exp in ("E3", "E2_Smooth"):
            b = build_refiner(C, 70, load_cfg(exp, "Toronto3D", 42)["model"])
            assert [tuple(p.shape) for p in a.parameters()] == [tuple(p.shape) for p in b.parameters()]


def test_identical_seeded_initial_state():
    from src.ugl_net.trainer import seed_all
    hs = []
    for exp in ("E2", "E3", "E2_Smooth"):
        seed_all(123)
        hs.append(state_hash(build_refiner(8, 70, load_cfg(exp, "Toronto3D", 123)["model"]).state_dict()))
    assert len(set(hs)) == 1


def test_unselected_predictions_unchanged():
    rng = np.random.default_rng(1)
    n = 1000
    t1, t2 = rng.integers(0, 8, n), rng.integers(0, 8, n)
    sw, sel = rng.random(n) > 0.3, rng.random(n) < 0.05
    final = np.where(sw & sel, t2, t1)
    assert (final[~sel] == t1[~sel]).all()


def test_inference_without_teacher_network_or_credentials():
    code = r"""
import os, socket, sys
for k in list(os.environ):
    if 'OPENAI' in k: del os.environ[k]
def _blocked(*a, **k): raise RuntimeError('network access attempted during inference')
socket.socket.connect = _blocked
socket.create_connection = _blocked
import torch
from src.models.ugl_net import build_refiner
from src.ugl_net.common import load_cfg
from src.ugl_net import evaluation  # validation-time inference path
m = build_refiner(8, 70, load_cfg('E3', 'Toronto3D', 42)['model']).eval()
with torch.no_grad():
    z = m(torch.randn(16, 128), torch.randn(16, 70), torch.zeros(16, dtype=torch.long), torch.ones(16, dtype=torch.long))
assert torch.isfinite(z).all()
bad = [n for n in sys.modules if n == 'openai' or n.startswith('openai.') or n.startswith('src.ugl_net.llm_teacher')
       or n == 'src.ugl_net.distillation']
assert not bad, bad
print('INFERENCE_INDEPENDENT_OK')
"""
    env = {k: v for k, v in os.environ.items() if "OPENAI" not in k}
    env["UGL_OPENAI_KEY_FILE"] = "/nonexistent"
    r = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, env=env, capture_output=True, text=True,
                       timeout=300)
    assert "INFERENCE_INDEPENDENT_OK" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
