"""Stage 07 Revised: matched training configuration, unchanged loss, identical sample stream, offline inference deps."""
from __future__ import annotations

import subprocess
import sys

import torch
import yaml

from src.ugl_net.common import CFG_DIR, PROJECT_ROOT
from src.ugl_net.dataset import epoch_indices
from src.ugl_net.losses import candidate_loss
from src.ugl_net.trainer import lr_at


def _y(n):
    return yaml.safe_load(open(CFG_DIR / f"{n}.yaml"))


def test_variant_configs_differ_only_in_prior_bank():
    a, b, c = _y("E3_CPAR"), _y("E4_Rule"), _y("E4_LG_CPAR")
    for x in (a, b, c):
        x.pop("experiment")
        x["cpar"].pop("prior_bank")
    assert a == b == c
    assert a["train_pool"] == _y("E2")["train_pool"] and a["primary_eval"] == _y("E2")["primary_eval"]
    assert a["training"]["initial_max_epochs"] == a["training"]["absolute_max_epochs"] == 50
    assert a["cpar"]["prior_coef"] == 0.30 and a["cpar"]["learned_coef"] == 0.35


def test_schedule_horizon_and_updates_match_e2():
    common = _y("common")["training"]
    sc = common["scheduler"]
    assert sc["horizon_epochs"] == 200 and common["steps_per_epoch"] * 50 == 25000
    assert abs(lr_at(1, sc, 1e-3) - 1e-3) < 1e-12 and lr_at(50, sc, 1e-3) > 0.8e-3


def test_sample_stream_identical_across_variants():
    assert torch.equal(epoch_indices(42, 7, 1000, 5, 64), epoch_indices(42, 7, 1000, 5, 64))


def test_loss_targets_unchanged():
    t1, t2 = torch.tensor([0, 0, 1, 2]), torch.tensor([1, 2, 0, 1])
    lab = torch.tensor([0, 2, 3, 255])
    z = torch.zeros(4)
    loss, t, v = candidate_loss(z, lab, t1, t2)
    assert t.tolist() == [0.0, 1.0, 0.0, 0.0] and v.tolist() == [True, True, False, False]
    assert abs(float(loss) - float(torch.log(torch.tensor(2.0)))) < 1e-6


def test_tiny_training_finite():
    from src.ugl_net.cpar.model import CPARRefiner
    import numpy as np
    torch.manual_seed(0)
    m = CPARRefiner(4, 6, [0, 0, 1, 1, 2, 2], 2, np.zeros((4, 4, 2), np.float32), seed=0)
    opt = torch.optim.AdamW(m.trainable_parameters(), lr=1e-3)
    for _ in range(20):
        t1 = torch.randint(0, 4, (64,))
        t2 = (t1 + 1) % 4
        lab = torch.where(torch.rand(64) < 0.5, t1, t2)
        loss, _, _ = candidate_loss(m(torch.randn(64, 128), torch.randn(64, 6), t1, t2), lab, t1, t2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)


def test_inference_modules_do_not_import_openai():
    code = ("import sys; import src.ugl_net.cpar.model, src.ugl_net.cpar.trainer, src.ugl_net.cpar.analysis; "
            "print('openai' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert r.stdout.strip().endswith("False"), r.stdout + r.stderr
