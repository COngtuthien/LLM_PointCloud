"""Training infrastructure: lr schedule continuity, duplicate-run lock, deterministic sample stream, settings."""
from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from src.ugl_net.dataset import epoch_indices
from src.ugl_net.trainer import RunLock, RunLocked, lr_at, settings_for


def test_cosine_schedule_valid_for_extension():
    sc = {"horizon_epochs": 200, "min_lr": 1e-5}
    assert abs(lr_at(1, sc, 1e-3) - 1e-3) < 1e-12
    l100 = lr_at(101, sc, 1e-3)
    assert 0.45e-3 < l100 < 0.55e-3  # not zero at epoch 100
    assert lr_at(200, sc, 1e-3) > 1e-5 and lr_at(201, sc, 1e-3) >= 1e-5
    assert all(lr_at(e, sc, 1e-3) >= lr_at(e + 1, sc, 1e-3) for e in range(1, 200))


def test_duplicate_run_prevention():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / ".lock"
        with RunLock(p):
            try:
                with RunLock(p):
                    raise AssertionError("second lock acquired")
            except RunLocked:
                pass
        with RunLock(p):  # released
            pass


def test_sample_stream_deterministic():
    a = epoch_indices(42, 3, 1000, 5, 64)
    b = epoch_indices(42, 3, 1000, 5, 64)
    c = epoch_indices(42, 4, 1000, 5, 64)
    assert torch.equal(a, b) and not torch.equal(a, c) and int(a.max()) < 1000


def test_primary_settings():
    assert settings_for("E1")[0] == "all" and settings_for("E2")[0] == 0.05
