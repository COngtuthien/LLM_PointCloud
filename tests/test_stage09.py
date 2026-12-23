"""Stage 09 unit tests (server, Stage 09 env): python -m pytest -q tests/test_stage09.py
No dataset, no held-out data; GPU tests are skipped when CUDA is unavailable."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.stage09.data import collate_sparse, voxelize
from src.stage09.experiment import RUNS, load_s09_config, lr_s09
from src.stage09.models.structure import varlen_attention
from src.utils.common import PROJECT_ROOT, load_yaml

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_configs_share_previous_protocol():
    base = load_yaml(PROJECT_ROOT / "configs/default.yaml")
    for run in RUNS:
        c = load_s09_config(run)
        assert c["seed"] == 42 and c["seed"] == base["seed"]
        assert c["train"] == base["train"] and c["augmentation"] == base["augmentation"]
        assert c["input"] == base["input"] and c["model_cfg"]["arch"]["in_channels"] == 3
        assert c["model_cfg"]["steps_per_epoch"] == 500
        assert c["dataset"] in ("Toronto3D", "ParisLille3D") and c["model"] in ("PTv3", "LitePT")
        assert c["export"] == {"splits": ["validation"]}
    assert {load_s09_config(r)["run_name"] for r in RUNS} == {
        "ptv3_toronto_seed42", "ptv3_paris_seed42", "litept_toronto_seed42", "litept_paris_seed42"}


def test_onecycle_epoch_schedule():
    o = {"lr": 0.002}
    s = {"name": "onecycle_epoch", "t_max": 100, "pct_start": 0.04, "div_factor": 10.0, "final_div_factor": 100.0}
    assert math.isclose(lr_s09(0, o, s), 0.0002)
    assert math.isclose(lr_s09(4, o, s), 0.002)
    assert math.isclose(lr_s09(100, o, s), 2e-6, rel_tol=1e-9)
    assert lr_s09(150, o, s) == lr_s09(100, o, s)  # constant after t_max (epoch extension)
    lrs = [lr_s09(e, o, s) for e in range(4, 101)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))


def test_voxelize_and_collate_mapping():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-3, 3, (5000, 3)).astype(np.float32)
    first, inv, grid = voxelize(xyz, 0.5)
    g_all = np.floor((xyz - xyz.min(0)) / 0.5).astype(np.int64)
    assert np.array_equal(g_all, grid[inv])                       # every point maps to its own voxel
    assert len(np.unique(grid, axis=0)) == len(first)             # unique voxels
    assert np.array_equal(inv[first], np.arange(len(first)))      # representative maps to itself
    items = [{"xyz": xyz, "labels": rng.integers(0, 5, 5000), "scene": 0, "pidx": np.arange(5000)},
             {"xyz": xyz[:3000] + 1, "labels": rng.integers(0, 5, 3000), "scene": 1, "pidx": np.arange(3000)}]
    b = collate_sparse(items, {"grid_size": 0.5})
    V = b["v_coord"].shape[0]
    assert b["v_offset"][-1] == V and b["v_inverse"].max() == V - 1 and b["lengths"] == [5000, 3000]
    assert torch.equal(b["v_coord"][b["v_inverse"][:5000][first]], torch.from_numpy(xyz[first]))


@pytest.mark.parametrize("lens", [[1024, 1024, 1024], [1024, 300, 1024, 77]])
def test_varlen_attention_matches_reference(lens):
    torch.manual_seed(0)
    H, D = 2, 8
    T = sum(lens)
    qkv = torch.randn(T, 3, H, D, dtype=torch.float64)
    cu = torch.tensor(np.cumsum([0] + lens), dtype=torch.int32)
    out = varlen_attention(qkv, cu, scale=D ** -0.5)
    ref = []
    for a, b in zip(cu[:-1].tolist(), cu[1:].tolist()):
        q, k, v = qkv[a:b].permute(1, 2, 0, 3)  # (H, L, D)
        att = torch.softmax(q @ k.transpose(-1, -2) * D ** -0.5, -1)
        ref.append((att @ v).transpose(0, 1).reshape(b - a, H * D))
    assert torch.allclose(out, torch.cat(ref), atol=1e-10)


def test_pointrope_cache_matches_official():
    from src.stage09.models.litept import PointROPE
    third = PROJECT_ROOT / "third_party/stage09/LitePT/libs/pointrope/pointrope_torch.py"
    if not third.exists():
        pytest.skip("official LitePT checkout not present")
    import importlib.util
    spec = importlib.util.spec_from_file_location("pr_off", third)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(0)
    tok = torch.randn(1, 4, 500, 18)
    pos = torch.randint(0, 3000, (1, 500, 3))
    a = PointROPE(100.0)(tok, pos)
    b = mod.PointROPE(freq=100.0)(tok, pos)
    assert torch.allclose(a, b, atol=1e-5)


@cuda
@pytest.mark.parametrize("run", ["ptv3_toronto", "litept_toronto"])
def test_model_forward_shapes_and_eval_path(run):
    from spconv.pytorch.conv import SparseConvolution
    from src.stage09.models import build_s09_model
    cfg = load_s09_config(run)
    torch.manual_seed(0)
    m = build_s09_model(cfg["model"], 8, cfg["model_cfg"]).cuda()
    rng = np.random.default_rng(0)
    items = [{"xyz": (rng.normal(size=(6000, 3)) * [3, 3, 1]).astype(np.float32), "labels": rng.integers(0, 8, 6000),
              "scene": 0, "pidx": np.arange(6000)} for _ in range(2)]
    b = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in collate_sparse(items, cfg["model_cfg"]["pipeline"]).items()}
    m.eval()
    assert all(mod.training for mod in m.modules() if isinstance(mod, SparseConvolution))
    with torch.no_grad():
        torch.manual_seed(1)
        a = m(b)
        for mod in m.modules():
            if isinstance(mod, SparseConvolution):
                mod.training = False
        torch.manual_seed(1)
        c = m(b)
    assert a.shape == (12000, 8)
    assert torch.equal(a, c)  # spconv training-mode path == inference path (fp32)
    m.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        o = m(b)
    assert torch.isfinite(o).all()


def test_controller_recovery_logic(tmp_path, monkeypatch):
    """Simulated launches: crash -> resume retry; OOM -> failed attempt preserved + batch halved (accum doubled);
    bounded retries -> FAILED and the controller continues; COMPLETED only after artifact verification."""
    import json
    import src.stage09.controller as C
    out = tmp_path / "outputs"
    monkeypatch.setattr(C, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(C, "RES", tmp_path / "res")
    monkeypatch.setattr(C, "MANIFEST", tmp_path / "logs/RUN_MANIFEST.json")
    monkeypatch.setattr(C, "STATUS", tmp_path / "res/TRAINING_STATUS.json")
    monkeypatch.setattr(C, "run_dir", lambda run: out / f"{run}_seed42")
    monkeypatch.setattr(C, "gpu_free", lambda own_pids=(): (True, {"ok": True}))
    monkeypatch.setattr(C, "gpu_state", lambda: {"ok": False})
    monkeypatch.setattr(C, "hdd_ok", lambda: (True, "ok"))
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    (tmp_path / "logs").mkdir()
    (tmp_path / "res").mkdir()
    script = {"ptv3_toronto": [1, 0], "ptv3_paris": [75, 0], "litept_toronto": [1, 1, 1], "litept_paris": [0]}
    calls = []

    def fake_launch(self, r):
        d = C.run_dir(r["run"])
        (d / "checkpoints").mkdir(parents=True, exist_ok=True)
        rc = script[r["run"]].pop(0)
        calls.append((r["run"], rc, list(r["overrides"])))
        r["attempts"].append({"attempt": len(r["attempts"]) + 1, "exit_code": rc})
        if rc == 0:
            for f in ("checkpoints/best.pth", "checkpoints/last.pth", "checkpoints/final.pth",
                      "metrics/validation_metrics.json", "metrics/per_class_metrics.csv",
                      "metrics/confusion_matrix.csv", "summary.md", "config.yaml", "model_summary.json",
                      "environment.json", "training.log"):
                (d / f).parent.mkdir(parents=True, exist_ok=True)
                (d / f).write_text("x")
            (d / "training_history.csv").write_text("epoch\n1\n2\n")
            (d / "status.json").write_text(json.dumps({"status": "COMPLETED", "epoch": 2}))
        return rc

    monkeypatch.setattr(C.Controller, "launch", fake_launch)
    import src.stage09.report as R
    monkeypatch.setattr(R, "generate", lambda: "ok")
    ctl = C.Controller()
    assert ctl.run() == 0
    st = {r["run"]: r for r in ctl.m["runs"]}
    assert st["ptv3_toronto"]["status"] == "COMPLETED" and st["ptv3_toronto"]["crash_retries"] == 1
    assert st["ptv3_paris"]["status"] == "COMPLETED" and st["ptv3_paris"]["oom_reductions"] == 1
    assert st["ptv3_paris"]["overrides"] == ["model_cfg.batch_size=2", "model_cfg.accum_steps=2",
                                             "model_cfg.eval_batch_size=2"]
    assert (out / "ptv3_paris_seed42.failed_attempt1_oom").exists()
    assert st["litept_toronto"]["status"] == "FAILED" and st["litept_toronto"]["crash_retries"] == 2
    assert st["litept_paris"]["status"] == "COMPLETED"
    assert ctl.m["final_status"] == "STAGE09_TRAINING_PARTIAL_COMPLETE"
    # a second controller start skips completed runs and does not retry the FAILED one
    calls.clear()
    assert C.Controller().run() == 0 and calls == []
