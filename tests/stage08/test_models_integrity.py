"""Architecture loading, frozen parameters, no optimizer updates, no ground-truth input, split / class mapping,
cache routing, offline guard, integrity comparison. Checkpoint tests run on the server only (skipped elsewhere)."""
from __future__ import annotations

import inspect
import socket

import numpy as np
import torch

from src.datasets.dataset_info import DATASETS, IGNORE
from src.stage08 import caches
from src.stage08.common import (CTX8, FEAT8, PROJECT_ROOT, REFINERS, NetworkBlocked, block_network, class_names,
                                sha256_file, state_hash)
from src.stage08.models import build_refiner_from_ckpt, frozen_hash, torch_load
from tests.ugl_net._util import skip


def _ck(method, ds="Toronto3D", seed=42, name="best.pth"):
    p = PROJECT_ROOT / f"outputs/ugl_net/{method}/{ds}/seed{seed}/checkpoints/{name}"
    if not p.exists():
        skip(f"{p.name} of {method} not present (server-only test)")
    return p


def _inputs(m, n=4096, C=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(n, m.struct_mean.numel(), generator=g)
    c = torch.randn(n, m.ctx_mean.numel(), generator=g)
    t1 = torch.randint(0, C, (n,), generator=g)
    t2 = (t1 + torch.randint(1, C, (n,), generator=g)) % C
    return s, c, t1, t2


def test_every_refiner_architecture_loads_strictly_and_stays_frozen():
    for ds in ("Toronto3D", "ParisLille3D"):
        C = len(class_names(ds))
        for meth in REFINERS + ["E2_CrossFit"]:
            p = _ck(meth, ds)
            h_file = sha256_file(p)
            ck = torch_load(p)
            sd_hash = state_hash(ck["model"])
            m = build_refiner_from_ckpt(ck)
            assert not m.training
            assert all(not q.requires_grad for q in m.parameters())
            h0 = frozen_hash(m)
            assert h0 == sd_hash, meth                       # strict load restored every parameter AND buffer
            with torch.inference_mode():
                z1 = m(*_inputs(m, C=C))
                z2 = m(*_inputs(m, C=C))
            assert torch.equal(z1, z2)                        # deterministic eval mode (no dropout / BN updates)
            assert frozen_hash(m) == h0                       # no parameter / buffer (incl. BN statistics) changed
            assert sha256_file(p) == h_file                   # checkpoint file untouched


def test_no_optimizer_updates_possible():
    p = _ck("E2")
    m = build_refiner_from_ckpt(torch_load(p))
    assert sum(q.numel() for q in m.parameters() if q.requires_grad) == 0
    with torch.inference_mode():
        z = m(*_inputs(m))
    assert not z.requires_grad


def test_refiner_inputs_contain_no_ground_truth():
    p = _ck("E6_Dynamic_LG")
    m = build_refiner_from_ckpt(torch_load(p))
    assert list(inspect.signature(m.forward).parameters) == ["struct", "ctx", "top1", "top2"]
    for ds in ("Toronto3D", "ParisLille3D"):
        man = PROJECT_ROOT / f"outputs/ugl_net/context_cache/{ds}/validation/manifest.json"
        if man.exists():
            import json
            j = json.loads(man.read_text())
            assert j.get("uses_ground_truth") is False
            cols = [str(c).lower() for c in j["feature_names"]]
            assert len(cols) == {"Toronto3D": 66, "ParisLille3D": 68}[ds]
            assert not [c for c in cols if "label" in c or c.startswith("gt") or "ground_truth" in c], cols


def test_unlocked_extractor_differs_by_one_assertion_only():
    from src.ugl_net import context_features as cf
    from src.ugl_net import feature_cache as fc
    for fn, line in ((fc.extract_split, caches.FC_ASSERT), (cf.build_split, caches.CF_ASSERT)):
        src = inspect.getsource(fn)
        assert src.count(line) == 1, fn.__name__
        f2, info = caches.unlocked(fn, line)
        assert callable(f2) and info["lines_original"] - info["lines_unlocked"] == 1


def test_cache_routing_heldout_only():
    from src.ugl_net import context_features as cf
    from src.ugl_net import feature_cache as fc
    caches.patch_cache_dirs()
    assert fc.cache_dir("Toronto3D", "heldout") == FEAT8 / "Toronto3D" / "heldout"
    assert cf.cache_dir("Toronto3D", "heldout") == CTX8 / "Toronto3D" / "heldout"
    assert "stage08" not in fc.cache_dir("Toronto3D", "validation").as_posix()
    assert "stage08" not in cf.cache_dir("ParisLille3D", "train").as_posix()


def test_cache_compatibility_with_stage03():
    if not (FEAT8 / "Toronto3D" / "heldout" / "manifest.json").exists():
        skip("held-out cache not built yet (built at S06, verified there against Stage 03)")
    v = caches.verify_against_stage03("Toronto3D")
    assert v["pred_mismatch"] <= 0.0005 * v["n_voxels"], v


def test_dataset_split_and_class_mapping():
    t, p = DATASETS["Toronto3D"], DATASETS["ParisLille3D"]
    assert t["heldout"] == ["L002"] and p["heldout"] == ["Lille2"]
    assert not set(t["heldout"]) & set(t["train_pool"]) and not set(p["heldout"]) & set(p["train_pool"])
    for ds in DATASETS:
        if ds not in ("Toronto3D", "ParisLille3D"):
            continue
        d = DATASETS[ds]
        C = len(d["class_names"])
        vals = sorted(v for v in d["raw_to_train"].values() if v != IGNORE)
        assert vals == list(range(C)) and d["raw_to_train"][0] == IGNORE == 255
    assert class_names("Toronto3D")[:2] == ["Road", "Road_marking"]


def test_offline_guard_blocks_external_connections():
    block_network()
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1)
    try:
        s.connect(("203.0.113.1", 443))                       # TEST-NET-3, never routed
        raise AssertionError("connection was not blocked")
    except NetworkBlocked:
        pass
    finally:
        s.close()
    import os
    assert "OPENAI_API_KEY" not in os.environ and os.environ["UGL_OPENAI_KEY_FILE"] == "/nonexistent"


def test_integrity_comparison_detects_changes():
    from src.stage08.controller import compare_snapshots
    a = {"files": {"x": "1", "y": "2", "z": "3"}}
    assert compare_snapshots(a, {"files": dict(a["files"])})["unchanged"]
    c = compare_snapshots(a, {"files": {"x": "1", "y": "CHANGED", "w": "9"}})
    assert c["changed"] == ["y"] and c["missing_after"] == ["z"] and not c["unchanged"]


def test_historical_artifacts_unchanged_so_far():
    import json
    p = PROJECT_ROOT / "outputs/stage08/integrity_before.json"
    if not p.exists():
        skip("integrity snapshot not taken yet (S02)")
    snap = json.loads(p.read_text())["files"]
    keys = sorted(k for k in snap if k.endswith((".json", ".jsonl")) and "size=" not in snap[k])[:200]
    bad = [k for k in keys if (PROJECT_ROOT / k).exists() and sha256_file(PROJECT_ROOT / k) != snap[k]]
    assert not bad, bad[:5]


def test_ignored_points_never_counted():
    from src.stage08.metrics import full_metrics
    W = np.array([[0, 0], [3, 1]])
    m, cm = full_metrics(W, np.array([1, 0]), ["a", "b"], np.array([255, 0], np.uint8))
    assert cm.sum() == 4 and m["voxel_level"]["n_voxels"] == 1
