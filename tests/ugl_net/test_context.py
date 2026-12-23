"""Context descriptors: shapes, numerically stable geometry, no ground truth, split-restricted neighbourhoods."""
from __future__ import annotations

import inspect
import re

import numpy as np

from src.ugl_net import context_features as cf
from tests.ugl_net._util import need_cache


def _geo(pts):
    idx = np.arange(len(pts))[None, :]
    return cf.geometry_chunk(pts.astype(np.float64), idx, np.array([0]))[0]


def test_geometry_descriptors_line_plane_volume():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 32)
    line = np.stack([t, 0 * t, 0 * t], 1) + rng.normal(0, 1e-4, (32, 3))
    gx, gy = np.meshgrid(np.linspace(0, 1, 6), np.linspace(0, 1, 6))
    plane = np.stack([gx.ravel(), gy.ravel(), np.zeros(36)], 1)
    vol = rng.random((32, 3))
    gl, gp, gv = _geo(line), _geo(plane), _geo(vol)
    assert gl[0] > 0.9 and gp[1] > 0.9 and gv[2] > 0.2  # linearity / planarity / scattering
    assert gp[6] < 0.05  # horizontal plane: normal vertical -> verticality ~ 0
    vert = np.stack([0 * t, 0 * t, t], 1) + rng.normal(0, 1e-4, (32, 3))
    assert _geo(vert)[7] > 0.99  # principal axis vertical


def test_degenerate_neighbourhoods_are_finite():
    dup = np.zeros((32, 3))  # all duplicates -> zero eigenvalues
    g = _geo(dup)
    assert np.all(np.isfinite(g))
    two = np.concatenate([np.zeros((16, 3)), np.ones((16, 3))])
    assert np.all(np.isfinite(_geo(two)))


def test_column_and_semantic_shapes():
    rng = np.random.default_rng(1)
    pts = rng.random((500, 3)) * 10
    col = cf.column_features(pts)
    assert col.shape == (500, 4) and np.all(np.isfinite(col)) and (col[:, 0] >= 0).all() and (col[:, 1] >= 0).all()
    C = 8
    P = rng.dirichlet(np.ones(C), 500).astype(np.float32)
    top = np.argsort(-P, 1)[:, :3].astype(np.uint8)
    nb = rng.integers(0, 500, (100, 32))
    s = cf.semantic_chunk(P, top[:, 0], top, rng.random(500).astype(np.float32), rng.random(500).astype(np.float32),
                          nb, np.arange(100), C)
    g, sn = cf.feature_names(C)
    assert s.shape == (100, len(sn)) and np.all(np.isfinite(s))
    assert len(g) == 2 * 16 + 4


def test_no_ground_truth_in_context_code():
    src = inspect.getsource(cf)
    code = "\n".join(l.split("#")[0] for l in src.splitlines() if not l.strip().startswith(('"', "'")))
    assert not re.search(r"(sub_labels|raw_labels|\.labels\b|_labels\.npy)", code), "context code reads labels"
    assert "labels" not in inspect.signature(cf.semantic_chunk).parameters


def test_split_restricted_cache_alignment():
    need_cache("Toronto3D", "validation", "context")
    from src.datasets.patch_dataset import SplitCloud
    from src.ugl_net.common import load_json
    for ds in ("Toronto3D", "ParisLille3D"):
        for split in ("train", "validation"):
            if not cf.is_complete(ds, split):
                continue
            man = load_json(cf.cache_dir(ds, split) / "manifest.json")
            assert man["split_restricted"] and not man["uses_ground_truth"]
            cl = SplitCloud(ds, split)
            # the KD-tree used for neighbourhoods contains exactly the voxels of this split
            assert [t.n for t in cl.trees] == man["sizes"]
            d = cf.cache_dir(ds, split)
            for s in man["scenes"][:1]:
                x = np.load(d / f"{s}_context.npy", mmap_mode="r")
                assert x.shape[1] == len(man["feature_names"])
                assert np.isfinite(np.asarray(x[:200000])).all()
