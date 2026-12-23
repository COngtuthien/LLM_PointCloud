"""Stage 06D spatial partition: buffer geometry, determinism, one anchor per cell, exclusions (synthetic), and on the
real frozen partition: disjointness, historical / validation / held-out exclusion (skipped until built)."""
from __future__ import annotations

import json

import numpy as np

from src.ugl_net import spatial_pilot_partition as sp
from tests.ugl_net._util import skip


def _grid(seed=0, n=20000, span=200.0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, span, (n, 2)), np.zeros(n, np.int64)


def test_buffer_is_exact_linf_band():
    xy, sc = _grid()
    tile = 40.0
    pilot = sp.codes(np.zeros(2, np.int64), np.array([1, 3]), np.array([2, 1]))
    buf, inp = sp.buffer_mask(xy, sc, pilot, tile, 5.0)
    t = sp.tile_index(xy, tile)
    assert np.array_equal(inp, np.isin(sp.codes(sc, t[:, 0], t[:, 1]), pilot))
    # brute-force L-infinity distance to the pilot tiles
    d = np.full(len(xy), np.inf)
    for ix, iy in ((1, 2), (3, 1)):
        lo, hi = np.array([ix, iy]) * tile, (np.array([ix, iy]) + 1) * tile
        dd = np.maximum(np.maximum(lo - xy, xy - hi), 0).max(1)
        d = np.minimum(d, dd)
    ref = (d < 5.0) & ~inp
    assert np.array_equal(buf, ref)
    assert not (buf & inp).any()


def test_buffer_respects_scene():
    xy, _ = _grid(1)
    sc = (xy[:, 0] > 100).astype(np.int64)        # two scenes sharing coordinates
    pilot = sp.codes(np.zeros(1, np.int64), np.array([2]), np.array([2]))
    buf, inp = sp.buffer_mask(xy, sc, pilot, 40.0, 5.0)
    assert not (inp & (sc == 1)).any() and not (buf & (sc == 1)).any()


def test_draw_deterministic_one_per_cell_and_exclusion():
    rng = np.random.default_rng(0)
    cell = rng.integers(0, 50, 1000)
    cand = np.arange(1000)
    a = sp._draw(cand, cell, np.array([3, 4, 5]), 30, 9)
    b = sp._draw(cand, cell, np.array([3, 4, 5]), 30, 9)
    assert np.array_equal(a, b) and len(a) == 30
    assert len(set(cell[a].tolist())) == 30 and not np.isin(cell[a], [3, 4, 5]).any()
    assert not np.array_equal(a, sp._draw(cand, cell, np.array([3, 4, 5]), 30, 10))


def test_codes_unique():
    s = np.array([0, 0, 1, 1]); x = np.array([-3, 5, -3, 5]); y = np.array([7, 7, 7, -7])   # noqa: E702
    assert len(set(sp.codes(s, x, y).tolist())) == 4


def _real(ds):
    p = sp.part_dir(ds) / "partition_summary.json"
    m = sp.D06 / "manifests" / ds / "manifest_PRIVATE.jsonl"
    if not (p.exists() and m.exists()):
        skip(f"{ds}: Stage 06D partition / manifests not built")
    return sp.load_partition(ds), [json.loads(x) for x in open(m)]


def test_real_partition_disjoint_and_exclusions():
    from src.datasets.dataset_info import DATASETS
    from src.ugl_net.common import load_json, sha256_file
    for ds in ("Toronto3D", "ParisLille3D"):
        P, rows = _real(ds)
        s = load_json(sp.part_dir(ds) / "partition_summary.json")
        assert sha256_file(sp.part_dir(ds) / "partition_PRIVATE.npz") == s["partition_sha256"]
        assert not (P["pilot"] & P["buffer"]).any()
        assert not (P["crossfit_pool"] & (P["pilot"] | P["buffer"])).any()
        assert not (P["crossfit_pool"] & ~P["original_pool"]).any()
        assert s["buffer_m"] >= 5.0 and s["context_support"]["k32_radius_m"] <= s["buffer_m"]
        prim = [r for r in rows if r["role"] == "primary"]
        sec = [r for r in rows if r["role"] == "secondary"]
        assert len(prim) == 120 and len(sec) <= 90
        hv = set(np.flatnonzero(P["historical_anchor"]).tolist())
        hc = set(P["historical_cell_codes"].tolist())
        for r in rows:
            v = r["voxel"]
            assert v not in hv and int(P["cell_code"][v]) not in hc
            assert P["original_pool"][v]
            assert r["scene"] not in DATASETS[ds]["heldout"]
        assert all(P["pilot"][r["voxel"]] for r in prim)
        assert all(P["crossfit_pool"][r["voxel"]] for r in sec)
        cells = [r["cell"] for r in rows]
        assert len(set(cells)) == len(cells) and len({r["sample_id"] for r in rows}) == len(rows)
        assert not any(int(P["block_code"][r["voxel"]]) != r["block"] for r in rows)


def test_real_pilot_not_in_validation():
    from src.ugl_net import feature_cache as fc
    for ds in ("Toronto3D", "ParisLille3D"):
        _, rows = _real(ds)
        va = {}
        for r in rows:
            p = fc.cache_dir(ds, "validation") / f"{r['scene']}_sub_index.npy"
            if r["scene"] not in va:
                va[r["scene"]] = set(np.load(p).tolist()) if p.exists() else set()
            assert r["sub_index"] not in va[r["scene"]]


def test_real_payloads_allowlisted_and_label_free():
    from src.ugl_net.common import class_names
    from src.ugl_net.llm_teacher.payload import validate
    for ds in ("Toronto3D", "ParisLille3D"):
        _real(ds)
        pays, rows = sp.load_manifest(ds)
        assert [p["sample_id"] for p in pays] == [r["sample_id"] for r in rows]
        for p, r in zip(pays, rows):
            assert not validate(p, class_names(ds))
            t = json.dumps(p)
            assert "ground_truth" not in t and f'"{r["scene"]}"' not in t and f": {r['voxel']}," not in t
