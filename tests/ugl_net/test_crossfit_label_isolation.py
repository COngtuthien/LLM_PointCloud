"""Stage 06D E2-CrossFit label isolation: training pool, class weights, normalisation, sampler, checkpoint selection,
frozen backbone / parameter count, restoration of the historical trainer (synthetic + real partition when built)."""
from __future__ import annotations

import inspect

import numpy as np

from src.ugl_net import crossfit_trainer as ct
from src.ugl_net import dataset as dmod
from src.ugl_net import trainer as tmod
from tests.ugl_net._util import skip


def _need(ds):
    from src.ugl_net.spatial_pilot_partition import part_dir
    if not (part_dir(ds) / "partition_PRIVATE.npz").exists():
        skip(f"{ds}: partition not built")


def test_class_weight_formula_matches_preprocess():
    cnt = np.array([1000, 10, 300, 0, 5], float)
    freq = cnt / cnt.sum()
    w = 1.0 / np.sqrt(freq + 1e-6)
    w = w / (w * freq).sum()
    src = inspect.getsource(__import__("src.ugl_net.spatial_pilot_partition", fromlist=["build"]).build)
    assert "1.0 / np.sqrt(freq + 1e-6)" in src and "w / (w * freq).sum()" in src
    assert abs((w * freq).sum() - 1) < 1e-12


def test_patch_restores_historical_functions():
    _need("Toronto3D")
    orig = (dmod.select, tmod.load_class_weights, tmod.load_normalization)
    with ct.patched("Toronto3D"):
        assert dmod.select is not orig[0] and tmod.load_class_weights is not orig[1]
    assert (dmod.select, tmod.load_class_weights, tmod.load_normalization) == orig


def test_training_pool_excludes_pilot_and_buffer():
    for ds in ("Toronto3D", "ParisLille3D"):
        _need(ds)
        allowed, P = ct.permitted_mask(ds)
        with ct.patched(ds) as audit:
            tr = dmod.CachedSplit(ds, "train", "cpu", pool=0.10, max_rows=3000)
            assert tmod.load_class_weights(ds) == P["class_weights"].tolist()
        pi = tr.pool_index
        assert len(pi) > 0 and not P["pilot"][pi].any() and not P["buffer"][pi].any()
        assert P["original_pool"][pi].all() and audit["after_exclusion"] < audit["original_pool_unlabelled_included"]


def test_normalization_fitted_on_permitted_region_only():
    from src.ugl_net.common import load_json
    for ds in ("Toronto3D", "ParisLille3D"):
        p = ct.NORM06 / f"{ds}.json"
        if not p.exists():
            skip(f"{ds}: CrossFit normalisation not computed yet")
        allowed, _ = ct.permitted_mask(ds)
        assert load_json(p)["n_voxels"] == int(allowed.sum())


def test_sampler_indexes_only_pool():
    from src.ugl_net.dataset import epoch_indices
    for ep in (1, 2, 50):
        idx = epoch_indices(42, ep, 1234, 5, 64)
        assert int(idx.min()) >= 0 and int(idx.max()) < 1234
    assert np.array_equal(epoch_indices(42, 3, 99, 2, 8).numpy(), epoch_indices(42, 3, 99, 2, 8).numpy())


def test_checkpoint_selection_uses_validation_only():
    src = inspect.getsource(tmod.Run._execute)
    assert 'CachedSplit(self.ds, "validation"' in src and "self.va_eval" in src
    assert "best.pth" in src


def test_frozen_backbone_and_parameter_count():
    import torch

    from src.models.ugl_net import build_refiner
    from src.ugl_net.common import load_cfg
    cfg = load_cfg("E2_CrossFit", "Toronto3D", 42)
    assert cfg["training"]["initial_max_epochs"] == cfg["training"]["absolute_max_epochs"] == 50
    assert cfg["training"]["extension"]["enabled"] is False and cfg["train_pool"] == 0.10
    assert cfg["training"]["scheduler"]["horizon_epochs"] == 200
    exp = {"Toronto3D": 108865, "ParisLille3D": 109153}
    for ds, n in exp.items():
        from src.ugl_net.common import class_names
        from src.ugl_net import context_features as cf
        from src.ugl_net.common import load_json
        man = load_json(cf.cache_dir(ds, "train") / "manifest.json")
        if man is None:
            skip("context cache manifest missing")
        torch.manual_seed(0)
        m = build_refiner(len(class_names(ds)), len(man["feature_names"]), cfg["model"])
        assert sum(p.numel() for p in m.trainable_parameters()) == n
        assert not any("backbone" in k for k in m.state_dict())
