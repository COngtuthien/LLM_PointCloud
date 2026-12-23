"""Feature cache: R2 partition, scene/voxel alignment, ranking consistency, metadata, no cross-split overlap,
agreement with the stored Stage 03 multipass_r2 validation predictions."""
from __future__ import annotations

import numpy as np
import torch

from src.inference.multipass import partition_block
from src.ugl_net import feature_cache as fc
from src.ugl_net.common import load_json
from tests.ugl_net._util import need_cache


def test_r2_partition_direct_coverage():
    for k in (16384, 10000, 4096, 100):
        order, agg = partition_block(k, 4096, 2, 20261212, 7)
        cnt = np.bincount(order[agg], minlength=k)
        assert (cnt == 2).all()  # every block point exactly twice (R=2) among aggregated predictions
        o2, a2 = partition_block(k, 4096, 2, 20261212, 7)
        assert np.array_equal(order, o2) and np.array_equal(agg, a2)  # deterministic


def test_cache_metadata_alignment_and_ranking():
    need_cache("Toronto3D", "validation")
    from src.datasets.patch_dataset import SplitCloud
    for ds in ("Toronto3D", "ParisLille3D"):
        for split in ("train", "validation"):
            if not fc.is_complete(ds, split):
                continue
            d = fc.cache_dir(ds, split)
            man = load_json(d / "manifest.json")
            for k in ("schema", "source_checkpoint_sha256", "inference_config_hash", "feature_dim", "split_identity",
                      "disk_bytes", "extraction_seconds_total", "quantization_check"):
                assert k in man, k
            assert man["complete"] and man["feature_dim"] == 128
            cl = SplitCloud(ds, split)
            assert cl.scenes == man["scenes"]
            s = man["scenes"][0]
            assert np.array_equal(np.load(d / f"{s}_sub_index.npy"), cl.index[0])
            lg = np.load(d / f"{s}_logits.npy", mmap_mode="r")[:300000]
            t3 = np.load(d / f"{s}_top3_idx.npy", mmap_mode="r")[:300000]
            ti = torch.from_numpy(np.asarray(lg)).topk(3, 1)[1].numpy()
            assert np.array_equal(ti, t3)
            P = torch.softmax(torch.from_numpy(np.asarray(lg)), 1)
            tp = P.gather(1, torch.from_numpy(t3.astype(np.int64)))
            mg = np.load(d / f"{s}_margin.npy", mmap_mode="r")[:300000]
            assert np.allclose((tp[:, 0] - tp[:, 1]).numpy(), mg, atol=1e-6)
            assert (np.load(d / f"{s}_direct_count.npy") >= 2).all()
            for q in man["quantization_check"]:
                assert q["head_argmax_agreement_fp16_vs_fp32"] > 0.999, q


def test_no_cross_split_contamination():
    need_cache("Toronto3D", "validation")
    for ds in ("Toronto3D", "ParisLille3D"):
        if not (fc.is_complete(ds, "train") and fc.is_complete(ds, "validation")):
            continue
        mt = load_json(fc.cache_dir(ds, "train") / "manifest.json")
        for s in mt["scenes"]:
            a = np.load(fc.cache_dir(ds, "train") / f"{s}_sub_index.npy")
            b = np.load(fc.cache_dir(ds, "validation") / f"{s}_sub_index.npy")
            assert len(np.intersect1d(a, b)) == 0


def test_validation_cache_reproduces_stage03_r2():
    need_cache("Toronto3D", "validation")
    for ds in ("Toronto3D", "ParisLille3D"):
        if not fc.is_complete(ds, "validation"):
            continue
        rep = fc.validate_against_stage03(ds)
        assert rep["pred_mismatch_rate"] < 1e-4, rep
        assert rep["logit_max_abs_diff"] < 0.1, rep
