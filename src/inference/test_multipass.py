"""Lightweight tests for the multi-pass coverage inference (Stage 03). No training; eval mode; no gradients.

Usage: python -m src.inference.test_multipass   -> results/inference_refinement/tests.json
"""
from __future__ import annotations

import time

import numpy as np
import torch
from scipy.spatial import cKDTree

from src.analysis.common import confusion_w, metrics_cm, save_json
from src.datasets.patch_dataset import CoveragePatches
from src.inference.multipass import (MultiPassPatches, accumulate, collate_multi, load_frozen, partition_block,
                                     sha256_file, state_dict_hash, SRC_RUN, MODEL)
from src.utils.common import PROJECT_ROOT

RES = PROJECT_ROOT / "results/inference_refinement"


class FakeCloud:
    """Synthetic SplitCloud: scene 0 large, scene 1 smaller than a block (k < M), scene 2 smaller than N."""

    def __init__(self, sizes=(60000, 10000, 3000), seed=0):
        rng = np.random.default_rng(seed)
        self.points = [rng.uniform(0, [60, 20, 5], (n, 3)).astype(np.float32) for n in sizes]
        self.trees = [cKDTree(p) for p in self.points]
        self.labels = [rng.integers(0, 8, n).astype(np.uint8) for n in sizes]
        self.sizes = np.array(sizes)


def t_partition():
    out = {}
    for k, N, R in ((16384, 4096, 1), (16384, 4096, 2), (10000, 4096, 1), (10000, 4096, 2), (3000, 4096, 1)):
        order, agg = partition_block(k, N, R, 123, 7)
        cnt = np.bincount(order[agg], minlength=k)
        order2, agg2 = partition_block(k, N, R, 123, 7)
        out[f"k{k}_N{N}_R{R}"] = {
            "shape_ok": order.shape == (R * max(1, -(-k // N)), N),
            "every_point_exactly_R_times": bool((cnt == R).all()),
            "fill_ups_not_aggregated": int((~agg).sum()) == order.size - R * k,
            "deterministic": bool(np.array_equal(order, order2) and np.array_equal(agg, agg2)),
            "label_independent": "partition uses only (seed, block id, r) and k"}
    return out


def t_coverage_synthetic():
    cl = FakeCloud()
    cov = CoveragePatches(cl, 16384, 4096, seed=0)
    res = {}
    for R in (1, 2):
        ds = MultiPassPatches(cl, cov.items, 16384, 4096, R)
        seen = [np.zeros(n, np.int64) for n in cl.sizes]
        shapes_ok = xyz_ok = True
        for i in range(len(ds)):
            b = ds[i]
            si, c = ds.items[i]
            p = b["pidx"][b["agg"]]
            seen[si] += np.bincount(p, minlength=cl.sizes[si])
            blk = np.bincount(p, minlength=cl.sizes[si])
            if not (set(np.unique(p)) == set(b["nbr"]) and (blk[b["nbr"]] == R).all()):
                shapes_ok = False
            xyz_ok &= bool(np.allclose(b["xyz"], cl.points[si][b["pidx"]] - cl.points[si][c]))
            shapes_ok &= b["xyz"].shape == (b["pidx"].shape[0], 4096, 3)
        res[f"R{R}"] = {"blocks": len(ds), "all_points_directly_covered": all(bool((s > 0).all()) for s in seen),
                        "block_points_aggregated_exactly_R_times_per_block": shapes_ok,
                        "xyz_relative_to_block_centre": xyz_ok,
                        "incomplete_blocks_tested": "scene sizes 10000 (<M) and 3000 (<N)",
                        "deterministic_getitem": bool(np.array_equal(ds[0]["pidx"], ds[0]["pidx"]))}
    return res


def t_aggregation():
    """Logits that are a known function of the point id must be reproduced exactly by mean aggregation."""
    n, C = 5000, 4
    f = torch.arange(n * C, dtype=torch.float32).reshape(n, C) / 7.0
    acc, cnt = torch.zeros(n, C), torch.zeros(n)
    rng = np.random.default_rng(0)
    expected = np.zeros(n)
    for _ in range(30):
        pid = rng.integers(0, n, 3000)  # includes duplicate indices
        agg = rng.random(3000) < 0.8
        accumulate(acc, cnt, torch.from_numpy(pid), torch.from_numpy(agg), f[pid])
        expected += np.bincount(pid[agg], minlength=n)
    m = cnt > 0
    return {"counts_exact_incl_duplicates": bool(np.array_equal(cnt.numpy(), expected)),
            "mean_equals_true_logits": bool(torch.allclose(acc[m] / cnt[m, None], f[m], atol=1e-4))}


def t_metrics():
    rng = np.random.default_rng(1)
    C = 5
    W = rng.integers(0, 4, (2000, C))
    pred = rng.integers(0, C, 2000)
    cm = confusion_w(W, pred, C)
    lab = np.repeat(np.tile(np.arange(C), 2000), W.ravel())
    prd = np.repeat(np.repeat(pred, C), W.ravel())
    from sklearn.metrics import confusion_matrix
    cm2 = confusion_matrix(lab, prd, labels=range(C))
    m = metrics_cm(cm)
    iou2 = np.diag(cm2) / (cm2.sum(0) + cm2.sum(1) - np.diag(cm2))
    return {"weighted_cm_equals_expanded_sklearn": bool(np.array_equal(cm, cm2)),
            "mIoU_matches": bool(abs(m["mIoU"] - iou2.mean()) < 1e-12)}


@torch.no_grad()
def t_real_model(ds="Toronto3D"):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = SRC_RUN / ds / MODEL / "checkpoints/best.pth"
    h0 = sha256_file(ck)
    cfg, model, _ = load_frozen(ds, dev)
    s0 = state_dict_hash(model)
    from src.datasets.patch_dataset import SplitCloud
    cloud = SplitCloud(ds, "validation")
    cov = CoveragePatches(cloud, 16384, 4096, seed=cfg["eval"]["coverage_seed"])
    ds_ = MultiPassPatches(cloud, cov.items[:3], 16384, 4096, 1)
    batch = collate_multi([ds_[i] for i in range(3)])
    outs = []
    for _ in range(2):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            outs.append(model({"xyz": batch["xyz"].to(dev)}).float())
    P = torch.softmax(outs[0], -1)
    return {"input_shape": list(batch["xyz"].shape), "output_shape": list(outs[0].shape),
            "deterministic_forward_bitwise": bool(torch.equal(outs[0], outs[1])),
            "finite_logits": bool(torch.isfinite(outs[0]).all()),
            "probabilities_sum_to_1": bool(torch.allclose(P.sum(-1), torch.ones_like(P.sum(-1)), atol=1e-5)),
            "model_in_eval_mode": not model.training, "grad_disabled": not any(p.requires_grad for p in model.parameters()),
            "state_dict_unchanged": s0 == state_dict_hash(model), "checkpoint_file_unchanged": h0 == sha256_file(ck)}


def main():
    t0 = time.time()
    res = {"partition": t_partition(), "coverage_synthetic": t_coverage_synthetic(), "aggregation": t_aggregation(),
           "metrics": t_metrics(), "real_model_Toronto3D": t_real_model()}

    def flat(d):
        for v in d.values():
            if isinstance(v, dict):
                yield from flat(v)
            elif isinstance(v, bool):
                yield v
    res["all_passed"] = all(flat(res))
    res["seconds"] = time.time() - t0
    save_json(RES / "tests.json", res)
    print("all_passed:", res["all_passed"])
    if not res["all_passed"]:
        import json
        print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
