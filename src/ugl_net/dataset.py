"""Cached point-wise data for refinement training / validation (no backbone forward during training).

Training pool (identical rule for E1 and E2 apart from the gate):
  E1: every labelled training voxel (label != 255);
  E2: the labelled training voxels inside the scene-wise 10 % most-uncertain set (uncertainty_gate.select).
Ground-truth outside the original top-2 stays in the pool but is masked in the loss (losses.candidate_loss).
A training "sample" = 4,096 voxels and a batch = 16 samples, i.e. 65,536 voxels drawn uniformly with replacement
from the pool by a CPU torch.Generator seeded with (seed, epoch) -> deterministic, resumable per epoch, same
generator configuration for matched E1/E2 runs. No augmentation: the cached backbone is frozen.

Normalisation statistics (mean / std of the 128-D structural features and of the raw context descriptors) are
computed ONCE per dataset over ALL labelled and unlabelled TRAINING voxels and frozen in
outputs/ugl_net/normalization/<ds>.npz; validation only applies them.
"""
from __future__ import annotations

import numpy as np
import torch

from src.analysis.common import voxel_counts
from src.ugl_net import context_features as cf
from src.ugl_net import feature_cache as fc
from src.ugl_net.common import NORM_DIR, load_json, save_json, sha256_file
from src.ugl_net.uncertainty_gate import scene_ranks, select
from src.utils.common import now

ROW_CHUNK = 1_000_000


def _scene_files(ds, split):
    fman = load_json(fc.cache_dir(ds, split) / "manifest.json")
    cman = load_json(cf.cache_dir(ds, split) / "manifest.json")
    if not (fman and cman and fman.get("complete") and cman.get("complete")):
        raise RuntimeError(f"incomplete caches for {ds}/{split}")
    if fman["scenes"] != cman["scenes"] or fman["sizes"] != cman["sizes"]:
        raise RuntimeError(f"feature/context cache mismatch for {ds}/{split}")
    return fman, cman


def normalization_path(ds):
    return NORM_DIR / f"{ds}.npz"


def compute_normalization(ds, force=False):
    p = normalization_path(ds)
    if p.exists() and not force:
        return load_normalization(ds)
    fman, cman = _scene_files(ds, "train")
    fd, cd = fc.cache_dir(ds, "train"), cf.cache_dir(ds, "train")
    D = len(cman["feature_names"])
    acc = {"s1": np.zeros(128), "s2": np.zeros(128), "c1": np.zeros(D), "c2": np.zeros(D), "n": 0}
    for s in fman["scenes"]:
        F = np.load(fd / f"{s}_features.npy", mmap_mode="r")
        X = np.load(cd / f"{s}_context.npy", mmap_mode="r")
        for a in range(0, len(F), ROW_CHUNK):
            f = np.asarray(F[a:a + ROW_CHUNK], np.float64)
            x = np.asarray(X[a:a + ROW_CHUNK], np.float64)
            acc["s1"] += f.sum(0)
            acc["s2"] += (f * f).sum(0)
            acc["c1"] += x.sum(0)
            acc["c2"] += (x * x).sum(0)
            acc["n"] += len(f)
    n = acc["n"]
    sm = acc["s1"] / n
    ss = np.sqrt(np.maximum(acc["s2"] / n - sm ** 2, 0)) + 1e-6
    cm = acc["c1"] / n
    cs = np.sqrt(np.maximum(acc["c2"] / n - cm ** 2, 0)) + 1e-6
    NORM_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(p, struct_mean=sm.astype(np.float32), struct_std=ss.astype(np.float32), ctx_mean=cm.astype(np.float32),
             ctx_std=cs.astype(np.float32))
    save_json(p.with_suffix(".json"), {"dataset": ds, "split": "train", "n_voxels": n, "context_feature_names":
                                       cman["feature_names"], "eps_std": 1e-6, "npz_sha256": sha256_file(p),
                                       "note": "computed on the TRAINING split only; applied unchanged to validation",
                                       "created": now()})
    return load_normalization(ds)


def load_normalization(ds):
    z = np.load(normalization_path(ds))
    d = {k: z[k] for k in z.files}
    d["sha256"] = sha256_file(normalization_path(ds))
    return d


class CachedSplit:
    """Tensors of one split on `device` (fp16 features/context, int64 candidates). pool: 'all' | budget float."""

    def __init__(self, ds, split, device, pool="all", with_counts=False, max_rows=None):
        fman, cman = _scene_files(ds, split)
        fd, cd = fc.cache_dir(ds, split), cf.cache_dir(ds, split)
        self.ds, self.split, self.device = ds, split, device
        self.scenes, self.C = fman["scenes"], fman["num_classes"]
        self.ctx_dim = len(cman["feature_names"])
        self.feature_names = cman["feature_names"]
        margin = np.concatenate([np.load(fd / f"{s}_margin.npy") for s in self.scenes])
        offsets = np.concatenate([[0], np.cumsum(fman["sizes"])]).astype(np.int64)
        labels = np.concatenate([np.load(fd / f"{s}_labels.npy") for s in self.scenes])
        self.rank = scene_ranks(margin, offsets)
        if pool == "all":
            keep = np.ones(len(margin), bool)
        else:
            keep = select(self.rank, offsets, float(pool))
        if split == "train":
            keep &= labels != 255
        if max_rows is not None:  # smoke tests only: the first max_rows voxels of every scene
            lim = np.zeros(len(keep), bool)
            for s, e in zip(offsets[:-1], offsets[1:]):
                lim[s:min(e, s + max_rows)] = True
            keep &= lim
        self.pool_index = np.flatnonzero(keep)
        self.offsets_full = offsets
        n = len(self.pool_index)
        self.n = n
        self.struct = torch.empty(n, 128, dtype=torch.float16, device=device)
        self.ctx = torch.empty(n, self.ctx_dim, dtype=torch.float16, device=device)
        pos = 0
        top3_parts = []
        for si, s in enumerate(self.scenes):
            a, b = offsets[si], offsets[si + 1]
            loc = self.pool_index[(self.pool_index >= a) & (self.pool_index < b)] - a
            F = np.load(fd / f"{s}_features.npy", mmap_mode="r")
            X = np.load(cd / f"{s}_context.npy", mmap_mode="r")
            for c0 in range(0, len(loc), ROW_CHUNK):
                li = loc[c0:c0 + ROW_CHUNK]
                m = len(li)
                self.struct[pos:pos + m] = torch.from_numpy(np.ascontiguousarray(F[li])).to(device)
                self.ctx[pos:pos + m] = torch.from_numpy(np.ascontiguousarray(X[li]).astype(np.float16)).to(device)
                pos += m
            top3_parts.append(np.load(fd / f"{s}_top3_idx.npy")[loc])
        top3 = np.concatenate(top3_parts).astype(np.int64)
        self.top3_np = top3
        self.top1 = torch.from_numpy(top3[:, 0]).to(device)
        self.top2 = torch.from_numpy(top3[:, 1]).to(device)
        self.labels_np = labels[self.pool_index]
        self.labels = torch.from_numpy(self.labels_np.astype(np.int64)).to(device)
        self.margin_np = margin[self.pool_index]
        self.scene_id = np.searchsorted(offsets, self.pool_index, side="right") - 1
        if with_counts:
            if pool != "all" or max_rows is not None:
                raise ValueError("raw-point counts are only attached to the complete split")
            Ws = []
            for si, s in enumerate(self.scenes):
                vc = voxel_counts(ds, split, s)
                if not np.array_equal(vc["index"], np.load(fd / f"{s}_sub_index.npy")):
                    raise RuntimeError(f"{ds}/{split}/{s}: raw-count voxel order mismatch")
                Ws.append(vc["W"])
            self.W = np.concatenate(Ws)
        self.created = now()

    def nbytes_device(self):
        return (self.struct.numel() * 2 + self.ctx.numel() * 2 + 3 * self.n * 8)

    def batch(self, idx):
        return self.struct[idx], self.ctx[idx], self.top1[idx], self.top2[idx], self.labels[idx]


def estimate_bytes(ds, split, pool_fraction=1.0, ctx_dim=70):
    fman = load_json(fc.cache_dir(ds, split) / "manifest.json")
    n = sum(fman["sizes"]) * pool_fraction
    return int(n * (128 * 2 + ctx_dim * 2 + 3 * 8))


def epoch_indices(seed: int, epoch: int, n_pool: int, steps: int, batch_points: int):
    g = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(epoch))
    return torch.randint(0, n_pool, (steps, batch_points), generator=g)
