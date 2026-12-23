"""Stage 09 batch construction on top of the unchanged previous-work patch pipeline.

Patches come from src.datasets.patch_dataset (TrainPatches / CoveragePatches: KNN patch of M points of
the 0.06 m voxel-subsampled split-restricted cloud, XYZ relative to the patch centre, shared augmentation).
`collate_sparse` stacks the patches (offset layout) and voxelizes every patch on a regular grid of
`grid_size` metres, as Pointcept's GridSample(mode="train") does after augmentation: one representative
point per occupied voxel (the first one in the patch order, which is a random permutation of the patch),
`v_inverse` maps every input point to its voxel. The model predicts per voxel; predictions are copied
back to all input points through `v_inverse`, so labels, loss, coverage inference and evaluation use the
unchanged per-point layout of the previous baselines.
"""
from __future__ import annotations

import numpy as np
import torch

from src.datasets.patch_dataset import _meta


def voxelize(xyz: np.ndarray, grid_size: float):
    g = np.floor((xyz - xyz.min(0)) / grid_size).astype(np.int64)
    d = g.max(0) + 1
    key = (g[:, 0] * d[1] + g[:, 1]) * d[2] + g[:, 2]
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    return first, inv.ravel(), g[first].astype(np.int32)


def collate_sparse(batch, cfg):
    gs = float(cfg["grid_size"])
    out = _meta(batch)
    v_coord, v_grid, v_inv, v_len = [], [], [], []
    off = 0
    for b in batch:
        first, inv, grid = voxelize(b["xyz"], gs)
        v_coord.append(b["xyz"][first])
        v_grid.append(grid)
        v_inv.append(inv + off)
        v_len.append(len(first))
        off += len(first)
    out.update(
        xyz=torch.from_numpy(np.concatenate([b["xyz"] for b in batch])).float(),
        labels=torch.from_numpy(np.concatenate([b["labels"] for b in batch])),
        lengths=[len(b["xyz"]) for b in batch],
        v_coord=torch.from_numpy(np.concatenate(v_coord)).float(),
        v_grid=torch.from_numpy(np.concatenate(v_grid)),
        v_inverse=torch.from_numpy(np.concatenate(v_inv)).long(),
        v_offset=torch.from_numpy(np.cumsum(v_len)).long(),
        v_lengths=v_len)
    return out
