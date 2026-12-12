"""Patch-based data pipeline shared by all four baselines.

Common protocol (identical for every model):
  * input cloud  = 0.06 m voxel-grid subsampled scene (see preprocess.py), split-restricted:
    a training patch only ever contains training-region points, a validation patch only
    validation-region points (separate KD-trees per split => no neighbourhood overlap);
  * a patch     = the M nearest neighbours of a centre point (KNN neighbourhood);
  * model input = N points of the patch (N == M for RandLA-Net / KPConv; for PointNet++ and
    DGCNN a random subset of N out of M points, i.e. the classic "block + random sampling"
    protocol of those papers); input features = XYZ relative to the patch centre only;
  * training    = random patch centres + augmentation (z-rotation, scaling, x-flip, jitter);
  * inference   = deterministic greedy *coverage* of every point of the split; logits of the
    N predicted points are propagated to all M patch points by nearest-neighbour assignment
    and averaged over overlapping patches; the result is defined for every subsampled point
    and reprojected to every original point through raw_to_sub (full-resolution evaluation).
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch
from scipy.spatial import cKDTree

from src.datasets.dataset_info import (DATASETS, IGNORE, SPLIT_HELDOUT, SPLIT_TEST, SPLIT_TRAIN,
                                       SPLIT_VAL)
from src.utils.common import PROJECT_ROOT

SPLIT_CODES = {"train": SPLIT_TRAIN, "validation": SPLIT_VAL, "heldout": SPLIT_HELDOUT,
               "test": SPLIT_TEST}


class SplitCloud:
    """All subsampled points of one dataset split, organised per scene with KD-trees."""

    def __init__(self, dataset: str, split: str, root=None, max_points_per_scene=None):
        self.dataset, self.split = dataset, split
        root = root or (PROJECT_ROOT / "datasets/processed" / dataset)
        spec = DATASETS[dataset]
        if split in ("train", "validation"):
            scenes = spec["train_pool"]
        elif split == "heldout":
            scenes = spec["heldout"]
        else:
            scenes = spec["unlabeled_test"]
        code = SPLIT_CODES[split]
        self.scenes, self.points, self.labels, self.index, self.trees = [], [], [], [], []
        for s in scenes:
            d = root / s
            xyz = np.load(d / "sub_xyz.npy", mmap_mode="r")
            lab = np.load(d / "sub_labels.npy", mmap_mode="r")
            sp = np.load(d / "split.npy")
            idx = np.flatnonzero(sp == code)
            if max_points_per_scene is not None and len(idx) > max_points_per_scene:
                # smoke tests only: a contiguous spatial chunk around the first point
                pts_all = np.asarray(xyz[idx])
                d = ((pts_all - pts_all[len(pts_all) // 2]) ** 2).sum(1)
                idx = np.sort(idx[np.argpartition(d, max_points_per_scene)[:max_points_per_scene]])
            if len(idx) == 0:
                continue
            self.scenes.append(s)
            self.index.append(idx.astype(np.int64))
            self.points.append(np.ascontiguousarray(xyz[idx], dtype=np.float32))
            self.labels.append(np.ascontiguousarray(lab[idx]))
            self.trees.append(cKDTree(self.points[-1], leafsize=32, balanced_tree=False))
        self.sizes = np.array([len(p) for p in self.points], np.int64)

    def scene_weights(self):
        return self.sizes / self.sizes.sum()


def augment(xyz: np.ndarray, rng: np.random.Generator, cfg: dict) -> np.ndarray:
    th = rng.uniform(0, 2 * math.pi)
    c, s = math.cos(th), math.sin(th)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
    xyz = xyz @ R.T
    sc = rng.uniform(cfg.get("scale_min", 0.9), cfg.get("scale_max", 1.1))
    xyz = xyz * sc
    if rng.random() < cfg.get("flip_x_prob", 0.5):
        xyz[:, 0] = -xyz[:, 0]
    sig = cfg.get("jitter_sigma", 0.01)
    if sig > 0:
        xyz = xyz + np.clip(rng.normal(0, sig, xyz.shape), -5 * sig, 5 * sig).astype(np.float32)
    return xyz.astype(np.float32)


def extract_patch(cloud: SplitCloud, si: int, center: int, M: int, N: int, rng, shuffle: bool):
    pts = cloud.points[si]
    k = min(M, len(pts))
    _, nbr = cloud.trees[si].query(pts[center], k=k)
    nbr = np.atleast_1d(nbr).astype(np.int64)
    if k < M:  # region smaller than a patch: pad by random duplication (official RandLA-Net practice)
        nbr = np.concatenate([nbr, rng.choice(nbr, M - k)])
        k = M
    if N < k:
        sel = rng.choice(k, N, replace=False)
    else:
        sel = rng.permutation(k) if shuffle else np.arange(k)
    return nbr, sel


class TrainPatches(torch.utils.data.Dataset):
    def __init__(self, cloud: SplitCloud, M: int, N: int, length: int, aug_cfg: dict, augment_on=True):
        self.cloud, self.M, self.N, self.length = cloud, M, N, length
        self.aug_cfg, self.augment_on = aug_cfg, augment_on
        self.w = cloud.scene_weights()

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng((torch.initial_seed() + i * 7919) % (2 ** 63))
        si = int(rng.choice(len(self.w), p=self.w))
        center = int(rng.integers(len(self.cloud.points[si])))
        nbr, sel = extract_patch(self.cloud, si, center, self.M, self.N, rng, shuffle=True)
        pidx = nbr[sel]
        xyz = self.cloud.points[si][pidx] - self.cloud.points[si][center]
        if self.augment_on:
            xyz = augment(xyz, rng, self.aug_cfg)
        lab = self.cloud.labels[si][pidx].astype(np.int64)
        return {"xyz": xyz.astype(np.float32), "labels": lab, "scene": si, "pidx": pidx}


class CoveragePatches(torch.utils.data.Dataset):
    """Deterministic patches that jointly cover every point of the split."""

    def __init__(self, cloud: SplitCloud, M: int, N: int, seed: int = 0):
        self.cloud, self.M, self.N, self.seed = cloud, M, N, seed
        self.items = []
        for si, pts in enumerate(cloud.points):
            rng = np.random.default_rng(seed + 1000 * si)
            covered = np.zeros(len(pts), bool)
            k = min(M, len(pts))
            for p in rng.permutation(len(pts)):
                if covered[p]:
                    continue
                _, nb = cloud.trees[si].query(pts[p], k=k)
                covered[np.atleast_1d(nb)] = True
                self.items.append((si, int(p)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        si, center = self.items[i]
        rng = np.random.default_rng(self.seed + 7 * i + 1)
        nbr, sel = extract_patch(self.cloud, si, center, self.M, self.N, rng, shuffle=True)
        pts = self.cloud.points[si]
        pidx = nbr[sel]
        xyz = pts[pidx] - pts[center]
        if len(sel) < len(nbr):  # propagate predictions of the N inputs to all M patch points
            _, prop = cKDTree(pts[pidx]).query(pts[nbr], k=1)
        else:
            prop = np.empty(len(nbr), np.int64)
            prop[sel] = np.arange(len(sel))
        return {"xyz": xyz.astype(np.float32), "labels": self.cloud.labels[si][pidx].astype(np.int64),
                "scene": si, "pidx": pidx, "nbr": nbr, "prop": np.asarray(prop, np.int64)}


# ----------------------------------------------------------------------------- collate functions

def _meta(batch):
    out = {"scene": [b["scene"] for b in batch], "pidx": [b["pidx"] for b in batch]}
    if "nbr" in batch[0]:
        out["nbr"] = [b["nbr"] for b in batch]
        out["prop"] = [b["prop"] for b in batch]
    return out


def collate_dense(batch, cfg=None):
    """PointNet++ / DGCNN: fixed-size (B, N, 3)."""
    out = _meta(batch)
    out["xyz"] = torch.from_numpy(np.stack([b["xyz"] for b in batch]))
    out["labels"] = torch.from_numpy(np.stack([b["labels"] for b in batch]))
    out["lengths"] = [len(b["xyz"]) for b in batch]
    return out


def collate_randla(batch, cfg):
    """RandLA-Net: per-layer KNN, random-sampling (first n/r of a shuffled cloud), pooling and
    nearest-upsampling indices, exactly as in the official data pipeline (tf_map)."""
    k = cfg["k_n"]
    ratios = cfg["sub_sampling_ratio"]
    out = _meta(batch)
    xyz_l, neigh_l, sub_l, up_l = [], [], [], []
    per_sample = []
    for b in batch:
        pts = b["xyz"]
        layers = []
        for r in ratios:
            t = cKDTree(pts)
            _, neigh = t.query(pts, k=min(k, len(pts)))
            ns = max(len(pts) // r, 1)
            sub = pts[:ns]
            pool = neigh[:ns]
            _, up = cKDTree(sub).query(pts, k=1)
            layers.append((pts, neigh, pool, up))
            pts = sub
        per_sample.append(layers)
    for li in range(len(ratios)):
        xyz_l.append(torch.from_numpy(np.stack([s[li][0] for s in per_sample])).float())
        neigh_l.append(torch.from_numpy(np.stack([s[li][1] for s in per_sample]).astype(np.int64)))
        sub_l.append(torch.from_numpy(np.stack([s[li][2] for s in per_sample]).astype(np.int64)))
        up_l.append(torch.from_numpy(np.stack([s[li][3] for s in per_sample]).astype(np.int64)[..., None]))
    out.update(xyz=xyz_l, neigh_idx=neigh_l, sub_idx=sub_l, interp_idx=up_l,
               features=torch.from_numpy(np.stack([b["xyz"] for b in batch])).float(),
               labels=torch.from_numpy(np.stack([b["labels"] for b in batch])),
               lengths=[len(b["xyz"]) for b in batch])
    return out


def grid_sub_np(pts: np.ndarray, dl: float) -> np.ndarray:
    v = np.floor(pts / dl).astype(np.int64)
    v -= v.min(0)
    d = v.max(0) + 1
    key = (v[:, 0] * d[1] + v[:, 1]) * d[2] + v[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    sub = np.zeros((len(cnt), 3), np.float64)
    np.add.at(sub, inv, pts)
    return (sub / cnt[:, None]).astype(np.float32)


def _radius_nbrs(query, support, r, H):
    k = min(H, len(support))
    _, idx = cKDTree(support).query(query, k=k, distance_upper_bound=r)
    idx = np.asarray(idx).reshape(len(query), k)
    if k < H:  # pad with shadow index
        idx = np.concatenate([idx, np.full((len(query), H - k), len(support))], 1)
    return idx  # missing neighbours == len(support) (shadow)


def collate_kpconv(batch, cfg):
    """KPConv: stacked variable-length batch; per-layer grid subsampling (dl doubles each layer),
    radius neighbourhoods (conv_radius * dl, capped at max_neighbors closest), pooling and
    nearest-upsampling indices, as in the official KPConv-PyTorch input pipeline."""
    dl0 = cfg["first_subsampling_dl"]
    n_layers = cfg["num_layers"]
    H = cfg["max_neighbors"]
    conv_r = cfg["conv_radius"]
    out = _meta(batch)
    pts_layers = [[] for _ in range(n_layers)]
    for b in batch:
        p = b["xyz"]
        pts_layers[0].append(p)
        for l in range(1, n_layers):
            p = grid_sub_np(p, dl0 * 2 ** l)
            pts_layers[l].append(p)
    points, neighbors, pools, upsamples, lengths = [], [], [], [], []
    for l in range(n_layers):
        r = conv_r * dl0 * 2 ** l
        lens = [len(p) for p in pts_layers[l]]
        tot = sum(lens)
        offs = np.cumsum([0] + lens[:-1])
        nb_all, pl_all, up_all = [], [], []
        for bi, p in enumerate(pts_layers[l]):
            nb = _radius_nbrs(p, p, r, H)
            nb = np.where(nb >= len(p), tot, nb + offs[bi])
            nb_all.append(nb)
            if l < n_layers - 1:
                q = pts_layers[l + 1][bi]
                pl = _radius_nbrs(q, p, r, H)
                pl_all.append(np.where(pl >= len(p), tot, pl + offs[bi]))
                nxt_lens = [len(x) for x in pts_layers[l + 1]]
                nxt_off = int(np.sum(nxt_lens[:bi]))
                _, up = cKDTree(q).query(p, k=1)
                up_all.append(np.asarray(up, np.int64)[:, None] + nxt_off)
        points.append(torch.from_numpy(np.concatenate(pts_layers[l])).float())
        neighbors.append(torch.from_numpy(np.concatenate(nb_all)).long())
        if l < n_layers - 1:
            pools.append(torch.from_numpy(np.concatenate(pl_all)).long())
            upsamples.append(torch.from_numpy(np.concatenate(up_all)).long())
        lengths.append(lens)
    feats = np.concatenate([np.concatenate([np.ones((len(b["xyz"]), 1), np.float32), b["xyz"]], 1)
                            for b in batch])
    out.update(points=points, neighbors=neighbors, pools=pools, upsamples=upsamples,
               stack_lengths=lengths, features=torch.from_numpy(feats).float(),
               labels=torch.from_numpy(np.concatenate([b["labels"] for b in batch])),
               lengths=lengths[0])
    return out


COLLATE = {"dense": collate_dense, "randla": collate_randla, "kpconv": collate_kpconv}


def load_class_weights(dataset: str):
    p = PROJECT_ROOT / "datasets/processed" / dataset / "dataset_statistics.json"
    return json.load(open(p))["ce_class_weights_inv_sqrt_freq"]


def worker_init(_):
    torch.set_num_threads(1)
