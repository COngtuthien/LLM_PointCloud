"""Stage 11D reproducible LiDAR corruption operators (custom; NOT the Robo3D benchmark).

Applied to the RAW held-out point cloud (float64 local coordinates, identical offset to preprocessing) BEFORE the
0.06 m voxel-grid subsampling; everything downstream (voxels, KD-trees, coverage blocks, backbone predictions,
context descriptors, uncertainty margins) is recomputed from the corrupted cloud. Point identities are kept through
`retained` (indices into the original raw arrays). No operator reads labels.

  noise      sigma in {0.01, 0.03, 0.05} m: i.i.d. Gaussian offsets on x, y, z of every point (all points retained)
  dropout    p in {0.10, 0.30, 0.50}: every point removed independently with probability p (uniform)
  density    r in {0.25, 0.50, 0.75}: spatially NON-uniform thinning. The xy plane is cut into 10 m cells; each cell
             draws u ~ U(0,1) and gets the removal probability d = clip(r + s (2u - 1) + delta, 0, 0.98) with spread
             s = min(r, 1 - r); delta is found by bisection so that the point-weighted mean removal equals r exactly
             (expected value); points are removed independently with their cell's d. Different cells therefore keep
             very different densities (from almost all to almost none of their points) at the same global reduction.
  occlusion  f in {0.10, 0.20, 0.30} (target removed fraction): vertical cylinders of radius 5 m (infinite in z)
             centred on uniformly drawn raw points are removed one after another until at least f of the points are
             gone (contiguous, geometry-only "shadow" regions; label-independent).
Corruption seeds {42, 123, 2027} are independent of the model training seeds. numpy default_rng([seed, kind, level]).
"""
from __future__ import annotations

import numpy as np

from src.datasets.ply_io import memmap_vertices
from src.stage11.common import CORRUPTIONS, DENSITY_CELL_M, OCCLUSION_RADIUS_M, PROJECT_ROOT

KIND_ID = {"noise": 1, "dropout": 2, "density": 3, "occlusion": 4}


def load_raw_scene(ds, scene):
    """Raw XYZ (float64, local = minus floor(min) offset as in preprocessing) + train-id labels + processed arrays."""
    from src.datasets.dataset_info import DATASETS
    spec = DATASETS[ds]
    mm, _ = memmap_vertices(PROJECT_ROOT / spec["raw_dir"] / spec["files"][scene])
    xyz = np.empty((len(mm), 3), np.float64)
    for d, k in enumerate("xyz"):
        xyz[:, d] = mm[k]
    del mm
    xyz -= np.floor(xyz.min(0))
    root = PROJECT_ROOT / "datasets/processed" / ds / scene
    labels = np.load(root / "raw_labels.npy")
    if len(labels) != len(xyz):
        raise RuntimeError(f"{ds}/{scene}: raw label count differs from the PLY")
    return xyz, labels


def rng_for(kind, level, cseed):
    return np.random.default_rng([int(cseed), KIND_ID[kind], int(round(level * 1000))])


def corrupt(xyz, kind, level, cseed):
    """Returns (xyz_out float64 for retained points, retained int64 indices, info)."""
    rng = rng_for(kind, level, cseed)
    n = len(xyz)
    info = {"kind": kind, "level": level, "corruption_seed": cseed, "n_raw": n}
    if kind == "noise":
        out = xyz + rng.normal(0.0, level, xyz.shape)
        ret = np.arange(n)
        info["realised_sigma_m"] = float((out - xyz).std())
        return out, ret, info
    if kind == "dropout":
        keep = rng.random(n) >= level
    elif kind == "density":
        cell = np.floor(xyz[:, :2] / DENSITY_CELL_M).astype(np.int64)
        cell -= cell.min(0)
        key = cell[:, 0] * (cell[:, 1].max() + 1) + cell[:, 1]
        uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        u = rng.random(len(uk))
        s = min(level, 1 - level)
        base = level + s * (2 * u - 1)
        w = cnt / cnt.sum()
        lo, hi = -1.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if (np.clip(base + mid, 0, 0.98) * w).sum() < level:
                lo = mid
            else:
                hi = mid
        d = np.clip(base + (lo + hi) / 2, 0, 0.98)
        keep = rng.random(n) >= d[inv]
        info.update(cells=int(len(uk)), cell_m=DENSITY_CELL_M, expected_removal=float((d * w).sum()),
                    cell_removal_min=float(d.min()), cell_removal_max=float(d.max()),
                    cell_removal_sd_pointweighted=float(np.sqrt((w * (d - (d * w).sum()) ** 2).sum())))
    elif kind == "occlusion":
        from scipy.spatial import cKDTree
        tree = cKDTree(xyz[:, :2].astype(np.float32), leafsize=64, balanced_tree=False)
        keep = np.ones(n, bool)
        centres = []
        for _ in range(10000):
            if 1 - keep.mean() >= level:
                break
            c = int(rng.integers(n))
            idx = tree.query_ball_point(xyz[c, :2].astype(np.float32), OCCLUSION_RADIUS_M, workers=8)
            keep[np.asarray(idx, np.int64)] = False
            centres.append(xyz[c, :2].tolist())
        info.update(cylinders=len(centres), radius_m=OCCLUSION_RADIUS_M, centres_xy=centres)
    else:
        raise ValueError(kind)
    ret = np.flatnonzero(keep)
    info["realised_removed_fraction"] = float(1 - len(ret) / n)
    return xyz[ret], ret, info


def all_conditions():
    out = []
    for kind, spec in CORRUPTIONS.items():
        for lv in spec["levels"]:
            for cs in (42, 123, 2027):
                out.append((kind, lv, cs))
    return out
