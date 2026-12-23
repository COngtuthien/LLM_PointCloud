"""Context features (XYZ geometry + frozen-prediction semantics) for every voxel of a split.

All neighbourhoods are SPLIT-RESTRICTED: they are computed with the KD-tree of the same split of the same scene
(src.datasets.patch_dataset.SplitCloud), so no training/validation neighbourhood ever crosses the split boundary
(the 5 m buffer voxels belong to neither split). Ground-truth labels are never read here.

Geometric descriptors (k = 16 and k = 32 nearest voxels, neighbourhood includes the centre voxel):
  covariance eigenvalues l1 >= l2 >= l3 (clamped >= 0, eps-regularised):
    linearity (l1-l2)/l1, planarity (l2-l3)/l1, scattering l3/l1, omnivariance (e1 e2 e3)^(1/3),
    eigenentropy -sum e ln e, change of curvature e3   [e_i = l_i / sum l],
    verticality 1-|n_z| (n = eigenvector of l3), principal-axis |v1_z|,
    log sqrt(l1), log sqrt(l2), log sqrt(l3) (local extents),
    log radius (distance to k-th neighbour; density = k / (4/3 pi r^3) is a monotone function of it),
    log mean neighbour distance, z - min z, max z - z, z - mean z (within the neighbourhood).
  vertical columns (xy grid, split-restricted points of the scene): z - min z and max z - z in 2 m cells,
    z - min z in 5 m cells, log number of voxels in the 2 m cell.
Semantic descriptors (frozen Structural-Branch probabilities of the k nearest OTHER voxels):
  mean neighbour probability vector (k=16 and k=32), fraction of neighbours whose predicted class equals the
  centre top-1 / top-2 class (k=16, k=32), mean neighbour probability of the centre top-1 / top-2 class
  (k=16, k=32), normalised entropy of the k=32 mean distribution, mean neighbour margin (k=16),
  centre p_top1, p_top2, margin and normalised entropy.

Numerical safety: eigenvalues clamped to >= 0, ratios use eps = 1e-12 relative to the eigenvalue scale, logs of
small quantities are offset (1e-4 m), any remaining NaN/Inf is replaced by 0 and counted in the manifest.
Scenes with fewer than k+1 voxels reuse the available neighbours (cKDTree padding -> centre index).

Usage: python -m src.ugl_net.context_features --dataset Toronto3D --splits train validation
"""
from __future__ import annotations

import argparse
import shutil
import time

import numpy as np
from scipy.spatial import cKDTree

from src.datasets.patch_dataset import SplitCloud
from src.ugl_net.common import CONTEXT_CACHE, FEATURE_CACHE, class_names, load_json, save_json
from src.ugl_net.feature_cache import SCHEMA as FEAT_SCHEMA, cache_dir as feat_dir
from src.utils.common import hdd_ok, now

SCHEMA = "ugl_context_cache_v1"
KS = (16, 32)
CELLS = (2.0, 5.0)
CHUNK = 200_000
LOG_EPS = 1e-4


def feature_names(C: int, class_list=None):
    cl = class_list or [f"c{i}" for i in range(C)]
    g = []
    for k in KS:
        g += [f"g{k}_{n}" for n in ("linearity", "planarity", "scattering", "omnivariance", "eigenentropy",
                                    "curvature_change", "verticality", "principal_vertical", "log_ext1",
                                    "log_ext2", "log_ext3", "log_radius", "log_mean_dist", "z_above_min",
                                    "z_below_max", "z_minus_mean")]
    g += ["col2_z_above_min", "col2_z_below_max", "col5_z_above_min", "col2_log_count"]
    s = []
    for k in KS:
        s += [f"s{k}_meanprob_{c}" for c in cl]
    for k in KS:
        s += [f"s{k}_agree_top1", f"s{k}_agree_top2", f"s{k}_support_top1", f"s{k}_support_top2"]
    s += ["s32_mean_entropy_norm", "s16_mean_margin", "c_p_top1", "c_p_top2", "c_margin", "c_entropy_norm"]
    return g, s


def geometry_chunk(pts, nbr_idx, centre):
    """pts (n,3) float64 scene points; nbr_idx (m,k) incl. centre; centre (m,) -> (m, 16) float32."""
    P = pts[nbr_idx]  # m,k,3
    c = pts[centre]
    mu = P.mean(1, keepdims=True)
    X = P - mu
    cov = np.einsum("mki,mkj->mij", X, X) / nbr_idx.shape[1]
    w, v = np.linalg.eigh(cov)  # ascending
    w = np.clip(w, 0.0, None)
    l3, l2, l1 = w[:, 0], w[:, 1], w[:, 2]
    l1e = l1 + 1e-12
    S = w.sum(1) + 1e-12
    e = w / S[:, None]
    lin = (l1 - l2) / l1e
    pla = (l2 - l3) / l1e
    sca = l3 / l1e
    omni = np.cbrt(np.clip(e[:, 0] * e[:, 1] * e[:, 2], 0, None))
    eent = -(e * np.log(np.clip(e, 1e-12, None))).sum(1)
    curv = e[:, 0]
    normal = v[:, :, 0]
    principal = v[:, :, 2]
    vert = 1.0 - np.abs(normal[:, 2])
    pvert = np.abs(principal[:, 2])
    d = np.linalg.norm(P - c[:, None, :], axis=2)
    rad = d.max(1)
    mdist = d.sum(1) / max(nbr_idx.shape[1] - 1, 1)
    z = P[:, :, 2]
    zc = c[:, 2]
    out = np.stack([lin, pla, sca, omni, eent, curv, vert, pvert,
                    np.log(np.sqrt(l1) + LOG_EPS), np.log(np.sqrt(l2) + LOG_EPS), np.log(np.sqrt(l3) + LOG_EPS),
                    np.log(rad + LOG_EPS), np.log(mdist + LOG_EPS),
                    zc - z.min(1), z.max(1) - zc, zc - z.mean(1)], 1)
    return out.astype(np.float32)


def column_features(pts):
    out = []
    for cs in CELLS:
        key_xy = np.floor(pts[:, :2] / cs).astype(np.int64)
        key_xy -= key_xy.min(0)
        key = key_xy[:, 0] * (key_xy[:, 1].max() + 1) + key_xy[:, 1]
        u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        zmin = np.full(len(u), np.inf)
        zmax = np.full(len(u), -np.inf)
        np.minimum.at(zmin, inv, pts[:, 2])
        np.maximum.at(zmax, inv, pts[:, 2])
        if cs == CELLS[0]:
            out += [pts[:, 2] - zmin[inv], zmax[inv] - pts[:, 2], None, np.log(cnt[inv].astype(np.float64))]
        else:
            out[2] = pts[:, 2] - zmin[inv]
    return np.stack(out, 1).astype(np.float32)


def semantic_chunk(P, pred, top2, margin, ent_norm, nbr_idx, centre, C):
    """nbr_idx (m, 32) neighbours excluding the centre, ordered by distance."""
    t1, t2 = top2[centre, 0].astype(np.int64), top2[centre, 1].astype(np.int64)
    feats_mp, feats_ag = [], []
    ar = np.arange(len(centre))
    for k in KS:
        nb = nbr_idx[:, :k]
        Pn = P[nb]  # m,k,C
        mp = Pn.mean(1)
        npred = pred[nb]
        feats_mp.append(mp)
        feats_ag.append(np.stack([(npred == t1[:, None]).mean(1), (npred == t2[:, None]).mean(1),
                                  mp[ar, t1], mp[ar, t2]], 1))
        if k == 32:
            ent32 = -(mp * np.log(np.clip(mp, 1e-12, None))).sum(1) / np.log(C)
        if k == 16:
            mmarg = margin[nb].mean(1)
    cp = np.stack([P[centre, t1], P[centre, t2], margin[centre], ent_norm[centre]], 1)
    return np.concatenate(feats_mp + feats_ag + [ent32[:, None], mmarg[:, None], cp], 1).astype(np.float32)


def cache_dir(ds, split, root=CONTEXT_CACHE):
    return root / ds / split


def is_complete(ds, split, root=CONTEXT_CACHE) -> bool:
    m = load_json(cache_dir(ds, split, root) / "manifest.json")
    return bool(m and m.get("complete") and m.get("schema") == SCHEMA)


def build_split(ds, split, feat_root=FEATURE_CACHE, root=CONTEXT_CACHE, workers=8, log=print, max_points=None):
    assert split in ("train", "validation")
    ok, msg = hdd_ok()
    if not ok:
        raise RuntimeError(msg)
    fman = load_json(feat_dir(ds, split, feat_root) / "manifest.json")
    if not fman or fman.get("schema") != FEAT_SCHEMA:
        raise RuntimeError(f"feature cache missing for {ds}/{split}")
    C = len(class_names(ds))
    gnames, snames = feature_names(C, class_names(ds))
    t_all = time.time()
    cloud = SplitCloud(ds, split)
    if cloud.scenes != fman["scenes"]:
        raise RuntimeError("scene order differs between SplitCloud and feature cache")
    final = cache_dir(ds, split, root)
    part = final.with_name(split + ".partial")
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True)
    info, nonfinite = {}, {}
    for si, scene in enumerate(cloud.scenes):
        ts = time.time()
        fd = feat_dir(ds, split, feat_root)
        sub_index = np.load(fd / f"{scene}_sub_index.npy")
        if not np.array_equal(sub_index, cloud.index[si]):
            raise RuntimeError(f"{ds}/{split}/{scene}: voxel order mismatch")
        lg = np.load(fd / f"{scene}_logits.npy").astype(np.float32)
        z = lg - lg.max(1, keepdims=True)
        P = np.exp(z)
        P /= P.sum(1, keepdims=True)
        top3 = np.load(fd / f"{scene}_top3_idx.npy")
        pred = top3[:, 0]
        margin = np.load(fd / f"{scene}_margin.npy").astype(np.float32)
        ent_norm = np.load(fd / f"{scene}_entropy.npy").astype(np.float32) / np.log(C)
        pts = cloud.points[si].astype(np.float64)
        n = len(pts) if max_points is None else min(len(pts), max_points)
        tree = cloud.trees[si]
        kmax = max(KS) + 1
        out = np.empty((n, len(gnames) + len(snames)), np.float32)
        col = column_features(pts)
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            centre = np.arange(s, e)
            _, nb = tree.query(pts[s:e], k=min(kmax, len(pts)), workers=workers)
            nb = np.asarray(nb).reshape(e - s, -1)
            if nb.shape[1] < kmax:  # tiny scene: pad with the centre itself
                nb = np.concatenate([nb, np.repeat(centre[:, None], kmax - nb.shape[1], 1)], 1)
            # put the centre first (exact duplicates may be returned before it)
            is_c = nb == centre[:, None]
            has_c = is_c.any(1)
            first_c = np.where(has_c, is_c.argmax(1), 0)
            other = nb.copy()
            row = np.arange(e - s)
            other[row, first_c] = nb[:, 0]
            other[:, 0] = centre
            # geometry: centre + k-1 nearest others = k voxels; semantics: k nearest others
            geo = [geometry_chunk(pts, other[:, :k], centre) for k in KS]
            others = other[:, 1:]
            sem = semantic_chunk(P, pred, top3, margin, ent_norm, others, centre, C)
            out[s:e] = np.concatenate(geo + [col[s:e], sem], 1)
        bad = ~np.isfinite(out)
        nonfinite[scene] = int(bad.sum())
        out[bad] = 0.0
        np.save(part / f"{scene}_context.npy", out)
        info[scene] = {"n_voxels": n, "seconds": time.time() - ts}
        log(f"[context] {ds}/{split}/{scene}: {n} voxels, {out.shape[1]} features, {time.time() - ts:.1f}s, "
            f"non-finite replaced {nonfinite[scene]}")
    man = {"schema": SCHEMA, "dataset": ds, "split": split, "scenes": cloud.scenes,
           "sizes": [int(x) for x in cloud.sizes], "feature_names": gnames + snames,
           "n_geometric": len(gnames), "n_semantic": len(snames), "neighbourhoods_k": list(KS),
           "column_cells_m": list(CELLS), "dtype": "float32 (raw, un-normalised)",
           "split_restricted": True, "uses_ground_truth": False,
           "source_feature_cache_hash": fman["inference_config_hash"],
           "source_checkpoint_sha256": fman["source_checkpoint_sha256"], "nonfinite_replaced": nonfinite,
           "complete": max_points is None, "scene_info": info, "construction_seconds": time.time() - t_all,
           "disk_bytes": sum(f.stat().st_size for f in part.iterdir()), "created": now()}
    save_json(part / "manifest.json", man)
    if final.exists():
        shutil.rmtree(final)
    part.rename(final)
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "validation"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for sp in a.splits:
        if is_complete(a.dataset, sp) and not a.force:
            print(f"{a.dataset}/{sp}: context cache complete, skipping")
            continue
        build_split(a.dataset, sp)


if __name__ == "__main__":
    main()
