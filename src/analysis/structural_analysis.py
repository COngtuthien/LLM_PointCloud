"""Task 14 — spatial / structural failure analysis on VALIDATION voxels (exploratory, CPU only).

Unit of analysis: 0.06 m voxels of the validation windows (the resolution at which every model predicts);
voxel label = majority raw label (voxels whose majority is 'unlabelled' are skipped).
Geometric descriptors use XYZ only (k = 20 nearest voxels of the scene, labels never used as input):
eigenvalues l1>=l2>=l3 of the local covariance (normalised to sum 1), linearity (l1-l2)/l1,
planarity (l2-l3)/l1, scattering l3/l1, verticality 1-|n_z| (n = eigenvector of l3), local density
(k / volume of the k-NN ball), neighbourhood radius r_k, relative height above a local ground estimate
(minimum z over the 3x3 neighbourhood of 2 m x 2 m cells) and the local vertical extent.
Ground-truth labels are used only afterwards, to evaluate where errors/uncertainty occur.

Outputs: results/analysis/structure/<ds>_<model>.json, results/analysis/viz/<ds>_*.npz
Usage: python -m src.analysis.structural_analysis
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

from src.analysis.common import (ANA, CACHE, DATASETS_, MODELS_, class_names, derive, load_json, load_run_split,
                                 save_json, split_scenes)
from src.datasets.dataset_info import IGNORE, SPLIT_VAL
from src.utils.common import PROJECT_ROOT

OUT = ANA / "structure"
VIZ = ANA / "viz"
K_GEOM = 20
K_GRAPH = 8
SEG_LINK_M = 0.15      # same-label voxels closer than this belong to one GT segment
REGION_LINK_M = 0.25   # uncertain voxels closer than this belong to one uncertain region
UNC_FRACTION = 0.10    # uncertain set for region analysis = 10 % voxels with the smallest top-2 margin
DESC = ["linearity", "planarity", "scattering", "verticality", "log_density", "r_k", "rel_height",
        "vert_extent", "l1", "l2", "l3"]


# ----------------------------------------------------------------------------- geometry (model independent)

def scene_geometry(ds, scene):
    f = CACHE / ds / "validation" / f"{scene}_geom.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    root = PROJECT_ROOT / "datasets/processed" / ds / scene
    sp = np.load(root / "split.npy")
    xyz_all = np.load(root / "sub_xyz.npy", mmap_mode="r")
    man = load_json(PROJECT_ROOT / "datasets/processed" / ds / "split_manifest.json")["scenes"][scene]["split_protocol"]
    ax, org = np.array(man["principal_axis_xy"]), np.array(man["axis_origin_xy_local"])
    a, b = man["val_t_interval"]
    xyz_all = np.asarray(xyz_all)
    t = (xyz_all[:, :2].astype(np.float64) - org) @ ax
    near = np.flatnonzero((t >= a - 12) & (t <= b + 12))  # val window + buffer + a margin of context
    sup = xyz_all[near]
    vidx = np.flatnonzero(sp == SPLIT_VAL)
    q = xyz_all[vidx]
    tree = cKDTree(sup, leafsize=32, balanced_tree=False)
    feats = {k: np.empty(len(q), np.float32) for k in DESC}
    for s in range(0, len(q), 400_000):
        d, nb = tree.query(q[s:s + 400_000], k=K_GEOM, workers=8)
        P = sup[nb].astype(np.float64)
        Pc = P - P.mean(1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", Pc, Pc) / K_GEOM
        w, v = np.linalg.eigh(cov)  # ascending
        w = np.clip(w[:, ::-1], 1e-12, None)
        ws = w / w.sum(1, keepdims=True)
        sl = slice(s, s + len(nb))
        feats["l1"][sl], feats["l2"][sl], feats["l3"][sl] = ws[:, 0], ws[:, 1], ws[:, 2]
        feats["linearity"][sl] = (w[:, 0] - w[:, 1]) / w[:, 0]
        feats["planarity"][sl] = (w[:, 1] - w[:, 2]) / w[:, 0]
        feats["scattering"][sl] = w[:, 2] / w[:, 0]
        feats["verticality"][sl] = 1 - np.abs(v[:, 2, 0])
        rk = d[:, -1]
        feats["r_k"][sl] = rk
        feats["log_density"][sl] = np.log10(K_GEOM / (4 / 3 * np.pi * np.maximum(rk, 1e-3) ** 3))
        feats["vert_extent"][sl] = P[:, :, 2].max(1) - P[:, :, 2].min(1)
    # ground estimate: min z over 3x3 neighbourhood of 2 m cells (computed on the support cloud)
    cs = 2.0
    ij = np.floor(sup[:, :2] / cs).astype(np.int64)
    i0, j0 = ij.min(0)
    ij -= (i0, j0)
    nx, ny = ij.max(0) + 3
    zmin = np.full((nx, ny), np.inf, np.float32)
    np.minimum.at(zmin, (ij[:, 0] + 1, ij[:, 1] + 1), sup[:, 2])
    zz = np.full_like(zmin, np.inf)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            zz = np.minimum(zz, np.roll(np.roll(zmin, di, 0), dj, 1))
    qij = np.floor(q[:, :2] / cs).astype(np.int64) - (i0, j0) + 1
    qij = np.clip(qij, 0, [nx - 1, ny - 1])
    feats["rel_height"] = (q[:, 2] - zz[qij[:, 0], qij[:, 1]]).astype(np.float32)
    feats["index"] = vidx
    np.savez(f, **feats)
    return feats


def dataset_geometry(ds):
    parts = [scene_geometry(ds, s) for s in split_scenes(ds, "validation")]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


# ----------------------------------------------------------------------------- graphs on validation voxels

def knn_graph(xyz, k, max_d, mask_fn=None):
    tree = cKDTree(xyz, leafsize=32, balanced_tree=False)
    d, nb = tree.query(xyz, k=k + 1, workers=8)
    d, nb = d[:, 1:], nb[:, 1:]
    rows = np.repeat(np.arange(len(xyz)), k)
    ok = (d.ravel() <= max_d) & np.isfinite(d.ravel())
    r, c = rows[ok], nb.ravel()[ok]
    if mask_fn is not None:
        keep = mask_fn(r, c)
        r, c = r[keep], c[keep]
    return r, c, nb


def components(n, r, c):
    g = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def gt_segments(xyz, lab, scene):
    """Connected components of equal-label voxels (per scene) -> segment size of every voxel."""
    size = np.zeros(len(xyz), np.int64)
    for s in np.unique(scene):
        m = np.flatnonzero(scene == s)
        L = lab[m]
        r, c, _ = knn_graph(xyz[m], K_GRAPH, SEG_LINK_M, lambda r, c: L[r] == L[c])
        comp = components(len(m), r, c)
        cnt = np.bincount(comp)
        size[m] = cnt[comp]
    return size


def boundary_flags(xyz, lab, scene, k=16):
    out = np.zeros(len(xyz), bool)
    for s in np.unique(scene):
        m = np.flatnonzero(scene == s)
        _, nb = cKDTree(xyz[m]).query(xyz[m], k=k + 1, distance_upper_bound=0.5, workers=8)
        nb = nb[:, 1:]
        valid = nb < len(m)
        L = np.append(lab[m], IGNORE)
        nl = L[np.where(valid, nb, len(m))]
        out[m] = ((nl != lab[m][:, None]) & (nl != IGNORE) & valid).any(1)
    return out


def bin_table(x, edges, err, unc, labels=None):
    rows = []
    b = np.digitize(x, edges[1:-1])
    for i in range(len(edges) - 1):
        m = b == i
        n = int(m.sum())
        rows.append({"bin": labels[i] if labels else f"[{edges[i]:.3g},{edges[i + 1]:.3g})", "voxels": n,
                     "share": n / len(x), "error_rate": float(err[m].mean()) if n else None,
                     "mean_uncertainty_1mmargin": float(unc[m].mean()) if n else None,
                     "share_of_errors": float(err[m].sum() / max(err.sum(), 1))})
    return rows


def auc_sep(x, y):
    if len(np.unique(y)) < 2 or len(y) < 50:
        return None
    a = roc_auc_score(y, x)
    return float(max(a, 1 - a))


# ----------------------------------------------------------------------------- per run

def analyse(ds, m, G, segsize, bnd, rng):
    names = class_names(ds)
    C = len(names)
    R = load_run_split(ds, m, "validation")
    D = derive(R["P"], R["W"])
    lab = R["sub_labels"].astype(np.int64)
    ok = lab != IGNORE
    xyz, scene = R["xyz"], R["scene"]
    pred = D["pred"]
    err = (pred != lab) & ok
    unc = 1 - D["margin"]
    res = {"dataset": ds, "model": m, "unit": "validation voxels (0.06 m), majority label",
           "n_labelled_voxels": int(ok.sum()), "voxel_error_rate": float(err[ok].mean())}
    # (a) spatial clustering of errors / uncertainty
    _, _, nb = knn_graph(xyz, 16, np.inf)
    o = np.flatnonzero(ok)
    e = err.astype(np.float64)
    p_err = e[o].mean()
    nb_err = e[nb[o]].mean(1)
    res["error_clustering"] = {
        "P_error": p_err, "P_neighbour_error_given_error": float(nb_err[err[o]].mean()),
        "P_neighbour_error_given_correct": float(nb_err[~err[o]].mean()),
        "enrichment_ratio": float(nb_err[err[o]].mean() / p_err)}
    thr = np.quantile(D["margin"][o], UNC_FRACTION)
    uns = (D["margin"] <= thr) & ok
    nbu = uns.astype(np.float64)[nb[o]].mean(1)
    res["uncertainty_clustering"] = {"P_uncertain": float(uns[o].mean()),
                                     "P_neighbour_uncertain_given_uncertain": float(nbu[uns[o]].mean()),
                                     "enrichment_ratio": float(nbu[uns[o]].mean() / uns[o].mean())}
    # (b) boundaries
    res["boundary"] = {"share_voxels_at_gt_boundary": float(bnd[o].mean()),
                       "error_rate_boundary": float(err[o][bnd[o]].mean()),
                       "error_rate_interior": float(err[o][~bnd[o]].mean()),
                       "share_of_errors_at_boundary": float(err[o][bnd[o]].sum() / max(err[o].sum(), 1)),
                       "mean_uncertainty_boundary": float(unc[o][bnd[o]].mean()),
                       "mean_uncertainty_interior": float(unc[o][~bnd[o]].mean()),
                       "share_uncertain_at_boundary": float(bnd[o][uns[o]].mean())}
    # (c) object (GT segment) size, (d) density, (e) relative height
    res["segment_size"] = bin_table(segsize[o].astype(float), np.array([0, 10, 100, 1000, 10000, 1e12]),
                                    err[o], unc[o], ["<10", "10-100", "100-1k", "1k-10k", ">10k"])
    dq = np.quantile(G["log_density"][o], [0, .2, .4, .6, .8, 1.0])
    dq[-1] += 1e-6
    res["density_quintiles"] = bin_table(G["log_density"][o], dq, err[o], unc[o],
                                         ["Q1 (sparsest)", "Q2", "Q3", "Q4", "Q5 (densest)"])
    res["relative_height"] = bin_table(G["rel_height"][o], np.array([-1e9, 0.3, 1.0, 3.0, 8.0, 1e9]), err[o], unc[o],
                                       ["<0.3 m", "0.3-1 m", "1-3 m", "3-8 m", ">8 m"])
    # per-class mean geometry (descriptor table) and descriptor ranges of errors vs correct
    res["class_geometry_median"] = {names[c]: {k: float(np.median(G[k][o][lab[o] == c])) for k in DESC}
                                    for c in range(C) if (lab[o] == c).any()}
    # (f) do geometric descriptors separate the most confused pairs? (on uncertain voxels of that pair)
    pairs = {}
    t2 = D["top3"][:, :2]
    for a in range(C):
        for b in range(a + 1, C):
            cand = ok & (((t2[:, 0] == a) & (t2[:, 1] == b)) | ((t2[:, 0] == b) & (t2[:, 1] == a)))
            gt_ab = cand & ((lab == a) | (lab == b))
            nerr = int((gt_ab & err).sum())
            if nerr < 200:
                continue
            pairs[(a, b)] = (cand, gt_ab, nerr)
    top_pairs = sorted(pairs.items(), key=lambda kv: -kv[1][2])[:5]
    pr_out = []
    for (a, b), (cand, gt_ab, nerr) in top_pairs:
        sel = np.flatnonzero(gt_ab & uns)
        allp = np.flatnonzero(ok & ((lab == a) | (lab == b)))
        if len(sel) > 200_000:
            sel = rng.choice(sel, 200_000, replace=False)
        if len(allp) > 200_000:
            allp = rng.choice(allp, 200_000, replace=False)
        y_u, y_a = (lab[sel] == a).astype(int), (lab[allp] == a).astype(int)
        desc = {k: {"AUC_uncertain_voxels": auc_sep(G[k][sel], y_u), "AUC_all_voxels": auc_sep(G[k][allp], y_a),
                    "median_a_uncertain": float(np.median(G[k][sel][y_u == 1])) if (y_u == 1).any() else None,
                    "median_b_uncertain": float(np.median(G[k][sel][y_u == 0])) if (y_u == 0).any() else None}
                for k in DESC}
        best = sorted([(k, v["AUC_uncertain_voxels"]) for k, v in desc.items() if v["AUC_uncertain_voxels"]],
                      key=lambda kv: -kv[1])[:3]
        pr_out.append({"pair": f"{names[a]} / {names[b]}", "errors_with_pair_as_top2": nerr,
                       "uncertain_voxels_of_pair": int(len(sel)),
                       "model_prob_AUC_uncertain": auc_sep(R["P"][sel, a], y_u) if len(sel) else None,
                       "best_descriptors_uncertain": best, "descriptors": desc})
    res["pair_separability"] = pr_out
    # (g) region-level grouping of uncertain voxels
    ui = np.flatnonzero(uns)
    r, c, _ = knn_graph(xyz[ui], K_GRAPH, REGION_LINK_M,
                        lambda r, c: scene[ui][r] == scene[ui][c])
    comp = components(len(ui), r, c)
    sz = np.bincount(comp)
    lo, hi = np.minimum(t2[ui, 0], t2[ui, 1]), np.maximum(t2[ui, 0], t2[ui, 1])
    pair_id = lo * C + hi
    # modal candidate pair per region and consistency
    key = comp.astype(np.int64) * (C * C) + pair_id
    uk, cnt = np.unique(key, return_counts=True)
    reg = uk // (C * C)
    best_cnt = np.zeros(len(sz), np.int64)
    np.maximum.at(best_cnt, reg, cnt)
    # region-level oracle: one label per region (best of the region's GT labels within the candidate set)
    lab_u = lab[ui]
    err_u = err[ui]
    in2 = ((t2[ui, 0] == lab_u) | (t2[ui, 1] == lab_u)) & (lab_u != IGNORE)
    k2 = comp.astype(np.int64) * C + np.where(lab_u == IGNORE, 0, lab_u)
    uk2, c2 = np.unique(k2[in2], return_counts=True)
    best_lab_cnt = np.zeros(len(sz), np.int64)
    np.maximum.at(best_lab_cnt, uk2 // C, c2)
    n_lab_u = np.bincount(comp, weights=(lab_u != IGNORE)).astype(np.int64)
    point_oracle_correct = int(in2.sum())  # per-point top-2 oracle: correct iff GT within top-2
    region_oracle_correct = int(best_lab_cnt.sum())
    orig_correct = int(((~err_u) & (lab_u != IGNORE)).sum())
    res["regions"] = {
        "uncertain_definition": f"{int(UNC_FRACTION * 100)}% labelled validation voxels with the smallest top-2 margin "
                                f"(margin <= {thr:.4f})",
        "link_distance_m": REGION_LINK_M, "n_uncertain_voxels": int(len(ui)), "n_regions": int(len(sz)),
        "n_singletons": int((sz == 1).sum()), "size_median": float(np.median(sz)),
        "size_p90": float(np.percentile(sz, 90)), "size_max": int(sz.max()),
        "share_voxels_in_regions_ge10": float(sz[sz >= 10].sum() / len(ui)),
        "share_voxels_in_regions_ge100": float(sz[sz >= 100].sum() / len(ui)),
        "n_regions_ge10": int((sz >= 10).sum()), "n_regions_ge100": int((sz >= 100).sum()),
        "request_reduction_factor_all_regions": float(len(ui) / len(sz)),
        "request_reduction_factor_regions_ge10": float(sz[sz >= 10].sum() / max((sz >= 10).sum(), 1)),
        "candidate_pair_consistency": float(best_cnt.sum() / len(ui)),
        "errors_in_uncertain_set": int(err_u.sum()), "share_of_all_voxel_errors": float(err_u.sum() / max(err.sum(), 1)),
        "original_correct_in_set": orig_correct, "point_level_top2_oracle_correct": point_oracle_correct,
        "region_level_top2_oracle_correct": region_oracle_correct,
        "region_oracle_retains_share_of_point_oracle_gain": float(
            (region_oracle_correct - orig_correct) / max(point_oracle_correct - orig_correct, 1)),
        "labelled_voxels_in_set": int(n_lab_u.sum())}
    return res, D, err, unc


def make_viz(ds, per_model, xyz, lab, scene, G, best_model):
    """Two 30 m x 30 m crops: representative (centre of the first window) and failure (max uncertain density)."""
    VIZ.mkdir(parents=True, exist_ok=True)
    names = class_names(ds)
    D0 = per_model[best_model]
    s0 = 0
    m0 = np.flatnonzero(scene == s0)
    centre_rep = np.median(xyz[m0, :2], 0)
    # failure crop: 30 m cell with most uncertain voxels of the best model (all scenes)
    unc = per_model[best_model]["unc"]
    top = unc >= np.quantile(unc, 0.9)
    cell = np.floor(xyz[:, :2] / 30).astype(np.int64)
    key = scene.astype(np.int64) * 10 ** 12 + (cell[:, 0] + 10 ** 5) * 10 ** 6 + (cell[:, 1] + 10 ** 5)
    uk, cnt = np.unique(key[top], return_counts=True)
    kbest = uk[np.argmax(cnt)]
    sel_f = np.flatnonzero(key == kbest)
    crops = {"representative": (s0, centre_rep), "failure": (int(scene[sel_f[0]]), xyz[sel_f, :2].mean(0))}
    meta = {}
    for name, (s, c) in crops.items():
        msk = np.flatnonzero((scene == s) & (np.abs(xyz[:, 0] - c[0]) < 15) & (np.abs(xyz[:, 1] - c[1]) < 15))
        rng = np.random.default_rng(0)
        if len(msk) > 80_000:
            msk = np.sort(rng.choice(msk, 80_000, replace=False))
        arr = {"xyz": (xyz[msk] - np.r_[c, xyz[msk, 2].min()]).astype(np.float32), "gt": lab[msk].astype(np.uint8),
               "rel_height": G["rel_height"][msk].astype(np.float16)}
        for mm, d in per_model.items():
            arr[f"pred_{mm}"] = d["pred"][msk].astype(np.uint8)
            arr[f"margin_{mm}"] = d["margin"][msk].astype(np.float16)
        np.savez_compressed(VIZ / f"{ds}_{name}.npz", **arr)
        meta[name] = {"scene_index": s, "centre_xy_local": c, "n_voxels": int(len(msk)), "size_m": 30}
    # overview of the validation windows (top-down), best model
    rng = np.random.default_rng(1)
    pick = np.sort(rng.choice(len(xyz), min(300_000, len(xyz)), replace=False))
    np.savez_compressed(VIZ / f"{ds}_overview_{best_model}.npz", xy=xyz[pick, :2].astype(np.float32),
                        scene=scene[pick].astype(np.int8), gt=lab[pick].astype(np.uint8),
                        err=per_model[best_model]["err"][pick].astype(np.uint8),
                        margin=per_model[best_model]["margin"][pick].astype(np.float16))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS_)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        t0 = time.time()
        G = dataset_geometry(ds)
        R0 = load_run_split(ds, MODELS_[0], "validation")
        if not np.array_equal(G["index"], R0["sub_index"].astype(np.int64)):
            raise RuntimeError("geometry cache order differs from prediction order")
        lab = R0["sub_labels"].astype(np.int64)
        xyz, scene = R0["xyz"], R0["scene"]
        segsize = gt_segments(xyz, lab, scene)
        bnd = boundary_flags(xyz, lab, scene)
        print(ds, "geometry/segments/boundaries", f"{time.time() - t0:.0f}s", flush=True)
        per_model = {}
        rng = np.random.default_rng(0)
        best = None
        for m in MODELS_:
            res, D, err, unc = analyse(ds, m, G, segsize, bnd, rng)
            save_json(OUT / f"{ds}_{m}.json", res)
            per_model[m] = {"pred": D["pred"], "margin": D["margin"], "err": err, "unc": unc}
            val = load_json(PROJECT_ROOT / f"outputs/previous_work/{ds}/{m}/metrics/validation_metrics.json")
            score = val["validation_full_resolution"]["mIoU"]
            if best is None or score > best[1]:
                best = (m, score)
            print(ds, m, f"{time.time() - t0:.0f}s", flush=True)
        meta = make_viz(ds, per_model, xyz, lab, scene, G, best[0])
        # geometry summary per class (model independent)
        names = class_names(ds)
        ok = lab != IGNORE
        gsum = {"dataset": ds, "best_val_model_for_viz": best[0], "viz": meta,
                "descriptor_definitions": __doc__,
                "segment_size_median_by_class": {names[c]: float(np.median(segsize[ok & (lab == c)])) for c in range(len(names))},
                "class_descriptor_medians": {names[c]: {k: float(np.median(G[k][ok & (lab == c)])) for k in DESC}
                                             for c in range(len(names))}}
        # descriptor histograms per class for figures
        hist = {}
        for k, rngk in (("linearity", (0, 1)), ("planarity", (0, 1)), ("scattering", (0, 0.5)),
                        ("verticality", (0, 1)), ("rel_height", (-1, 20)), ("log_density", (1, 4.5))):
            e = np.linspace(*rngk, 41)
            hist[f"{k}_edges"] = e
            for c in range(len(names)):
                h = np.histogram(np.clip(G[k][ok & (lab == c)], e[0], e[-1]), e)[0]
                hist[f"{k}_{c}"] = h / max(h.sum(), 1)
        np.savez_compressed(OUT / f"{ds}_descriptor_hist.npz", **hist)
        save_json(OUT / f"{ds}_geometry_summary.json", gsum)


if __name__ == "__main__":
    main()
