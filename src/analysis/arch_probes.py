"""Task 04 — measured architecture probes on real validation patches (CPU only, no training).

* PointNet++ MSG: how often the radius constraint is active in the top-k ball query (i.e. whether the two
  grouping scales really differ, or degenerate into k-NN of different k).
* KPConv: radius-neighbour counts per layer vs the max_neighbors=40 cap (truncation) and shadow padding.
* DGCNN: overlap between the k-NN graphs of successive EdgeConv layers with the trained checkpoint
  (dynamic graph check) and spatial extent of feature-space neighbours.
* RandLA-Net: points per layer and spatial extent of the k=16 neighbourhoods.

Output: results/analysis/verification/architecture_probes.json
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree

from src.analysis.common import ANA, DATASETS_, exp_dir, load_json, save_json
from src.datasets.patch_dataset import CoveragePatches, SplitCloud, collate_kpconv, collate_randla, grid_sub_np
from src.training.trainer import load_config

N_PATCH = 8


def patches(ds, M, N, n=N_PATCH, cloud=None):
    cloud = cloud or SplitCloud(ds, "validation")
    cov = CoveragePatches(cloud, M, N, seed=0)
    idx = np.linspace(0, len(cov) - 1, n).astype(int)
    return [cov[i] for i in idx], cloud


def probe_pointnet2(ds, cloud):
    from src.models.pointnet2_msg import farthest_point_sample, index_points, square_distance
    cfg = load_config(ds, "PointNet2_MSG")
    a = cfg["model_cfg"]["arch"]
    s = a["radii_scale"]
    radii = [[0.05 * s, 0.1 * s], [0.1 * s, 0.2 * s], [0.2 * s, 0.4 * s], [0.4 * s, 0.8 * s]]
    ns = [16, 32]
    ps, _ = patches(ds, 16384, 4096, cloud=cloud)
    xyz = torch.from_numpy(np.stack([p["xyz"] for p in ps])).float()
    out = []
    cur = xyz
    for lvl, npt in enumerate(a["npoints"]):
        fps = farthest_point_sample(cur, min(npt, cur.shape[1]), random_start=False)
        new = index_points(cur, fps)
        d2 = square_distance(new, cur)
        for r, k in zip(radii[lvl], ns):
            dk, _ = d2.topk(min(k, cur.shape[1]), dim=-1, largest=False)
            dk = dk.sqrt()
            padded = dk > r
            out.append({"level": lvl + 1, "npoint": npt, "radius_m": r, "nsample": k,
                        "share_groups_radius_active": float(padded.any(-1).float().mean()),
                        "share_slots_padded": float(padded.float().mean()),
                        "median_dist_kth_neighbour_m": float(dk[..., -1].median()),
                        "median_effective_radius_m": float(torch.where(padded, torch.zeros_like(dk), dk).max(-1)[0].median())})
        cur = new
    return {"patches": len(ps), "input_points": 4096, "levels": out}


def probe_kpconv(ds, cloud):
    cfg = load_config(ds, "KPConv")["model_cfg"]["pipeline"]
    ps, _ = patches(ds, 16384, 16384, n=4, cloud=cloud)
    dl0, H, cr = cfg["first_subsampling_dl"], cfg["max_neighbors"], cfg["conv_radius"]
    out = []
    pts_l = [p["xyz"] for p in ps]
    for l in range(cfg["num_layers"]):
        if l > 0:
            pts_l = [grid_sub_np(p, dl0 * 2 ** l) for p in pts_l]
        r = cr * dl0 * 2 ** l
        cnt = np.concatenate([cKDTree(p).query_ball_point(p, r, return_length=True) for p in pts_l])
        out.append({"layer": l, "grid_dl_m": dl0 * 2 ** l, "radius_m": r, "points_per_patch_mean": float(np.mean([len(p) for p in pts_l])),
                    "neighbours_median_uncapped": float(np.median(cnt)), "neighbours_p90_uncapped": float(np.percentile(cnt, 90)),
                    "share_rows_truncated_at_cap": float((cnt > H).mean()),
                    "share_neighbours_dropped_by_cap": float(np.clip(cnt - H, 0, None).sum() / cnt.sum()),
                    "share_slots_shadow": float(np.clip(H - cnt, 0, None).sum() / (H * len(cnt)))})
    return {"patches": len(ps), "max_neighbors": H, "layers": out}


def probe_dgcnn(ds, cloud):
    import src.models.dgcnn as dg
    from src.models import build_model
    ck = torch.load(exp_dir(ds, "DGCNN") / "checkpoints/best.pth", map_location="cpu", weights_only=False)
    model = build_model("DGCNN", len(load_json(exp_dir(ds, "DGCNN") / "model_summary.json")["class_names"]),
                        ck["config"]["model_cfg"])
    model.load_state_dict(ck["model"])
    model.eval()
    ps, _ = patches(ds, 16384, 4096, n=2, cloud=cloud)
    xyz = torch.from_numpy(np.stack([p["xyz"] for p in ps])).float()
    rec = []
    orig = dg.knn

    def spy(x, k):
        idx = orig(x, k)
        rec.append(idx.clone())
        return idx

    dg.knn = spy
    try:
        with torch.no_grad():
            model({"xyz": xyz})
    finally:
        dg.knn = orig
    res = {"graphs_built": len(rec)}
    g0 = rec[0]
    B, N, k = g0.shape
    for li in range(1, len(rec)):
        gi = rec[li]
        ov = (gi.unsqueeze(-1) == g0.unsqueeze(-2)).any(-1).float().mean()
        res[f"layer{li + 1}_edges_shared_with_xyz_graph"] = float(ov)
    for li, g in enumerate(rec):
        nb = torch.gather(xyz, 1,
                          g.reshape(B, -1, 1).expand(-1, -1, 3)).reshape(B, N, k, 3)
        dist = (nb - xyz.unsqueeze(2)).norm(dim=-1)
        res[f"layer{li + 1}_median_spatial_dist_to_neighbours_m"] = float(dist[..., 1:].median())
        res[f"layer{li + 1}_p90_spatial_dist_to_neighbours_m"] = float(torch.quantile(dist[..., 1:].reshape(-1)[:2_000_000], 0.9))
    return res


def probe_randla(ds, cloud):
    cfg = load_config(ds, "RandLANet")["model_cfg"]["pipeline"]
    ps, _ = patches(ds, 65536, 65536, n=1, cloud=cloud)
    b = collate_randla([ps[0]], cfg)
    out = []
    for li, (x, nb) in enumerate(zip(b["xyz"], b["neigh_idx"])):
        x, nb = x[0].numpy(), nb[0].numpy()
        d = np.linalg.norm(x[nb[:, -1]] - x, axis=1)
        out.append({"layer": li, "points": int(len(x)), "median_dist_16th_neighbour_m": float(np.median(d)),
                    "p90_dist_16th_neighbour_m": float(np.percentile(d, 90))})
    return {"layers": out, "patch_extent_m": float(np.ptp(ps[0]["xyz"][:, :2], 0).max())}


def main():
    torch.set_num_threads(4)
    res = {}
    for ds in DATASETS_:
        cloud = SplitCloud(ds, "validation")
        res[ds] = {"PointNet2_MSG": probe_pointnet2(ds, cloud), "KPConv": probe_kpconv(ds, cloud),
                   "DGCNN": probe_dgcnn(ds, cloud), "RandLANet": probe_randla(ds, cloud)}
        res[ds]["patch_extent"] = {}
        for name, (M, N) in {"dense_16384": (16384, 4096), "kpconv_16384": (16384, 16384), "randla_65536": (65536, 65536)}.items():
            ps, _ = patches(ds, M, N, n=4, cloud=cloud)
            ext = [float(np.ptp(cloud.points[p["scene"]][p["nbr"]][:, :2], 0).max()) for p in ps]
            res[ds]["patch_extent"][name] = {"M": M, "N": N, "median_xy_extent_m": float(np.median(ext))}
        print(ds, "done", flush=True)
    save_json(ANA / "verification/architecture_probes.json", res)


if __name__ == "__main__":
    main()
