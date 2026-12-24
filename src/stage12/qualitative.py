"""QUAL|ds - qualitative panels on the held-out scene (backbone seed 42, head seed 42: the only setting with E1).

Regions are 25 m tiles chosen by fixed rules, not by eye (LG-CPAR Full, 5 % gate, raw points):
  success     largest net number of corrected points
  regression  largest net number of introduced errors
  ambiguous   largest min(corrected, introduced): the same candidates are both repaired and damaged
  failure     most initially wrong points whose label is outside Top-2 (no Top-2 method can repair them)
Renders contain dataset geometry: results/stage12/qualitative is private and excluded from publication.
"""
from __future__ import annotations

import numpy as np

from src.stage12.common import RES, class_names, load_head12, load_json, now, save_json  # noqa: F401
from src.stage12.evaluate import eval_dir

QD = RES / "qualitative"
PAL = {"Toronto3D": ["#7f7f7f", "#f2e205", "#2ca02c", "#c58c5c", "#17becf", "#9467bd", "#1f4fd8", "#e377c2"],
       "ParisLille3D": ["#7f7f7f", "#c58c5c", "#9467bd", "#f2a600", "#17becf", "#e377c2", "#d62728", "#1f4fd8", "#2ca02c"]}
ERR = [("unchanged correct", "#d9d9d9"), ("unchanged wrong", "#f2a600"), ("wrong → correct", "#0072b2"), ("correct → wrong", "#d62728")]


def project(x, az, el):
    """Orthographic camera looking down at elevation el from azimuth az: (right, up, nearness)."""
    a, e = np.deg2rad(az), np.deg2rad(el)
    c = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])       # scene -> camera
    r = np.array([-np.sin(a), np.cos(a), 0.0])
    return x @ r, x @ np.cross(c, r), x @ c


def run_qual(ds, log=print):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.datasets.dataset_info import DATASETS
    from src.stage08.evaluate import Truth
    from src.analysis.common import voxel_counts
    names, scenes = class_names(ds), DATASETS[ds]["heldout"]
    tr = Truth(ds, "heldout", scenes)
    xyz = np.concatenate([voxel_counts(ds, "heldout", s)["xyz"] for s in scenes])
    P = eval_dir(ds, 42) / "predictions"
    top3 = np.load(P / "E0_heldout.npz")["top3"].astype(int)
    t1, t2 = top3[:, 0], top3[:, 1]
    pred = {"E0 - Backbone": t1, "E1 - Context Refinement": np.load(P / "E1__h42_all_heldout.npz")["final"].astype(int),
            "LG-CPAR w/o LLM Prior": np.load(P / "A1hist_P_heldout.npz")["final"].astype(int),
            "LG-CPAR Full": np.load(P / "A0_P_heldout.npz")["final"].astype(int)}
    f, lab, W, ar = pred["LG-CPAR Full"], tr.sub_labels.astype(int), tr.W, np.arange(len(t1))
    S = f != t1
    cor, intro = np.where(S, W[ar, t2], 0), np.where(S, W[ar, t1], 0)
    out2 = W.sum(1) - W[ar, t1] - W[ar, t2]
    agg = lambda v: np.bincount(tr.tile, weights=v, minlength=tr.n_tiles)  # noqa: E731
    C, I, O = agg(cor), agg(intro), agg(out2)
    used, regions = set(), {}
    for k, sc in (("success", C - I), ("regression", I - C), ("ambiguous", np.minimum(C, I)), ("failure", O)):
        t = next(int(x) for x in np.argsort(-sc) if int(x) not in used)
        used.add(t)
        regions[k] = (t, float(sc[t]))
    QD.mkdir(parents=True, exist_ok=True)
    meta = {"dataset": ds, "scene": scenes, "backbone_seed": 42, "head_seed": 42, "created": now(), "rules": __doc__, "regions": {}}
    cam = {"azimuth_deg": 45, "elevation_deg": 50, "projection": "orthographic"}
    for k, (t, score) in regions.items():
        m = np.flatnonzero((tr.tile == t) & (lab != 255))
        X = xyz[m]
        # zoom window (6 m): centre = the 2 m cell with the most relevant points of this category
        w = (cor + intro)[m] if k != "failure" else out2[m]
        cell = np.floor((X[:, :2] - X[:, :2].min(0)) / 2).astype(int)
        key = cell[:, 0] * 1000 + cell[:, 1]
        u, inv = np.unique(key, return_inverse=True)
        b = np.bincount(inv, weights=w).argmax()
        cen = X[inv == b].mean(0)
        zm = (np.abs(X[:, :2] - cen[:2]) < 3).all(1)
        ok0, ok1 = t1[m] == lab[m], f[m] == lab[m]
        e = np.where(ok0 & ok1, 0, np.where(~ok0 & ~ok1, 1, np.where(~ok0 & ok1, 2, 3)))
        U, V, D = project(X, cam["azimuth_deg"], cam["elevation_deg"])
        cols = np.array(PAL[ds])
        panels = [("(a) Ground truth", cols[lab[m]])] + [(f"({c}) {n}", cols[p[m]]) for c, (n, p) in zip("bcde", pred.items())] + \
                 [("(f) Error transitions, Full vs E0", np.array([c for _, c in ERR])[e])]
        fig, ax = plt.subplots(5, 3, figsize=(7.2, 7.8), gridspec_kw={"height_ratios": [1.25, 1, 0.12, 1.25, 1]})
        for a in ax[2]:
            a.axis("off")
        for i, (title, c) in enumerate(panels):
            for z, a in ((0, ax[3 * (i // 3), i % 3]), (1, ax[3 * (i // 3) + 1, i % 3])):
                q = np.flatnonzero(zm) if z else np.arange(len(m))
                o = q[np.argsort(D[q], kind="stable")]
                if i == 5:                       # changed points are drawn last so that they stay visible
                    o = o[np.argsort(e[o] >= 2, kind="stable")]
                a.scatter(U[o], V[o], c=c[o], s=3.2 if z else 0.35, linewidths=0, rasterized=True)
                a.set_aspect("equal")
                a.set_xticks([]); a.set_yticks([])
                a.set_xlim(U[q].min(), U[q].max()); a.set_ylim(V[q].min(), V[q].max())
                for sp in a.spines.values():
                    sp.set_visible(bool(z)); sp.set_color("#666666"); sp.set_linewidth(0.6)
                if not z:
                    a.set_title(title, fontsize=7.5)
                    zz = np.flatnonzero(zm)
                    a.add_patch(plt.Rectangle((U[zz].min(), V[zz].min()), np.ptp(U[zz]), np.ptp(V[zz]), fill=False, ec="#191919", lw=0.7))
        pres = sorted(set(lab[m]) | set(np.concatenate([p[m] for p in pred.values()])))
        h1 = [plt.Line2D([], [], ls="", marker="o", ms=4, color=cols[c], label=names[c].replace("_", " ")) for c in pres]
        h2 = [plt.Line2D([], [], ls="", marker="o", ms=4, color=c, label=n) for n, c in ERR]
        fig.legend(handles=h1, ncol=min(len(h1), 9), loc="lower center", bbox_to_anchor=(0.5, 0.0), fontsize=6.5, frameon=False)
        fig.legend(handles=h2, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.025), fontsize=6.5, frameon=False)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.045, wspace=0.03, hspace=0.08)
        name = f"Qual_{ds}_{k}"
        for ext in ("png", "pdf"):
            fig.savefig(QD / f"{name}.{ext}", dpi=600 if ext == "png" else 300, bbox_inches="tight")
        fig.savefig(QD / f"{name}_preview.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        pr = t1[m] * len(names) + t2[m]
        sw = S[m]
        tp = np.bincount(pr[sw] if sw.any() else pr, minlength=len(names) ** 2).argmax()
        meta["regions"][k] = {"tile": t, "rule_score_raw_points": score, "corrected_raw": float(C[t]), "introduced_raw": float(I[t]),
                              "outside_top2_raw": float(O[t]), "voxels": int(len(m)), "camera": cam,
                              "bounds_xyz_min": X.min(0).tolist(), "bounds_xyz_max": X.max(0).tolist(),
                              "zoom_centre_xy": cen[:2].tolist(), "zoom_half_width_m": 3.0,
                              "dominant_switched_pair": [names[tp // len(names)], names[tp % len(names)]],
                              "voxel_transitions": {n: int((e == i).sum()) for i, (n, _) in enumerate(ERR)}}
        log(f"{name}: {meta['regions'][k]}")
    save_json(QD / f"{ds}_regions.json", meta)
