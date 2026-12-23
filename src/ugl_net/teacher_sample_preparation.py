"""Stage 05B — LOCAL candidate manifests for a future (Stage 06) LLM-teacher pilot. NOTHING is sent anywhere.

Source: TRAINING split only (backbone predictions there are IN-SAMPLE). Candidate pool = labelled training voxels in
the scene-wise 10 % lowest-margin set (the E2 training pool), i.e. selected by a label-free rule.

Spatial roles: every (scene, 20 m x 20 m tile) is assigned deterministically (seeded permutation of the sorted
tile list) to prompt_development (10 %), pilot_assessment (20 %) or teacher_generation (70 %). Anchors must lie at
least 1 m inside their tile. Teacher responses for pilot_assessment anchors must never enter a distillation cache.

De-duplication: at most one anchor per (scene, 5 m cell, directed candidate pair) cluster (the lowest-margin
voxel, ties by voxel position); in the pilot at most one anchor per (scene, 5 m cell) overall.

Pilot inventory (per dataset):
  prompt_development    label-free sampling, stratified by directed candidate pair (sqrt allocation)
  pilot_natural         label-free sampling, same rule, from pilot_assessment tiles
  pilot_label_balanced  DIAGNOSTIC ONLY, selected WITH ground truth (half top-1 correct, half top-2 correct);
                        not an unbiased estimate of anything; the label is never placed in the payload.

Outputs (private, remote HDD, outputs/ugl_net/stage05b/teacher_candidates/<ds>/):
  payload_candidates.jsonl           label-free fields only (schema PAYLOAD_SCHEMA) — NOT to be transmitted
                                     before the dataset / API permission checklist is resolved
  evaluation_manifest_PRIVATE.jsonl  sample id -> scene, voxel, xyz, ground truth, role (never sent anywhere)
  generation_pool.npz                all teacher_generation cluster anchors (ids only, no payload yet)
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd

from src.ugl_net import context_features as cf
from src.ugl_net.calibration import OUT_B
from src.ugl_net.common import PROJECT_ROOT, class_names, load_json
from src.ugl_net.error_diagnostics import _load_split_arrays
from src.ugl_net.uncertainty_gate import scene_ranks, select

ROLES = ("prompt_development", "pilot_assessment", "teacher_generation")
FORBIDDEN_PAYLOAD_KEYS = {"label", "labels", "gt", "ground_truth", "true_class", "correct", "is_correct", "top1_correct",
                          "top2_correct", "outside_top2", "answer", "target", "scene", "xyz", "x", "y", "z",
                          "coordinates", "path", "file", "sub_index", "voxel_index", "voxel", "role",
                          "selection_used_labels", "subset_type", "user", "server"}
PAYLOAD_SCHEMA = {
    "sample_id": "anonymous id (salted hash; salt kept privately)",
    "class_vocabulary": "class names of the dataset benchmark",
    "candidates": {"top1": "class", "top2": "class"},
    "probabilities": {"top1": "p", "top2": "p", "top3_class": "class", "top3": "p"},
    "margin": "p_top1 - p_top2", "normalised_entropy": "entropy / ln C",
    "local_geometry": "k16/k32 covariance shape descriptors (linearity, planarity, scattering, verticality, "
                      "omnivariance, eigenentropy, principal_vertical, extent std in m, neighbourhood radius in m)",
    "relative_height_m": "height above local / column minima and below maxima (no absolute coordinates)",
    "local_density": "voxels in the 2 m column, k32 radius",
    "neighbour_predicted_classes_k32": "mean neighbour probability per class (>= 0.01), from frozen predictions",
    "candidate_support": "fraction / mean probability of neighbours supporting top-1 and top-2",
    "neighbour_context": "k16 mean neighbour margin, k32 normalised entropy of the mean distribution",
}


def _salt():
    p = OUT_B / "teacher_candidates" / "SALT_PRIVATE.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text(os.urandom(16).hex())
    return p.read_text().strip()


def anon_id(ds, scene, voxel, salt):
    return "s" + hashlib.sha256(f"{salt}|{ds}|{scene}|{int(voxel)}".encode()).hexdigest()[:12]


def assign_roles(keys, fractions, seed):
    """keys: sorted unique (scene_idx, tx, ty) rows -> role index per key (deterministic)."""
    perm = np.random.default_rng(seed).permutation(len(keys))
    cut = np.cumsum([fractions[r] for r in ROLES])
    pos = np.empty(len(keys), np.float64)
    pos[perm] = (np.arange(len(keys)) + 0.5) / len(keys)
    return np.searchsorted(cut, pos, side="left").clip(0, len(ROLES) - 1)


def sqrt_allocation(counts: dict, n: int):
    """Largest-remainder allocation proportional to sqrt(cluster count), capped by availability."""
    keys = [k for k, v in counts.items() if v > 0]
    alloc = {k: 0 for k in keys}
    remaining = n
    while remaining > 0 and keys:
        w = np.array([np.sqrt(counts[k]) for k in keys])
        q = remaining * w / w.sum()
        base = np.floor(q).astype(int)
        rem = q - base
        for k, b in zip(keys, base):
            alloc[k] += int(b)
        left = remaining - int(base.sum())
        for i in np.argsort(-rem, kind="stable")[:left]:
            alloc[keys[i]] += 1
        over = 0
        for k in keys:
            if alloc[k] > counts[k]:
                over += alloc[k] - counts[k]
                alloc[k] = counts[k]
        keys = [k for k in keys if alloc[k] < counts[k]]
        remaining = over
    return alloc


def build_payload(row_ctx, fidx, names, t1, t2, t3, p3, margin, ent_norm, sid):
    g = lambda n: float(row_ctx[fidx[n]])  # noqa: E731
    r3 = lambda v: round(float(v), 3)  # noqa: E731
    geo = {}
    for k in (16, 32):
        geo[f"k{k}"] = {n: r3(g(f"g{k}_{n}")) for n in ("linearity", "planarity", "scattering", "verticality",
                                                        "omnivariance", "eigenentropy", "principal_vertical")}
        geo[f"k{k}"]["extent_std_m"] = [r3(np.exp(g(f"g{k}_log_ext{i}"))) for i in (1, 2, 3)]
        geo[f"k{k}"]["radius_m"] = r3(np.exp(g(f"g{k}_log_radius")))
    nb = {n: r3(g(f"s32_meanprob_{n}")) for n in names if g(f"s32_meanprob_{n}") >= 0.01}
    return {"sample_id": sid, "class_vocabulary": list(names),
            "candidates": {"top1": names[t1], "top2": names[t2]},
            "probabilities": {"top1": r3(p3[0]), "top2": r3(p3[1]), "top3_class": names[t3], "top3": r3(p3[2])},
            "margin": r3(margin), "normalised_entropy": r3(ent_norm), "local_geometry": geo,
            "relative_height_m": {"above_local_min_k32": r3(g("g32_z_above_min")),
                                  "below_local_max_k32": r3(g("g32_z_below_max")),
                                  "above_column_min_2m": r3(g("col2_z_above_min")),
                                  "below_column_max_2m": r3(g("col2_z_below_max")),
                                  "above_column_min_5m": r3(g("col5_z_above_min"))},
            "local_density": {"voxels_in_2m_column": int(round(np.exp(g("col2_log_count")))),
                              "k32_radius_m": r3(np.exp(g("g32_log_radius")))},
            "neighbour_predicted_classes_k32": nb,
            "candidate_support": {f"{w}_k{k}": r3(g(f"s{k}_{w}")) for k in (16, 32)
                                  for w in ("agree_top1", "agree_top2", "support_top1", "support_top2")},
            "neighbour_context": {"mean_margin_k16": r3(g("s16_mean_margin")),
                                  "mean_distribution_entropy_k32": r3(g("s32_mean_entropy_norm"))}}


def payload_violations(p: dict):
    """Keys anywhere in the payload that are forbidden; strings that look like paths."""
    bad = []

    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if k.lower() in FORBIDDEN_PAYLOAD_KEYS:
                    bad.append(path + k)
                walk(v, path + k + ".")
        elif isinstance(o, list):
            for v in o:
                walk(v, path)
        elif isinstance(o, str) and ("/" in o or "\\" in o or "media" in o.lower()):
            bad.append(path + "<path-like string>")
    walk(p)
    return bad


def prepare_dataset(ds, tcfg, log=print):
    names = class_names(ds)
    C = len(names)
    a = _load_split_arrays(ds, "train")
    fd_scenes = a["scenes"]
    from src.ugl_net import feature_cache as fc
    sub_index = np.concatenate([np.load(fc.cache_dir(ds, "train") / f"{s}_sub_index.npy") for s in fd_scenes])
    rank = scene_ranks(a["margin"], a["offsets"])
    pool = (a["labels"] != 255) & select(rank, a["offsets"], float(tcfg["candidate_pool_budget"]))
    idx = np.flatnonzero(pool)
    scene_id = np.searchsorted(a["offsets"], idx, side="right") - 1
    xyz = np.empty((len(idx), 3), np.float64)
    for si, s in enumerate(fd_scenes):
        m = scene_id == si
        X = np.load(PROJECT_ROOT / "datasets/processed" / ds / s / "sub_xyz.npy", mmap_mode="r")
        xyz[m] = np.asarray(X[sub_index[idx[m]]], np.float64)
    tile = float(tcfg["tile_m"])
    t = np.floor(xyz[:, :2] / tile).astype(np.int64)
    keys, kinv = np.unique(np.column_stack([scene_id, t]), axis=0, return_inverse=True)
    kinv = kinv.ravel()
    role_of_key = assign_roles(keys, tcfg["role_fractions"], int(tcfg["role_seed"]))
    role = role_of_key[kinv]
    loc = xyz[:, :2] - t * tile
    edge = float(tcfg["tile_edge_exclusion_m"])
    inside = np.all((loc >= edge) & (loc <= tile - edge), 1)
    t1, t2, t3 = a["top3"][idx, 0], a["top3"][idx, 1], a["top3"][idx, 2]
    cell = np.floor(xyz[:, :2] / float(tcfg["cluster_cell_m"])).astype(np.int64)
    ckey, cinv, csize = np.unique(np.column_stack([scene_id, cell, t1, t2]), axis=0, return_inverse=True,
                                  return_counts=True)
    cinv = cinv.ravel()
    # anchor = lowest-margin eligible voxel of each cluster (ties: voxel position)
    elig = np.flatnonzero(inside)
    o = elig[np.lexsort((idx[elig], a["margin"][idx[elig]], cinv[elig]))]
    first = np.unique(cinv[o], return_index=True)[1]
    anchors = o[first]                                      # positions into idx
    an = pd.DataFrame({"pos": anchors, "voxel": idx[anchors], "scene_id": scene_id[anchors], "role": role[anchors],
                       "t1": t1[anchors], "t2": t2[anchors], "t3": t3[anchors], "margin": a["margin"][idx[anchors]],
                       "cluster_size": csize[cinv[anchors]],
                       "cell_x": cell[anchors, 0], "cell_y": cell[anchors, 1],
                       "label": a["labels"][idx[anchors]]})
    an["pair"] = [f"{names[i]}->{names[j]}" for i, j in zip(an.t1, an.t2)]
    rng = np.random.default_rng(int(tcfg["sample_seed"]))
    per = tcfg["pilot_per_dataset"]
    chosen = []
    used_cells = set()

    def natural(rolename, n, tag):
        sub = an[an.role == ROLES.index(rolename)]
        alloc = sqrt_allocation(sub.groupby("pair").size().to_dict(), n)
        got = []
        for pair, k in sorted(alloc.items()):
            cand = sub[sub.pair == pair]
            for i in rng.permutation(len(cand)):
                if len([g for g in got if g[1] == pair]) >= k:
                    break
                r = cand.iloc[i]
                ck = (r.scene_id, r.cell_x, r.cell_y)
                if ck in used_cells:
                    continue
                used_cells.add(ck)
                got.append((r.pos, pair))
        for p_, _ in got:
            chosen.append((p_, rolename, tag, False))

    natural("prompt_development", per["prompt_development"], "prompt_development")
    natural("pilot_assessment", per["pilot_natural"], "pilot_natural")
    # label-balanced diagnostic supplement (uses ground truth for SELECTION only)
    sub = an[(an.role == ROLES.index("pilot_assessment")) & ~an.pos.isin([c[0] for c in chosen])]
    half = per["pilot_label_balanced"] // 2
    for cond, k in (((sub.label == sub.t1), half), ((sub.label == sub.t2), per["pilot_label_balanced"] - half)):
        cand = sub[cond]
        got, per_pair = 0, {}
        for i in rng.permutation(len(cand)):
            if got >= k:
                break
            r = cand.iloc[i]
            ck = (r.scene_id, r.cell_x, r.cell_y)
            if ck in used_cells or per_pair.get(r.pair, 0) >= max(2, k // 5):
                continue
            used_cells.add(ck)
            per_pair[r.pair] = per_pair.get(r.pair, 0) + 1
            chosen.append((r.pos, "pilot_assessment", "pilot_label_balanced", True))
            got += 1
    # payloads
    cman = load_json(cf.cache_dir(ds, "train") / "manifest.json")
    fidx = {n: i for i, n in enumerate(cman["feature_names"])}
    salt = _salt()
    out = OUT_B / "teacher_candidates" / ds
    out.mkdir(parents=True, exist_ok=True)
    pay, evm = [], []
    for p_, rolename, tag, used_labels in chosen:
        v = int(idx[p_])
        si = int(scene_id[p_])
        scene = fd_scenes[si]
        lv = v - int(a["offsets"][si])
        Z = np.load(cf.cache_dir(ds, "train") / f"{scene}_context.npy", mmap_mode="r")
        sid = anon_id(ds, scene, lv, salt)
        p3 = a["prob"][v]
        P = build_payload(np.asarray(Z[lv], np.float64), fidx, names, int(t1[p_]), int(t2[p_]), int(t3[p_]), p3,
                          float(a["margin"][v]), float(a["entropy"][v] / np.log(C)), sid)
        bad = payload_violations(P)
        if bad:
            raise RuntimeError(f"payload contains forbidden fields: {bad}")
        lab = int(a["labels"][v])
        pay.append(P)
        evm.append({"sample_id": sid, "dataset": ds, "scene": scene, "voxel_local": lv,
                    "sub_index": int(sub_index[v]), "xyz": [round(float(x), 3) for x in xyz[p_]], "role": rolename,
                    "subset_type": tag, "selection_used_labels": used_labels, "pair": f"{names[t1[p_]]}->{names[t2[p_]]}",
                    "ground_truth": names[lab], "top1_correct": lab == int(t1[p_]), "top2_correct": lab == int(t2[p_]),
                    "outside_top2": lab not in (int(t1[p_]), int(t2[p_])), "margin": float(a["margin"][v]),
                    "cluster_size": int(csize[cinv[p_]])})
    with open(out / "payload_candidates.jsonl", "w") as f:
        for P in pay:
            f.write(json.dumps(P) + "\n")
    with open(out / "evaluation_manifest_PRIVATE.jsonl", "w") as f:
        for e in evm:
            f.write(json.dumps(e) + "\n")
    gen = an[an.role == ROLES.index("teacher_generation")]
    np.savez(out / "generation_pool.npz", voxel=gen.voxel.to_numpy(), scene_id=gen.scene_id.to_numpy(),
             t1=gen.t1.to_numpy(), t2=gen.t2.to_numpy(), margin=gen.margin.to_numpy(),
             cluster_size=gen.cluster_size.to_numpy())
    # aggregate inventory (no sample-level information)
    ev = pd.DataFrame(evm)
    inv = []
    for (r_, tg), g in ev.groupby(["role", "subset_type"]):
        inv.append({"dataset": ds, "role": r_, "subset_type": tg, "samples": len(g), "distinct_pairs": g.pair.nunique(),
                    "selection_used_labels": bool(g.selection_used_labels.any()),
                    "margin_median": float(g.margin.median()), "top1_correct_share": float(g.top1_correct.mean()),
                    "top2_correct_share": float(g.top2_correct.mean()), "outside_top2_share": float(g.outside_top2.mean()),
                    "scenes": g.scene.nunique()})
    pool_stats = {"dataset": ds, "pool_voxels": int(len(idx)), "tiles": int(len(keys)),
                  "tiles_per_role": {r: int((role_of_key == i).sum()) for i, r in enumerate(ROLES)},
                  "pool_voxels_per_role": {r: int((role == i).sum()) for i, r in enumerate(ROLES)},
                  "clusters": int(len(ckey)), "anchors": int(len(an)),
                  "anchors_per_role": {r: int((an.role == i).sum()) for i, r in enumerate(ROLES)},
                  "pool_label_composition": {"top1_correct": float((a["labels"][idx] == t1).mean()),
                                             "top2_correct": float((a["labels"][idx] == t2).mean()),
                                             "outside_top2": float(((a["labels"][idx] != t1) &
                                                                    (a["labels"][idx] != t2)).mean())}}
    pair_dist = []
    for (r_, tg), g in ev.groupby(["role", "subset_type"]):
        for pair, n in g.pair.value_counts().items():
            pair_dist.append({"dataset": ds, "role": r_, "subset_type": tg, "pair": pair, "samples": int(n)})
    gp = an[an.role == ROLES.index("teacher_generation")].pair.value_counts()
    for pair, n in gp.items():
        pair_dist.append({"dataset": ds, "role": "teacher_generation", "subset_type": "generation_pool_anchors",
                          "pair": pair, "samples": int(n)})
    log(f"teacher candidates {ds}: {len(pay)} pilot samples, {len(gen)} generation anchors")
    return pd.DataFrame(inv), pool_stats, pd.DataFrame(pair_dist), pay
