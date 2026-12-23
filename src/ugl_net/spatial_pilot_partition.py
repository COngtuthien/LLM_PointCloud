"""Stage 06D — deterministic spatial partition of the ORIGINAL TRAINING split into E2-CrossFit training region,
pilot tiles and buffer, plus label-free pilot sample manifests and teacher payloads.

Coordinates: datasets/processed/<ds>/<scene>/sub_xyz.npy[sub_index] (the frame the context columns use).
Blocks: floor(xy / 20 m) per scene; pilot regions: 40 m tiles (2 x 2 blocks) chosen in a seeded order among tiles
with >= 200 voxels of the ORIGINAL E2 pool and no historical teacher-pilot anchor, until >= 15 % of the original pool
is reserved. Buffer: every non-pilot training voxel within buffer_m (L-infinity) of a pilot tile.
E2-CrossFit pool = original E2 pool (scene-wise 10 % over the FULL training split, labelled) minus pilot and buffer.
Labels are used only (a) for the historical "label exists" pool condition and (b) for the class-weight recount over
the permitted training region. Pilot sampling is label-free.
Private outputs: outputs/ugl_net/stage06d/partitions, manifests.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from src.ugl_net import context_features as cf
from src.ugl_net import feature_cache as fc
from src.ugl_net.common import OUT, PROJECT_ROOT, class_names, load_json, save_json
from src.ugl_net.uncertainty_gate import scene_ranks, select

D06 = OUT / "stage06d"
K = 1 << 20          # tile-code stride (tile indices are offset by K // 2)


def part_dir(ds):
    return D06 / "partitions" / ds


def train_xy(ds, a):
    """xy (float64) of every TRAINING-cache voxel, in cache order."""
    out = []
    for s in a["scenes"]:
        sub = np.load(fc.cache_dir(ds, "train") / f"{s}_sub_index.npy")
        xyz = np.load(PROJECT_ROOT / "datasets/processed" / ds / s / "sub_xyz.npy", mmap_mode="r")
        out.append(np.asarray(xyz[sub][:, :2], np.float64))
    return np.concatenate(out)


def scene_of(a):
    return np.repeat(np.arange(len(a["scenes"])), np.diff(a["offsets"]))


def codes(scene, ix, iy):
    return (scene.astype(np.int64) * K + (ix + K // 2)) * K + (iy + K // 2)


def tile_index(xy, size):
    return np.floor(xy / size).astype(np.int64)


def buffer_mask(xy, scene, pilot_codes, tile_m, b):
    """True for voxels outside pilot tiles but within L-infinity distance b of one (b < tile_m)."""
    t = tile_index(xy, tile_m)
    f = xy - t * tile_m
    in_p = np.isin(codes(scene, t[:, 0], t[:, 1]), pilot_codes)
    near = np.zeros(len(xy), bool)
    for dx in (-1, 0, 1):
        okx = np.ones(len(xy), bool) if dx == 0 else (f[:, 0] < b if dx < 0 else f[:, 0] >= tile_m - b)
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            oky = np.ones(len(xy), bool) if dy == 0 else (f[:, 1] < b if dy < 0 else f[:, 1] >= tile_m - b)
            m = okx & oky
            if m.any():
                near[m] |= np.isin(codes(scene[m], t[m, 0] + dx, t[m, 1] + dy), pilot_codes)
    return near & ~in_p, in_p


def historical_anchor_voxels(ds, a):
    from src.ugl_net.llm_teacher.manifests import load_stage05b
    _, man = load_stage05b(ds)
    si = {s: i for i, s in enumerate(a["scenes"])}
    return np.array([int(a["offsets"][si[m["scene"]]]) + int(m["voxel_local"]) for m in man], np.int64), man


def context_support(ds, a, q):
    """Quantile q of the k=32 neighbour radius over training voxels (sampled), metres."""
    cman = load_json(cf.cache_dir(ds, "train") / "manifest.json")
    j = cman["feature_names"].index("g32_log_radius")
    vals = []
    for s in a["scenes"]:
        X = np.load(cf.cache_dir(ds, "train") / f"{s}_context.npy", mmap_mode="r")
        idx = np.arange(0, len(X), 7)
        vals.append(np.exp(np.asarray(X[idx, j], np.float64)) - cf.LOG_EPS)
    v = np.concatenate(vals)
    return {"quantile": q, "k32_radius_m": float(np.quantile(v, q)), "k32_radius_max_sampled_m": float(v.max()),
            "share_above_5m": float((v > 5).mean())}


def build(ds, cfg, log=print):
    """Deterministic partition; writes partition npz + summary json. Returns summary."""
    from src.ugl_net.error_diagnostics import _load_split_arrays
    pc = cfg["partition"]
    a = _load_split_arrays(ds, "train")
    n = len(a["labels"])
    scene = scene_of(a)
    xy = train_xy(ds, a)
    pool = select(scene_ranks(a["margin"], a["offsets"]), a["offsets"], 0.10) & (a["labels"] != 255)
    tile_m = pc["block_m"] * pc["pilot_tile_blocks"]
    t = tile_index(xy, tile_m)
    tc = codes(scene, t[:, 0], t[:, 1])
    hv, hman = historical_anchor_voxels(ds, a)
    hist_tiles = set(tc[hv].tolist())
    ut, inv = np.unique(tc, return_inverse=True)
    pool_per_tile = np.bincount(inv, weights=pool.astype(float), minlength=len(ut))
    eligible = (pool_per_tile >= pc["min_tile_pool_voxels"]) & ~np.isin(ut, list(hist_tiles))
    order = np.random.default_rng(cfg["seed"] + (0 if ds == "Toronto3D" else 1)).permutation(np.flatnonzero(eligible))
    target = pc["pilot_fraction_of_pool"] * pool.sum()
    chosen, acc = [], 0.0
    for k in order:
        if acc >= target:
            break
        chosen.append(ut[k])
        acc += pool_per_tile[k]
    pilot_codes = np.array(sorted(chosen), np.int64)
    sup = context_support(ds, a, pc["context_support_quantile"])
    b = max(pc["buffer_m"], float(np.ceil(sup["k32_radius_m"])))
    buf, in_p = buffer_mask(xy, scene, pilot_codes, tile_m, b)
    hist = np.zeros(n, bool)
    hist[hv] = True
    blocks = tile_index(xy, pc["block_m"])
    bc = codes(scene, blocks[:, 0], blocks[:, 1])
    cells = tile_index(xy, pc["cell_m"])
    cc = codes(scene, cells[:, 0], cells[:, 1])
    hist_cells = np.unique(cc[hv])
    cf_pool = pool & ~in_p & ~buf
    labelled = a["labels"] != 255
    permitted = labelled & ~in_p & ~buf
    # class weights exactly as src/datasets/preprocess.py but over the permitted training region only
    C = len(class_names(ds))
    cnt = np.bincount(a["labels"][permitted], minlength=C)[:C].astype(np.int64)
    freq = cnt / cnt.sum()
    w = 1.0 / np.sqrt(freq + 1e-6)
    w = w / (w * freq).sum()
    cnt_full = np.bincount(a["labels"][labelled], minlength=C)[:C].astype(np.int64)
    st = load_json(PROJECT_ROOT / "datasets/processed" / ds / "dataset_statistics.json")
    ff = cnt_full / cnt_full.sum()
    wf = 1.0 / np.sqrt(ff + 1e-6)
    wf = wf / (wf * ff).sum()
    pd_ = part_dir(ds)
    pd_.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pd_ / "partition_PRIVATE.npz", pilot=in_p, buffer=buf, original_pool=pool,
                        crossfit_pool=cf_pool, block_code=bc, cell_code=cc, historical_anchor=hist,
                        historical_cell_codes=hist_cells, pilot_tile_codes=pilot_codes, class_weights=w.astype(np.float64))
    summ = {"dataset": ds, "train_voxels": int(n), "labelled_train_voxels": int(labelled.sum()),
            "original_pool_voxels": int(pool.sum()), "tile_m": tile_m, "block_m": pc["block_m"], "buffer_m": b,
            "context_support": sup, "column_cells_aligned_with_tiles": all(tile_m % c == 0 for c in cf.CELLS),
            "tiles_total": int(len(ut)), "tiles_eligible": int(eligible.sum()),
            "tiles_with_historical_pilot": int(len(hist_tiles)), "pilot_tiles": int(len(pilot_codes)),
            "pilot_blocks": int(len(np.unique(bc[in_p]))), "buffer_blocks_touched": int(len(np.unique(bc[buf]))),
            "training_blocks": int(len(np.unique(bc[~in_p & ~buf]))),
            "pilot_voxels": int(in_p.sum()), "buffer_voxels": int(buf.sum()),
            "pilot_pool_voxels": int((pool & in_p).sum()), "buffer_pool_voxels": int((pool & buf).sum()),
            "crossfit_pool_voxels": int(cf_pool.sum()),
            "crossfit_pool_share_of_original": float(cf_pool.sum() / pool.sum()),
            "excluded_pool_voxels": int(pool.sum() - cf_pool.sum()),
            "permitted_labelled_voxels": int(permitted.sum()),
            "historical_anchors": int(len(hv)), "historical_anchors_in_pilot_or_buffer": int((hist & (in_p | buf)).sum()),
            "class_counts_permitted": cnt.tolist(), "class_weights_crossfit": w.tolist(),
            "class_weights_historical": st["ce_class_weights_inv_sqrt_freq"],
            "class_weights_full_recount_matches_historical": bool(np.allclose(wf, st["ce_class_weights_inv_sqrt_freq"],
                                                                              rtol=1e-6, atol=1e-9)),
            "class_weight_max_abs_diff_vs_historical": float(np.abs(w - np.array(st["ce_class_weights_inv_sqrt_freq"])).max()),
            "partition_sha256": hashlib.sha256((pd_ / "partition_PRIVATE.npz").read_bytes()).hexdigest(),
            "selection": f"seeded ({cfg['seed']}) permutation of eligible 40 m tiles until >= "
                         f"{pc['pilot_fraction_of_pool']:.0%} of the original pool"}
    save_json(pd_ / "partition_summary.json", summ)
    log(f"{ds}: partition {summ['pilot_tiles']} pilot tiles, buffer {b} m, CrossFit pool {summ['crossfit_pool_voxels']} "
        f"/ {summ['original_pool_voxels']} ({summ['crossfit_pool_share_of_original']:.1%})")
    return summ


def load_partition(ds):
    z = np.load(part_dir(ds) / "partition_PRIVATE.npz")
    return {k: z[k] for k in z.files}


def _draw(cand, cell_code, exclude_cells, n, seed):
    """Seeded uniform order over candidate voxels; first voxel per 5 m cell; skip excluded cells."""
    order = np.random.default_rng(seed).permutation(cand)
    seen = set(exclude_cells.tolist())
    out = []
    for v in order:
        c = int(cell_code[v])
        if c in seen:
            continue
        seen.add(c)
        out.append(int(v))
        if len(out) >= n:
            break
    return np.array(out, np.int64)


def build_manifests(ds, cfg, log=print):
    """Primary (pilot tiles) + secondary (CrossFit pool) label-free samples, payloads (allowlist) and manifests."""
    from src.ugl_net.error_diagnostics import _load_split_arrays
    from src.ugl_net.llm_teacher.payload import from_stage05b, payload_hash, validate
    from src.ugl_net.teacher_sample_preparation import _salt, anon_id, build_payload
    P = load_partition(ds)
    a = _load_split_arrays(ds, "train")
    names = class_names(ds)
    C = len(names)
    sp = cfg["sampling"]
    prim = _draw(np.flatnonzero(P["original_pool"] & P["pilot"] & ~P["historical_anchor"]), P["cell_code"],
                 P["historical_cell_codes"], sp["primary_per_dataset"], cfg["seed"] + 11 + (ds == "ParisLille3D"))
    sec = _draw(np.flatnonzero(P["crossfit_pool"] & ~P["historical_anchor"]), P["cell_code"],
                np.concatenate([P["historical_cell_codes"], P["cell_code"][prim]]), sp["secondary_per_dataset"],
                cfg["seed"] + 21 + (ds == "ParisLille3D"))
    cman = load_json(cf.cache_dir(ds, "train") / "manifest.json")
    fidx = {nm: i for i, nm in enumerate(cman["feature_names"])}
    salt = _salt()
    ctx = {s: np.load(cf.cache_dir(ds, "train") / f"{s}_context.npy", mmap_mode="r") for s in a["scenes"]}
    sub = {s: np.load(fc.cache_dir(ds, "train") / f"{s}_sub_index.npy", mmap_mode="r") for s in a["scenes"]}
    rows, pays = [], []
    for role, vs in (("primary", prim), ("secondary", sec)):
        for v in vs:
            si = int(np.searchsorted(a["offsets"], v, side="right") - 1)
            s, lv = a["scenes"][si], int(v - a["offsets"][si])
            t1, t2, t3 = (int(x) for x in a["top3"][v])
            sid = anon_id(ds, s, lv, salt)
            p05 = build_payload(np.asarray(ctx[s][lv], np.float64), fidx, names, t1, t2, t3, a["prob"][v],
                                float(a["margin"][v]), float(a["entropy"][v] / np.log(C)), sid)
            pay = from_stage05b(p05, ds)
            bad = validate(pay, names)
            if bad:
                raise RuntimeError(f"payload violates allowlist: {bad[:3]}")
            lab = int(a["labels"][v])
            pays.append(pay)
            rows.append({"sample_id": sid, "dataset": ds, "role": role, "voxel": int(v), "scene": s, "voxel_local": lv,
                         "sub_index": int(sub[s][lv]), "block": int(P["block_code"][v]), "cell": int(P["cell_code"][v]),
                         "top1": names[t1], "top2": names[t2], "pair": f"{names[t1]}->{names[t2]}",
                         "margin": float(a["margin"][v]), "p_top2": float(a["prob"][v][1]),
                         "ground_truth": names[lab] if lab != 255 else None, "payload_hash": payload_hash(pay),
                         "in_pilot_tile": bool(P["pilot"][v]), "in_buffer": bool(P["buffer"][v]),
                         "in_crossfit_pool": bool(P["crossfit_pool"][v])})
    md = D06 / "manifests" / ds
    md.mkdir(parents=True, exist_ok=True)
    with open(md / "payloads.jsonl", "w") as f:
        for p in pays:
            f.write(json.dumps(p) + "\n")
    with open(md / "manifest_PRIVATE.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    # label-free distribution check: primary vs the pilot-tile pool it was drawn from
    pool_pt = np.flatnonzero(P["original_pool"] & P["pilot"])
    pp = np.array([f"{names[i]}->{names[j]}" for i, j in a["top3"][pool_pt, :2]])
    vc = {k: v / len(pp) for k, v in zip(*np.unique(pp, return_counts=True))}
    prim_rows = [r for r in rows if r["role"] == "primary"]
    pv = {}
    for r in prim_rows:
        pv[r["pair"]] = pv.get(r["pair"], 0) + 1 / len(prim_rows)
    top = sorted(vc, key=lambda k: -vc[k])[:8]
    info = {"dataset": ds, "primary": len(prim), "secondary": len(sec),
            "primary_blocks": len({r["block"] for r in prim_rows}),
            "primary_scenes": len({r["scene"] for r in prim_rows}), "primary_pairs": len(pv),
            "pair_share_pool_vs_primary_top8": {k: [round(vc[k], 3), round(pv.get(k, 0.0), 3)] for k in top},
            "margin_quartiles_pool": np.quantile(a["margin"][pool_pt], [.25, .5, .75]).round(4).tolist(),
            "margin_quartiles_primary": np.quantile([r["margin"] for r in prim_rows], [.25, .5, .75]).round(4).tolist(),
            "payload_file_sha256": hashlib.sha256((md / "payloads.jsonl").read_bytes()).hexdigest(),
            "manifest_sha256": hashlib.sha256((md / "manifest_PRIVATE.jsonl").read_bytes()).hexdigest(),
            "ids_unique": len({r["sample_id"] for r in rows}) == len(rows)}
    save_json(md / "manifest_summary.json", info)
    log(f"{ds}: {len(prim)} primary / {len(sec)} secondary anchors, {info['primary_blocks']} primary blocks")
    return info


def load_manifest(ds, role=None):
    md = D06 / "manifests" / ds
    rows = [json.loads(x) for x in open(md / "manifest_PRIVATE.jsonl")]
    pays = [json.loads(x) for x in open(md / "payloads.jsonl")]
    keep = [i for i, r in enumerate(rows) if role is None or r["role"] == role]
    return [pays[i] for i in keep], [rows[i] for i in keep]
