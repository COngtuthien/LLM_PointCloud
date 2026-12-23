"""Stage 06 sample manifests (private, remote HDD; nothing here is transmitted).

* load_stage05b       — the frozen Stage 05B pilot payloads + private ground-truth manifest.
* verify_training_split — every sample is a TRAINING-split voxel of the E2 training pool (train-cache sub_index
                          matches; the sub_index does not occur in the validation cache of the same scene); held-out
                          scenes never occur.
* build_generation    — teacher_payload_v1 for all teacher_generation anchors + private manifest + a FROZEN,
                          label-free priority order (sqrt-weighted round robin over directed pairs, seeded permutation
                          within a pair; one anchor per (scene, 5 m cell, pair) cluster already holds).
* e2_anchor_scores    — original E2 SWITCH scores (3 seeds) + training 5 % gate membership + p_top2 per anchor.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from src.datasets.dataset_info import DATASETS
from src.ugl_net import context_features as cf
from src.ugl_net import feature_cache as fc
from src.ugl_net.calibration import OUT_B
from src.ugl_net.common import OUT, SEEDS, class_names, load_json, run_dir
from src.ugl_net.llm_teacher.payload import from_stage05b, payload_hash, validate
from src.ugl_net.uncertainty_gate import scene_ranks, select

TEACHER_OUT = OUT / "llm_teacher_openai"


def stage05b_dir(ds):
    return OUT_B / "teacher_candidates" / ds


def load_stage05b(ds):
    d = stage05b_dir(ds)
    pays = [json.loads(x) for x in open(d / "payload_candidates.jsonl")]
    man = [json.loads(x) for x in open(d / "evaluation_manifest_PRIVATE.jsonl")]
    if [p["sample_id"] for p in pays] != [m["sample_id"] for m in man]:
        raise RuntimeError(f"{ds}: payload / private manifest misaligned")
    names = class_names(ds)
    for p, m in zip(pays, man):
        m["top1"], m["top2"] = p["candidates"]["top1"], p["candidates"]["top2"]
        m["p_top2"] = p["probabilities"]["top2"]
        assert m["pair"] == f"{m['top1']}->{m['top2']}" and m["top1"] in names
    return [from_stage05b(p, ds) for p in pays], man


def verify_training_split(ds, man_rows):
    heldout = set(DATASETS[ds]["heldout"])
    tr_man = load_json(fc.cache_dir(ds, "train") / "manifest.json")
    va_man = load_json(fc.cache_dir(ds, "validation") / "manifest.json")
    tr_sub = {s: np.load(fc.cache_dir(ds, "train") / f"{s}_sub_index.npy", mmap_mode="r") for s in tr_man["scenes"]}
    va_sub = {s: set(np.load(fc.cache_dir(ds, "validation") / f"{s}_sub_index.npy").tolist()) for s in va_man["scenes"]}
    bad = {"heldout_scene": 0, "not_train_scene": 0, "sub_index_mismatch": 0, "in_validation": 0}
    for m in man_rows:
        s = m["scene"]
        if s in heldout:
            bad["heldout_scene"] += 1
            continue
        if s not in tr_sub:
            bad["not_train_scene"] += 1
            continue
        if int(tr_sub[s][m["voxel_local"]]) != int(m["sub_index"]):
            bad["sub_index_mismatch"] += 1
        if int(m["sub_index"]) in va_sub.get(s, ()):
            bad["in_validation"] += 1
    return {"samples": len(man_rows), **bad, "ok": not any(bad.values())}


def _arrays(ds):
    from src.ugl_net.error_diagnostics import _load_split_arrays
    return _load_split_arrays(ds, "train")


def priority_order(pairs: np.ndarray, seed: int):
    """Label-free frozen order: sqrt-weighted round robin across directed pairs; seeded permutation within a pair."""
    rng = np.random.default_rng(seed)
    groups = {p: list(rng.permutation(np.flatnonzero(pairs == p))) for p in sorted(set(pairs.tolist()))}
    w = {p: np.sqrt(len(v)) for p, v in groups.items()}
    taken = {p: 0 for p in groups}
    order = []
    while len(order) < len(pairs):
        live = [p for p in groups if taken[p] < len(groups[p])]
        p = min(live, key=lambda q: ((taken[q] + 1) / w[q], q))
        order.append(groups[p][taken[p]])
        taken[p] += 1
    return np.array(order, np.int64)


def build_generation(ds, tcfg, seed=20261215, log=print):
    from src.ugl_net.teacher_sample_preparation import _salt, anon_id, build_payload
    names = class_names(ds)
    C = len(names)
    g = np.load(stage05b_dir(ds) / "generation_pool.npz")
    a = _arrays(ds)
    cman = load_json(cf.cache_dir(ds, "train") / "manifest.json")
    fidx = {n: i for i, n in enumerate(cman["feature_names"])}
    salt = _salt()
    sub_all = {s: np.load(fc.cache_dir(ds, "train") / f"{s}_sub_index.npy") for s in a["scenes"]}
    ctx = {s: np.load(cf.cache_dir(ds, "train") / f"{s}_context.npy", mmap_mode="r") for s in a["scenes"]}
    pays, man = [], []
    for v, si, t1, t2 in zip(g["voxel"], g["scene_id"], g["t1"], g["t2"]):
        v, si = int(v), int(si)
        scene = a["scenes"][si]
        lv = v - int(a["offsets"][si])
        sid = anon_id(ds, scene, lv, salt)
        t3 = int(a["top3"][v, 2])
        p05 = build_payload(np.asarray(ctx[scene][lv], np.float64), fidx, names, int(t1), int(t2), t3, a["prob"][v],
                            float(a["margin"][v]), float(a["entropy"][v] / np.log(C)), sid)
        P = from_stage05b(p05, ds)
        bad = validate(P, names)
        if bad:
            raise RuntimeError(f"generation payload violates allowlist: {bad[:3]}")
        lab = int(a["labels"][v])
        pays.append(P)
        man.append({"sample_id": sid, "dataset": ds, "scene": scene, "voxel_local": lv, "sub_index": int(sub_all[scene][lv]),
                    "role": "teacher_generation", "top1": names[int(t1)], "top2": names[int(t2)],
                    "pair": f"{names[int(t1)]}->{names[int(t2)]}", "ground_truth": names[lab] if lab != 255 else None,
                    "margin": float(a["margin"][v]), "p_top2": float(a["prob"][v][1]), "payload_hash": payload_hash(P)})
    pairs = np.array([m["pair"] for m in man])
    order = priority_order(pairs, seed)
    out = TEACHER_OUT / "manifests" / ds
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "generation_payloads.jsonl", "w") as f:
        for i in order:
            f.write(json.dumps(pays[i]) + "\n")
    with open(out / "generation_manifest_PRIVATE.jsonl", "w") as f:
        for rank, i in enumerate(order):
            f.write(json.dumps({**man[i], "priority_rank": rank}) + "\n")
    h = hashlib.sha256((out / "generation_payloads.jsonl").read_bytes()).hexdigest()
    info = {"dataset": ds, "generation_anchors": len(pays), "distinct_pairs": int(len(set(pairs.tolist()))),
            "order_rule": "sqrt-weighted round robin over directed pairs, seeded permutation within pair (label-free)",
            "order_seed": seed, "payload_file_sha256": h,
            "ids_unique": len({m["sample_id"] for m in man}) == len(man)}
    log(f"{ds}: {len(pays)} generation payloads built (allowlist ok), order frozen sha {h[:12]}")
    return info, man


def e2_anchor_scores(ds, man_rows, device="cpu"):
    """E2 SWITCH score per anchor for the 3 historical seeds (eval mode, fp32), train-split 5 % gate membership."""
    import torch

    from src.models.ugl_net import build_refiner
    a = _arrays(ds)
    rank = scene_ranks(a["margin"], a["offsets"])
    g5 = select(rank, a["offsets"], 0.05)
    tr_man = load_json(fc.cache_dir(ds, "train") / "manifest.json")
    si = {s: i for i, s in enumerate(tr_man["scenes"])}
    gv = np.array([int(a["offsets"][si[m["scene"]]]) + int(m["voxel_local"]) for m in man_rows], np.int64)
    F = {s: np.load(fc.cache_dir(ds, "train") / f"{s}_features.npy", mmap_mode="r") for s in tr_man["scenes"]}
    X = {s: np.load(cf.cache_dir(ds, "train") / f"{s}_context.npy", mmap_mode="r") for s in tr_man["scenes"]}
    struct = np.stack([np.asarray(F[m["scene"]][m["voxel_local"]], np.float32) for m in man_rows])
    ctxv = np.stack([np.asarray(X[m["scene"]][m["voxel_local"]], np.float32) for m in man_rows])
    t1 = torch.from_numpy(a["top3"][gv, 0])
    t2 = torch.from_numpy(a["top3"][gv, 1])
    probs = []
    for s in SEEDS:
        ck = torch.load(run_dir("E2", ds, s) / "checkpoints/best.pth", map_location="cpu", weights_only=False)  # own
        m = build_refiner(len(class_names(ds)), ck["ctx_dim"], ck["config"]["model"])
        m.load_state_dict(ck["model"])
        m.eval().to(device)
        with torch.no_grad():
            z = m(torch.from_numpy(struct).to(device), torch.from_numpy(ctxv).to(device), t1.to(device), t2.to(device))
        probs.append(torch.sigmoid(z.float()).cpu().numpy())
    return {"e2_prob": np.stack(probs), "gate5_train": g5[gv], "p_top2": a["prob"][gv, 1].astype(np.float64),
            "top1_ok": np.array_equal(a["top3"][gv, 0], [class_names(ds).index(m["top1"]) for m in man_rows])}
