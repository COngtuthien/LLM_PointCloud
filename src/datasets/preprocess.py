"""Dataset preprocessing (run once, frozen before training).

For every scene:
  1. memory-map the PLY, read XYZ (float64) and the semantic label field only
     (RGB / intensity / reflectance are NOT used: XYZ-only protocol);
  2. shift by a per-scene integer offset (keeps float32 precision for UTM coordinates);
  3. voxel-grid subsample (barycentre per voxel, majority label per voxel);
  4. store the raw->subsampled index map (`raw_to_sub`) so that predictions on subsampled
     points can be reprojected exactly to every original point (full-resolution evaluation);
  5. assign the frozen spatial split (train / validation / buffer / held-out / unlabeled test).

Validation protocol (training-pool scenes only): each scene is projected onto its principal
horizontal axis; a contiguous window holding `val_fraction` of the subsampled points becomes the
validation region, points within `buffer_m` metres on either side are discarded (buffer), the rest
is training. The window position is chosen among fixed candidates to best match the scene's
class distribution (training labels only; held-out scenes are never inspected).

Usage: python -m src.datasets.preprocess --dataset Toronto3D [--scenes L001 L002]
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np

from src.datasets.dataset_info import (DATASETS, IGNORE, PREPROCESS, SPLIT_BUFFER, SPLIT_HELDOUT,
                                       SPLIT_NAMES, SPLIT_TEST, SPLIT_TRAIN, SPLIT_VAL)
from src.datasets.ply_io import memmap_vertices
from src.utils.common import PROJECT_ROOT, atomic_write_json, hdd_ok, now

log = logging.getLogger("preprocess")


def grid_subsample(xyz: np.ndarray, labels: np.ndarray, dl: float, n_lab: int):
    """xyz float64 (N,3) local coords, labels uint8 train ids (IGNORE allowed).
    Returns sub_xyz float32, sub_labels uint8, inverse int32 (raw -> sub)."""
    vox = np.floor(xyz / dl).astype(np.int64)
    vox -= vox.min(0)
    dims = vox.max(0) + 1
    key = (vox[:, 0] * dims[1] + vox[:, 1]) * dims[2] + vox[:, 2]
    del vox
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    del key
    inv = inv.astype(np.int64).ravel()
    m = cnt.shape[0]
    sub = np.empty((m, 3), np.float64)
    for d in range(3):
        sub[:, d] = np.bincount(inv, weights=xyz[:, d], minlength=m)
    sub /= cnt[:, None]
    lab_idx = labels.astype(np.int64)
    lab_idx[lab_idx == IGNORE] = n_lab  # extra column for unlabeled
    counts = np.bincount(inv * (n_lab + 1) + lab_idx, minlength=m * (n_lab + 1)).reshape(m, n_lab + 1)
    maj = counts.argmax(1)
    sub_labels = np.where(maj == n_lab, IGNORE, maj).astype(np.uint8)
    return sub.astype(np.float32), sub_labels, inv.astype(np.int32), cnt


def class_hist(labels: np.ndarray, n: int) -> np.ndarray:
    lab = labels[labels != IGNORE]
    return np.bincount(lab.astype(np.int64), minlength=n)


def choose_val_window(sub_xyz, sub_labels, n_cls, frac, buffer_m):
    xy = sub_xyz[:, :2].astype(np.float64)
    c = xy.mean(0)
    rng = np.random.default_rng(PREPROCESS["split_seed"])
    samp = xy[rng.choice(len(xy), size=min(len(xy), 500000), replace=False)] - c
    w, v = np.linalg.eigh(samp.T @ samp)
    axis = v[:, np.argmax(w)]
    t = (xy - c) @ axis
    order_t = np.sort(t)
    n = len(t)
    scene_h = class_hist(sub_labels, n_cls).astype(np.float64)
    scene_p = scene_h / scene_h.sum()
    best = None
    for q in np.round(np.arange(0.0, 1.0 - frac + 1e-9, 0.05), 2):
        a = order_t[int(q * (n - 1))]
        b = order_t[int(min(q + frac, 1.0) * (n - 1))]
        m = (t >= a) & (t <= b)
        p = class_hist(sub_labels[m], n_cls).astype(np.float64)
        p = p / max(p.sum(), 1)
        score = float(np.abs(np.log((p + 1e-4) / (scene_p + 1e-4))).sum())
        if best is None or score < best[0] - 1e-9:
            best = (score, float(q), float(a), float(b))
    score, q, a, b = best
    split = np.full(n, SPLIT_TRAIN, np.uint8)
    split[(t >= a - buffer_m) & (t <= b + buffer_m)] = SPLIT_BUFFER
    split[(t >= a) & (t <= b)] = SPLIT_VAL
    info = {"principal_axis_xy": axis.tolist(), "axis_origin_xy_local": c.tolist(),
            "t_range": [float(t.min()), float(t.max())], "val_t_interval": [a, b],
            "buffer_m": buffer_m, "window_start_quantile": q, "window_score": score}
    return split, info


def process_scene(ds: str, scene: str, role: str, out_root):
    spec = DATASETS[ds]
    n_cls = len(spec["class_names"])
    path = PROJECT_ROOT / spec["raw_dir"] / spec["files"][scene]
    t0 = time.time()
    mm, hdr = memmap_vertices(path)
    names = mm.dtype.names
    log.info("%s/%s: %s, %d vertices, fields=%s", ds, scene, path, len(mm), names)
    xyz = np.empty((len(mm), 3), np.float64)
    for d, k in enumerate("xyz"):
        xyz[:, d] = mm[k]
    offset = np.floor(xyz.min(0))
    xyz -= offset
    lf = spec["label_field"]
    if lf in names:
        raw = np.asarray(mm[lf])
        raw_int = np.rint(raw).astype(np.int64)
        uniq_raw, raw_counts = np.unique(raw_int, return_counts=True)
        lut = np.full(max(int(uniq_raw.max()) + 1, 256), IGNORE, np.uint8)
        for r, tid in spec["raw_to_train"].items():
            if r < len(lut):
                lut[r] = tid
        unknown = [int(u) for u in uniq_raw if int(u) not in spec["raw_to_train"]]
        if unknown:
            raise ValueError(f"{scene}: unexpected raw labels {unknown}")
        labels = lut[raw_int]
        raw_label_counts = {int(u): int(c) for u, c in zip(uniq_raw, raw_counts)}
        del raw, raw_int
    else:
        if role != "unlabeled_test":
            raise ValueError(f"{scene}: label field {lf} missing")
        labels = np.full(len(mm), IGNORE, np.uint8)
        raw_label_counts = {}
    del mm
    sub_xyz, sub_labels, inv, cnt = grid_subsample(xyz, labels, PREPROCESS["grid_size"], n_cls)
    extent = (xyz.max(0)).tolist()
    del xyz
    if role == "train_pool":
        split, split_info = choose_val_window(sub_xyz, sub_labels, n_cls, PREPROCESS["val_fraction"],
                                              PREPROCESS["buffer_m"])
    else:
        code = SPLIT_HELDOUT if role == "heldout" else SPLIT_TEST
        split, split_info = np.full(len(sub_xyz), code, np.uint8), {}
    out = out_root / scene
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "sub_xyz.npy", sub_xyz)
    np.save(out / "sub_labels.npy", sub_labels)
    np.save(out / "split.npy", split)
    np.save(out / "raw_to_sub.npy", inv)
    np.save(out / "raw_labels.npy", labels)
    raw_split = split[inv]
    meta = {
        "dataset": ds, "scene": scene, "role": role, "source_file": str(path),
        "ply_header": hdr["header_lines"], "fields_used": ["x", "y", "z", lf],
        "offset_xyz": offset.tolist(), "extent_local_xyz": extent,
        "n_raw": int(len(inv)), "n_sub": int(len(sub_xyz)), "grid_size": PREPROCESS["grid_size"],
        "points_per_voxel_mean": float(cnt.mean()), "raw_label_value_counts": raw_label_counts,
        "class_counts_raw": class_hist(labels, n_cls).tolist(),
        "class_counts_sub": class_hist(sub_labels, n_cls).tolist(),
        "ignored_raw": int((labels == IGNORE).sum()),
        "split_counts_sub": {SPLIT_NAMES[k]: int((split == k).sum()) for k in SPLIT_NAMES},
        "split_counts_raw": {SPLIT_NAMES[k]: int((raw_split == k).sum()) for k in SPLIT_NAMES},
        "class_counts_by_split_sub": {SPLIT_NAMES[k]: class_hist(sub_labels[split == k], n_cls).tolist()
                                      for k in SPLIT_NAMES if (split == k).any()},
        "class_counts_by_split_raw": {SPLIT_NAMES[k]: class_hist(labels[raw_split == k], n_cls).tolist()
                                      for k in SPLIT_NAMES if (raw_split == k).any()},
        "split_protocol": split_info, "processed_at": now(),
        "seconds": round(time.time() - t0, 1),
        "files": {"sub_xyz.npy": "float32 (n_sub,3) local coords (raw - offset_xyz), voxel barycentres",
                  "sub_labels.npy": "uint8 (n_sub,) train id, 255 = ignore (majority vote per voxel)",
                  "split.npy": "uint8 (n_sub,) 0 train,1 validation,2 buffer,3 heldout,4 unlabeled test",
                  "raw_to_sub.npy": "int32 (n_raw,) index of the voxel containing each original point",
                  "raw_labels.npy": "uint8 (n_raw,) train id per original point, 255 = ignore"},
    }
    atomic_write_json(out / "meta.json", meta)
    log.info("%s/%s: n_raw=%d n_sub=%d split_sub=%s (%.1fs)", ds, scene, meta["n_raw"], meta["n_sub"],
             meta["split_counts_sub"], meta["seconds"])
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--scenes", nargs="*")
    args = ap.parse_args()
    ok, msg = hdd_ok()
    if not ok:
        raise SystemExit(f"HDD check failed: {msg}")
    (PROJECT_ROOT / "research_logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
        logging.FileHandler(PROJECT_ROOT / "research_logs/dataset_preparation.log"), logging.StreamHandler()])
    spec = DATASETS[args.dataset]
    out_root = PROJECT_ROOT / "datasets/processed" / args.dataset
    roles = {**{s: "train_pool" for s in spec["train_pool"]}, **{s: "heldout" for s in spec["heldout"]},
             **{s: "unlabeled_test" for s in spec["unlabeled_test"]}}
    scenes = args.scenes or list(roles)
    metas = {}
    for s in scenes:
        metas[s] = process_scene(args.dataset, s, roles[s], out_root)
    # dataset-level statistics (re-read every scene meta so partial reruns stay consistent)
    allm = {s: json.load(open(out_root / s / "meta.json")) for s in roles if (out_root / s / "meta.json").exists()}
    n_cls = len(spec["class_names"])
    tr = np.zeros(n_cls, np.int64)
    for m in allm.values():
        if m["role"] == "train_pool":
            tr += np.array(m["class_counts_by_split_sub"]["train"])
    freq = tr / tr.sum()
    w = 1.0 / np.sqrt(freq + 1e-6)
    w = w / (w * freq).sum()
    stats = {
        "dataset": args.dataset, "class_names": spec["class_names"], "ignore_label": IGNORE,
        "raw_to_train": spec["raw_to_train"], "preprocess": PREPROCESS,
        "roles": roles, "scenes": {s: {k: m[k] for k in ("role", "n_raw", "n_sub", "split_counts_sub",
                                                          "split_counts_raw", "class_counts_raw",
                                                          "class_counts_sub", "ignored_raw")}
                                   for s, m in allm.items()},
        "train_class_counts_sub": tr.tolist(), "train_class_freq_sub": freq.tolist(),
        "ce_class_weights_inv_sqrt_freq": w.tolist(), "updated": now(),
    }
    atomic_write_json(out_root / "dataset_statistics.json", stats)
    manifest = {"dataset": args.dataset, "frozen": True, "protocol": __doc__, "preprocess": PREPROCESS,
                "scenes": {s: {"role": m["role"], "split_protocol": m["split_protocol"],
                               "split_counts_sub": m["split_counts_sub"]} for s, m in allm.items()}}
    atomic_write_json(out_root / "split_manifest.json", manifest)
    log.info("dataset statistics written: %s", out_root / "dataset_statistics.json")


if __name__ == "__main__":
    main()
