"""Builds a tiny synthetic *processed* dataset in a separate test root (code testing only)."""
import json, sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1])
from src.datasets.dataset_info import DATASETS, IGNORE
rng = np.random.default_rng(0)
for ds, spec in DATASETS.items():
    C = len(spec["class_names"])
    out = root / "datasets/processed" / ds
    scenes = {**{s: "train_pool" for s in spec["train_pool"]}, **{s: "heldout" for s in spec["heldout"]}}
    stats = {"scenes": {}}
    tr_counts = np.zeros(C, np.int64)
    for s, role in scenes.items():
        n = 400_000
        x = rng.uniform(0, 200, n); y = rng.uniform(0, 30, n)
        z = np.where(rng.random(n) < 0.5, rng.normal(0, 0.02, n), rng.uniform(0, 12, n))
        lab = np.minimum((z * 1.5).astype(int) + (x // 40).astype(int) % 2, C - 1).astype(np.uint8)
        lab[rng.random(n) < 0.02] = IGNORE
        xyz = np.stack([x, y, z], 1).astype(np.float32)
        if role == "train_pool":
            split = np.zeros(n, np.uint8); split[(x > 120) & (x < 150)] = 1; split[((x > 115) & (x <= 120)) | ((x >= 150) & (x < 155))] = 2
        else:
            split = np.full(n, 3, np.uint8)
        d = out / s; d.mkdir(parents=True, exist_ok=True)
        np.save(d / "sub_xyz.npy", xyz); np.save(d / "sub_labels.npy", lab); np.save(d / "split.npy", split)
        r2s = np.repeat(np.arange(n), 2).astype(np.int32)
        np.save(d / "raw_to_sub.npy", r2s); np.save(d / "raw_labels.npy", lab[r2s])
        json.dump({"role": role}, open(d / "meta.json", "w"))
        if role == "train_pool":
            tr_counts += np.bincount(lab[(split == 0) & (lab != IGNORE)], minlength=C)
    f = tr_counts / tr_counts.sum(); w = 1 / np.sqrt(f + 1e-6); w = w / (w * f).sum()
    json.dump({"ce_class_weights_inv_sqrt_freq": w.tolist(), "synthetic": True}, open(out / "dataset_statistics.json", "w"))
print("synthetic test root ready", root)
