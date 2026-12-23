"""Preparation after the caches: baseline hashes, training-only normalisation, E0 reference metrics from the cache,
consistency with the stored Stage 03 multipass_r2 validation predictions, context-feature statistics.

Usage: python -m src.ugl_net.prepare
"""
from __future__ import annotations

import numpy as np

from src.ugl_net import context_features as cf
from src.ugl_net import feature_cache as fc
from src.ugl_net.common import (BACKBONE_CFG, BACKBONE_CKPT, CONTEXT_CACHE, DATASETS_, E0_DIR, E0_R2_DIR, LOGS,
                                PROJECT_ROOT, class_names, load_json, save_json, sha256_file)
from src.ugl_net.dataset import CachedSplit, compute_normalization
from src.ugl_net.evaluation import metrics_from_pred, structural_uncertainty, write_cm, write_per_class
from src.utils.common import now

CRITICAL_CONFIGS = ["configs/default.yaml", "configs/models/PointNet2_MSG.yaml",
                    "configs/inference/PointNet2_MSG_multipass.yaml", "src/datasets/dataset_info.py"]


def record_baseline_hashes():
    d = {"checkpoints": {ds: sha256_file(BACKBONE_CKPT[ds]) for ds in DATASETS_},
         "run_configs": {ds: sha256_file(BACKBONE_CFG[ds]) for ds in DATASETS_},
         "critical_configs": {f: sha256_file(PROJECT_ROOT / f) for f in CRITICAL_CONFIGS},
         "stage03_r2_validation_metrics": {ds: sha256_file(E0_R2_DIR[ds] / "metrics.json") for ds in DATASETS_},
         "note": "recorded before Stage 05 training; the queue refuses to run if a checkpoint hash changes",
         "created": now()}
    save_json(LOGS / "baseline_hashes.json", d)
    return d


def e0_reference(ds):
    import torch
    names = class_names(ds)
    C = len(names)
    va = CachedSplit(ds, "validation", torch.device("cpu"), pool="all", with_counts=True)
    top1 = va.top3_np[:, 0]
    met, cm = metrics_from_pred(va.W, top1, C, names, va.labels_np)
    fd = fc.cache_dir(ds, "validation")
    man = load_json(fd / "manifest.json")
    p1 = np.concatenate([np.load(fd / f"{s}_top3_prob.npy")[:, 0] for s in man["scenes"]])
    mg = np.concatenate([np.load(fd / f"{s}_margin.npy") for s in man["scenes"]])
    en = np.concatenate([np.load(fd / f"{s}_entropy.npy") for s in man["scenes"]]) / np.log(C)
    unc = structural_uncertainty(va.W, va.top3_np, p1, mg, en, va.offsets_full, C)
    ref = load_json(E0_R2_DIR[ds] / "metrics.json")["metrics"]["full_resolution"]
    cons = fc.validate_against_stage03(ds)
    out_dir = E0_DIR / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    write_cm(out_dir / "confusion_matrix.csv", cm, names)
    write_per_class(out_dir / "per_class_metrics.csv", met, names)
    # training-split structural statistics (training-only, for documentation)
    tman = load_json(fc.cache_dir(ds, "train") / "manifest.json")
    res = {"dataset": ds, "split": "validation", "protocol": "multipass_r2 recomputed from the Stage 05 cache",
           "full_resolution": {k: met[k] for k in ("mIoU", "OA", "mAcc", "macro_F1")},
           "per_class_IoU": {n: met["per_class"][n]["IoU"] for n in names}, "voxel_level": met["voxel_level"],
           "structural_uncertainty": unc,
           "stage03_stored": {"mIoU": ref["mIoU"], "OA": ref["OA"]},
           "difference_vs_stage03": {"mIoU": met["mIoU"] - ref["mIoU"], "OA": met["OA"] - ref["OA"]},
           "stage03_prediction_consistency": cons,
           "train_split_structural": tman["scene_info"], "created": now()}
    save_json(out_dir / "metrics.json", res)
    print(f"[E0] {ds}: cache mIoU {met['mIoU']:.4f} OA {met['OA']:.4f} | stored Stage03 {ref['mIoU']:.4f} "
          f"{ref['OA']:.4f} | pred mismatches {cons['pred_mismatch']}", flush=True)
    return res


def context_stats(ds):
    out = {}
    for sp in ("train", "validation"):
        man = load_json(cf.cache_dir(ds, sp) / "manifest.json")
        acc = None
        n = 0
        for s in man["scenes"]:
            X = np.load(cf.cache_dir(ds, sp) / f"{s}_context.npy", mmap_mode="r")
            step = max(1, len(X) // 200_000)
            x = np.asarray(X[::step], np.float64)
            acc = x if acc is None else np.concatenate([acc, x])
            n += len(X)
        out[sp] = {"n_voxels": n, "feature_names": man["feature_names"], "mean": acc.mean(0), "std": acc.std(0),
                   "p01": np.percentile(acc, 1, 0), "p99": np.percentile(acc, 99, 0),
                   "nonfinite_replaced": man["nonfinite_replaced"], "construction_seconds": man["construction_seconds"],
                   "disk_bytes": man["disk_bytes"], "note": "statistics on a systematic subsample (~200k voxels/scene)"}
    save_json(CONTEXT_CACHE / ds / "context_feature_stats.json", out)


def main():
    if not load_json(LOGS / "baseline_hashes.json"):
        record_baseline_hashes()
    for ds in DATASETS_:
        compute_normalization(ds)
        e0_reference(ds)
        context_stats(ds)
    print("PREPARE_DONE", flush=True)


if __name__ == "__main__":
    main()
