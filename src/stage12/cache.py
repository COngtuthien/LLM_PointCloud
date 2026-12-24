"""CACHE|ds|seed - training-split multipass_r2 caches for head training (inference of the frozen backbone only).

Stage 11 deleted its training-split caches after use. They are rebuilt with the unchanged Stage 11 extraction code in
outputs/stage12/caches; validation caches are symlinks to the Stage 11 ones. Proof that the rebuilt cache is the one the
reused heads were trained on: seed 42 - array comparison with the retained historical cache; seeds 123 / 2027 - the
training-split normalisation recomputed from the rebuilt cache equals the stored Stage 11 normalisation. Training always
uses the ORIGINAL normalisation file.
"""
from __future__ import annotations

import os
import shutil
import time

import numpy as np
import torch

from src.stage11 import caches as C11
from src.stage11.common import FEATURE_TAP, baseline_ckpt, cache_root as root11
from src.stage12.common import ARCH, OUT, OUT_UGL, now, rel, save_json, sha256_file


def cache_root12(arch, ds, seed):
    return OUT / "caches" / arch / ds / f"seed{seed}"


def use_stage12_caches():
    """In-process redirection of the Stage 11 cache lookups (features, semantic, normalisation; geometry is shared)."""
    C11.cache_root = cache_root12


def original_normalization(ds, seed):
    return OUT_UGL / "normalization" / f"{ds}.npz" if seed == 42 else root11(ARCH, ds, seed) / "normalization.npz"


def compare_seed42(ds, scenes):
    hf, hc = OUT_UGL / "feature_cache" / ds / "train", OUT_UGL / "context_cache" / ds / "train"
    fd, sd, gd = C11.feat_dir(ARCH, ds, 42, "train"), C11.sem_dir(ARCH, ds, 42, "train"), C11.geo_dir(ds, "train")
    out = {}
    for s in scenes:
        r = {k: int((np.load(fd / f"{s}_{k}.npy") != np.load(hf / f"{s}_{k}.npy")).sum())
             for k in ("logits", "features", "top3_idx", "margin", "sub_index", "labels")}
        new = np.concatenate([np.load(gd / f"{s}_geo.npy"), np.load(sd / f"{s}_sem.npy")], 1)
        r["context_max_abs_diff"] = float(np.abs(new - np.load(hc / f"{s}_context.npy", mmap_mode="r")).max())
        out[s] = r
    return out


def run_cache(ds, seed, device, log=print):
    from src.datasets.patch_dataset import SplitCloud
    from src.stage11.backbones import extract_r2, load_backbone
    use_stage12_caches()
    root = cache_root12(ARCH, ds, seed)
    for kind in ("features", "semantic"):
        link = root / kind / "validation"
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            os.symlink(root11(ARCH, ds, seed) / kind / "validation", link)
    src = original_normalization(ds, seed)
    shutil.copy2(src, root / "normalization.npz")
    fd = C11.feat_dir(ARCH, ds, seed, "train")
    rep = {"dataset": ds, "seed": seed, "protocol": "multipass_r2", "started": now()}
    if not C11.complete(fd, C11.SCHEMA_F):
        ex, info = load_backbone(ARCH, ds, seed, device, runtime_name=str(OUT / "runtime" / f"cache__{ds}__seed{seed}"))
        t0 = time.time()
        arrs, xi = extract_r2(ex.model, ex.cfg, SplitCloud(ds, "train"), device, log=log)
        xi["total_seconds"] = time.time() - t0
        C11.save_feature_arrays(fd, ds, "train", arrs, xi, {
            "arch": ARCH, "seed": seed, "backbone_checkpoint": rel(baseline_ckpt(ARCH, ds, seed)),
            "backbone_checkpoint_sha256": info["checkpoint_sha256"], "backbone_state_sha256": info["state_sha256"],
            "feature_tap": FEATURE_TAP[ARCH]})
        del arrs, ex
        torch.cuda.empty_cache()
    C11.build_semantic(ARCH, ds, seed, "train", log=log)
    # ---- proof of identity
    p = root / "recomputed" / "normalization.npz"
    old = C11.norm_path
    C11.norm_path = lambda *_: p
    try:
        z = C11.compute_normalization(ARCH, ds, seed, force=True)
    finally:
        C11.norm_path = old
    o = np.load(src)
    d = {k: float((np.abs(z[k] - o[k]) / np.maximum(np.abs(o[k]), 1e-6)).max()) for k in o.files}
    rep.update(normalization_source=rel(src), normalization_sha256=sha256_file(src),
               normalization_max_relative_difference=d,
               normalization_exact=all(np.array_equal(z[k], o[k]) for k in o.files))
    if seed == 42:
        rep["historical_comparison"] = compare_seed42(ds, C11.load_feature_split(fd)["scenes"])
        bad = sum(v["top3_idx"] + v["sub_index"] + v["labels"] for v in rep["historical_comparison"].values())
    else:
        bad = 0
    rep.update(status="COMPLETED" if max(d.values()) < 1e-4 and bad == 0 else "MISMATCH", finished=now())
    save_json(root / "CACHE_REPORT.json", rep)
    log(str(rep))
    if rep["status"] != "COMPLETED":
        raise RuntimeError("the rebuilt training cache differs from the original one")
