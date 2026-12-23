"""S06 — held-out structural (R2) feature cache and context cache for the frozen refinement backbone.

The historical extractors (src.ugl_net.feature_cache.extract_split, src.ugl_net.context_features.build_split) refuse
held-out scenes by an assertion (Stage 05 policy). Stage 08 is authorised to evaluate held-out data, so it executes the
UNCHANGED source of those two functions with exactly that one assertion line removed (verified textually: the source
hash before/after and the removed line are recorded). Every other line - backbone loading (best.pth, strict),
multipass_r2 partitions, bf16 autocast, aggregation, split-restricted KNN context, no ground truth - is identical.
Outputs go to outputs/stage08/{feature_cache,context_cache}/<ds>/heldout (never into the historical cache folders).

Ground truth: the feature cache stores the voxel majority labels in a separate *_labels.npy (as historically) for the
metric stage only; neither extractor uses labels to build inputs (asserted by tests/stage08).
"""
from __future__ import annotations

import hashlib
import inspect
import sys

import numpy as np

from src.stage08.common import CTX8, E0_R2_HELDOUT, FEAT8, load_json

FC_ASSERT = '    assert split in ("train", "validation"), "Stage 05 never processes held-out scenes"\n'
CF_ASSERT = '    assert split in ("train", "validation")\n'


def unlocked(fn, line):
    # decorated functions (e.g. @torch.no_grad()): take source AND globals from the original module; the decorator
    # line is part of the source and is re-applied by exec
    fn = inspect.unwrap(fn)
    src = inspect.getsource(fn)
    if src.count(line) != 1:
        raise RuntimeError(f"{fn.__module__}.{fn.__name__}: expected exactly one guard line")
    new = src.replace(line, "")
    ns = dict(vars(sys.modules[fn.__module__]))
    exec(compile(new, f"<stage08 unlocked {fn.__module__}.{fn.__name__}>", "exec"), ns)  # noqa: S102 (own source)
    info = {"function": f"{fn.__module__}.{fn.__name__}", "removed_line": line.strip(),
            "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
            "unlocked_source_sha256": hashlib.sha256(new.encode()).hexdigest(),
            "lines_original": src.count("\n"), "lines_unlocked": new.count("\n")}
    return ns[fn.__name__], info


def build_heldout_feature_cache(ds, device, num_workers=6, log=print):
    from src.ugl_net import feature_cache as fc
    if fc.is_complete(ds, "heldout", FEAT8):
        return load_json(fc.cache_dir(ds, "heldout", FEAT8) / "manifest.json"), None
    fn, info = unlocked(fc.extract_split, FC_ASSERT)
    man = fn(ds, "heldout", device, num_workers=num_workers, root=FEAT8, log=log)
    return man, info


def build_heldout_context_cache(ds, log=print):
    from src.ugl_net import context_features as cf
    if cf.is_complete(ds, "heldout", CTX8):
        return load_json(cf.cache_dir(ds, "heldout", CTX8) / "manifest.json"), None
    fn, info = unlocked(cf.build_split, CF_ASSERT)
    man = fn(ds, "heldout", feat_root=FEAT8, root=CTX8, log=log)
    return man, info


def verify_against_stage03(ds):
    """The Stage 08 held-out cache logits must reproduce the Stage 03 multipass_r2 held-out export (fp16)."""
    d = FEAT8 / ds / "heldout"
    man = load_json(d / "manifest.json")
    ref = E0_R2_HELDOUT[ds] / "predictions"
    rep = {"scenes": {}}
    tot = mism = t3m = 0
    mx = 0.0
    for s in man["scenes"]:
        lg = np.load(d / f"{s}_logits.npy")
        rl = np.load(ref / f"{s}_logits.npy").astype(np.float32)
        si = np.load(d / f"{s}_sub_index.npy")
        rsi = np.load(ref / f"{s}_sub_index.npy").astype(np.int64)
        if not np.array_equal(si, rsi):
            raise RuntimeError(f"{ds}/{s}: held-out voxel order differs from Stage 03")
        t3 = np.load(d / f"{s}_top3_idx.npy")
        rt3 = np.load(ref / f"{s}_top3_idx.npy")
        diff = np.abs(lg - rl)
        rep["scenes"][s] = {"n": len(lg), "pred_mismatch": int((t3[:, 0] != rt3[:, 0]).sum()),
                            "top2_mismatch": int((t3[:, :2] != rt3[:, :2]).any(1).sum()),
                            "logit_max_abs_diff_vs_fp16_reference": float(diff.max())}
        tot += len(lg)
        mism += rep["scenes"][s]["pred_mismatch"]
        t3m += rep["scenes"][s]["top2_mismatch"]
        mx = max(mx, float(diff.max()))
    rep.update(n_voxels=tot, pred_mismatch=mism, pred_mismatch_rate=mism / tot, top2_mismatch=t3m,
               logit_max_abs_diff=mx, reference=str(ref))
    return rep


# ------------------------------------------------------------------ CachedSplit access to held-out caches
_PATCHED = {}


def patch_cache_dirs():
    """Route split 'heldout' of src.ugl_net.{feature_cache,context_features}.cache_dir to the Stage 08 caches
    (in-process only; train/validation keep the historical folders). Idempotent."""
    from src.ugl_net import context_features as cf
    from src.ugl_net import feature_cache as fc
    if _PATCHED:
        return
    _PATCHED["fc"], _PATCHED["cf"] = fc.cache_dir, cf.cache_dir
    FEATURE_CACHE, CONTEXT_CACHE = fc.FEATURE_CACHE, cf.CONTEXT_CACHE

    def fcd(ds, split, root=None):
        return (root or (FEAT8 if split == "heldout" else FEATURE_CACHE)) / ds / split

    def cfd(ds, split, root=None):
        return (root or (CTX8 if split == "heldout" else CONTEXT_CACHE)) / ds / split
    fc.cache_dir, cf.cache_dir = fcd, cfd


def load_split(ds, split, device):
    """CachedSplit (all voxels, raw-point count matrix attached) for validation or held-out."""
    import torch
    from src.ugl_net.dataset import CachedSplit
    patch_cache_dirs()
    return CachedSplit(ds, split, torch.device(device), pool="all", with_counts=True)


def split_arrays(ds, split):
    """Label-free E0 arrays of the cache (probabilities, margin, entropy) in voxel order."""
    from src.ugl_net import feature_cache as fc
    patch_cache_dirs()
    d = fc.cache_dir(ds, split)
    man = load_json(d / "manifest.json")
    ld = lambda f: np.concatenate([np.load(d / f"{s}_{f}.npy") for s in man["scenes"]])  # noqa: E731
    return {"top3_prob": ld("top3_prob"), "margin": ld("margin"), "entropy": ld("entropy"), "logits": ld("logits"),
            "manifest": man}
