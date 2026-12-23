"""S17 — computational efficiency under one consistent setting (shared RTX 3090, bf16 autocast, eval mode).

Refinement head: representative seed-42 validation_best state of each method; 2 warm-up passes, then 5 timed passes
over the whole held-out split (torch.cuda.synchronize around each pass, inside predict_switch_prob). Peak VRAM is
measured with the cached held-out tensors resident (their size is reported separately). One-time costs (frozen backbone
R2 cache, context descriptors) come from the held-out cache manifests; raw-point reconstruction is timed explicitly
(raw_to_sub gather of the voxel predictions for every raw point of the held-out scene). Baselines: forward-only latency
of Experiment.infer (historical protocol, 5 warm-up + 30 timed batches) and end-to-end coverage inference wall time
from the Stage 08 baseline jobs. Cached refinement time is NOT deployment latency.
"""
from __future__ import annotations

import resource
import time

import numpy as np
import torch

from src.stage08.common import FEAT8, CTX8, PROJECT_ROOT, load_json
from src.stage08.models import build_refiner_from_ckpt, torch_load


def head_timing(ctx, ck_path, device, warm=2, reps=5):
    from src.ugl_net.evaluation import predict_switch_prob
    ck = torch_load(ck_path, "cpu")
    model = build_refiner_from_ckpt(ck, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated() if device.type == "cuda" else 0
    for _ in range(warm):
        with torch.inference_mode():
            predict_switch_prob(model, ctx.data, amp=True)
    ts = []
    for _ in range(reps):
        with torch.inference_mode():
            _, s = predict_switch_prob(model, ctx.data, amp=True)
        ts.append(s)
    peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
    n = ctx.data.n
    raw = float(ctx.truth.W.sum())
    out = {"experiment": ck["experiment"], "seed": ck["seed"], "voxels": int(n), "raw_points_labelled": raw,
           "head_seconds_mean": float(np.mean(ts)), "head_seconds_std": float(np.std(ts, ddof=1)),
           "head_seconds_all": ts, "head_voxels_per_second": float(n / np.mean(ts)),
           "peak_vram_GB_incl_resident_data": peak / 2 ** 30,
           "peak_vram_GB_above_resident_data": (peak - base) / 2 ** 30,
           "resident_cached_data_GB": ctx.data.nbytes_device() / 2 ** 30,
           "parameters_total": int(sum(p.numel() for p in model.parameters())),
           "parameters_trainable_historical": int(sum(p.numel() for p in model.parameters())),
           "buffers_bytes": int(sum(b.numel() * b.element_size() for b in model.buffers())),
           "prior_buffer_bytes": int(model.pair_prior.numel() * 4) if hasattr(model, "pair_prior") else 0,
           "checkpoint_file_bytes": int((PROJECT_ROOT / ck_path).stat().st_size),
           "forward_passes": "1 head pass per held-out voxel (batched 1,000,000 voxels)"}
    del model
    return out


def reconstruction_timing(ds, pred):
    """Time of projecting voxel predictions to every raw point of the held-out scene(s) (raw_to_sub gather)."""
    from src.datasets.dataset_info import DATASETS, SPLIT_HELDOUT
    t0 = time.perf_counter()
    n_raw, off = 0, 0
    for s in DATASETS[ds]["heldout"]:
        root = PROJECT_ROOT / "datasets/processed" / ds / s
        sp = np.load(root / "split.npy")
        idx = np.flatnonzero(sp == SPLIT_HELDOUT)
        pos = np.full(len(sp), -1, np.int64)
        pos[idx] = np.arange(len(idx))
        r2s = np.load(root / "raw_to_sub.npy", mmap_mode="r")
        p = pred[off:off + len(idx)]
        for a in range(0, len(r2s), 5_000_000):
            q = pos[np.asarray(r2s[a:a + 5_000_000])]
            ok = q >= 0
            _ = p[q[ok]]
            n_raw += int(ok.sum())
        off += len(idx)
    sec = time.perf_counter() - t0
    return {"raw_points_reconstructed": n_raw, "seconds": sec, "raw_points_per_second": n_raw / sec}


def one_time_costs(ds):
    f = load_json(FEAT8 / ds / "heldout" / "manifest.json", {})
    c = load_json(CTX8 / ds / "heldout" / "manifest.json", {})
    return {"backbone_r2_cache_seconds_total": f.get("extraction_seconds_total"),
            "backbone_r2_forward_and_aggregation_seconds": f.get("forward_and_aggregation_seconds"),
            "backbone_r2_forward_inputs": f.get("forward_inputs"), "backbone_r2_peak_gpu_GB": f.get("peak_gpu_memory_GB"),
            "context_cache_seconds": c.get("construction_seconds"),
            "feature_cache_bytes": f.get("disk_bytes"), "context_cache_bytes": c.get("disk_bytes")}


def process_peak_rss_GB():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
