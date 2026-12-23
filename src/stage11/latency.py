"""Stage 11A - standardized latency benchmark (no training; seed-42 PointNet++ family; online LLM calls: 0).

A. Refinement-head latency (GPU only, CUDA events): identical candidate counts {1,024, 4,096, 16,384, 65,536} taken
   from the VALID gated candidates of the clean held-out cache (lowest-margin voxels in scene-wise rank order; the 5 %
   gate contains >= 212k voxels per scene, so all four sizes are real candidate sets). Precomputed structural
   features, context descriptors and candidate classes are resident on the GPU; excluded: backbone, disk, context
   extraction, reconstruction. bf16 autocast + sigmoid, exactly predict_switch_prob's computation. 10 warm-up + 50
   timed iterations per (method, size); an instrumented second pass splits the forward into normalisation /
   class-pair modulation (group weights + feature scaling) / context branch / Top-2 head.
B. Fixed-input pipeline latency (wall clock, perf_counter, synchronised): complete spatial blocks of 4,096 / 16,384 /
   65,536 held-out voxels (the N nearest voxels of a fixed label-free centre). Every block is run with its full
   spatial support: all voxels within 10 m (xy) of the block's bounding box are part of the input, so KNN context
   (k <= 33), 2 m / 5 m column statistics and the backbone's 16,384-voxel coverage blocks are not truncated; only the
   N block voxels are evaluated. Pipeline = voxel cloud + KD-tree -> backbone R2 -> gate -> context -> head -> labels.
   10 warm-up + 30 timed runs per (method, size); DataLoader workers = 0 (no per-call process spawning).
C. Full-scene runtime (held-out L002 / Lille2): warm = in-process, 1 warm-up + 5 timed runs, each from the processed
   voxel files on disk to raw-point labels, with synchronised component boundaries AND a directly measured total;
   cold = 3 fresh interpreter processes per method (imports, CUDA context, model loading, one full run; OS page
   cache not flushed: "process-cold"). Context scope: historical (all voxels); LG-CPAR also with gated context.
GPU contention (other users' compute processes) is recorded before/after every measurement block.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import numpy as np
import torch

from src.stage11.common import (OUT11, PROJECT_ROOT, class_names, gpu_snapshot, load_json, now, save_json)
from src.stage11.pipeline import METHODS, Family, MemCloud, clean_heldout_cloud, heldout_raw_mapping, sync

LAT = OUT11 / "latency"
SIZES = [1024, 4096, 16384, 65536]
BLOCKS = [4096, 16384, 65536]
HEAD_ORDER = ["E1", "E2", "E3_CPAR", "LG_CPAR"]


def stats(ms, n_points=None):
    a = np.asarray(ms, np.float64)
    out = {"n": int(len(a)), "mean_ms": float(a.mean()), "std_ms": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
           "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)), "min_ms": float(a.min()),
           "max_ms": float(a.max())}
    if n_points:
        out["throughput_points_per_s"] = float(n_points / (a.mean() / 1000.0))
    return out


def llm_guard():
    mods = [m for m in sys.modules if m.split(".")[0] in ("openai", "anthropic", "httpx", "requests")]
    return {"online_llm_calls": 0, "llm_client_modules_loaded": mods}


# ------------------------------------------------------------------ A. head latency
def instrumented(model, s, c, t1, t2):
    """Same math as CPARRefiner.forward / UGLNetRefiner.forward, with CUDA events between parts."""
    from src.ugl_net.cpar.modulation import expand
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ev[0].record()
        sn, cn = model.normalize(s, c)
        ev[1].record()
        if hasattr(model, "group_weights"):
            w, _ = model.group_weights(t1, t2)
            cn = cn * expand(w, model.column_group).to(cn.dtype)
        ev[2].record()
        fused = torch.cat([sn, model.context(cn)], -1)
        ev[3].record()
        z = torch.sigmoid(model.head(fused, t1.long(), t2.long()).float())
        ev[4].record()
    torch.cuda.synchronize()
    return [ev[i].elapsed_time(ev[i + 1]) for i in range(4)], z


def head_latency(ds, device, warm=10, reps=50, log=print):
    from src.stage08.models import build_refiner_from_ckpt
    from src.stage11.backbones import torch_load
    from src.stage11.caches import S11CachedSplit
    from src.stage11.common import historical_head_dir
    from src.stage11.pipeline import HEAD_METHODS
    data = S11CachedSplit("PointNet2_MSG", ds, 42, "heldout", device, pool="all")
    order = np.argsort(data.rank, kind="stable")          # rank 0 = most uncertain; scene-interleaved
    rows = []
    snap0 = gpu_snapshot()
    for m in HEAD_ORDER:
        exp, _ = HEAD_METHODS[m]
        ck = torch_load(historical_head_dir(exp, ds, 42) / "checkpoints/best.pth", "cpu")
        model = build_refiner_from_ckpt(ck, device)
        nparam = int(sum(p.numel() for p in model.parameters()))
        nmod = int(sum(p.numel() for p in model.modulator.parameters())) if hasattr(model, "modulator") else 0
        for n in SIZES:
            idx = torch.from_numpy(np.sort(order[:n])).to(device)
            s, c, t1, t2 = data.struct[idx], data.ctx[idx], data.top1[idx], data.top2[idx]
            sync(device)
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            base_r = torch.cuda.memory_reserved()
            with torch.inference_mode():
                for _ in range(warm):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z = torch.sigmoid(model(s, c, t1, t2).float())
                sync(device)
                times = []
                for _ in range(reps):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z = torch.sigmoid(model(s, c, t1, t2).float())
                    b.record()
                    torch.cuda.synchronize()
                    times.append(a.elapsed_time(b))
                parts = []
                for _ in range(reps):
                    p, z2 = instrumented(model, s, c, t1, t2)
                    parts.append(p)
                same = bool(torch.allclose(z, z2, atol=1e-3))
            peak = torch.cuda.max_memory_allocated()
            P = np.asarray(parts)
            rows.append({"dataset": ds, "method": m, "candidates": n, **stats(times, n),
                         "part_normalize_ms": float(P[:, 0].mean()), "part_modulation_ms": float(P[:, 1].mean()),
                         "part_context_branch_ms": float(P[:, 2].mean()), "part_head_ms": float(P[:, 3].mean()),
                         "instrumented_output_matches": same, "peak_alloc_above_resident_MB": (peak - base) / 2 ** 20,
                         "reserved_MB": torch.cuda.memory_reserved() / 2 ** 20, "reserved_before_MB": base_r / 2 ** 20,
                         "parameters": nparam, "modulator_parameters": nmod, "precision": "bf16 autocast",
                         "batch": "one batch of all candidates", "warmup": warm, "timed": reps})
            log(f"[11A-head] {ds} {m} n={n}: {rows[-1]['mean_ms']:.3f} ms (p95 {rows[-1]['p95_ms']:.3f})")
        del model
    return rows, {"before": snap0, "after": gpu_snapshot(),
                  "candidate_source": "clean held-out cache (PointNet++ seed 42, Stage 11 = Stage 08 cache), "
                                      "lowest-margin voxels in scene-wise rank order (within the 5 % gate)"}


# ------------------------------------------------------------------ B. fixed-input pipeline
def block_support(cloud, n, margin_m=10.0, seed=0):
    pts = cloud.points[0]
    rng = np.random.default_rng([seed, n])
    c = int(rng.integers(len(pts)))
    _, nb = cloud.trees[0].query(pts[c], k=n)
    blk = np.sort(np.asarray(nb))
    lo, hi = pts[blk, :2].min(0) - margin_m, pts[blk, :2].max(0) + margin_m
    sup = np.flatnonzero(((pts[:, :2] >= lo) & (pts[:, :2] <= hi)).all(1))
    return blk, sup


def fixed_input(ds, fam, device, warm=10, reps=30, log=print):
    cloud = clean_heldout_cloud(ds)
    rows = []
    snap0 = gpu_snapshot()
    for n in BLOCKS:
        blk, sup = block_support(cloud, n)
        pos = np.searchsorted(sup, blk)
        pts, lab = cloud.points[0][sup], cloud.labels[0][sup]
        for m in ["E0", "E1", "E3_CPAR", "LG_CPAR"]:
            methods = ["E0"] if m == "E0" else [m]
            tt, comp = [], []
            for i in range(warm + reps):
                sync(device)
                t0 = time.perf_counter()
                mc = MemCloud(ds, "heldout", ["block"], [pts], [lab])
                t1 = time.perf_counter()
                preds, T, _ = run_workers0(fam, mc, methods)
                final = preds[m][pos]
                sync(device)
                t2 = time.perf_counter()
                if i >= warm:
                    tt.append((t2 - t0) * 1000)
                    comp.append({"cloud_kdtree_ms": (t1 - t0) * 1000, **{k: v * 1000 for k, v in T.items()
                                                                          if k.endswith("_s")}})
            ck = {k.replace("_s", "_ms"): float(np.mean([c[k] for c in comp])) for k in comp[0]}
            rows.append({"dataset": ds, "method": m, "target_block_voxels": n, "evaluated_voxels": int(len(blk)),
                         "input_voxels_with_support": int(len(sup)), "support_margin_m": 10.0, **stats(tt, len(blk)),
                         **ck, "candidates": int(T.get(f"candidates_{m}", 0)), "warmup": warm, "timed": reps,
                         "dataloader_workers": 0, "final_labels": int(len(final))})
            log(f"[11A-fixed] {ds} {m} block {n} (input {len(sup)}): {rows[-1]['mean_ms']:.1f} ms")
    return rows, {"before": snap0, "after": gpu_snapshot()}


def run_workers0(fam, cloud, methods):
    orig = fam.backbone

    def bb(c, workers=0):
        return orig(c, workers=0)
    fam.backbone = bb
    try:
        return fam.run(cloud, methods)
    finally:
        fam.backbone = orig


# ------------------------------------------------------------------ C. full scene
def full_run(fam, ds, method, scope="all"):
    """One full held-out run from the processed voxel files to raw-point labels. Returns component times (s)."""
    from src.datasets.dataset_info import DATASETS
    dev = fam.device
    scene = DATASETS[ds]["heldout"][0]
    sync(dev)
    t0 = time.perf_counter()
    cloud = clean_heldout_cloud(ds)
    t1 = time.perf_counter()
    methods = ["E0"] if method == "E0" else [method]
    preds, T, _ = fam.run(cloud, methods, context_scope=scope)
    sync(dev)
    t2 = time.perf_counter()
    pos = heldout_raw_mapping(ds, scene)
    raw = preds[method][pos]
    t3 = time.perf_counter()
    comp = {"load_voxels_kdtree_s": t1 - t0, "backbone_s": T["backbone_s"], "gate_s": T.get("gate_s", 0.0),
            "context_s": T.get("context_s", 0.0), "head_s": T.get(f"head_{method}_s", 0.0),
            "reconstruct_s": t3 - t2, "total_direct_s": t3 - t0, "raw_points": int(len(raw)),
            "voxels": int(cloud.sizes.sum()), "candidates": int(T.get(f"candidates_{method}", 0)),
            "context_rows": int(T.get("context_rows", 0)), "backbone_forward_inputs": T["backbone_info"]["forward_inputs"],
            "peak_gpu_GB": torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else None}
    comp["unaccounted_s"] = comp["total_direct_s"] - sum(comp[k] for k in ("load_voxels_kdtree_s", "backbone_s",
                                                                           "gate_s", "context_s", "head_s",
                                                                           "reconstruct_s"))
    return comp, raw


E2E_VARIANTS = [("E0", "all"), ("E1", "all"), ("E3_CPAR", "all"), ("LG_CPAR", "all"), ("LG_CPAR", "gated")]


def full_scene_warm(ds, fam, reps=5, log=print):
    rows = []
    for m, scope in E2E_VARIANTS:
        full_run(fam, ds, m, scope)                       # warm-up
        for r in range(reps):
            torch.cuda.reset_peak_memory_stats()
            snap = gpu_snapshot()
            comp, _ = full_run(fam, ds, m, scope)
            rows.append({"dataset": ds, "method": m, "context_scope": scope, "mode": "warm", "repeat": r, **comp,
                         "foreign_gpu_apps": snap.get("foreign_compute_apps"), "gpu_util_before": snap.get("util_percent")})
            log(f"[11A-e2e] {ds} {m}/{scope} warm {r}: {comp['total_direct_s']:.1f}s")
    return rows


def cold_child(ds, method, scope):
    """Executed in a fresh interpreter (see main): imports already timed by the parent wall clock."""
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    torch.zeros(1, device=dev)
    t1 = time.perf_counter()
    fam = Family(ds, dev, methods=["E0"] if method == "E0" else ["E0", method])
    t2 = time.perf_counter()
    comp, _ = full_run(fam, ds, method, scope)
    comp.update(cuda_init_s=t1 - t0, model_load_s=t2 - t1)
    print("COLD_RESULT " + json.dumps(comp), flush=True)


def full_scene_cold(ds, reps=3, log=print):
    rows = []
    for m, scope in E2E_VARIANTS:
        for r in range(reps):
            snap = gpu_snapshot()
            t0 = time.perf_counter()
            p = subprocess.run([sys.executable, "-m", "src.stage11.latency", "cold", "--dataset", ds, "--method", m,
                                "--scope", scope], capture_output=True, text=True, cwd=str(PROJECT_ROOT))
            wall = time.perf_counter() - t0
            line = [x for x in p.stdout.splitlines() if x.startswith("COLD_RESULT ")]
            if p.returncode != 0 or not line:
                raise RuntimeError(f"cold run failed: {p.stderr[-2000:]}")
            comp = json.loads(line[-1][len("COLD_RESULT "):])
            rows.append({"dataset": ds, "method": m, "context_scope": scope, "mode": "cold", "repeat": r,
                         "process_wall_s": wall, **comp, "foreign_gpu_apps": snap.get("foreign_compute_apps"),
                         "gpu_util_before": snap.get("util_percent")})
            log(f"[11A-e2e] {ds} {m}/{scope} cold {r}: process {wall:.1f}s")
    return rows


def run_all(device, part, log=print):
    out = LAT / f"{part}.json"
    res = {"part": part, "started": now(), "llm": llm_guard(), "gpu_before": gpu_snapshot(), "rows": [], "meta": {}}
    for ds in ("Toronto3D", "ParisLille3D"):
        if part == "head":
            rows, meta = head_latency(ds, device, log=log)
        elif part == "fixed":
            fam = Family(ds, device)
            rows, meta = fixed_input(ds, fam, device, log=log)
            del fam
        elif part == "e2e_warm":
            fam = Family(ds, device)
            rows, meta = full_scene_warm(ds, fam, log=log), {}
            del fam
        elif part == "e2e_cold":
            rows, meta = full_scene_cold(ds, log=log), {}
        else:
            raise ValueError(part)
        res["rows"] += rows
        res["meta"][ds] = meta
        torch.cuda.empty_cache()
    res.update(gpu_after=gpu_snapshot(), llm_after=llm_guard(), finished=now(), status="COMPLETED",
               device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    save_json(out, res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--dataset")
    ap.add_argument("--method")
    ap.add_argument("--scope", default="all")
    a = ap.parse_args()
    if a.part == "cold":
        cold_child(a.dataset, a.method, a.scope)
        return
    run_all(torch.device("cuda"), a.part)


if __name__ == "__main__":
    main()
