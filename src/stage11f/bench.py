"""Stage 11F controlled efficiency benchmark (seed-42 checkpoints; no training; online LLM calls: 0).

Controlled-timing rule: a measurement is VALID only if no foreign process used the GPU's SMs while it ran. Before every
sub-measurement two `nvidia-smi pmon` samples must show no foreign SM activity; during it a monitor thread samples pmon
continuously (~1 s period) and the measurement is marked INVALID_CONTENDED as soon as any process outside this job's
process tree shows SM utilisation > 0. Invalid measurements are kept in the history (never in the tables) and repeated
later. Foreign processes that only hold GPU memory (SM 0 %) are recorded but do not invalidate a measurement.
Historical Stage 11A (shared-GPU) timings are never mixed with these measurements.

Parts (job ids)
  HEAD|ds            refinement-head-only latency: E1, E2, E3-CPAR, LG-CPAR heads on 1,024 / 4,096 / 16,384 / 65,536
                     gated candidates of the clean held-out single-pass cache (lowest margin first, resident on the
                     GPU), bf16, CUDA events; 10 warm-up + 30 timed. Full and Selective LG-CPAR share one head.
  FWD|ds|arch        backbone forward-only latency: (a) one native evaluation batch (the run's eval batch size and points
                     per sample, real coverage patches), (b) matched input: ONE sample of the 4,096 / 16,384 nearest
                     voxels of a fixed centre through the arch's own collate (grid sampling etc.); 10 warm-up + 30 timed.
  FIX|ds|method      fixed-input full pipeline for target blocks of 4,096 / 16,384 / 65,536 held-out voxels with their
                     support (all voxels within 10 m (xy) of the block's bounding box, same blocks as Stage 11A):
                     cloud + KD-tree -> coverage patches -> backbone -> gate -> context -> head -> labels of the block;
                     DataLoader workers 0; 10 warm-up + 30 timed; perf_counter with CUDA synchronisation.
  WARM|ds|method     full held-out scene, in-process: 1 warm-up + 5 timed runs from the processed voxel files on disk
                     to raw-point labels (loading INCLUDED, model loading excluded).
  COLD|ds|method     3 fresh interpreter processes: imports + CUDA context + model loading + one full run (OS page
                     cache not flushed: "process-cold").
Methods: previous works DGCNN, RandLANet, KPConv, PTv3, LitePT (native single-pass coverage inference), PointNet++ MSG
(= SP:E0, identical computation, measured once), and SP:/MP: x {E0, E1, E2, E3_CPAR, LG_FULL, LG_SEL}.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import torch

from src.stage11f.common import (OUT, PROJECT_ROOT, descendants, foreign_activity, gpu_snapshot, load_json, now,
                                 pmon_sample, rss_mib, save_json)

TIM = OUT / "timing"
WARM, REPS = 10, 30
HEAD_SIZES = [1024, 4096, 16384, 65536]
BLOCKS = [4096, 16384, 65536]
MATCHED = [4096, 16384]
E2E_WARM, E2E_COLD = 5, 3
PREV = ["DGCNN", "RandLANet", "KPConv", "PTv3", "LitePT"]
FAMILY = ["E0", "E1", "E2", "E3_CPAR", "LG_FULL", "LG_SEL"]
METHODS = PREV + [f"SP:{m}" for m in FAMILY] + [f"MP:{m}" for m in FAMILY]
EXIT_BUSY = 20


class Busy(Exception):
    pass


def stats(ms, n_points=None):
    a = np.asarray(ms, np.float64)
    out = {"n": int(len(a)), "mean_ms": float(a.mean()), "std_ms": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
           "median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95)), "min_ms": float(a.min()),
           "max_ms": float(a.max())}
    if n_points:
        out["throughput_points_per_s"] = float(n_points / (a.mean() / 1000.0))
    return out


# ------------------------------------------------------------------ contention monitor
class Monitor:
    def __init__(self):
        self.stop = threading.Event()
        self.samples, self.max_sm, self.foreign_pids, self.max_fb = 0, 0.0, set(), 0.0
        self.rss_peak = 0.0
        self.errors = 0

    def _pm(self):
        while not self.stop.is_set():
            s = pmon_sample()
            a = foreign_activity(s, descendants(os.getpid()))
            if a is None:
                self.errors += 1
                time.sleep(1)
                continue
            self.samples += 1
            self.max_sm = max(self.max_sm, a["max_sm"])
            self.max_fb = max(self.max_fb, a["fb_mib"])
            if a["max_sm"] > 0:
                self.foreign_pids |= set(a["pids"])

    def _rss(self):
        while not self.stop.is_set():
            tot = sum(rss_mib(p) for p in descendants(os.getpid()))
            self.rss_peak = max(self.rss_peak, tot)
            time.sleep(0.2)

    def __enter__(self):
        self.t = [threading.Thread(target=self._pm, daemon=True), threading.Thread(target=self._rss, daemon=True)]
        for t in self.t:
            t.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        for t in self.t:
            t.join(timeout=30)
        return False

    def record(self):
        return {"pmon_samples": self.samples, "pmon_errors": self.errors, "foreign_max_sm_percent": self.max_sm,
                "foreign_active_pids": sorted(self.foreign_pids), "foreign_fb_mib_max": self.max_fb,
                "valid": self.samples > 0 and self.max_sm == 0, "peak_rss_mib_process_tree": self.rss_peak}


def idle_now(wait_s=120):
    """Two pmon samples 2 s apart without foreign SM activity; waits up to wait_s, else raises Busy."""
    t0 = time.time()
    while True:
        ok = True
        for _ in range(2):
            a = foreign_activity(pmon_sample(), descendants(os.getpid()))
            if a is None or a["max_sm"] > 0:
                ok = False
                break
            time.sleep(2)
        if ok:
            return True
        if time.time() - t0 > wait_s:
            raise Busy()
        time.sleep(10)


class Unit:
    """Result file of one timing job; sub-measurements keyed, invalid ones kept in history and repeated."""

    def __init__(self, part, ds, method):
        self.path = TIM / part / ds / f"{method.replace(':', '_')}.json"
        self.d = load_json(self.path, None) or {"part": part, "dataset": ds, "method": method, "subs": {},
                                                "history": [], "created": now()}

    def done(self, key):
        return key in self.d["subs"] and self.d["subs"][key].get("valid")

    def put(self, key, rec):
        rec["measured"] = now()
        if rec.get("valid"):
            self.d["subs"][key] = rec
        else:
            self.d["history"].append({"key": key, **rec, "status": "INVALID_CONTENDED"})
        self.save()

    def save(self):
        self.d["updated"] = now()
        save_json(self.path, self.d)


def env_record(dev):
    g = gpu_snapshot()
    return {"gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "sm_clock_mhz": g.get("sm_clock_mhz"),
            "temperature_c": g.get("temperature_c"), "gpu_util_before": g.get("util_percent"),
            "load_avg": os.getloadavg(), "torch": torch.__version__}


def measured(unit, key, fn, dev, extra=None):
    """Run fn() under the contention monitor; store a valid result or an INVALID_CONTENDED history entry."""
    idle_now()
    e = env_record(dev)
    with Monitor() as mon:
        out = fn()
    rec = {**out, **mon.record(), "env": e, **(extra or {})}
    unit.put(key, rec)
    return rec["valid"]


# ------------------------------------------------------------------ HEAD
def part_head(ds, dev, log):
    from src.stage11f.common import historical_head_dir
    from src.stage08.models import build_refiner_from_ckpt
    from src.stage11.backbones import torch_load
    from src.stage11f.data import Split
    from src.stage11f.pipe import HEADS
    u = Unit("HEAD", ds, "heads")
    D = Split("SP", ds, 42, "heldout", dev)
    order = np.argsort(D.rank, kind="stable")
    all_ok = True
    for h in ("E1", "E2", "E3_CPAR", "LG"):
        p = historical_head_dir(HEADS[h][0], ds, 42) / "checkpoints/best.pth"
        model = build_refiner_from_ckpt(torch_load(p, "cpu"), dev)
        nparam = int(sum(q.numel() for q in model.parameters()))
        for n in HEAD_SIZES:
            key = f"{h}|{n}"
            if u.done(key):
                continue
            idx = torch.from_numpy(np.sort(order[:n])).to(dev)
            s, c, t1, t2 = D.struct[idx], D.ctx[idx], D.t1[idx], D.t2[idx]

            def fn():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                times = []
                with torch.inference_mode():
                    for i in range(WARM + REPS):
                        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        a.record()
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            torch.sigmoid(model(s, c, t1, t2).float())
                        b.record()
                        torch.cuda.synchronize()
                        if i >= WARM:
                            times.append(a.elapsed_time(b))
                return {**stats(times, n), "candidates": n, "parameters": nparam,
                        "peak_alloc_above_resident_MB": (torch.cuda.max_memory_allocated() - base) / 2 ** 20,
                        "precision": "bf16 autocast + sigmoid", "timer": "CUDA events", "warmup": WARM, "timed": REPS,
                        "batch": "one batch of all candidates (resident on the GPU)"}
            ok = measured(u, key, fn, dev, {"head": h, "candidates": n})
            all_ok &= ok
            log(f"[HEAD] {ds} {h} n={n}: {'ok' if ok else 'CONTENDED'}")
        del model
    D.free()
    return all_ok


# ------------------------------------------------------------------ FWD
def matched_item(cloud, n, seed=0):
    pts = cloud.points[0]
    rng = np.random.default_rng([seed, n, 7])
    c = int(rng.integers(len(pts)))
    _, nb = cloud.trees[0].query(pts[c], k=n)
    nb = np.asarray(nb, np.int64)
    return {"xyz": (pts[nb] - pts[c]).astype(np.float32), "labels": cloud.labels[0][nb].astype(np.int64), "scene": 0,
            "pidx": nb, "nbr": nb, "prop": np.arange(n, dtype=np.int64)}


def part_fwd(ds, arch, dev, log):
    from src.datasets.patch_dataset import CoveragePatches
    from src.stage11.latency import block_support
    from src.stage11.pipeline import MemCloud, clean_heldout_cloud
    from src.stage11.backbones import seed_all
    from src.stage11f.pipe import Backbone
    from src.training.trainer import to_device
    u = Unit("FWD", ds, arch)
    bb = Backbone(arch, ds, dev)
    ex = bb.ex
    cloud = clean_heldout_cloud(ds)
    _, sup = block_support(cloud, 65536)
    sub = MemCloud(ds, "heldout", ["support65536"], [cloud.points[0][sup]], [cloud.labels[0][sup]])
    all_ok = True
    bs = ex.mcfg.get("eval_batch_size", ex.mcfg["batch_size"])
    modes = [("native", None)] + [(f"matched_{n}", n) for n in MATCHED]
    for mode, n in modes:
        if u.done(mode):
            continue
        if n is None:
            cov = CoveragePatches(sub, ex.mcfg["patch"]["M"], ex.mcfg["patch"]["N"], seed=ex.cfg["eval"]["coverage_seed"])
            items = [cov[i] for i in range(min(bs, len(cov)))]
        else:
            items = [matched_item(sub, n)]
        batch = to_device(ex.collate(items), dev)
        pts_in = int(sum(batch["lengths"]))
        proc = int(sum(batch["v_lengths"])) if "v_lengths" in batch else pts_in

        def fn():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            try:
                with torch.inference_mode():
                    for i in range(WARM + REPS):
                        if arch in ("PTv3", "LitePT"):
                            seed_all()
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        ex.forward(batch)
                        torch.cuda.synchronize()
                        if i >= WARM:
                            times.append((time.perf_counter() - t) * 1000)
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                return {"status": "OOM", "error": str(e)[:300], "batch_size": len(items), "input_points": pts_in}
            return {**stats(times, pts_in), "status": "OK", "batch_size": len(items), "input_points": pts_in,
                    "processed_points": proc, "points_per_sample": pts_in // len(items),
                    "peak_gpu_alloc_MB": torch.cuda.max_memory_allocated() / 2 ** 20,
                    "precision": "the run's own forward (autocast as in Experiment.forward)",
                    "timer": "perf_counter + torch.cuda.synchronize", "warmup": WARM, "timed": REPS}
        ok = measured(u, mode, fn, dev, {"mode": mode, "arch": arch, "parameters": bb.parameters})
        all_ok &= ok
        log(f"[FWD] {ds} {arch} {mode}: {'ok' if ok else 'CONTENDED'}")
    return all_ok


# ------------------------------------------------------------------ pipelines (FIX / WARM / COLD)
def build_runner(ds, method, dev):
    """Returns (runner(cloud, workers, ctx_workers) -> (voxel_pred, components), parameters, forward-pass note)."""
    from src.stage11f.pipe import Backbone, Family, tick
    if method in PREV:
        bb = Backbone(method, ds, dev)

        def run(cloud, workers=None, ctx_workers=8):
            T = {}
            arrs, info = bb.run(cloud, "SP", workers=workers, tap=False)
            t = tick(dev)
            pred = np.concatenate([arrs[s]["top3_idx"][:, 0] for s in cloud.scenes]).astype(np.int64)
            T.update(coverage_s=info["coverage_seconds"], backbone_s=info["forward_seconds"] + info["finalize_seconds"],
                     gate_s=0.0, context_s=0.0, head_s=0.0, candidates=0, context_rows=0,
                     post_s=tick(dev) - t, backbone_info=info)
            return pred, T
        return run, bb.parameters
    proto, m = method.split(":")
    heads = () if m == "E0" else ({"E1": ("E1",), "E2": ("E2",), "E3_CPAR": ("E3_CPAR",)}.get(m, ("LG",)))
    fam = Family(ds, dev, heads=heads)

    def run(cloud, workers=None, ctx_workers=8):
        T = {}
        arrs, info = fam.bb.run(cloud, proto, workers=workers, tap=m != "E0")
        T.update(coverage_s=info["coverage_seconds"], backbone_s=info["forward_seconds"] + info.get("finalize_seconds", 0),
                 backbone_info=info)
        pred, _ = fam.refine(cloud, arrs, m, T, ctx_workers)
        return pred, T
    return run, fam.parameters(m)


def part_fix(ds, method, dev, log):
    from src.stage11.latency import block_support
    from src.stage11.pipeline import MemCloud, clean_heldout_cloud
    from src.stage11f.pipe import tick
    u = Unit("FIX", ds, method)
    run, nparam = build_runner(ds, method, dev)
    cloud = clean_heldout_cloud(ds)
    all_ok = True
    for n in BLOCKS:
        key = str(n)
        if u.done(key):
            continue
        blk, sup = block_support(cloud, n)
        pos = np.searchsorted(sup, blk)
        pts, lab = cloud.points[0][sup], cloud.labels[0][sup]

        def fn():
            torch.cuda.reset_peak_memory_stats()
            tt, comps = [], []
            for i in range(WARM + REPS):
                t0 = tick(dev)
                mc = MemCloud(ds, "heldout", ["block"], [pts], [lab])
                t1 = tick(dev)
                pred, T = run(mc, workers=0)
                t2 = tick(dev)
                final = pred[pos]
                t3 = tick(dev)
                if i >= WARM:
                    tt.append((t3 - t0) * 1000)
                    comps.append({"preprocess_ms": (t1 - t0 + T["coverage_s"]) * 1000, "backbone_ms": T["backbone_s"] * 1000,
                                  "gate_ms": T["gate_s"] * 1000, "context_ms": T["context_s"] * 1000,
                                  "head_ms": T["head_s"] * 1000, "reconstruct_ms": (t3 - t2) * 1000,
                                  "unaccounted_ms": ((t3 - t0) - (t1 - t0) - (t2 - t1) - (t3 - t2)) * 1000})
            bi = T["backbone_info"]
            out = {**stats(tt, len(blk)), **{k: float(np.mean([c[k] for c in comps])) for k in comps[0]},
                   "target_block_voxels": n, "evaluated_voxels": int(len(blk)), "input_voxels_with_support": int(len(sup)),
                   "support_margin_m": 10.0, "candidates": T.get("candidates", 0), "context_rows": T.get("context_rows", 0),
                   "forward_calls": bi["forward_calls"], "forward_samples": bi["forward_samples"],
                   "processed_points": bi["processed_points"], "coverage_blocks": bi["coverage_blocks"],
                   "parameters": nparam, "peak_gpu_alloc_MB": torch.cuda.max_memory_allocated() / 2 ** 20,
                   "dataloader_workers": 0, "warmup": WARM, "timed": REPS, "final_labels": int(len(final))}
            out["pipeline_ms_sum_check"] = out["mean_ms"]
            return out
        ok = measured(u, key, fn, dev, {"method": method})
        all_ok &= ok
        log(f"[FIX] {ds} {method} {n}: {'ok' if ok else 'CONTENDED'}")
    return all_ok


def full_run(run, ds, dev):
    """One full held-out run from the processed voxel files to raw-point labels (components in seconds)."""
    from src.stage11.pipeline import clean_heldout_cloud
    from src.stage11f.pipe import heldout_raw_positions, tick
    torch.cuda.reset_peak_memory_stats()
    t0 = tick(dev)
    cloud = clean_heldout_cloud(ds)
    t1 = tick(dev)
    pred, T = run(cloud)
    t2 = tick(dev)
    raw = pred[heldout_raw_positions(ds)[0]]
    t3 = tick(dev)
    bi = T["backbone_info"]
    comp = {"load_voxels_kdtree_s": t1 - t0, "coverage_patches_s": T["coverage_s"],
            "load_and_preprocess_s": t1 - t0 + T["coverage_s"], "backbone_s": T["backbone_s"],
            "gate_s": T["gate_s"], "context_s": T["context_s"], "head_s": T["head_s"],
            "reconstruct_s": t3 - t2 + T.get("post_s", 0.0), "total_s": t3 - t0, "raw_points": int(len(raw)),
            "voxels": int(cloud.sizes.sum()), "candidates": int(T.get("candidates", 0)),
            "context_rows": int(T.get("context_rows", 0)), "forward_calls": bi["forward_calls"],
            "forward_samples": bi["forward_samples"], "processed_points": bi["processed_points"],
            "coverage_blocks": bi["coverage_blocks"], "batch_size": bi["batch_size"], "dataloader_workers": bi["workers"],
            "peak_gpu_alloc_GB": torch.cuda.max_memory_allocated() / 2 ** 30,
            "peak_gpu_reserved_GB": torch.cuda.max_memory_reserved() / 2 ** 30}
    comp["unaccounted_s"] = comp["total_s"] - sum(comp[k] for k in ("load_and_preprocess_s", "backbone_s", "gate_s",
                                                                     "context_s", "head_s", "reconstruct_s"))
    comp["raw_points_per_s"] = comp["raw_points"] / comp["total_s"]
    return comp, pred


def pred_metrics(ds, pred):
    from src.datasets.dataset_info import DATASETS
    from src.stage08 import metrics as M
    from src.analysis.common import voxel_counts
    from src.stage11f.common import class_names
    vc = voxel_counts(ds, "heldout", DATASETS[ds]["heldout"][0])
    met, _ = M.full_metrics(vc["W"], pred, class_names(ds))
    import hashlib
    return {"mIoU": met["mIoU"], "OA": met["OA"], "mAcc": met["mAcc"], "macro_F1": met["macro_F1"],
            "voxel_pred_sha256": hashlib.sha256(np.ascontiguousarray(pred.astype(np.uint8)).tobytes()).hexdigest()}


def part_warm(ds, method, dev, log):
    u = Unit("WARM", ds, method)
    if all(u.done(str(r)) for r in range(E2E_WARM)):
        return True
    run, nparam = build_runner(ds, method, dev)
    comp, pred = full_run(run, ds, dev)          # warm-up (untimed)
    u.d["warmup_metrics"] = pred_metrics(ds, pred)
    u.d["parameters"] = nparam
    u.save()
    all_ok = True
    for r in range(E2E_WARM):
        if u.done(str(r)):
            continue
        holder = {}

        def fn():
            c, p = full_run(run, ds, dev)
            holder["pred"] = p
            return c
        ok = measured(u, str(r), fn, dev, {"method": method, "mode": "warm", "repeat": r, "parameters": nparam})
        if ok:
            u.d["subs"][str(r)]["metrics"] = pred_metrics(ds, holder["pred"])
            u.save()
        all_ok &= ok
        log(f"[WARM] {ds} {method} rep {r}: {'ok' if ok else 'CONTENDED'}")
    return all_ok


def cold_child(ds, method):
    t_main = time.time()
    dev = torch.device("cuda")
    t0 = time.perf_counter()
    torch.zeros(1, device=dev)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    run, nparam = build_runner(ds, method, dev)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    comp, pred = full_run(run, ds, dev)
    comp.update(cuda_init_s=t1 - t0, model_load_s=t2 - t1, child_main_epoch=t_main, parameters=nparam,
                metrics=pred_metrics(ds, pred))
    import resource
    comp["child_ru_maxrss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print("COLD_RESULT " + json.dumps(comp), flush=True)


def part_cold(ds, method, dev, log):
    u = Unit("COLD", ds, method)
    all_ok = True
    for r in range(E2E_COLD):
        if u.done(str(r)):
            continue

        def fn():
            t_spawn = time.time()
            t0 = time.perf_counter()
            p = subprocess.run([sys.executable, "-m", "src.stage11f.bench", "cold", "--dataset", ds, "--method", method],
                               capture_output=True, text=True, cwd=str(PROJECT_ROOT))
            wall = time.perf_counter() - t0
            line = [x for x in p.stdout.splitlines() if x.startswith("COLD_RESULT ")]
            if p.returncode != 0 or not line:
                raise RuntimeError(f"cold run failed: {p.stderr[-3000:]}")
            c = json.loads(line[-1][len("COLD_RESULT "):])
            c["process_wall_s"] = wall
            c["imports_and_startup_s"] = c.pop("child_main_epoch") - t_spawn
            return c
        ok = measured(u, str(r), fn, dev, {"method": method, "mode": "cold", "repeat": r})
        all_ok &= ok
        log(f"[COLD] {ds} {method} rep {r}: {'ok' if ok else 'CONTENDED'}")
    return all_ok


def run_part(jid, log=print):
    f = jid.split("|")
    dev = torch.device("cuda")
    part, ds = f[0], f[1]
    try:
        if part == "HEAD":
            ok = part_head(ds, dev, log)
        elif part == "FWD":
            ok = part_fwd(ds, f[2], dev, log)
        elif part == "FIX":
            ok = part_fix(ds, f[2], dev, log)
        elif part == "WARM":
            ok = part_warm(ds, f[2], dev, log)
        elif part == "COLD":
            ok = part_cold(ds, f[2], dev, log)
        else:
            raise ValueError(jid)
    except Busy:
        log(f"{jid}: GPU in use by another process before a sub-measurement; deferred")
        return EXIT_BUSY
    return 0 if ok else EXIT_BUSY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--dataset")
    ap.add_argument("--method")
    a = ap.parse_args()
    if a.part == "cold":
        cold_child(a.dataset, a.method)


if __name__ == "__main__":
    main()
