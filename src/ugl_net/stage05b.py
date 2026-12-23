"""Stage 05B controller (detached in tmux <TMUX_SESSION>).

Steps: verify -> scores -> calibration (partition, grid, reproduction, selection) -> diagnostics (probability-only
control, matched-count, class pairs, Road_marking, oracle) -> distribution shift -> teacher candidates -> report ->
notebook -> diary / final verification. No training, no checkpoint is written, held-out scenes are never read, no
network call is made.

Usage: python -m src.ugl_net.stage05b [--steps verify scores calibration diagnostics shift teacher report notebook finish]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
import traceback

import numpy as np
import pandas as pd
import torch

from src.ugl_net import calibration as cal
from src.ugl_net import error_diagnostics as ed
from src.ugl_net.calibration import LOGS_B, OUT_B, RESULTS_B
from src.ugl_net.common import (BACKBONE_CKPT, DATASETS_, PROJECT_ROOT, SEEDS, class_names, load_json, run_dir,
                                save_json, sha256_file)
from src.utils.common import hdd_ok, now

ALL_STEPS = ["verify", "scores", "calibration", "diagnostics", "shift", "teacher", "report", "notebook", "finish"]
A = OUT_B / "analysis"
STATE = {"step": "starting", "detail": ""}


def log(msg):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    LOGS_B.mkdir(parents=True, exist_ok=True)
    with open(LOGS_B / "MASTER_STAGE05B.log", "a") as f:
        f.write(line + "\n")


def heartbeat(stop):
    import os
    while not stop.is_set():
        try:
            g = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20).stdout.strip().split(",")
        except Exception:  # noqa: BLE001
            g = [None, None]
        save_json(LOGS_B / "HEARTBEAT.json", {"time": now(), "epoch_s": time.time(), "pid": os.getpid(),
                                              "step": STATE["step"], "detail": STATE["detail"],
                                              "gpu_used_MiB": g[0], "gpu_util": g[-1]})
        stop.wait(30)


def status(**kw):
    s = load_json(LOGS_B / "STATUS.json", {}) or {}
    s.update(kw, updated=now())
    save_json(LOGS_B / "STATUS.json", s)


def checkpoint_hashes():
    h = {f"backbone_{ds}": {"path": str(BACKBONE_CKPT[ds].relative_to(PROJECT_ROOT)), "sha256": sha256_file(BACKBONE_CKPT[ds])}
         for ds in DATASETS_}
    for exp in ("E1", "E2"):
        for ds in DATASETS_:
            for s in SEEDS:
                p = cal.checkpoint_path(exp, ds, s)
                h[f"{exp}_{ds}_seed{s}"] = {"path": str(p.relative_to(PROJECT_ROOT)), "sha256": sha256_file(p)}
    return h


def wait_gpu(max_wait_s=6 * 3600):
    t0 = time.time()
    while True:
        try:
            q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
            busy = sum(float(x.split(",")[1]) for x in q if x.strip()) > 2048
        except Exception:  # noqa: BLE001
            busy = False
        if not busy or time.time() - t0 > max_wait_s:
            return not busy
        STATE["detail"] = "waiting for the shared GPU (another user's process > 2 GB)"
        time.sleep(120)


# ----------------------------------------------------------------------------- steps
def step_verify(cfg):
    ok, msg = hdd_ok()
    if not ok:
        raise RuntimeError(f"storage check failed: {msg}")
    before = OUT_B / "checkpoint_hashes_before.json"
    h = checkpoint_hashes()
    if before.exists():
        prev = load_json(before)["hashes"]
        diff = [k for k in h if prev.get(k, {}).get("sha256") != h[k]["sha256"]]
        if diff:
            raise RuntimeError(f"checkpoint hashes changed since the first Stage 05B run: {diff}")
    else:
        save_json(before, {"time": now(), "hashes": h})
    ref = load_json(PROJECT_ROOT / "outputs/ugl_net/baseline_hashes.json") or {}
    log(f"storage ok ({msg}); 14 checkpoint hashes recorded/verified; CUDA {torch.cuda.is_available()}")
    return {"storage": msg, "n_checkpoints": len(h), "baseline_hashes_file": bool(ref)}


def step_scores(cfg):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and not wait_gpu():
        dev = "cpu"
    for ds in DATASETS_:
        cal.extract_scores(ds, dev, log=log)


def load_vd(ds, cfg):
    vd = cal.ValData(ds)
    pf = OUT_B / "partition" / f"{ds}.npz"
    p = cfg["partition"]
    if pf.exists():
        z = np.load(pf)
        sub, stripe = z["subset"], z["stripe"]
    else:
        sub, stripe, info = cal.make_partition(vd.xyz, vd.offsets, p["stripes_per_scene"], p["buffer_half_width_m"])
        pf.parent.mkdir(parents=True, exist_ok=True)
        np.savez(pf, subset=sub, stripe=stripe)
        save_json(pf.with_suffix(".json"), {"dataset": ds, "config": p, "scenes": vd.scenes, "geometry": info,
                                            "min_distance_calibration_assessment_m":
                                                cal.separation_check(vd.xyz, sub, vd.offsets), "created": now()})
    vd.part = sub
    vd.masks = cal.masks_from_partition(sub)
    return vd


def step_calibration(cfg):
    A.mkdir(parents=True, exist_ok=True)
    grids, inv, repro, sels = [], [], [], {}
    for ds in DATASETS_:
        STATE["detail"] = ds
        vd = load_vd(ds, cfg)
        if not cal.budget_count_check(vd):
            raise RuntimeError("gate budget counts differ from ceil(b * n_scene)")
        inv += cal.partition_inventory(vd, vd.part, None)
        sc = cal.load_scores(ds)
        g = cal.run_grid(vd, sc, cfg, log=log)
        grids.append(g)
        r = cal.reproduce_stage05(vd, sc, g)
        repro.append(r)
        log(f"{ds}: reproduction max |dmIoU| (rule '>') = {r[r.rule == '>'].abs_diff_mIoU.max():.2e}, "
            f"(rule '>=') = {r[r.rule == '>='].abs_diff_mIoU.max():.2e}")
    grid = pd.concat(grids, ignore_index=True)
    grid.to_csv(A / "grid_per_seed.csv", index=False)
    agg = cal.aggregate(grid)
    agg.to_csv(A / "grid_aggregate.csv", index=False)
    pd.DataFrame(inv).to_csv(A / "partition_inventory.csv", index=False)
    rp = pd.concat(repro, ignore_index=True)
    rp.to_csv(A / "reproduction.csv", index=False)
    if rp[rp.rule == ">"].abs_diff_mIoU.max() > 1e-6 or rp[rp.rule == ">"].abs_diff_OA.max() > 1e-6:
        raise RuntimeError("Stage 05 metrics NOT reproduced within 1e-6 — stopping before calibration")
    for ds in DATASETS_:
        sels[ds] = cal.select_protocol(agg, ds, cfg)
        log(f"{ds}: selection {sels[ds]['status']} budget {sels[ds].get('budget')} threshold {sels[ds].get('threshold')}")
    save_json(A / "selection.json", sels)


def configs_for(sel):
    return {"E2 original": (0.05, 0.5), "E2 calibrated": (sel["budget"], sel["threshold"])}


def step_diagnostics(cfg):
    sels = load_json(A / "selection.json")
    agg = pd.read_csv(A / "grid_aggregate.csv", dtype={"budget": str, "threshold": str})
    po, mc, comp, pairs, rm, orc = [], [], [], [], [], []
    for ds in DATASETS_:
        STATE["detail"] = ds
        vd = load_vd(ds, cfg)
        sc = cal.load_scores(ds)
        ev = cal.Evaluator(vd, vd.masks)
        sel = sels[ds]
        confs = configs_for(sel)
        cw = load_json(run_dir("E2", ds, 42) / "initialization_manifest.json")["class_weights"]
        cw = [cw[n] for n in vd.names] if isinstance(cw, dict) else cw
        log(f"{ds}: probability-only control")
        po.append(ed.probability_only_control(vd, sc))
        a, b = ed.matched_count(vd, sc, confs, ev, cw)
        mc.append(a)
        comp.append(b)
        log(f"{ds}: class pairs")
        pairs.append(ed.class_pairs(vd, sc, confs, ev, gate=0.05))
        if sel["budget"] != 0.05:
            pairs.append(ed.class_pairs(vd, sc, confs, ev, gate=sel["budget"]))
        rmc = {"E1": ("E1", "all", 0.5), "E1 + gate 5 %": ("E1", 0.05, 0.5), "E2 original": ("E2", 0.05, 0.5),
               "E2 calibrated": ("E2", sel["budget"], sel["threshold"])}
        rm.append(ed.road_marking(vd, sc, rmc, ev, [float(t) for t in cfg["decision"]["thresholds"]]))
        ref = {}
        for sub in cal.SUBSETS:
            q = agg[(agg.dataset == ds) & (agg.subset == sub) & (agg.experiment == "E2") & (agg.rule == ">=")]
            fb = lambda b, t: float(q[(q.budget == b) & (q.threshold == t)].mIoU_mean.iloc[0])  # noqa: E731
            ref[sub] = {"E0": float(q.E0_mIoU.iloc[0]), "E2_original": fb("0.05", "0.50"),
                        "E2_calibrated": fb(str(sel["budget"]), f"{sel['threshold']:.2f}"),
                        "same_budget": {str(b): fb(str(b), "0.50") for b in (0.02, 0.05, 0.1)}}
        o = ed.oracle_headroom(vd, ev, ref)
        orc.append(o)
    pd.concat(po).to_csv(A / "probability_only_control.csv", index=False)
    pd.concat(mc).to_csv(A / "matched_count.csv", index=False)
    pd.concat(comp).to_csv(A / "switch_composition.csv", index=False)
    pd.concat(pairs).to_csv(A / "class_pairs.csv", index=False)
    pd.concat(rm).to_csv(A / "road_marking.csv", index=False)
    pd.concat(orc).to_csv(A / "oracle_headroom.csv", index=False)


def step_shift(cfg):
    out = {k: [] for k in ("stats", "dists", "per_class", "pairs", "geo", "hist")}
    for ds in DATASETS_:
        STATE["detail"] = ds
        r = ed.distribution_shift(ds, class_names(ds), cfg["diagnostics"]["shift_subsample"],
                                  cfg["diagnostics"]["shift_seed"])
        for k, v in zip(out, r):
            out[k].append(v)
        log(f"{ds}: distribution shift done")
    for k, v in out.items():
        pd.concat(v).to_csv(A / f"shift_{k}.csv", index=False)


def step_teacher(cfg):
    from src.ugl_net import teacher_sample_preparation as tp
    inv, pools, pairs = [], {}, []
    for ds in DATASETS_:
        STATE["detail"] = ds
        i, p, pr, _ = tp.prepare_dataset(ds, cfg["teacher"], log=log)
        inv.append(i)
        pools[ds] = p
        pairs.append(pr)
    pd.concat(inv).to_csv(A / "teacher_inventory.csv", index=False)
    pd.concat(pairs).to_csv(A / "teacher_pair_distribution.csv", index=False)
    save_json(A / "teacher_pools.json", pools)
    save_json(A / "teacher_payload_schema.json", {"schema": tp.PAYLOAD_SCHEMA,
                                                  "forbidden_keys": sorted(tp.FORBIDDEN_PAYLOAD_KEYS)})


def step_report(cfg):
    from src.ugl_net import stage05b_report
    stage05b_report.main()


def step_notebook(cfg):
    py = PROJECT_ROOT / "environments/lidar-pt24/bin/python"
    nb = PROJECT_ROOT / "notebooks/04_UGLNet_Results.ipynb"
    arch = PROJECT_ROOT / "notebooks/archive/04_UGLNet_Results_stage05.ipynb"
    if nb.exists() and not arch.exists():  # preserve the Stage 05 version once
        arch.parent.mkdir(parents=True, exist_ok=True)
        arch.write_bytes(nb.read_bytes())
    r = subprocess.run([str(py), "scripts/build_ugl_net_notebooks.py", "--execute", "--only", "04_UGLNet_Results.ipynb"],
                       cwd=PROJECT_ROOT,
                       capture_output=True, text=True)
    log(f"notebooks rc {r.returncode}: {r.stdout.strip().splitlines()[-2:] if r.stdout else r.stderr[-500:]}")
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])


def step_finish(cfg):
    before = load_json(OUT_B / "checkpoint_hashes_before.json")["hashes"]
    after = checkpoint_hashes()
    same = all(before[k]["sha256"] == after[k]["sha256"] for k in before)
    save_json(OUT_B / "checkpoint_hashes_after.json", {"time": now(), "hashes": after, "identical_to_before": same})
    if not same:
        raise RuntimeError("checkpoint hashes changed during Stage 05B")
    log("final verification: 14/14 checkpoint hashes unchanged")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="*", default=ALL_STEPS)
    a = ap.parse_args()
    cfg = cal.load_b_cfg()
    LOGS_B.mkdir(parents=True, exist_ok=True)
    RESULTS_B.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    th = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    th.start()
    t_all = time.time()
    status(state="RUNNING", steps=a.steps, started=now(), completed_steps=[])
    log(f"=== Stage 05B start: steps {a.steps} ===")
    done = []
    try:
        for s in a.steps:
            STATE["step"], STATE["detail"] = s, ""
            t = time.time()
            log(f"step {s} ...")
            globals()[f"step_{s}"](cfg)
            done.append({"step": s, "seconds": round(time.time() - t, 1)})
            status(completed_steps=done, current=None)
            log(f"step {s} done ({time.time() - t:.0f}s)")
        status(state="COMPLETED", total_seconds=round(time.time() - t_all, 1), finished=now())
        log(f"=== Stage 05B finished ({time.time() - t_all:.0f}s) ===")
        rc = 0
    except Exception as e:  # noqa: BLE001
        status(state="FAILED", error=str(e)[-2000:], failed_step=STATE["step"])
        log(f"FAILED in step {STATE['step']}: {traceback.format_exc()[-3000:]}")
        rc = 1
    STATE["step"] = "finished" if rc == 0 else "failed"
    stop.set()
    th.join(timeout=5)
    save_json(LOGS_B / "HEARTBEAT.json", {"time": now(), "epoch_s": time.time(), "step": STATE["step"], "detail": "exited"})
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
