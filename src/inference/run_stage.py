"""Stage 03 driver: tests -> validation (3 protocols x 2 datasets) -> freeze protocol (validation rule) ->
held-out once (reference + frozen) -> checkpoint integrity. No training. Run inside a detached tmux session.

Usage: python -m src.inference.run_stage
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time

import torch

from src.analysis.common import save_json
from src.inference import test_multipass
from src.inference.multipass import MODEL, OUT_ROOT, SRC_RUN, run, sha256_file
from src.utils.common import PROJECT_ROOT, hdd_ok, now

DATASETS = ["Toronto3D", "ParisLille3D"]
VAL_PROTOCOLS = ["single_pass", "multipass_r1", "multipass_r2"]
RES = PROJECT_ROOT / "results/inference_refinement"
CFG = PROJECT_ROOT / "configs/inference/PointNet2_MSG_multipass.yaml"
MIN_GAIN_PP = 0.20


def ckpt_hashes():
    return {f"{ds}/{n}": sha256_file(SRC_RUN / ds / MODEL / "checkpoints" / n) for ds in DATASETS
            for n in ("best.pth", "last.pth")}


def foreign_gpu_use():
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip()
    me = str(os.getpid())
    return [l for l in q.splitlines() if l.strip() and l.split(",")[0].strip() != me]  # ignore this process


def wait_gpu(log, max_hours=12):
    t0 = time.time()
    while True:
        apps = foreign_gpu_use()
        if not apps:
            return
        log(f"GPU in use by other processes {apps}; waiting (never interrupting them)")
        if time.time() - t0 > max_hours * 3600:
            raise RuntimeError("GPU busy for too long")
        time.sleep(120)


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    logf = open(OUT_ROOT / "stage03.log", "a")

    def log(msg):
        line = f"{now()} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    ok, msg = hdd_ok()
    assert ok, msg
    shutil.copy2(CFG, OUT_ROOT / "inference_config.yaml")
    stage = {"started": now(), "checkpoint_sha256_before": ckpt_hashes(), "config": str(CFG)}
    log("checkpoint hashes recorded")
    test_multipass.main()
    stage["tests"] = str(RES / "tests.json")
    dev = torch.device("cuda")
    wait_gpu(log)
    val = {}
    for ds in DATASETS:
        for pr in VAL_PROTOCOLS:
            wait_gpu(log)
            r = run(ds, "validation", pr, dev)
            val[f"{ds}/{pr}"] = r["metrics"]["full_resolution"]["mIoU"]
            log(f"validation {ds} {pr} mIoU={val[f'{ds}/{pr}']:.5f}")
    gains = {ds: 100 * (val[f"{ds}/multipass_r2"] - val[f"{ds}/multipass_r1"]) for ds in DATASETS}
    frozen = "multipass_r2" if all(g >= MIN_GAIN_PP for g in gains.values()) else "multipass_r1"
    decision = {"rule": f"freeze multipass_r2 only if val mIoU(r2) - mIoU(r1) >= {MIN_GAIN_PP} pp on both datasets",
                "validation_mIoU": val, "gain_r2_minus_r1_pp": gains, "frozen_protocol": frozen,
                "decided": now(), "heldout_used": False}
    save_json(RES / "frozen_protocol.json", decision)
    save_json(OUT_ROOT / "frozen_protocol.json", decision)
    log(f"frozen protocol: {frozen} (gains r2-r1 pp: {gains})")
    for ds in DATASETS:
        for pr in ("single_pass", frozen):
            wait_gpu(log)
            r = run(ds, "heldout", pr, dev)
            log(f"heldout {ds} {pr} mIoU={r['metrics']['full_resolution']['mIoU']:.5f} (reporting only)")
    after = ckpt_hashes()
    stage.update(checkpoint_sha256_after=after, checkpoints_unchanged=after == stage["checkpoint_sha256_before"],
                 frozen_protocol=frozen, finished=now())
    save_json(OUT_ROOT / "stage03_run.json", stage)
    save_json(RES / "stage03_run.json", stage)
    log(f"STAGE03 INFERENCE DONE; checkpoints unchanged: {stage['checkpoints_unchanged']}")


if __name__ == "__main__":
    main()
