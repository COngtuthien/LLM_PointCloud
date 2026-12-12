"""Unattended sequential queue for the 8 previous-work experiments (launched by
scripts/run_all_baselines.sh inside a detached tmux session).

Per experiment: HDD identity + free space -> dataset readiness -> RAM -> GPU availability
(waits while another workload uses the GPU; never touches foreign processes) -> GPU preflight
(src.training.train --smoke) -> training subprocess (resumes from last.pth) -> evaluation/export.

Recovery: CUDA OOM -> halve batch size and double gradient accumulation (effective batch kept),
max 2 reductions; other crashes -> resume from last.pth, max 2 retries; HDD lost -> stop queue.
Status: research_logs/TRAINING_STATUS.json (atomic, heartbeat every 60 s),
        research_logs/experiment_registry.json, research_logs/MASTER_TRAINING.log.
"""
from __future__ import annotations

import fcntl
import logging
import os
import subprocess
import sys
import time

import psutil

from src.datasets.dataset_info import DATASETS
from src.utils.common import (PROJECT_ROOT, atomic_write_json, free_gb, hdd_ok, load_yaml, now,
                              read_json)

LOGS = PROJECT_ROOT / "research_logs"
STATUS = LOGS / "TRAINING_STATUS.json"
REGISTRY = LOGS / "experiment_registry.json"
PY = sys.executable

GPU_POLL_S = int(os.environ.get("LIDAR_QUEUE_GPU_POLL_S", 600))  # check every 10 minutes while waiting
GPU_MAX_WAIT_H = 48              # per experiment; then WAIT_TIMEOUT and the queue stops
GPU_FREE_MEM_MIB = 2000          # total used memory above this (without our job) => GPU busy
DATA_MAX_WAIT_H = 72             # waiting for dataset preparation (e.g. archive still transferring)
MIN_FREE_GB = 50
MIN_RAM_AVAIL_GB = 10
MAX_OOM_REDUCTIONS = 2
MAX_CRASH_RETRIES = 2
PREFLIGHT_TIMEOUT_S = 3600
EXIT_OOM, EXIT_HDD = 75, 76

log = logging.getLogger("queue")


def setup_logging():
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [queue] %(message)s")
    for h in (logging.FileHandler(LOGS / "MASTER_TRAINING.log"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


def diary(text):
    with open(LOGS / "RESEARCH_DIARY.md", "a") as f:
        f.write(f"- {now()} [runner] {text}\n")


def gpu_state():
    try:
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60).stdout
        mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60).stdout
        used, total, util = [float(x) for x in mem.strip().split("\n")[0].split(",")]
        procs = [l.strip() for l in apps.strip().split("\n") if l.strip()]
        return {"ok": True, "used_mib": used, "total_mib": total, "util": util, "compute_apps": procs}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def gpu_free(own_pids=()):
    g = gpu_state()
    if not g["ok"]:
        return False, g
    foreign = [p for p in g["compute_apps"] if int(p.split(",")[0]) not in own_pids]
    return (not foreign and g["used_mib"] < GPU_FREE_MEM_MIB), g


def dataset_ready(ds):
    root = PROJECT_ROOT / "datasets/processed" / ds
    if not (root / "dataset_statistics.json").exists():
        return False
    spec = DATASETS[ds]
    for s in spec["train_pool"] + spec["heldout"]:
        for f in ("sub_xyz.npy", "sub_labels.npy", "split.npy", "raw_to_sub.npy", "raw_labels.npy", "meta.json"):
            if not (root / s / f).exists():
                return False
    return True


class Queue:
    def __init__(self):
        cfg = load_yaml(PROJECT_ROOT / "configs/default.yaml")
        self.order = [tuple(x) for x in cfg["queue_order"]]
        self.seed = cfg["seed"]
        self.max_epochs = cfg["train"]["max_epochs"]
        reg = read_json(REGISTRY, {}) or {}
        self.reg = reg.get("experiments", {})
        for i, (ds, m) in enumerate(self.order, 1):
            k = f"{ds}/{m}"
            self.reg.setdefault(k, {"run": i, "dataset": ds, "model": m, "seed": self.seed, "status": "PENDING",
                                    "attempts": [], "overrides": [], "oom_reductions": 0, "crash_retries": 0})
        self.pipeline = "RUNNING"
        self.current = None
        self.gpu_wait = {"waiting": False}
        self.started = now()

    def exp_dir(self, k):
        ds, m = k.split("/")
        return PROJECT_ROOT / "outputs/previous_work" / ds / m

    def save(self):
        atomic_write_json(REGISTRY, {"updated": now(), "experiments": self.reg})
        cur = None
        if self.current:
            e = self.reg[self.current]
            st = read_json(self.exp_dir(self.current) / "status.json", {}) or {}
            cur = {"key": self.current, "dataset": e["dataset"], "model": e["model"], "seed": e["seed"],
                   "status": e["status"], "phase": st.get("phase"), "current_epoch": st.get("epoch"),
                   "max_epochs": st.get("max_epochs", self.max_epochs),
                   "latest_train_loss": st.get("latest_train_loss", st.get("running_train_loss")),
                   "latest_val_mIoU": st.get("latest_val_mIoU"), "best_val_mIoU": st.get("best_val_mIoU"),
                   "train_step": st.get("step"), "experiment_heartbeat": st.get("heartbeat"),
                   "start_time": e.get("start_time"), "overrides": e.get("overrides")}
        vals = list(self.reg.values())
        done = sum(v["status"] == "COMPLETED" for v in vals)
        failed = sum(v["status"] in ("FAILED", "WAIT_TIMEOUT") for v in vals)
        g = gpu_state()
        atomic_write_json(STATUS, {
            "pipeline_status": self.pipeline, "pipeline_started": self.started, "last_heartbeat": now(),
            "runner_pid": os.getpid(), "current_experiment": cur,
            "completed_count": done, "failed_count": failed, "remaining_count": len(vals) - done - failed,
            "gpu_waiting": self.gpu_wait, "gpu_now": g,
            "experiments": [{"run": v["run"], "dataset": v["dataset"], "model": v["model"], "seed": v["seed"],
                             "status": v["status"], "start_time": v.get("start_time"),
                             "finish_time": v.get("finish_time"), "failure_reason": v.get("failure_reason"),
                             "best_val_mIoU": v.get("best_val_mIoU"), "epochs": v.get("epochs"),
                             "log": str(self.exp_dir(k) / "training.log"),
                             "checkpoints": str(self.exp_dir(k) / "checkpoints")}
                            for k, v in sorted(self.reg.items(), key=lambda kv: kv[1]["run"])],
            "logs": {"master": str(LOGS / "MASTER_TRAINING.log"), "registry": str(REGISTRY),
                     "diary": str(LOGS / "RESEARCH_DIARY.md")},
            "policy": {"gpu_poll_seconds": GPU_POLL_S, "gpu_max_wait_hours": GPU_MAX_WAIT_H,
                       "gpu_busy_if_used_mib_over": GPU_FREE_MEM_MIB, "max_oom_reductions": MAX_OOM_REDUCTIONS,
                       "max_crash_retries": MAX_CRASH_RETRIES}})

    def set(self, k, status, **kw):
        self.reg[k]["status"] = status
        self.reg[k].update(kw)
        self.save()

    # ----------------------------------------------------------------- waits
    def wait_for(self, k, what, check, max_h, poll):
        t0 = time.time()
        first = True
        while True:
            ok, info = check()
            if ok:
                if not first:
                    log.info("%s: %s available after %.1f h", k, what, (time.time() - t0) / 3600)
                if what == "GPU":
                    self.gpu_wait = {"waiting": False}
                return True
            if first:
                log.info("%s: waiting for %s (%s); poll %ds, max %dh", k, what, info, poll, max_h)
                first = False
            if what == "GPU":
                self.gpu_wait = {"waiting": True, "since": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
                                 "max_wait_hours": max_h, "last_check": now(), "gpu": info}
                self.set(k, "WAITING_FOR_GPU")
            else:
                self.save()
            if time.time() - t0 > max_h * 3600:
                return False
            time.sleep(poll)

    # ----------------------------------------------------------------- per experiment
    def run_one(self, k):
        e = self.reg[k]
        ds, m = e["dataset"], e["model"]
        self.current = k
        self.set(k, "PREPARING")
        ok, msg = hdd_ok()
        if not ok:
            raise SystemExit(f"HDD check failed: {msg}")
        if free_gb() < MIN_FREE_GB:
            self.set(k, "FAILED", failure_reason=f"HDD free space below {MIN_FREE_GB} GB")
            return
        if not self.wait_for(k, f"dataset {ds}", lambda: (dataset_ready(ds), "processed files missing"),
                             DATA_MAX_WAIT_H, 600):
            self.set(k, "FAILED", failure_reason="dataset not prepared within wait limit")
            return
        self.wait_for(k, "RAM", lambda: (psutil.virtual_memory().available / 1e9 >= MIN_RAM_AVAIL_GB,
                                         f"{psutil.virtual_memory().available / 1e9:.1f} GB available"), 24, 300)
        while True:
            if not self.wait_for(k, "GPU", gpu_free, GPU_MAX_WAIT_H, GPU_POLL_S):
                self.set(k, "WAIT_TIMEOUT", failure_reason=f"GPU busy for more than {GPU_MAX_WAIT_H} h")
                self.pipeline = "WAIT_TIMEOUT"
                return
            if not e.get("preflight_passed"):
                self.set(k, "PREFLIGHT")
                rc = self.subprocess(k, ["--smoke"], timeout=PREFLIGHT_TIMEOUT_S, tag="preflight")
                res = read_json(self.exp_dir(k) / "preflight/smoke_result.json", {}) or {}
                if rc == EXIT_OOM and e["oom_reductions"] < MAX_OOM_REDUCTIONS:
                    self.reduce_batch(k, "OOM during preflight")
                    continue
                if rc != 0 or not res.get("passed"):
                    self.set(k, "FAILED", failure_reason=f"preflight failed (rc={rc}): {res.get('error')}",
                             finish_time=now())
                    diary(f"{k} preflight FAILED: {res.get('error')}")
                    return
                e["preflight_passed"] = True
                e["preflight"] = {x: res.get(x) for x in ("train_seconds_per_step", "gpu_peak_mem_gb_overall",
                                                          "trainable_parameters", "seconds")}
                log.info("%s: preflight passed %s", k, e["preflight"])
            e.setdefault("start_time", now())
            self.set(k, "RUNNING")
            rc = self.subprocess(k, [], timeout=None, tag="train")
            st = read_json(self.exp_dir(k) / "status.json", {}) or {}
            if rc == 0 and (self.exp_dir(k) / "summary.md").exists():
                vm = read_json(self.exp_dir(k) / "metrics/validation_metrics.json", {}) or {}
                self.set(k, "COMPLETED", finish_time=now(), best_val_mIoU=st.get("best_val_mIoU"),
                         epochs=st.get("epoch"),
                         val_full_res_mIoU=(vm.get("validation_full_resolution") or {}).get("mIoU"))
                diary(f"{k} COMPLETED: best val mIoU {st.get('best_val_mIoU')} after {st.get('epoch')} epochs")
                return
            if rc == EXIT_HDD:
                self.set(k, "INTERRUPTED", failure_reason="HDD not mounted")
                raise SystemExit("HDD lost during training")
            if rc == EXIT_OOM and e["oom_reductions"] < MAX_OOM_REDUCTIONS:
                self.reduce_batch(k, f"CUDA OOM at epoch {st.get('epoch')}")
                continue
            if rc not in (0, EXIT_OOM) and e["crash_retries"] < MAX_CRASH_RETRIES:
                e["crash_retries"] += 1
                self.set(k, "INTERRUPTED", failure_reason=f"rc={rc}: {st.get('error')}; retry {e['crash_retries']}")
                diary(f"{k} crashed (rc={rc}, {st.get('error')}); resuming from last.pth "
                      f"(retry {e['crash_retries']}/{MAX_CRASH_RETRIES})")
                time.sleep(60)
                continue
            self.set(k, "FAILED", failure_reason=f"rc={rc}: {st.get('error')}", finish_time=now())
            diary(f"{k} FAILED permanently (rc={rc}, {st.get('error')}); continuing with next experiment")
            return

    def reduce_batch(self, k, why):
        e = self.reg[k]
        cfg = load_yaml(PROJECT_ROOT / f"configs/models/{e['model']}.yaml")
        bs, acc = cfg["batch_size"], cfg.get("accum_steps", 1)
        for o in e["overrides"]:
            if o.startswith("model_cfg.batch_size="):
                bs = int(o.split("=")[1])
            if o.startswith("model_cfg.accum_steps="):
                acc = int(o.split("=")[1])
        nbs = max(bs // 2, 1)
        nacc = acc * bs // nbs
        e["overrides"] = [f"model_cfg.batch_size={nbs}", f"model_cfg.accum_steps={nacc}"]
        e["oom_reductions"] += 1
        e["preflight_passed"] = False
        log.info("%s: %s -> batch %d->%d, accumulation %d->%d", k, why, bs, nbs, acc, nacc)
        diary(f"{k}: {why}; batch size {bs}->{nbs}, gradient accumulation {acc}->{nacc} (effective batch kept)")
        self.save()

    def subprocess(self, k, extra, timeout, tag):
        e = self.reg[k]
        cmd = [PY, "-u", "-m", "src.training.train", "--dataset", e["dataset"], "--model", e["model"],
               "--seed", str(e["seed"])] + [x for o in e["overrides"] for x in ("--override", o)] + extra
        logf = self.exp_dir(k) / f"{tag}_stdout.log"
        logf.parent.mkdir(parents=True, exist_ok=True)
        log.info("%s: launching %s", k, " ".join(cmd[1:]))
        e.setdefault("attempts", []).append({"tag": tag, "start": now(), "overrides": list(e["overrides"])})
        with open(logf, "a") as out:
            p = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=out, stderr=subprocess.STDOUT)
            t0 = time.time()
            while True:
                try:
                    rc = p.wait(timeout=60)
                    break
                except subprocess.TimeoutExpired:
                    self.save()  # heartbeat
                    if timeout and time.time() - t0 > timeout:
                        p.kill()
                        rc = -9
                        break
        e["attempts"][-1].update(end=now(), returncode=rc)
        log.info("%s: %s exited with rc=%s", k, tag, rc)
        self.save()
        return rc

    def run(self):
        diary("queue started")
        for ds, m in self.order:
            k = f"{ds}/{m}"
            if self.reg[k]["status"] == "COMPLETED":
                log.info("%s already COMPLETED, skipping", k)
                continue
            if self.reg[k]["status"] == "FAILED" and self.reg[k].get("final"):
                continue
            try:
                self.run_one(k)
            except SystemExit as ex:
                self.pipeline = "FAILED"
                log.error("queue stopped: %s", ex)
                diary(f"queue stopped: {ex}")
                self.save()
                return
            if self.pipeline == "WAIT_TIMEOUT":
                log.error("GPU wait timeout; stopping queue (all prepared artifacts preserved)")
                diary("GPU wait timeout; queue stopped")
                self.save()
                return
        self.current = None
        self.pipeline = "FINISHED"
        self.save()
        self.write_summary()
        diary("queue finished")
        log.info("queue finished")

    def write_summary(self):
        rows = []
        for k, v in sorted(self.reg.items(), key=lambda kv: kv[1]["run"]):
            d = self.exp_dir(k)
            vm = read_json(d / "metrics/validation_metrics.json", {}) or {}
            hm = read_json(d / "metrics/heldout_metrics.json", {}) or {}
            ms = read_json(d / "model_summary.json", {}) or {}
            rows.append({"run": v["run"], "dataset": v["dataset"], "model": v["model"], "seed": v["seed"],
                         "status": v["status"], "failure_reason": v.get("failure_reason"),
                         "trainable_parameters": ms.get("trainable_parameters"), "epochs": v.get("epochs"),
                         "best_epoch": vm.get("best_epoch"),
                         "val_subsampled": {x: (vm.get("validation_subsampled") or {}).get(x)
                                            for x in ("OA", "mIoU", "mAcc", "macro_F1", "top2_acc", "top3_acc")},
                         "val_full_resolution": {x: (vm.get("validation_full_resolution") or {}).get(x)
                                                 for x in ("OA", "mIoU", "mAcc", "macro_F1", "top2_acc", "top3_acc")},
                         "heldout_full_resolution": {x: (hm.get("heldout_full_resolution") or {}).get(x)
                                                     for x in ("OA", "mIoU", "mAcc", "macro_F1", "top2_acc",
                                                               "top3_acc")},
                         "inference_latency": vm.get("inference_latency"), "exp_dir": str(d)})
        atomic_write_json(PROJECT_ROOT / "results/previous_work_summary.json",
                          {"created": now(), "note": "local validation / local held-out results of adapted "
                           "baselines, single seed; not official benchmark scores", "experiments": rows})


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    setup_logging()
    lockf = open(PROJECT_ROOT / "tmp/run_all_baselines.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log.error("another run_all_baselines queue holds the lock; exiting")
        return 3
    lockf.write(str(os.getpid()))
    lockf.flush()
    ok, msg = hdd_ok()
    if not ok:
        log.error("HDD check failed: %s — refusing to run (no fallback to system disk)", msg)
        return 4
    q = Queue()
    log.info("queue start pid=%d python=%s order=%s", os.getpid(), PY, q.order)
    q.save()
    q.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
