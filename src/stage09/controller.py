"""Stage 09 persistent training controller (TRAINING ONLY; runs inside tmux session <TMUX_SESSION>).

Executes the four official runs sequentially:
  01 ptv3_toronto   02 ptv3_paris   03 litept_toronto   04 litept_paris   (seed 42)

Per run: skip if COMPLETED (artifacts verified) -> HDD / free space / RAM checks -> wait while another workload
uses the GPU (WAITING_FOR_GPU, never touches foreign processes) -> RUNNING (fresh) or RESUMING (last.pth exists)
-> training subprocess `python -m src.stage09.train --run <run>` (resumes from last.pth) -> verify artifacts.

Recovery (bounded, no infinite loops):
  * crash (any non-zero exit except OOM / HDD) -> resume the same logical run from last.pth, at most 2 retries;
  * CUDA OOM (exit 75) -> the failed attempt directory is preserved as <run>_seed42.failed_attempt<k>_oom and the
    run restarts fresh with batch_size/2 and accum_steps*2 (effective batch kept), at most 2 reductions; the
    replacement configuration is recorded in the manifest;
  * HDD unavailable (exit 76 or failed check) -> the controller halts (nothing can be written safely);
  * after the bounded retries the run is FAILED and the controller continues with the next independent run.
When all four runs are terminal it writes the final Stage 09 training report (src.stage09.report) and exits.
No held-out / test data is used; no evaluation stage is started.

Status files (atomic): results/stage09/TRAINING_STATUS.json, research_logs/stage09/RUN_MANIFEST.json,
log: research_logs/stage09/CONTROLLER.log; per-run stdout: outputs/stage09/<run>_seed42/train_stdout.log.
"""
from __future__ import annotations

import fcntl
import logging
import os
import shutil
import subprocess
import sys
import time

import psutil

from src.stage09.experiment import S09_OUT
from src.utils.common import PROJECT_ROOT, atomic_write_json, free_gb, hdd_ok, load_yaml, now, read_json

LOGS = PROJECT_ROOT / "research_logs/stage09"
RES = PROJECT_ROOT / "results/stage09"
MANIFEST = LOGS / "RUN_MANIFEST.json"
STATUS = RES / "TRAINING_STATUS.json"
LOCK = LOGS / ".controller.lock"
RUN_ORDER = [("01", "ptv3_toronto"), ("02", "ptv3_paris"), ("03", "litept_toronto"), ("04", "litept_paris")]
PY = sys.executable
SESSION = "<TMUX_SESSION>"

GPU_POLL_S = int(os.environ.get("S09_GPU_POLL_S", 300))
GPU_MAX_WAIT_H = 72
GPU_FOREIGN_MEM_MIB = 2000
MIN_FREE_GB = 50
MIN_RAM_AVAIL_GB = 8
MAX_CRASH_RETRIES = 2
MAX_OOM_REDUCTIONS = 2
HEARTBEAT_S = 60
EXIT_OOM, EXIT_HDD = 75, 76
TERMINAL = ("COMPLETED", "FAILED")

log = logging.getLogger("s09ctl")


def setup_logging():
    LOGS.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [stage09] %(message)s")
    for h in (logging.FileHandler(LOGS / "CONTROLLER.log"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


def diary(text):
    with open(LOGS / "RESEARCH_DIARY.md", "a") as f:
        f.write(f"- {now()} [stage09 controller] {text}\n")


def gpu_state():
    try:
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=60).stdout
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60).stdout
        used, total, util = [float(x) for x in q.strip().split("\n")[0].split(",")]
        procs = []
        for line in apps.strip().split("\n"):
            if line.strip():
                pid, mem = [x.strip() for x in line.split(",")]
                procs.append({"pid": int(pid), "used_mib": float(mem)})
        return {"ok": True, "used_mib": used, "total_mib": total, "util": util, "compute_apps": procs}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def gpu_free(own_pids=()):
    g = gpu_state()
    if not g["ok"]:
        return False, g
    foreign = [p for p in g["compute_apps"] if p["pid"] not in own_pids]
    return (not foreign and g["used_mib"] < GPU_FOREIGN_MEM_MIB), g


def run_dir(run):
    return S09_OUT / f"{run}_seed42"


def verify_completed(run):
    """COMPLETED only if every required training artifact exists and is consistent."""
    d = run_dir(run)
    st = read_json(d / "status.json", {})
    problems = []
    if st.get("status") != "COMPLETED":
        problems.append(f"status={st.get('status')}")
    for f in ("checkpoints/best.pth", "checkpoints/last.pth", "checkpoints/final.pth", "training_history.csv",
              "metrics/validation_metrics.json", "metrics/per_class_metrics.csv", "metrics/confusion_matrix.csv",
              "summary.md", "config.yaml", "model_summary.json", "environment.json", "training.log"):
        if not (d / f).exists():
            problems.append(f"missing {f}")
    if (d / "training_history.csv").exists():
        n = sum(1 for _ in open(d / "training_history.csv")) - 1
        if n != st.get("epoch"):
            problems.append(f"history rows {n} != epoch {st.get('epoch')}")
    if (d / "predictions/heldout").exists() or (d / "metrics/heldout_metrics.json").exists():
        problems.append("held-out artifact present (must not exist in Stage 09)")
    return not problems, problems


class Controller:
    def __init__(self):
        self.m = read_json(MANIFEST) or self._new_manifest()
        self.m["controller_pid"] = os.getpid()
        self.m["controller_started"] = now()
        self.m.setdefault("controller_starts", []).append(now())
        self._save()

    def _new_manifest(self):
        runs = []
        for rid, run in RUN_ORDER:
            c = load_yaml(PROJECT_ROOT / f"configs/stage09/{run}.yaml")
            runs.append({"id": rid, "run": run, "run_name": c["run_name"], "experiment": c["experiment"],
                         "model": c["model"], "dataset": c["dataset"], "seed": c["seed"], "status": "PENDING",
                         "out_dir": str(run_dir(run).relative_to(PROJECT_ROOT)), "overrides": [], "attempts": [],
                         "crash_retries": 0, "oom_reductions": 0, "started": None, "finished": None,
                         "preserved_failed_attempts": []})
        return {"stage": "stage09", "scope": "TRAINING ONLY (development train/validation); no held-out evaluation",
                "created": now(), "tmux_session": SESSION, "runs": runs, "final_status": None}

    def _save(self):
        self.m["updated"] = now()
        atomic_write_json(MANIFEST, self.m)
        self._write_status()

    def _write_status(self, current=None, extra=None):
        runs = self.m["runs"]
        s = {"stage": "stage09", "scope": self.m["scope"], "updated": now(), "controller_pid": os.getpid(),
             "tmux_session": SESSION, "completed_runs": sum(r["status"] == "COMPLETED" for r in runs),
             "failed_runs": sum(r["status"] == "FAILED" for r in runs), "total_runs": len(runs),
             "final_status": self.m.get("final_status"), "current_run": current,
             "runs": [{k: r[k] for k in ("id", "run_name", "experiment", "model", "dataset", "seed", "status",
                                         "started", "finished", "crash_retries", "oom_reductions", "overrides")}
                      | {"exit_codes": [a.get("exit_code") for a in r["attempts"]]} for r in runs]}
        if current:
            rs = read_json(run_dir(current) / "status.json", {})
            s["current_run_status"] = {k: rs.get(k) for k in (
                "status", "phase", "epoch", "max_epochs", "step", "steps", "running_train_loss", "latest_train_loss",
                "latest_val_mIoU", "latest_val_OA", "best_val_mIoU", "best_epoch", "heartbeat", "lr",
                "peak_gpu_mem_gb")}
            g = gpu_state()
            if g.get("ok"):
                s["gpu"] = {k: g[k] for k in ("used_mib", "total_mib", "util")}
        if extra:
            s.update(extra)
        atomic_write_json(STATUS, s)

    def set_status(self, r, status, **kw):
        r["status"] = status
        r.update(kw)
        self._save()

    # ------------------------------------------------------------------ checks
    def storage_ok(self):
        ok, msg = hdd_ok()
        if not ok:
            return False, msg
        fg = free_gb(PROJECT_ROOT)
        if fg < MIN_FREE_GB:
            return False, f"only {fg:.0f} GB free on the project disk"
        return True, "ok"

    def wait_gpu(self, r):
        t0 = time.time()
        announced = False
        while True:
            free, g = gpu_free()
            if free:
                if announced:
                    log.info("GPU free again after %.1f h", (time.time() - t0) / 3600)
                return True
            if not announced:
                log.info("GPU busy (used %s MiB, foreign apps %s): waiting, never touching foreign processes",
                         g.get("used_mib"), g.get("compute_apps"))
                announced = True
            self.set_status(r, "WAITING_FOR_GPU")
            self._write_status(current=r["run"], extra={"gpu_wait_since_hours": (time.time() - t0) / 3600,
                                                         "gpu_seen": g})
            if time.time() - t0 > GPU_MAX_WAIT_H * 3600:
                return False
            time.sleep(GPU_POLL_S)

    def wait_ram(self):
        for _ in range(120):
            if psutil.virtual_memory().available / 1e9 >= MIN_RAM_AVAIL_GB:
                return True
            time.sleep(30)
        return False

    # ------------------------------------------------------------------ one run
    def preserve_failed_attempt(self, r, reason):
        d = run_dir(r["run"])
        if not d.exists():
            return None
        k = len(r["preserved_failed_attempts"]) + 1
        dst = d.with_name(f"{d.name}.failed_attempt{k}_{reason}")
        os.rename(d, dst)
        r["preserved_failed_attempts"].append({"path": str(dst.relative_to(PROJECT_ROOT)), "reason": reason,
                                               "time": now(), "overrides": list(r["overrides"])})
        log.info("preserved failed attempt of %s as %s", r["run"], dst)
        return dst

    def launch(self, r):
        d = run_dir(r["run"])
        d.mkdir(parents=True, exist_ok=True)
        resuming = (d / "checkpoints/last.pth").exists()
        self.set_status(r, "RESUMING" if resuming else "RUNNING", started=r["started"] or now())
        cmd = [PY, "-W", "ignore::FutureWarning", "-m", "src.stage09.train", "--run", r["run"]]
        for o in r["overrides"]:
            cmd += ["--override", o]
        att = {"attempt": len(r["attempts"]) + 1, "start": now(), "cmd": " ".join(cmd[1:]), "resumed": resuming,
               "overrides": list(r["overrides"])}
        r["attempts"].append(att)
        self._save()
        log.info("launch %s (%s): %s", r["run"], "resume from last.pth" if resuming else "fresh", " ".join(cmd[3:]))
        with open(d / "train_stdout.log", "a") as out:
            out.write(f"\n===== {now()} controller attempt {att['attempt']} ({'resume' if resuming else 'fresh'}) =====\n")
            out.flush()
            p = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=out, stderr=subprocess.STDOUT)
            att["pid"] = p.pid
            self._save()
            last_hb = 0.0
            while p.poll() is None:
                if time.time() - last_hb >= HEARTBEAT_S:
                    rs = read_json(d / "status.json", {})
                    if rs.get("status") == "RUNNING" and r["status"] == "RESUMING":
                        r["status"] = "RUNNING"
                        self.m["updated"] = now()
                        atomic_write_json(MANIFEST, self.m)
                    self._write_status(current=r["run"])
                    last_hb = time.time()
                time.sleep(5)
        att["end"], att["exit_code"] = now(), p.returncode
        self._save()
        log.info("%s attempt %d exited with code %d", r["run"], att["attempt"], p.returncode)
        return p.returncode

    def run_one(self, r):
        """Returns False if the whole controller must halt (storage unavailable)."""
        ok, probs = verify_completed(r["run"])
        if ok:
            if r["status"] != "COMPLETED":
                self.set_status(r, "COMPLETED", finished=r["finished"] or now())
            log.info("%s already COMPLETED (artifacts verified) - skipped", r["run"])
            return True
        while True:
            sok, msg = self.storage_ok()
            if not sok:
                log.error("storage check failed: %s - controller halts", msg)
                self.set_status(r, "PENDING", halt_reason=msg)
                return False
            if not self.wait_ram():
                log.error("system RAM below %d GB for 1 h; %s marked FAILED", MIN_RAM_AVAIL_GB, r["run"])
                self.set_status(r, "FAILED", finished=now(), failure="insufficient RAM")
                return True
            if not self.wait_gpu(r):
                log.error("GPU busy for more than %d h; %s marked FAILED (wait timeout)", GPU_MAX_WAIT_H, r["run"])
                self.set_status(r, "FAILED", finished=now(), failure="GPU wait timeout")
                return True
            rc = self.launch(r)
            if rc == 0:
                ok, probs = verify_completed(r["run"])
                if ok:
                    self.set_status(r, "COMPLETED", finished=now())
                    diary(f"{r['run_name']} COMPLETED (best val mIoU "
                          f"{read_json(run_dir(r['run']) / 'status.json', {}).get('best_val_mIoU')})")
                    return True
                log.error("%s exited 0 but artifact verification failed: %s", r["run"], probs)
                rc = -1
            if rc == EXIT_HDD:
                log.error("%s: HDD unavailable - controller halts", r["run"])
                self.set_status(r, "PENDING", halt_reason="HDD unavailable")
                return False
            if rc == EXIT_OOM:
                if r["oom_reductions"] >= MAX_OOM_REDUCTIONS:
                    self.set_status(r, "FAILED", finished=now(), failure="CUDA OOM after max batch reductions")
                    diary(f"{r['run_name']} FAILED (OOM after {MAX_OOM_REDUCTIONS} reductions)")
                    return True
                c = load_yaml(PROJECT_ROOT / f"configs/stage09/{r['run']}.yaml")["model_cfg"]
                f = 2 ** (r["oom_reductions"] + 1)
                bs = max(c["batch_size"] // f, 1)
                acc = c.get("accum_steps", 1) * (c["batch_size"] // bs)
                self.preserve_failed_attempt(r, "oom")
                r["oom_reductions"] += 1
                r["overrides"] = [f"model_cfg.batch_size={bs}", f"model_cfg.accum_steps={acc}",
                                  f"model_cfg.eval_batch_size={bs}"]
                log.warning("%s OOM: restarting fresh with batch %d x accum %d (effective batch kept)", r["run"], bs, acc)
                diary(f"{r['run_name']} CUDA OOM -> failed attempt preserved; official replacement configuration "
                      f"batch {bs} x accum {acc}")
                self._save()
                continue
            if r["crash_retries"] >= MAX_CRASH_RETRIES:
                self.set_status(r, "FAILED", finished=now(), failure=f"exit code {rc} after {MAX_CRASH_RETRIES} retries")
                diary(f"{r['run_name']} FAILED (exit {rc})")
                return True
            r["crash_retries"] += 1
            log.warning("%s crashed (exit %s): retry %d/%d from last.pth in 60 s", r["run"], rc, r["crash_retries"],
                        MAX_CRASH_RETRIES)
            self._save()
            time.sleep(60)

    def run(self):
        log.info("Stage 09 controller start (pid %d); runs: %s", os.getpid(), [r["run"] for r in self.m["runs"]])
        for r in self.m["runs"]:
            if r["status"] == "FAILED":
                log.info("%s is FAILED (terminal) - not retried automatically", r["run"])
                continue
            if not self.run_one(r):
                self.m["final_status"] = None
                self._write_status(extra={"halted": True, "halt_time": now()})
                log.error("controller halted; re-run scripts/resume_stage09.sh when the storage is available")
                return 2
        statuses = [r["status"] for r in self.m["runs"]]
        if all(s in TERMINAL for s in statuses):
            n_ok = statuses.count("COMPLETED")
            self.m["final_status"] = ("STAGE09_TRAINING_COMPLETED" if n_ok == len(statuses)
                                      else "STAGE09_TRAINING_PARTIAL_COMPLETE" if n_ok else "STAGE09_TRAINING_FAILED")
            self.m["finished"] = now()
            self._save()
            try:
                from src.stage09.report import generate
                generate()
                log.info("final report written: results/stage09/STAGE09_FINAL_REPORT.md")
            except Exception as e:  # the report must never break the training record
                log.exception("report generation failed: %s", e)
            diary(f"Stage 09 training finished: {self.m['final_status']} ({n_ok}/{len(statuses)} runs completed). "
                  "No evaluation stage started.")
            log.info("FINAL STATUS %s", self.m["final_status"])
        self._write_status()
        return 0


def main():
    setup_logging()
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    fh = open(LOCK, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another Stage 09 controller holds the lock - not starting a duplicate")
        return 3
    fh.write(str(os.getpid()))
    fh.flush()
    return Controller().run()


if __name__ == "__main__":
    sys.exit(main())
