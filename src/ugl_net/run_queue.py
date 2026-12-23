"""Stage 05 detached controller: preparation -> tests -> smoke -> 12 sequential runs -> analysis -> notebooks.

Runs inside tmux session <TMUX_SESSION> (scripts/run_ugl_net_stage05.sh); independent of any SSH or
local Claude process. One queue at a time (flock on research_logs/ugl_net_stage05/.queue.lock); each training run
is a separate subprocess (src.ugl_net.trainer) holding its own run lock.

GPU policy (shared RTX 3090, never touches other processes): before every GPU step the controller waits while
another user's process holds > OTHER_MEM_GB of GPU memory or the GPU is > BUSY_UTIL % utilised in 3 consecutive
samples; poll every POLL_S seconds. Each run waits at most MAX_WAIT_RUN_H hours (then RESOURCE_BLOCKED, next run);
after MAX_WAIT_TOTAL_H hours of cumulative waiting the queue stops (remaining runs RESOURCE_BLOCKED, resumable by
relaunching the queue).

Failure policy: a run-specific failure (exit 5) is retried once; a CUDA OOM is retried once with the cached tensors
kept in CPU memory (UGL_DATA_DEVICE=cpu: storage location only, identical computation); a numerical failure (exit 4)
is recorded and the queue continues. Global problems (storage, checkpoint integrity, failing correctness tests)
stop the queue. SIGTERM/SIGINT: the active run is asked to stop, saves its state and stays resumable.
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from src.ugl_net.common import (DATASETS_, LOGS, OUT, PROJECT_ROOT, RESULTS, RUN_ORDER, SMOKE_DIR, load_json,
                                protocol_code_hash, run_dir, run_name, save_json)
from src.utils.common import free_gb, hdd_ok, now

SESSION = "<TMUX_SESSION>"
PY = sys.executable
POLL_S = 120
OTHER_MEM_GB = 2.0
BUSY_UTIL = 50
MAX_WAIT_RUN_H = 12
MAX_WAIT_TOTAL_H = 48
MIN_FREE_GB = 60
HEARTBEAT_S = 60

STATE = {"stage": "starting", "active": None, "child": None, "stop": False, "waited_s": 0.0, "detail": ""}
log = logging.getLogger("ugl.queue")


def setup_logging():
    LOGS.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fh = logging.FileHandler(LOGS / "MASTER_TRAINING.log")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(sh)


def diary(text):
    p = LOGS / "RESEARCH_DIARY_STAGE05.md"
    with open(p, "a") as f:
        f.write(f"\n- {now()} — {text}\n")


# ----------------------------------------------------------------------------- GPU
def gpu_query():
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        used, total, util = [float(x) for x in g.strip().splitlines()[0].split(",")]
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30).stdout
        apps = []
        for line in a.strip().splitlines():
            if line.strip():
                pid, mem = line.split(",")
                apps.append((int(pid), float(mem)))
        return {"used_MiB": used, "total_MiB": total, "util": util, "apps": apps}
    except Exception as e:  # pragma: no cover
        return {"error": str(e)}


def _own_pids():
    own = {os.getpid()}
    ch = STATE.get("child")
    if ch is not None:
        own.add(ch.pid)
    return own


def gpu_busy_by_others():
    busy = 0
    for _ in range(3):
        q = gpu_query()
        if "error" in q:
            return False, f"nvidia-smi error {q['error']}"
        other = sum(m for p, m in q["apps"] if p not in _own_pids()) / 1024
        if other > OTHER_MEM_GB or q["util"] > BUSY_UTIL:
            busy += 1
        else:
            return False, f"free (other processes {other:.1f} GB, util {q['util']:.0f} %)"
        time.sleep(5)
    return True, f"busy (other processes {other:.1f} GB, util {q['util']:.0f} %)"


def wait_for_gpu(what):
    t0 = time.time()
    while True:
        busy, msg = gpu_busy_by_others()
        if not busy:
            return True
        if STATE["stop"]:
            return False
        waited = time.time() - t0
        STATE["detail"] = f"waiting for GPU before {what}: {msg} ({waited / 60:.0f} min)"
        log.info(STATE["detail"])
        if waited > MAX_WAIT_RUN_H * 3600 or STATE["waited_s"] + waited > MAX_WAIT_TOTAL_H * 3600:
            STATE["waited_s"] += waited
            return False
        time.sleep(POLL_S)


# ----------------------------------------------------------------------------- registry / status
def registry():
    p = LOGS / "EXPERIMENT_REGISTRY.json"
    reg = load_json(p)
    if not reg:
        reg = {"total": 12, "runs": [{"name": run_name(e, d, s), "experiment": e, "dataset": d, "seed": s,
                                      "run_dir": str(run_dir(e, d, s).relative_to(PROJECT_ROOT)), "status": "PENDING",
                                      "attempts": 0, "started": None, "finished": None, "exit_codes": []}
                                     for e, d, s in RUN_ORDER], "created": now()}
        save_json(p, reg)
    return reg


def update_registry(name, **kw):
    reg = registry()
    for r in reg["runs"]:
        if r["name"] == name:
            r.update(kw)
    reg["updated"] = now()
    save_json(LOGS / "EXPERIMENT_REGISTRY.json", reg)
    return reg


def observed_epoch_seconds():
    secs = []
    for e, d, s in RUN_ORDER:
        st = load_json(run_dir(e, d, s) / "status.json") or {}
        if st.get("epoch"):
            secs.append((d, st.get("train_seconds", 0) / max(st["epoch"], 1)))
    return secs


def write_status():
    reg = registry()
    runs = reg["runs"]
    act = STATE["active"]
    active = None
    if act:
        st = load_json(run_dir(*act) / "status.json") or {}
        active = {"run": run_name(*act), "experiment": act[0], "dataset": act[1], "seed": act[2],
                  "status": st.get("status"), "stage": st.get("stage"), "epoch": st.get("epoch"),
                  "current_max_epoch": st.get("max_epochs"), "current_val_mIoU": st.get("current_val_mIoU"),
                  "best_val_mIoU": st.get("best_val_mIoU"), "best_epoch": st.get("best_epoch"),
                  "early_stopping_counter": st.get("early_stopping_counter"),
                  "extension_status": ("extended" if st.get("extended") else
                                       ("not extended" if st.get("extension_decided") else "undecided")),
                  "elapsed_training_seconds": st.get("train_seconds"), "run_heartbeat": st.get("heartbeat")}
    g = gpu_query()
    done = [r["name"] for r in runs if r["status"] == "COMPLETED"]
    failed = [r["name"] for r in runs if r["status"] in ("FAILED", "NUMERICAL_FAILURE", "RESOURCE_BLOCKED")]
    pend = [r["name"] for r in runs if r["status"] in ("PENDING", "INTERRUPTED_RESUMABLE", "RUNNING")]
    # workload estimate from OBSERVED epoch durations only
    obs = observed_epoch_seconds()
    est = None
    if obs:
        per = {}
        for d, sec in obs:
            per.setdefault(d, []).append(sec)
        mean_by_ds = {d: sum(v) / len(v) for d, v in per.items()}
        rem = [r for r in runs if r["status"] not in ("COMPLETED", "FAILED", "NUMERICAL_FAILURE")]
        lo = hi = 0.0
        known = True
        for r in rem:
            m = mean_by_ds.get(r["dataset"])
            if m is None:
                known = False
                continue
            lo += 50 * m
            hi += 200 * m
        est = {"observed_mean_train_seconds_per_epoch": mean_by_ds, "remaining_runs": len(rem),
               "remaining_hours_min_50_epochs": lo / 3600, "remaining_hours_max_200_epochs": hi / 3600,
               "complete_estimate": known,
               "note": "training seconds only (validation adds a few s/epoch); bounds = 50 and 200 epochs per run"}
    s = {"stage_status": STATE["stage"], "detail": STATE["detail"], "total_experiments": 12,
         "completed_experiments": done, "pending_experiments": pend, "failed_experiments": failed,
         "n_completed": len(done), "n_pending": len(pend), "n_failed": len(failed), "active": active,
         "gpu": g, "last_heartbeat": now(), "queue_pid": os.getpid(), "workload_estimate": est,
         "llm_api_calls": 0, "heldout_evaluation_scheduled": False, "github_push_scheduled": False}
    save_json(LOGS / "TRAINING_STATUS.json", s)
    save_json(LOGS / "HEARTBEAT.json", {"time": now(), "epoch_s": time.time(), "pid": os.getpid(), "stage": STATE["stage"],
                                        "active": run_name(*act) if act else None,
                                        "gpu_used_MiB": g.get("used_MiB"), "gpu_util": g.get("util")})


def heartbeat_loop():
    while True:
        try:
            write_status()
        except Exception as e:  # pragma: no cover
            log.warning("heartbeat error: %s", e)
        time.sleep(HEARTBEAT_S)


# ----------------------------------------------------------------------------- subprocess helper
def run_child(args, env_extra=None, logfile=None):
    env = dict(os.environ)
    env.update(env_extra or {})
    out = open(logfile, "a") if logfile else None
    p = subprocess.Popen([PY, "-m"] + args, cwd=PROJECT_ROOT, env=env, stdout=out or None,
                         stderr=subprocess.STDOUT if out else None, start_new_session=False)
    STATE["child"] = p
    try:
        while p.poll() is None:
            if STATE["stop"]:
                p.send_signal(signal.SIGTERM)
                p.wait()
                break
            time.sleep(2)
    finally:
        STATE["child"] = None
        if out:
            out.close()
    return p.returncode


def _on_signal(signum, _f):
    STATE["stop"] = True
    log.warning("signal %s received: stopping after the active step saves its state", signum)


# ----------------------------------------------------------------------------- steps
def verify_global():
    ok, msg = hdd_ok()
    if not ok:
        raise SystemExit(f"STORAGE CHECK FAILED: {msg}")
    fg = free_gb()
    if fg < MIN_FREE_GB:
        raise SystemExit(f"insufficient free space on project storage: {fg:.0f} GB")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    from src.ugl_net.structural_branch import checkpoint_sha256
    ref = load_json(LOGS / "baseline_hashes.json")
    if not ref:
        from src.ugl_net.prepare import record_baseline_hashes
        ref = record_baseline_hashes()
    for ds in DATASETS_:
        h = checkpoint_sha256(ds)
        if h != ref["checkpoints"][ds]:
            raise SystemExit(f"BASELINE CHECKPOINT CHANGED for {ds}: {h}")
    log.info("storage ok (%.0f GB free), CUDA ok (%s), baseline checkpoints verified", fg, torch.cuda.get_device_name(0))


def prepare_caches():
    from src.ugl_net import context_features as cf
    from src.ugl_net import feature_cache as fc
    for ds in DATASETS_:
        for sp in ("validation", "train"):
            if not fc.is_complete(ds, sp):
                STATE["stage"], STATE["detail"] = "cache_preparation", f"feature cache {ds}/{sp}"
                if not wait_for_gpu(f"feature cache {ds}/{sp}"):
                    raise SystemExit("GPU unavailable for cache preparation")
                rc = run_child(["src.ugl_net.feature_cache", "--dataset", ds, "--splits", sp],
                               logfile=LOGS / "cache_preparation.log")
                if rc != 0 or not fc.is_complete(ds, sp):
                    raise SystemExit(f"feature cache failed {ds}/{sp} (rc {rc})")
    for ds in DATASETS_:
        for sp in ("validation", "train"):
            if not cf.is_complete(ds, sp):
                STATE["stage"], STATE["detail"] = "cache_preparation", f"context cache {ds}/{sp}"
                rc = run_child(["src.ugl_net.context_features", "--dataset", ds, "--splits", sp],
                               logfile=LOGS / "cache_preparation.log")
                if rc != 0 or not cf.is_complete(ds, sp):
                    raise SystemExit(f"context cache failed {ds}/{sp} (rc {rc})")
    STATE["stage"], STATE["detail"] = "cache_preparation", "normalisation + E0 reference"
    rc = run_child(["src.ugl_net.prepare"], logfile=LOGS / "cache_preparation.log")
    if rc != 0:
        raise SystemExit("normalisation / E0 reference preparation failed")
    log.info("caches, normalisation and E0 reference ready")


def run_tests():
    STATE["stage"], STATE["detail"] = "tests", "implementation tests"
    rep = OUT / "tests/test_report.json"
    rc = run_child(["tests.ugl_net.run_tests", "--report", str(rep)], logfile=LOGS / "tests.log")
    r = load_json(rep, {})
    log.info("tests: %s (rc %d)", r.get("summary"), rc)
    if rc != 0:
        raise SystemExit("implementation tests failed - main runs not started")


def run_smoke():
    rep = load_json(SMOKE_DIR / "smoke_report.json", {})
    if rep.get("passed") and rep.get("protocol_code_hash") == protocol_code_hash():
        log.info("smoke tests already passed for protocol %s", rep["protocol_code_hash"])
        return
    STATE["stage"], STATE["detail"] = "smoke_tests", "E1/E2 GPU smoke tests"
    if not wait_for_gpu("smoke tests"):
        raise SystemExit("GPU unavailable for smoke tests")
    rc = run_child(["src.ugl_net.smoke"], logfile=LOGS / "smoke.log")
    rep = load_json(SMOKE_DIR / "smoke_report.json", {})
    if rc != 0 or not rep.get("passed"):
        raise SystemExit("smoke tests failed - main runs not started")
    log.info("smoke tests passed")


def run_is_complete(e, d, s):
    st = load_json(run_dir(e, d, s) / "status.json") or {}
    rd = run_dir(e, d, s)
    return st.get("status") == "COMPLETED" and (rd / "metrics.json").exists() and (rd / "checkpoints/best.pth").exists()


def run_all():
    STATE["stage"] = "training"
    for e, d, s in RUN_ORDER:
        if STATE["stop"]:
            return False
        name = run_name(e, d, s)
        if run_is_complete(e, d, s):
            # the trainer re-verifies the config hash; a completed run with a different config is re-run
            from src.ugl_net.trainer import Run
            r = Run(e, d, s, "cpu", console=False)
            st = load_json(run_dir(e, d, s) / "status.json")
            if st.get("config_hash") == r.chash:
                update_registry(name, status="COMPLETED", stop_reason=(load_json(run_dir(e, d, s) / "metrics.json")
                                                                       or {}).get("stop_reason"))
                continue
        attempts, env = 0, {}
        while True:
            if not wait_for_gpu(name):
                update_registry(name, status="RESOURCE_BLOCKED", finished=now())
                log.error("%s RESOURCE_BLOCKED (GPU wait limit)", name)
                if STATE["waited_s"] > MAX_WAIT_TOTAL_H * 3600:
                    return False
                break
            attempts += 1
            STATE["active"] = (e, d, s)
            STATE["detail"] = f"training {name} (attempt {attempts})"
            reg = registry()
            prev = next(r for r in reg["runs"] if r["name"] == name)
            update_registry(name, status="RUNNING", attempts=prev["attempts"] + 1, started=prev["started"] or now())
            log.info("START %s (attempt %d)%s", name, attempts, f" env {env}" if env else "")
            rd = run_dir(e, d, s)
            rd.mkdir(parents=True, exist_ok=True)
            rc = run_child(["src.ugl_net.trainer", "--exp", e, "--dataset", d, "--seed", str(s)], env_extra=env,
                           logfile=rd / "stdout.log")
            STATE["active"] = None
            codes = prev["exit_codes"] + [rc]
            st = load_json(rd / "status.json") or {}
            if rc == 0:
                m = load_json(rd / "metrics.json") or {}
                update_registry(name, status="COMPLETED", finished=now(), exit_codes=codes,
                                stop_reason=m.get("stop_reason"), best_epoch=m.get("best_epoch"),
                                primary_mIoU=(m.get("primary") or {}).get("mIoU"))
                log.info("DONE %s: %s best epoch %s mIoU %s", name, m.get("stop_reason"), m.get("best_epoch"),
                         (m.get("primary") or {}).get("mIoU"))
                diary(f"{name} completed: {m.get('stop_reason')}, best epoch {m.get('best_epoch')}, primary "
                      f"validation mIoU {(m.get('primary') or {}).get('mIoU')} (E0 {(m.get('E0') or {}).get('mIoU')})")
                break
            if rc == 3:
                update_registry(name, status="INTERRUPTED_RESUMABLE", exit_codes=codes)
                if STATE["stop"]:
                    return False
                if attempts < 3:
                    continue
            if rc == 4:
                update_registry(name, status="NUMERICAL_FAILURE", finished=now(), exit_codes=codes)
                log.error("%s NUMERICAL_FAILURE", name)
                break
            if rc == 6:
                log.error("%s is locked by another process; skipping", name)
                update_registry(name, exit_codes=codes)
                break
            err = str(st.get("error", ""))
            if "out of memory" in err.lower() and "UGL_DATA_DEVICE" not in env and attempts < 3:
                env = {"UGL_DATA_DEVICE": "cpu"}
                log.warning("%s OOM -> retry with cached tensors in CPU memory", name)
                continue
            if attempts < 2:
                log.warning("%s failed (rc %s); retrying once", name, rc)
                continue
            update_registry(name, status="FAILED", finished=now(), exit_codes=codes, error=err[-1500:])
            log.error("%s FAILED (rc %s); continuing with the next independent run", name, rc)
            diary(f"{name} FAILED (rc {rc}); logs preserved in {rd}")
            break
    return True


def final_analysis():
    STATE["stage"], STATE["detail"] = "final_analysis", "aggregation, tables, figures, reports"
    rc = run_child(["src.ugl_net.analysis"], logfile=LOGS / "analysis.log")
    log.info("analysis rc %d", rc)
    STATE["detail"] = "notebooks"
    rc2 = subprocess.run([PY, "scripts/build_ugl_net_notebooks.py", "--execute"], cwd=PROJECT_ROOT,
                         stdout=open(LOGS / "notebooks.log", "a"), stderr=subprocess.STDOUT).returncode
    log.info("notebooks rc %d", rc2)
    return rc == 0 and rc2 == 0


def main():
    setup_logging()
    lockf = open(LOGS / ".queue.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log.error("another Stage 05 queue is running; exiting")
        sys.exit(2)
    lockf.write(str(os.getpid()))
    lockf.flush()
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    log.info("=== Stage 05 queue start pid %d (protocol code %s) ===", os.getpid(), protocol_code_hash())
    registry()
    threading.Thread(target=heartbeat_loop, daemon=True).start()
    try:
        verify_global()
        prepare_caches()
        run_tests()
        run_smoke()
        ok = run_all()
        if not ok:
            STATE["stage"] = "STOPPED_RESUMABLE" if STATE["stop"] else "STOPPED_RESOURCE_BLOCKED"
            write_status()
            log.warning("queue stopped: %s", STATE["stage"])
            return
        reg = registry()
        n_done = sum(r["status"] == "COMPLETED" for r in reg["runs"])
        ana = final_analysis()
        STATE["stage"] = ("STAGE05_COMPLETED" if n_done == 12 and ana else
                          "STAGE05_COMPLETED_WITH_LIMITATIONS" if n_done >= 1 else "STAGE05_BLOCKED")
        STATE["detail"] = f"{n_done}/12 runs completed; analysis {'ok' if ana else 'with errors'}"
        diary(f"Queue finished: {STATE['stage']} ({STATE['detail']}). Final reports in {RESULTS}.")
        log.info("=== queue finished: %s ===", STATE["stage"])
    except SystemExit as e:
        STATE["stage"], STATE["detail"] = "STAGE05_BLOCKED", str(e)
        log.error("queue stopped: %s", e)
        diary(f"Queue stopped: {e}")
    except Exception as e:  # pragma: no cover
        import traceback
        STATE["stage"], STATE["detail"] = "STAGE05_BLOCKED", f"unexpected error: {e}"
        log.error("unexpected error:\n%s", traceback.format_exc())
    finally:
        write_status()


if __name__ == "__main__":
    main()
