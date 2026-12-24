"""Stage 11F resumable controller (tmux session lidar_Stage11F).

Persistent manifest research_logs/stage11f/STATE.json (atomic; per-job status PENDING / RUNNING / COMPLETED / FAILED /
BLOCKED, attempts, exit codes, times, log path, deferrals), heartbeat research_logs/stage11f/HEARTBEAT.json (every 60 s),
controller lock (one controller) + per-job locks (no duplicate job). Restart-safe: RUNNING jobs found at start-up are
re-run; every job resumes or skips completed work (caches committed atomically, timing sub-measurements stored
individually).

Phases
  1. accuracy / verification jobs (SPX, ACC, EQUIV, EQUIVPIPE), one at a time, memory-aware GPU admission: a job may
     start while other projects use the GPU when free VRAM >= its requirement in two snapshots 30 s apart
     (requirement = estimated peak + 1 GiB context + >= 2 GiB margin). Other users' processes are never touched.
  2. REPORT_INTERIM: accuracy / equivalence tables and reports (timing marked pending) - preserved while waiting.
  3. controlled timing units, EXCLUSIVE: started only when pmon shows no foreign SM activity, never concurrently with
     another job of this campaign; a unit that meets contention stops (sub-measurement marked INVALID_CONTENDED, kept
     in history) and is retried later (exit 20 = deferred, not a failure). Poll every S11F_POLL_S (default 120 s).
     If no uncontended window occurs for S11F_MAX_WAIT_H (default 168 h), remaining units are BLOCKED and reported
     as not measured.
  4. REPORT (final; always runs).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time

from src.stage11f.common import (DATASETS_, ENV_S09, LOG, OUT, PROJECT_ROOT, RES, foreign_activity, gpu_snapshot,
                                 load_json, now, pmon_sample, save_json, descendants)
from src.utils.common import hdd_ok

STATE = LOG / "STATE.json"
HEART = LOG / "HEARTBEAT.json"
JOBLOG = LOG / "jobs"
POLL_S = int(os.environ.get("S11F_POLL_S", 120))
MAX_WAIT_H = float(os.environ.get("S11F_MAX_WAIT_H", 168))
MIN_FREE_GB = 60
MAX_RETRIES = 2
EXIT_BUSY = 20
TIMING = ("HEAD", "FWD", "FIX", "WARM", "COLD")
CPU_ONLY = ("REPORT", "REPORT_INTERIM")
VRAM_GIB = {"SPX": 0.8, "ACC": 3.0, "EQUIV": 0.5, "EQUIVPIPE": 4.5}     # estimated peak (GiB)
PREV = ["DGCNN", "RandLANet", "KPConv", "PTv3", "LitePT"]
FAMILY = ["E0", "E1", "E2", "E3_CPAR", "LG_FULL", "LG_SEL"]
TMETHODS = PREV + [f"SP:{m}" for m in FAMILY] + [f"MP:{m}" for m in FAMILY]
BACKBONES = ["PointNet2_MSG"] + PREV


def build_queue():
    q = []
    for ds in DATASETS_:
        for seed in (42, 123, 2027):
            q.append((f"SPX|{ds}|{seed}", []))
    for ds in DATASETS_:
        for seed in (42, 123, 2027):
            q.append((f"ACC|{ds}|{seed}|MP", []))
            q.append((f"ACC|{ds}|{seed}|SP", [f"SPX|{ds}|{seed}"]))
    for ds in DATASETS_:
        for seed in (42, 123, 2027):
            for p in ("SP", "MP"):
                q.append((f"EQUIV|{ds}|{seed}|{p}", [f"ACC|{ds}|{seed}|{p}"]))
        for p in ("SP", "MP"):
            q.append((f"EQUIVPIPE|{ds}|{p}", [f"ACC|{ds}|42|{p}"]))
    q.append(("REPORT_INTERIM", []))
    for ds in DATASETS_:
        q.append((f"HEAD|{ds}", [f"SPX|{ds}|42"]))
    for ds in DATASETS_:
        for a in BACKBONES:
            q.append((f"FWD|{ds}|{a}", []))
    for ds in DATASETS_:
        for m in TMETHODS:
            q.append((f"WARM|{ds}|{m}", []))
    for ds in DATASETS_:
        for m in TMETHODS:
            q.append((f"FIX|{ds}|{m}", []))
    for ds in DATASETS_:
        for m in TMETHODS:
            q.append((f"COLD|{ds}|{m}", []))
    q.append(("REPORT", []))
    return q


def is_timing(j):
    return j.split("|")[0] in TIMING


class Controller:
    def __init__(self):
        LOG.mkdir(parents=True, exist_ok=True)
        JOBLOG.mkdir(parents=True, exist_ok=True)
        self.queue = build_queue()
        self.deps = dict(self.queue)
        st = load_json(STATE, {})
        jobs = st.get("jobs", {})
        for jid, _ in self.queue:
            jobs.setdefault(jid, {"status": "PENDING", "attempts": 0, "exit_codes": [], "deferrals": 0})
            if jobs[jid]["status"] == "RUNNING":
                jobs[jid]["status"] = "PENDING"
                jobs[jid].setdefault("notes", []).append(f"{now()} found RUNNING at controller start -> re-run")
            if jobs[jid]["status"] == "BLOCKED":
                jobs[jid]["status"] = "PENDING"
        self.s = {"stage": "stage11f", "controller_pid": os.getpid(), "started": st.get("started", now()),
                  "restarted": now(), "jobs": jobs, "order": [j for j, _ in self.queue], "phase": "starting",
                  "timing_wait_started": st.get("timing_wait_started")}
        self.lock = threading.Lock()
        self.current = None
        self.save()
        threading.Thread(target=self.heartbeat, daemon=True).start()

    def save(self):
        with self.lock if hasattr(self, "lock") else _Null():
            self.s["updated"] = now()
            c = {}
            for j in self.s["jobs"].values():
                c[j["status"]] = c.get(j["status"], 0) + 1
            self.s["counts"] = c
            save_json(STATE, self.s)

    def heartbeat(self):
        while True:
            try:
                save_json(HEART, {"time": now(), "controller_pid": os.getpid(), "phase": self.s.get("phase"),
                                  "current": self.current, "counts": self.s.get("counts"),
                                  "gpu": gpu_snapshot()})
            except Exception:
                pass
            time.sleep(60)

    def log(self, msg):
        line = f"{now()} [controller] {msg}"
        print(line, flush=True)
        with open(LOG / "CONTROLLER.log", "a") as f:
            f.write(line + "\n")

    def ok(self, j):
        return self.s["jobs"][j]["status"] == "COMPLETED"

    def dead(self, j):
        return self.s["jobs"][j]["status"] in ("FAILED", "BLOCKED")

    def runnable(self):
        out = []
        for jid, deps in self.queue:
            st = self.s["jobs"][jid]
            if st["status"] != "PENDING" or jid in ("REPORT",):
                continue
            if any(self.dead(d) for d in deps):
                st["status"] = "BLOCKED"
                st["blocked_by"] = [d for d in deps if self.dead(d)]
                self.log(f"{jid} BLOCKED by {st['blocked_by']}")
                continue
            if all(self.ok(d) for d in deps):
                out.append(jid)
        self.save()
        return out

    def storage_ok(self):
        ok, msg = hdd_ok()
        if not ok:
            return False, msg
        free = shutil.disk_usage(str(OUT.parent)).free / 2 ** 30
        return free >= MIN_FREE_GB, f"free {free:.0f} GB"

    # -------------------------------------------------------------- GPU admission
    def admit_memory(self, jid):
        kind = jid.split("|")[0]
        need = int(round((VRAM_GIB.get(kind, 4.0) + 1.0 + 2.0) * 1024))
        t0 = time.time()
        while True:
            a = gpu_snapshot()
            if not a.get("error"):
                fa = a["mem_total_mib"] - a["mem_used_mib"]
                if fa >= need:
                    time.sleep(30)
                    b = gpu_snapshot()
                    fb = b["mem_total_mib"] - b["mem_used_mib"]
                    if fb >= need:
                        b["admission"] = {"policy": "memory_aware", "required_free_mib": need, "free_mib": [fa, fb],
                                          "estimated_peak_GiB": VRAM_GIB.get(kind, 4.0), "overhead_GiB": 1.0,
                                          "margin_GiB": 2.0}
                        return b
            self.s["gpu_waiting"] = {"job": jid, "since": now(), "required_free_mib": need}
            self.save()
            self.log(f"insufficient free VRAM for {jid} (need {need} MiB); waiting")
            time.sleep(POLL_S)
            if time.time() - t0 > 48 * 3600:
                return None

    def gpu_uncontended(self):
        for _ in range(3):
            a = foreign_activity(pmon_sample(), descendants(os.getpid()))
            if a is None or a["max_sm"] > 0:
                return False, a
            time.sleep(3)
        return True, a

    # -------------------------------------------------------------- run
    def run_job(self, jid, snap=None):
        st = self.s["jobs"][jid]
        ok, msg = self.storage_ok()
        if not ok:
            self.log(f"storage check failed ({msg}); {jid} stays PENDING")
            time.sleep(POLL_S)
            return None
        if snap is None and not is_timing(jid) and jid not in CPU_ONLY:
            snap = self.admit_memory(jid)
            if snap is None:
                st["status"] = "BLOCKED"
                st["blocked_by"] = ["GPU memory wait timeout (48 h)"]
                self.save()
                return None
        self.s.pop("gpu_waiting", None)
        st.update(status="RUNNING", started=now(), attempts=st["attempts"] + 1, gpu_at_start=snap,
                  log=str((JOBLOG / (jid.replace("|", "__").replace(":", "_") + ".log")).relative_to(PROJECT_ROOT)))
        self.current = jid
        self.save()
        self.log(f"start {jid} (attempt {st['attempts']})")
        t0 = time.time()
        with open(PROJECT_ROOT / st["log"], "a") as f:
            proc = subprocess.Popen([str(ENV_S09), "-u", "-m", "src.stage11f.jobs", jid], stdout=f,
                                    stderr=subprocess.STDOUT, cwd=str(PROJECT_ROOT))
            rc = proc.wait()
        st["exit_codes"].append(rc)
        st["seconds"] = st.get("seconds", 0) + time.time() - t0
        st["finished"] = now()
        if rc == 0:
            st["status"] = "COMPLETED"
        elif rc == EXIT_BUSY and is_timing(jid):
            st["status"] = "PENDING"
            st["attempts"] -= 1
            st["deferrals"] = st.get("deferrals", 0) + 1
            st["last_deferral"] = now()
        elif rc in (75, -9, 137, 3) and st["attempts"] <= MAX_RETRIES:
            st["status"] = "PENDING"
            st.setdefault("notes", []).append(f"{now()} exit {rc} -> retry")
        else:
            st["status"] = "FAILED"
            st["failure"] = f"exit code {rc}; see {st['log']}"
        self.current = None
        self.save()
        self.log(f"end {jid}: {st['status']} (rc {rc}, {time.time() - t0:.0f}s)")
        return rc

    def loop(self):
        self.log(f"controller start pid {os.getpid()}; {len(self.queue)} jobs")
        last_wait_log = 0
        while True:
            r = self.runnable()
            acc = [j for j in r if not is_timing(j) and j != "REPORT_INTERIM"]
            if acc:
                self.s["phase"] = "accuracy"
                self.run_job(acc[0])
                continue
            if "REPORT_INTERIM" in r:
                self.s["phase"] = "interim_report"
                self.run_job("REPORT_INTERIM")
                continue
            tim = [j for j in r if is_timing(j)]
            if not tim:
                break
            self.s["phase"] = "controlled_timing"
            if not self.s.get("timing_wait_started"):
                self.s["timing_wait_started"] = time.time()
            idle, act = self.gpu_uncontended()
            if idle:
                rc = self.run_job(tim[0])
                if rc == 0:
                    self.s["timing_wait_started"] = time.time()
                elif rc == EXIT_BUSY:
                    # rotate: a deferred unit goes behind the other pending units
                    self.queue = [x for x in self.queue if x[0] != tim[0]] + [x for x in self.queue if x[0] == tim[0]]
                    rq = [x for x in self.queue if x[0] == "REPORT"]
                    self.queue = [x for x in self.queue if x[0] != "REPORT"] + rq
                continue
            waited_h = (time.time() - self.s["timing_wait_started"]) / 3600
            if waited_h > MAX_WAIT_H:
                for j in tim:
                    self.s["jobs"][j]["status"] = "BLOCKED"
                    self.s["jobs"][j]["blocked_by"] = [f"no uncontended GPU window for {MAX_WAIT_H:.0f} h"]
                self.log(f"timing: no uncontended window for {waited_h:.1f} h -> remaining units BLOCKED")
                self.save()
                continue
            if time.time() - last_wait_log > 1800:
                self.log(f"timing deferred: GPU used by other processes ({act}); {len(tim)} units pending; "
                         f"waited {waited_h:.2f} h")
                last_wait_log = time.time()
            self.s["gpu_waiting"] = {"phase": "controlled_timing", "since_epoch": self.s["timing_wait_started"],
                                     "foreign": act, "checked": now()}
            self.save()
            time.sleep(POLL_S)
        self.s["phase"] = "final_report"
        st = self.s["jobs"]["REPORT"]
        st["status"] = "PENDING"
        self.run_job("REPORT")
        self.s["phase"] = "finished"
        self.save()
        self.log(f"queue finished: {self.s['counts']}")


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        st = load_json(STATE, {})
        for jid, _ in build_queue():
            j = st.get("jobs", {}).get(jid, {})
            print(f"{j.get('status', 'PENDING'):12s} d{j.get('deferrals', 0):<3d} {jid}")
        print(st.get("counts"), st.get("phase"))
        return
    import fcntl
    LOG.mkdir(parents=True, exist_ok=True)
    lock = open(LOG / ".controller.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another Stage 11F controller is running", file=sys.stderr)
        sys.exit(1)
    Controller().loop()


if __name__ == "__main__":
    main()
