"""Stage 12 controller (tmux lidar_Stage12): one job at a time, restart-safe, never touches foreign
processes. State research_logs/stage12/STATE.json (atomic), heartbeat every 60 s, single controller via flock. GPU jobs
start when free VRAM >= estimated peak + 1 GiB context + 2 GiB margin in two snapshots 30 s apart; otherwise wait.
TRAIN resumes from last.pth; completed work is skipped by the jobs themselves. Failures: OOM / kill / interruption are
retried up to 3 times, any other failure once; then FAILED and dependants BLOCKED. REPORT and VERIFY always run and
report what is missing. `--retry-failed` resets FAILED jobs. `--list` prints the queue.
"""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

from src.stage12.common import ENV_S09, LOG, OUT, PROJECT_ROOT, gpu_snapshot, load_json, now, save_json
from src.stage12.jobs import CPU_JOBS, build_jobs
from src.utils.common import hdd_ok

STATE, HEART, JOBLOG = LOG / "STATE.json", LOG / "HEARTBEAT.json", LOG / "jobs"
POLL_S, MIN_FREE_GB = 60, 60
ALWAYS = ("REPORT", "VERIFY")
TRANSIENT = (75, 3, -9, -15, 137, 143)


class Controller:
    def __init__(self, retry_failed=False):
        JOBLOG.mkdir(parents=True, exist_ok=True)
        self.jobs = {j["id"]: j for j in build_jobs()}
        old = load_json(STATE, {})
        st = old.get("jobs", {})
        for jid in self.jobs:
            s = st.setdefault(jid, {"status": "PENDING", "attempts": 0, "exit_codes": []})
            if s["status"] in ("RUNNING", "BLOCKED") or (retry_failed and s["status"] == "FAILED"):
                if s["status"] == "FAILED":
                    s["attempts"] = 0
                s["status"] = "PENDING"
        for jid in ALWAYS:
            if any(st[j]["status"] == "PENDING" for j in self.jobs if j not in ALWAYS):
                st[jid]["status"] = "PENDING"
        self.s = {"stage": "stage12", "controller_pid": os.getpid(), "started": old.get("started", now()),
                  "restarted": now(), "order": list(self.jobs), "jobs": {j: st[j] for j in self.jobs}, "phase": "start"}
        self.current, self.proc, self.stop = None, None, False
        self.lock = threading.Lock()
        self.save()
        signal.signal(signal.SIGTERM, self.on_stop)
        signal.signal(signal.SIGINT, self.on_stop)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        threading.Thread(target=self.heartbeat, daemon=True).start()

    def on_stop(self, *_):
        self.stop = True
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()               # own child only; training saves and exits resumable

    def save(self):
        with self.lock:
            c = {}
            for j in self.s["jobs"].values():
                c[j["status"]] = c.get(j["status"], 0) + 1
            self.s.update(updated=now(), counts=c)
            save_json(STATE, self.s)

    def heartbeat(self):
        while True:
            try:
                save_json(HEART, {"time": now(), "controller_pid": os.getpid(), "phase": self.s["phase"],
                                  "current": self.current, "counts": self.s.get("counts"), "gpu": gpu_snapshot()})
            except Exception:
                pass
            time.sleep(60)

    def log(self, msg):
        line = f"{now()} [controller] {msg}"
        print(line, flush=True)
        with open(LOG / "CONTROLLER.log", "a") as f:
            f.write(line + "\n")

    def next_job(self):
        J = self.s["jobs"]
        for jid, d in self.jobs.items():
            if J[jid]["status"] != "PENDING":
                continue
            if jid in ALWAYS:
                return jid                       # ordered last: everything else is finished, failed or blocked
            bad = [x for x in d["deps"] if J[x]["status"] in ("FAILED", "BLOCKED")]
            if bad:
                J[jid].update(status="BLOCKED", blocked_by=bad)
                self.log(f"{jid} BLOCKED by {bad}")
                continue
            if all(J[x]["status"] == "COMPLETED" for x in d["deps"]):
                return jid
        return None

    def admit(self, jid):
        need = (self.jobs[jid]["est_vram_GiB"] + 3.0) * 1024
        last = 0
        while not self.stop:
            free = []
            for i in range(2):
                g = gpu_snapshot()
                free.append(-1 if g.get("error") else g["mem_total_mib"] - g["mem_used_mib"])
                if free[-1] < need:
                    break
                if i == 0 and g["foreign_compute_apps"]:
                    time.sleep(30)               # another user is active: confirm that the headroom is stable
            if len(free) == 2 and min(free) >= need:
                self.s.pop("gpu_waiting", None)
                return {**g, "required_free_mib": need, "free_mib": free}
            self.s["gpu_waiting"] = {"job": jid, "required_free_mib": need, "free_mib": free, "checked": now()}
            self.save()
            if time.time() - last > 1800:
                self.log(f"waiting for GPU memory for {jid}: need {need:.0f} MiB, free {free}")
                last = time.time()
            time.sleep(POLL_S)
        return None

    def run_job(self, jid):
        st = self.s["jobs"][jid]
        while not self.stop:
            ok, msg = hdd_ok()
            free = shutil.disk_usage(str(OUT.parent)).free / 2 ** 30
            if ok and free >= MIN_FREE_GB:
                break
            self.log(f"storage check failed ({msg}, free {free:.0f} GB); waiting")
            time.sleep(POLL_S)
        snap = None if jid.split("|")[0] in CPU_JOBS else self.admit(jid)
        if self.stop:
            return
        lp = JOBLOG / (jid.replace("|", "__") + ".log")
        st.update(status="RUNNING", started=now(), attempts=st["attempts"] + 1, gpu_at_start=snap,
                  log=str(lp.relative_to(PROJECT_ROOT)))
        self.current, self.s["phase"] = jid, self.jobs[jid]["phase"]
        self.save()
        self.log(f"start {jid} (attempt {st['attempts']})")
        t0 = time.time()
        with open(lp, "a") as f:
            self.proc = subprocess.Popen([str(ENV_S09), "-u", "-m", "src.stage12.jobs", jid], stdout=f,
                                         stderr=subprocess.STDOUT, cwd=str(PROJECT_ROOT), start_new_session=True)
            rc = self.proc.wait()
        st["exit_codes"].append(rc)
        st.update(seconds=st.get("seconds", 0) + time.time() - t0, finished=now())
        if rc == 0:
            st["status"] = "COMPLETED"
            st.pop("failure", None)
        elif self.stop:
            st.update(status="PENDING", attempts=st["attempts"] - 1)
        elif st["attempts"] < (4 if rc in TRANSIENT else 2):
            st["status"] = "PENDING"
            st.setdefault("notes", []).append(f"{now()} exit {rc} -> retry")
            time.sleep(60 if rc in TRANSIENT else 5)
        else:
            st.update(status="FAILED", failure=f"exit code {rc}; see {st['log']}")
        self.current = None
        self.save()
        self.log(f"end {jid}: {st['status']} (rc {rc}, {time.time() - t0:.0f}s)")

    def loop(self):
        self.log(f"controller start pid {os.getpid()}; {len(self.jobs)} jobs; {self.s['counts']}")
        while not self.stop:
            j = self.next_job()
            if j is None:
                break
            self.run_job(j)
        self.s["phase"] = "stopped" if self.stop else "finished"
        self.save()
        self.log(f"{self.s['phase']}: {self.s['counts']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()
    if a.list:
        st = load_json(STATE, {}).get("jobs", {})
        for j in build_jobs():
            print(f"{st.get(j['id'], {}).get('status', 'PENDING'):10s} {j['phase']} {j['id']}")
        return
    import fcntl
    LOG.mkdir(parents=True, exist_ok=True)
    lock = open(LOG / ".controller.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another Stage 12 controller is running", file=sys.stderr)
        sys.exit(1)
    if not (OUT / "PROTOCOL.sha256").exists():
        print("protocol is not frozen: run python -m src.stage12.freeze first", file=sys.stderr)
        sys.exit(2)
    Controller(a.retry_failed).loop()


if __name__ == "__main__":
    main()
