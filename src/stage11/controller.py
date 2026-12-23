"""Stage 11 resumable experiment controller (run inside tmux session <TMUX_SESSION>).

Sequential: exactly one job process at a time (one official experiment on the shared GPU). State manifest
research_logs/stage11/STATE.json (atomic) with per-job status PENDING / RUNNING / COMPLETED / FAILED / BLOCKED /
SKIPPED_VALID_EXISTING, attempts, exit codes, times and log path. Restart-safe: a RUNNING job found at start-up
(controller crash / reboot) is re-run; every job itself resumes or skips completed work.

GPU policy (historical src/training/run_queue.py): before a GPU job, wait (poll 10 min, never touch other processes)
while foreign processes use > 2,000 MiB of GPU memory. Latency jobs (LAT|*) additionally prefer a window without any
foreign compute process: if the GPU is shared they are deferred while other work remains, and finally run with the
contention recorded in every row. Amendment 2026-12-23 (GPU_POLICY, VRAM_REQUIREMENTS): the remaining LitePT/Paris
HEAD and HEVAL jobs may also start when free VRAM >= estimated peak + overhead + margin (see
results/stage11/audits/GPU_SCHEDULING_AMENDMENT.md); S11_GPU_POLICY=legacy restores the original rule. Failures: OOM / interrupted -> retried (max 2); deterministic errors -> FAILED
(dependents BLOCKED), the queue continues with independent jobs. Storage: refuse to start a job when the HDD is not the
expected disk or has < 60 GB free.

Usage: python -m src.stage11.controller            (normal)
       python -m src.stage11.controller --list     (print queue + status)
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time

from src.stage11.common import (ARCHS, DATASETS_, LOG11, NEW_SEEDS, OUT11, PROJECT_ROOT, R11, gpu_snapshot, load_json,
                                now, save_json)
from src.utils.common import hdd_ok

STATE = LOG11 / "STATE.json"
JOBLOG = LOG11 / "jobs"
POLL_S = int(os.environ.get("S11_GPU_POLL_S", 600))
FOREIGN_MAX_MIB = 2000
MIN_FREE_GB = 60
MAX_RETRIES = 2
RETRY_CODES = {75, 3, -9, 137}
CPU_JOBS = ("AUDIT", "GEOM", "CLEAN", "REPORT")
KINDS = ["noise", "dropout", "density", "occlusion"]

# Operational amendment 2026-12-23 (results/stage11/audits/GPU_SCHEDULING_AMENDMENT.md): memory-aware admission for
# the remaining non-latency GPU jobs. A job listed here may start while other projects use the GPU when the free VRAM
# (total - used, from nvidia-smi) is >= required_free_mib in two snapshots ADMIT_GAP_S apart. required_free_mib =
# estimated peak + CUDA context/allocator overhead + safety margin (>= 2 GiB, larger when the estimate is unmeasured).
# Jobs not listed keep the original rule (foreign processes <= FOREIGN_MAX_MIB); LAT|* keep the exclusive-GPU rule.
# Only scheduling changes: no job command, config, seed, checkpoint or acceptance criterion is affected.
GPU_POLICY = os.environ.get("S11_GPU_POLICY", "memory_aware")     # "legacy" restores the original rule exactly
ADMIT_GAP_S = 30
VRAM_REQUIREMENTS = {
    # prefix: (estimated peak GiB, overhead GiB, margin GiB, basis)
    "HEAD|LitePT|ParisLille3D|": (6.89, 1.0, 3.0, "measured peak_gpu_memory_GB 6.886 (seed 42 LG/NEUTRAL) and 6.887 "
                                  "(seed 123 LG/NEUTRAL), torch max_memory_allocated; +1 GiB context/allocator cache, "
                                  "+3 GiB margin (allocated < reserved)"),
    "HEVAL|LitePT|ParisLille3D|": (9.0, 1.0, 4.0, "not measured by the HEVAL job; estimated from the HEAD peak scaled by "
                                   "held-out/validation voxels (5.56 M / 4.58 M = 1.21 -> 8.4, rounded up to 9 GiB); "
                                   "+1 GiB context, +4 GiB margin because unmeasured"),
}


def vram_requirement(jid):
    for prefix, (peak, ovh, margin, basis) in VRAM_REQUIREMENTS.items():
        if jid.startswith(prefix):
            return {"estimated_peak_GiB": peak, "overhead_GiB": ovh, "margin_GiB": margin,
                    "required_free_mib": int(round((peak + ovh + margin) * 1024)), "basis": basis}
    return None


def descendants(pid):
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        try:
            for t in os.listdir(f"/proc/{p}/task"):
                with open(f"/proc/{p}/task/{t}/children") as f:
                    todo += [int(x) for x in f.read().split()]
        except OSError:
            pass
    return set(out)


def combo_jobs(arch, ds, seed):
    j = []
    if seed != 42:
        j.append((f"TRAIN|{arch}|{ds}|{seed}", [f"SMOKE_TRAIN|{arch}"]))
        base_dep = [f"TRAIN|{arch}|{ds}|{seed}"]
    else:
        base_dep = []
    j.append((f"BASE|{arch}|{ds}|{seed}", base_dep))
    ex_dep = [f"BASE|{arch}|{ds}|{seed}", f"GEOM|{ds}|validation", f"GEOM|{ds}|heldout"]
    if not (arch == "PointNet2_MSG" and seed == 42):
        ex_dep.append(f"GEOM|{ds}|train")
    j.append((f"EXTRACT|{arch}|{ds}|{seed}", ex_dep))
    for v in ("LG", "NEUTRAL"):
        j.append((f"HEAD|{arch}|{ds}|{seed}|{v}", [f"EXTRACT|{arch}|{ds}|{seed}"]))
    j.append((f"HEVAL|{arch}|{ds}|{seed}", [f"HEAD|{arch}|{ds}|{seed}|LG", f"HEAD|{arch}|{ds}|{seed}|NEUTRAL"]))
    if not (arch == "PointNet2_MSG" and seed == 42):
        j.append((f"CLEAN|{arch}|{ds}|{seed}", [f"HEVAL|{arch}|{ds}|{seed}"]))
    return j


def build_queue():
    q = [("AUDIT", [])]
    for ds in DATASETS_:
        for sp in ("validation", "heldout", "train"):
            q.append((f"GEOM|{ds}|{sp}", ["AUDIT"]))
    # PointNet++ seed 42 first (verifies the extraction against the historical caches; needed by 11A head latency)
    for ds in DATASETS_:
        q += combo_jobs("PointNet2_MSG", ds, 42)
    q.append(("LAT|head", [f"EXTRACT|PointNet2_MSG|{ds}|42" for ds in DATASETS_]))
    for arch in ARCHS[1:]:
        for ds in DATASETS_:
            q += combo_jobs(arch, ds, 42)
    for ds in DATASETS_:
        for k in KINDS:
            q.append((f"ROB|{ds}|{k}", ["AUDIT"]))
    q.append(("LAT|fixed", ["LAT|head"]))
    q.append(("LAT|e2e_warm", ["LAT|head"]))
    q.append(("LAT|e2e_cold", ["LAT|head"]))
    for arch in ARCHS:
        q.append((f"SMOKE_TRAIN|{arch}", ["AUDIT"]))
    for seed in NEW_SEEDS:
        for arch in ARCHS:
            for ds in DATASETS_:
                q += combo_jobs(arch, ds, seed)
    q.append(("REPORT", []))      # always runs last (no hard dependencies: reports partial results)
    return q


class Controller:
    def __init__(self):
        LOG11.mkdir(parents=True, exist_ok=True)
        JOBLOG.mkdir(parents=True, exist_ok=True)
        self.queue = build_queue()
        self.deps = dict(self.queue)
        st = load_json(STATE, {})
        jobs = st.get("jobs", {})
        for jid, _ in self.queue:
            jobs.setdefault(jid, {"status": "PENDING", "attempts": 0, "exit_codes": []})
            if jobs[jid]["status"] == "RUNNING":
                jobs[jid]["status"] = "PENDING"
                jobs[jid].setdefault("notes", []).append(f"{now()} found RUNNING at controller start -> re-run")
            if jobs[jid]["status"] == "BLOCKED":
                jobs[jid]["status"] = "PENDING"    # re-evaluated below
        self.s = {"stage": "stage11", "controller_pid": os.getpid(), "started": st.get("started", now()),
                  "restarted": now(), "jobs": jobs, "order": [j for j, _ in self.queue]}
        self.save()

    def save(self):
        self.s["updated"] = now()
        c = {}
        for j in self.s["jobs"].values():
            c[j["status"]] = c.get(j["status"], 0) + 1
        self.s["counts"] = c
        save_json(STATE, self.s)
        try:
            save_json(R11 / "manifests/STATE.json", self.s)
        except Exception:
            pass

    def log(self, msg):
        line = f"{now()} [controller] {msg}"
        print(line, flush=True)
        with open(LOG11 / "CONTROLLER.log", "a") as f:
            f.write(line + "\n")

    def ok(self, jid):
        return self.s["jobs"][jid]["status"] in ("COMPLETED", "SKIPPED_VALID_EXISTING")

    def dead(self, jid):
        return self.s["jobs"][jid]["status"] in ("FAILED", "BLOCKED")

    def runnable(self):
        out = []
        for jid, deps in self.queue:
            st = self.s["jobs"][jid]
            if st["status"] != "PENDING":
                continue
            if jid == "REPORT":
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
        free = shutil.disk_usage(str(OUT11.parent)).free / 2 ** 30
        return free >= MIN_FREE_GB, f"free {free:.0f} GB"

    def admit_memory_aware(self, jid, req, snap):
        """Memory-aware admission: free VRAM >= requirement in two snapshots ADMIT_GAP_S apart."""
        free = snap["mem_total_mib"] - snap["mem_used_mib"]
        if free < req["required_free_mib"]:
            return None, free
        time.sleep(ADMIT_GAP_S)
        snap2 = gpu_snapshot()
        if snap2.get("error"):
            return None, free
        free2 = snap2["mem_total_mib"] - snap2["mem_used_mib"]
        if free2 < req["required_free_mib"]:
            return None, free2
        snap2["admission"] = {"policy": "memory_aware", "free_mib": [free, free2], **req}
        self.log(f"memory-aware admission {jid}: free {free:.0f}/{free2:.0f} MiB >= required "
                 f"{req['required_free_mib']} MiB (foreign {snap2['foreign_mem_mib']:.0f} MiB, "
                 f"util {snap2['util_percent']:.0f} %)")
        return snap2, free2

    def wait_gpu(self, jid):
        t0 = time.time()
        req = vram_requirement(jid) if GPU_POLICY == "memory_aware" else None
        while True:
            snap = gpu_snapshot()
            if snap.get("error") or snap.get("foreign_mem_mib", 0) <= FOREIGN_MAX_MIB:
                if not snap.get("error"):
                    snap["admission"] = {"policy": "legacy", "foreign_max_mib": FOREIGN_MAX_MIB}
                return snap
            if req is not None:
                adm, free = self.admit_memory_aware(jid, req, snap)
                if adm is not None:
                    return adm
                self.s["gpu_waiting"] = {"job": jid, "since": now(), "snapshot": snap, "requirement": req}
                self.save()
                self.log(f"GPU memory insufficient (free {free:.0f} MiB < required {req['required_free_mib']} MiB, "
                         f"foreign {snap['foreign_mem_mib']:.0f} MiB); waiting before {jid}")
                time.sleep(POLL_S)
                if time.time() - t0 > 48 * 3600:
                    return None
                continue
            self.s["gpu_waiting"] = {"job": jid, "since": now(), "snapshot": snap}
            self.save()
            self.log(f"GPU busy (foreign {snap['foreign_mem_mib']:.0f} MiB); waiting before {jid}")
            time.sleep(POLL_S)
            if time.time() - t0 > 48 * 3600:
                return None

    def gpu_idle(self):
        a = gpu_snapshot()
        time.sleep(20)
        b = gpu_snapshot()
        return a.get("foreign_compute_apps", 1) == 0 and b.get("foreign_compute_apps", 1) == 0, [a, b]

    def python_for(self, jid):
        return sys.executable

    def run_job(self, jid, contended=False):
        st = self.s["jobs"][jid]
        ok, msg = self.storage_ok()
        if not ok:
            self.log(f"storage check failed ({msg}); {jid} stays PENDING")
            return False
        snap = None
        if not jid.startswith(CPU_JOBS):
            snap = self.wait_gpu(jid)
            if snap is None:
                st["status"] = "BLOCKED"
                st["blocked_by"] = ["GPU wait timeout (48 h)"]
                self.save()
                return True
        self.s.pop("gpu_waiting", None)
        if snap and snap.get("admission", {}).get("policy") == "memory_aware":
            st["runtime_note"] = ("started under memory-aware admission while foreign GPU processes were running; "
                                  "its duration is not an isolated runtime benchmark")
        st.update(status="RUNNING", started=now(), attempts=st["attempts"] + 1, gpu_at_start=snap,
                  log=str((JOBLOG / (jid.replace("|", "__") + ".log")).relative_to(PROJECT_ROOT)))
        if contended:
            st["latency_contention"] = "run while foreign GPU compute processes were present (recorded per row)"
        self.s["current"] = jid
        self.save()
        self.log(f"start {jid} (attempt {st['attempts']})")
        t0 = time.time()
        with open(PROJECT_ROOT / st["log"], "a") as f:
            proc = subprocess.Popen([self.python_for(jid), "-u", "-m", "src.stage11.jobs", jid], stdout=f,
                                    stderr=subprocess.STDOUT, cwd=str(PROJECT_ROOT))
            sample = GPU_POLICY == "memory_aware" and not jid.startswith(CPU_JOBS) and not jid.startswith("LAT|")
            peak_job, peak_total = 0.0, 0.0
            while True:
                try:
                    rc = proc.wait(timeout=15 if sample else None)
                    break
                except subprocess.TimeoutExpired:
                    g = gpu_snapshot()     # observation only (nvidia-smi process memory, incl. CUDA context)
                    if not g.get("error"):
                        mine = descendants(proc.pid)
                        peak_job = max(peak_job, sum(a["used_mib"] for a in g["compute_apps"] if a["pid"] in mine))
                        peak_total = max(peak_total, g["mem_used_mib"])
            if sample:
                st["observed_vram_mib"] = {"job_process_peak": peak_job, "gpu_total_used_peak": peak_total,
                                           "sampling": "nvidia-smi every 15 s (may miss short spikes)"}
        st["exit_codes"].append(rc)
        st["seconds"] = st.get("seconds", 0) + time.time() - t0
        st["finished"] = now()
        if rc == 0:
            st["status"] = "COMPLETED"
        elif rc == 10:
            st["status"] = "SKIPPED_VALID_EXISTING"
        elif rc in RETRY_CODES and st["attempts"] <= MAX_RETRIES:
            st["status"] = "PENDING"
            st.setdefault("notes", []).append(f"{now()} exit {rc} -> retry")
        else:
            st["status"] = "FAILED"
            st["failure"] = f"exit code {rc}; see {st['log']}"
        self.s["current"] = None
        self.save()
        self.log(f"end {jid}: {st['status']} (rc {rc}, {time.time() - t0:.0f}s)")
        return True

    def loop(self):
        self.log(f"controller start pid {os.getpid()}; {len(self.queue)} jobs")
        deferred_rounds = 0
        last_idle_check = 0.0
        while True:
            r = self.runnable()
            if not r:
                break
            lat = [j for j in r if j.startswith("LAT|")]
            other = [j for j in r if not j.startswith("LAT|")]
            if lat:
                if other and time.time() - last_idle_check < 600:
                    self.run_job(other[0])
                    continue
                last_idle_check = time.time()
                idle, snaps = self.gpu_idle()
                if idle:
                    self.run_job(lat[0])
                    continue
                if other:
                    deferred_rounds += 1
                    if deferred_rounds % 20 == 1:
                        self.log(f"latency job {lat[0]} deferred (GPU shared by {snaps[-1].get('foreign_compute_apps')} "
                                 f"foreign process(es)); continuing with other work")
                    self.run_job(other[0])
                    continue
                self.run_job(lat[0], contended=True)
                continue
            if not self.run_job(other[0]):
                time.sleep(POLL_S)
        # final report (partial or complete)
        st = self.s["jobs"]["REPORT"]
        st["status"] = "PENDING"
        self.run_job("REPORT")
        self.log(f"queue finished: {self.s['counts']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        st = load_json(STATE, {})
        for jid, _ in build_queue():
            j = st.get("jobs", {}).get(jid, {})
            print(f"{j.get('status', 'PENDING'):24s} {jid}")
        print(st.get("counts"))
        return
    import fcntl
    lock = open(LOG11 / ".controller.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another Stage 11 controller is running", file=sys.stderr)
        sys.exit(1)
    Controller().loop()


if __name__ == "__main__":
    LOG11.mkdir(parents=True, exist_ok=True)
    main()
