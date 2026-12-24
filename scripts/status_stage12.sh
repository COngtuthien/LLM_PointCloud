#!/bin/bash
# Stage 12 status: phase, counts, current job and epoch, estimated remaining time, failures, GPU.
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$PROJECT_ROOT" || exit 1
PYTHONPATH=$PROJECT_ROOT environments/stage09-ptv3/bin/python - <<'PY'
import json, datetime, glob, os
from src.stage12.jobs import build_jobs
s = json.load(open("research_logs/stage12/STATE.json")); h = json.load(open("research_logs/stage12/HEARTBEAT.json"))
J, jobs = s["jobs"], build_jobs()
print("phase", s["phase"], "| counts", s["counts"], "| updated", s["updated"])
print("controller pid", s["controller_pid"], "alive" if os.path.exists(f"/proc/{s['controller_pid']}") else "NOT RUNNING",
      "| heartbeat", h["time"], "| current", h["current"])
cur = h["current"] or ""
if cur.startswith("TRAIN|"):
    _, c, ds, sd = cur.split("|"); p = f"outputs/stage12/heads/{ds}/seed{sd}/{c}/status.json"
    if os.path.exists(p):
        t = json.load(open(p)); print("  epoch", t.get("epoch"), "/", t.get("max_epochs"), "best", t.get("best_val_mIoU"), "@", t.get("best_epoch"))
def kind(j): return j["id"].split("|")[0] + (j["id"].split("|")[2] if j["id"].startswith("TRAIN") else "")
obs = {}
for j in jobs:
    if J[j["id"]]["status"] == "COMPLETED": obs.setdefault(kind(j), []).append(J[j["id"]].get("seconds", 0) / 60)
left = sum((sum(obs[kind(j)]) / len(obs[kind(j)]) if kind(j) in obs else j["est_minutes"]) for j in jobs if J[j["id"]]["status"] in ("PENDING", "RUNNING"))
print(f"estimated remaining {left / 60:.1f} h -> {(datetime.datetime.now() + datetime.timedelta(minutes=left)):%Y-%m-%d %H:%M}")
if s.get("gpu_waiting"): print("GPU waiting:", s["gpu_waiting"])
for k, v in J.items():
    if v["status"] in ("FAILED", "BLOCKED"): print(" ", v["status"], k, v.get("failure") or v.get("blocked_by"))
PY
tail -n 5 research_logs/stage12/CONTROLLER.log
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.free --format=csv,noheader
