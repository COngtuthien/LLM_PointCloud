#!/bin/bash
# Stage 11F status: phase, counts, current job, heartbeat age, deferred timing units, GPU.
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$PROJECT_ROOT" || exit 1
python3 - <<'PY'
import json, time, datetime
s = json.load(open("research_logs/stage11f/STATE.json"))
h = json.load(open("research_logs/stage11f/HEARTBEAT.json"))
print("phase", s.get("phase"), "| updated", s.get("updated"), "| counts", s.get("counts"))
print("heartbeat", h.get("time"), "| current", h.get("current"), "| controller pid", h.get("controller_pid"))
if s.get("gpu_waiting"): print("GPU waiting:", s["gpu_waiting"])
d = [(j, s["jobs"][j].get("deferrals", 0)) for j in s["order"] if s["jobs"][j].get("deferrals")]
print("timing units deferred at least once:", len(d))
for j in s["order"]:
    st = s["jobs"][j]
    if st["status"] in ("RUNNING", "FAILED", "BLOCKED"):
        print(f"  {st['status']:10s} {j} {st.get('failure', '') or st.get('blocked_by', '')}")
PY
tail -n 5 research_logs/stage11f/CONTROLLER.log
tmux ls 2>/dev/null | grep Stage11F
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
