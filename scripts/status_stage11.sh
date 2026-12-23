#!/bin/bash
# Stage 11 status: queue counts, current job, last controller lines, GPU.
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$PROJECT_ROOT" || exit 1
python3 - <<'PY'
import json
s = json.load(open("research_logs/stage11/STATE.json"))
print("updated", s.get("updated"), "| current", s.get("current"), "| counts", s.get("counts"))
if s.get("gpu_waiting"): print("GPU waiting:", s["gpu_waiting"].get("job"), s["gpu_waiting"].get("since"))
for j in s["order"]:
    st = s["jobs"][j]
    if st["status"] in ("RUNNING", "FAILED", "BLOCKED"):
        print(f"  {st['status']:10s} {j} {st.get('failure', '') or st.get('blocked_by', '')}")
PY
tail -n 5 research_logs/stage11/CONTROLLER.log
tmux ls 2>/dev/null | grep Stage11
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
