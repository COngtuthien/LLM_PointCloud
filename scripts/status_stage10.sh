#!/bin/bash
# Stage 10 evaluation status (read-only).  From Windows:  ssh ${SSH_HOST:-<SSH_HOST>} "bash ${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}/scripts/status_stage10.sh"
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
cd "$R" || exit 1
S=results/stage10/EVALUATION_STATUS.json
echo "tmux: $(tmux has-session -t ${TMUX_SESSION:-lidar_Stage10} 2>/dev/null && echo present || echo absent);  controller running: $(pgrep -u "$(id -u)" -f 'm src.stage10.controller' >/dev/null && echo yes || echo no)"
python3 - "$S" <<'EOF'
import json, sys
try:
    s = json.load(open(sys.argv[1]))
except Exception as e:
    print("no status yet", e); sys.exit()
print("final_status:", s.get("final_status"), "| updated:", s.get("updated"), "| heartbeat:", s.get("heartbeat"), "| gpu_wait:", s.get("gpu_wait"))
for k, v in sorted(s.get("steps", {}).items()):
    print(f"  {k}: {v['status']:8s} {v['detail'][:150]}")
jobs = s.get("jobs", {})
print(f"jobs: {sum(j.get('status')=='COMPLETED' for j in jobs.values())}/{s.get('jobs_total')} completed")
for k, j in jobs.items():
    print(f"  {k:52s} {j.get('status'):10s} val {j.get('validation_mIoU', float('nan')):.4f} held {j.get('heldout_mIoU', float('nan')):.4f} {j.get('reproduction','')} {j.get('error','')[:80]}")
EOF
tail -n 4 research_logs/stage10/CONTROLLER.log 2>/dev/null
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
