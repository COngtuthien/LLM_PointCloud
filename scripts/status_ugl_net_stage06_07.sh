#!/bin/bash
# Stage 06/07 status (read-only; never reads or prints credentials).
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
cd "$R" || exit 1
L=research_logs/ugl_net_stage06_07
echo "== tmux"; tmux ls 2>/dev/null | grep ${TMUX_SESSION:-lidar_Stage06_07} || echo "no session"
echo "== process"; pgrep -af "src.ugl_net.stage06_07|src.ugl_net.distillation_trainer" | grep -v pgrep || echo "not running"
echo "== heartbeat"; cat $L/HEARTBEAT.json 2>/dev/null; echo
echo "== status"; python3 -c "import json;s=json.load(open('$L/EXECUTION_STATUS.json'));print(json.dumps({k:s.get(k) for k in ('status','updated','datasets','budget','runs','failed_step')},indent=1))" 2>/dev/null
echo "== GPU"; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "== recent log"; tail -15 $L/MASTER_EXECUTION.log 2>/dev/null
