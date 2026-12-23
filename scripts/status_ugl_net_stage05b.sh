#!/bin/bash
# Stage 05B status (safe to run any time; read-only).
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
cd "$R" || exit 1
echo "== tmux"; tmux ls 2>/dev/null | grep ${TMUX_SESSION:-lidar_Stage05B} || echo "no session"
echo "== process"; pgrep -af "src.ugl_net.stage05b" | grep -v pgrep || echo "not running"
L=research_logs/ugl_net_stage05b
echo "== heartbeat"; cat $L/HEARTBEAT.json 2>/dev/null; echo
echo "== status"; cat $L/STATUS.json 2>/dev/null; echo
echo "== GPU"; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "== recent log"; tail -15 $L/MASTER_STAGE05B.log 2>/dev/null
