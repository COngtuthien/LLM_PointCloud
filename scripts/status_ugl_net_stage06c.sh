#!/bin/bash
# Stage 06C status (read-only; never reads credentials).
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
cd "$R" || exit 1
L=research_logs/ugl_net_stage06c
echo "== tmux"; tmux ls 2>/dev/null | grep ${TMUX_SESSION:-lidar_Stage06C} || echo "no session"
echo "== process"; pgrep -af "src.ugl_net.stage06c" | grep -v pgrep || echo "not running"
echo "== heartbeat"; cat $L/HEARTBEAT.json 2>/dev/null; echo
echo "== status"; cat $L/EXECUTION_STATUS.json 2>/dev/null | head -c 1500; echo
echo "== recent log"; tail -12 $L/STAGE06C_EXECUTION.log 2>/dev/null
