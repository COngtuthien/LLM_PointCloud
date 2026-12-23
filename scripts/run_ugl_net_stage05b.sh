#!/bin/bash
# Stage 05B (calibration, diagnostics, teacher readiness) — detached controller, no training.
#   start [steps...] : creates tmux session ${TMUX_SESSION:-lidar_Stage05B} running the controller
#   inner [steps...] : what runs inside tmux
set -u
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
SESSION=${TMUX_SESSION:-lidar_Stage05B}
cd "$R" || exit 1
source scripts/env_vars.sh
mkdir -p research_logs/ugl_net_stage05b
mode="${1:-start}"; shift || true
case "$mode" in
  start)
    if ! mountpoint -q ${STORAGE_MOUNT:-<STORAGE_MOUNT>}; then echo "HDD not mounted"; exit 1; fi
    if tmux has-session -t "$SESSION" 2>/dev/null; then
      if pgrep -f "src.ugl_net.stage05b" >/dev/null; then echo "Stage 05B already running"; exit 0; fi
      tmux kill-session -t "$SESSION"   # our own idle session from a previous run
    fi
    tmux new-session -d -s "$SESSION" "bash $R/scripts/run_ugl_net_stage05b.sh inner $*"
    sleep 2; tmux ls | grep "$SESSION" && echo "started $SESSION"
    ;;
  inner)
    "$ENV_PREFIX/bin/python" -W ignore -m src.ugl_net.stage05b ${1:+--steps "$@"} 2>&1 | tee -a research_logs/ugl_net_stage05b/stdout.log
    echo "Stage 05B controller exited. This window stays open for inspection; type exit to close."
    exec bash
    ;;
  *) echo "usage: $0 [start|inner] [steps...]"; exit 2;;
esac
