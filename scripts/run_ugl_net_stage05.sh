#!/bin/bash
# Stage 05 (UGL-Net E1/E2, 12 runs) — detached, resumable controller.
#   start : bash scripts/run_ugl_net_stage05.sh start     (creates tmux session ${TMUX_SESSION:-lidar_Stage05})
#   inner : bash scripts/run_ugl_net_stage05.sh inner     (what runs inside tmux; restarts nothing on its own)
# The Python controller (src.ugl_net.run_queue) holds an exclusive lock, so a second launch exits immediately.
# Completed runs are verified and skipped; interrupted runs resume from their last checkpoint.
set -u
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
SESSION=${TMUX_SESSION:-lidar_Stage05}
cd "$R" || exit 1
source scripts/env_vars.sh
mkdir -p research_logs/ugl_net_stage05
case "${1:-start}" in
  start)
    if ! mountpoint -q ${STORAGE_MOUNT:-<STORAGE_MOUNT>}; then echo "HDD not mounted"; exit 1; fi
    if tmux has-session -t "$SESSION" 2>/dev/null; then
      echo "tmux session $SESSION already exists"; tmux ls | grep "$SESSION"; exit 0
    fi
    tmux new-session -d -s "$SESSION" "bash $R/scripts/run_ugl_net_stage05.sh inner"
    sleep 2; tmux ls | grep "$SESSION" && echo "started $SESSION"
    ;;
  inner)
    echo "[$(date -Is)] Stage 05 queue starting (host $(hostname))" >> research_logs/ugl_net_stage05/MASTER_TRAINING.log
    "$ENV_PREFIX/bin/python" -W ignore::UserWarning -m src.ugl_net.run_queue 2>&1 | tee -a research_logs/ugl_net_stage05/queue_stdout.log
    echo "[$(date -Is)] Stage 05 queue process exited" >> research_logs/ugl_net_stage05/MASTER_TRAINING.log
    echo "Queue finished. This tmux window stays open for inspection; type exit to close."
    exec bash
    ;;
  *) echo "usage: $0 [start|inner]"; exit 2;;
esac
