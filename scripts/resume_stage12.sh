#!/bin/bash
# Resume Stage 12 after a reboot or interruption (no-op when the controller is alive). Completed jobs are skipped,
# training continues from last.pth. Add --retry-failed to run FAILED jobs again.
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
S=lidar_Stage12
if ! flock -n "$PROJECT_ROOT/research_logs/stage12/.controller.lock" true; then
  echo "controller already running"; exit 0
fi
if tmux has-session -t "=$S" 2>/dev/null; then
  tmux send-keys -t "=$S:" "bash $PROJECT_ROOT/scripts/run_stage12.sh $*" C-m
else
  tmux new-session -d -s "$S" "bash $PROJECT_ROOT/scripts/run_stage12.sh $*"
fi
sleep 5; bash "$PROJECT_ROOT/scripts/status_stage12.sh"
