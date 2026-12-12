#!/bin/bash
# Unattended 8-experiment previous-work queue. Launch inside a detached tmux session, e.g.
#   tmux new-session -d -s lidar_baselines "bash <PROJECT_ROOT>/scripts/run_all_baselines.sh"
# Needs no interactive input. Configuration comes from scripts/env_vars.sh (copy of env_vars.example.sh).
set -u
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$PROJECT_ROOT" || exit 1
source "$PROJECT_ROOT/scripts/env_vars.sh"
mkdir -p "$PROJECT_ROOT/research_logs"
LOG=$PROJECT_ROOT/research_logs/MASTER_TRAINING.log

# Optional storage guard: refuse to run (never fall back to the system disk) if the configured data disk is absent.
if [ -n "${LIDAR_STORAGE_MOUNT:-}" ]; then
  if ! mountpoint -q "$LIDAR_STORAGE_MOUNT" || \
     { [ -n "${LIDAR_STORAGE_UUID:-}" ] && [ "$(findmnt -no UUID "$LIDAR_STORAGE_MOUNT")" != "$LIDAR_STORAGE_UUID" ]; }; then
    echo "$(date -Is) [runner] $LIDAR_STORAGE_MOUNT is not the expected data disk; refusing to start" >&2
    exit 4
  fi
fi
if [ ! -x "$ENV_PREFIX/bin/python" ]; then
  echo "$(date -Is) [runner] environment missing: $ENV_PREFIX" | tee -a "$LOG" >&2
  exit 5
fi
echo "$(date -Is) [runner] run_all_baselines.sh start (pid $$)" >> "$LOG"
"$ENV_PREFIX/bin/python" -u -m src.training.run_queue
rc=$?
echo "$(date -Is) [runner] queue exited rc=$rc" >> "$LOG"
echo "Queue finished (rc=$rc). See $PROJECT_ROOT/research_logs/TRAINING_STATUS.json"
# keep the tmux pane open for inspection
exec bash
