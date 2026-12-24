#!/bin/bash
# Stage 11F controller launcher. Start detached:
#   tmux new-session -d -s lidar_Stage11F "bash <PROJECT_ROOT>/scripts/run_stage11f.sh"
# Resume after any interruption with the same command (the controller is restart-safe; one controller via flock).
set -u
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$PROJECT_ROOT" || exit 1
source "$PROJECT_ROOT/scripts/env_vars.sh"
if ! mountpoint -q "$LIDAR_STORAGE_MOUNT" || [ "$(findmnt -no UUID "$LIDAR_STORAGE_MOUNT")" != "$LIDAR_STORAGE_UUID" ]; then
  echo "$(date -Is) data disk not mounted / wrong UUID; refusing to start" >&2; exit 4
fi
PY=$PROJECT_ROOT/environments/stage09-ptv3/bin/python
mkdir -p research_logs/stage11f
echo "$(date -Is) [run_stage11f] start pid $$" >> research_logs/stage11f/CONTROLLER.log
"$PY" -u -m src.stage11f.controller "$@"
echo "$(date -Is) [run_stage11f] controller exited rc=$?" >> research_logs/stage11f/CONTROLLER.log
exec bash
