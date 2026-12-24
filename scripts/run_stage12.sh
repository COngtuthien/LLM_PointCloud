#!/bin/bash
# Stage 12 controller launcher (restart-safe, single instance). Start detached:
#   tmux new-session -d -s lidar_Stage12 "bash <PROJECT_ROOT>/scripts/run_stage12.sh"
set -u
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$PROJECT_ROOT" || exit 1
source "$PROJECT_ROOT/scripts/env_vars.sh"
if [ "$(findmnt -no UUID "$LIDAR_STORAGE_MOUNT")" != "$LIDAR_STORAGE_UUID" ]; then
  echo "$(date -Is) data disk not mounted / wrong UUID; refusing to start" >&2; exit 4
fi
mkdir -p research_logs/stage12
"$PROJECT_ROOT/environments/stage09-ptv3/bin/python" -u -m src.stage12.controller "$@"
echo "$(date -Is) [run_stage12] controller exited rc=$?" >> research_logs/stage12/CONTROLLER.log
exec bash
