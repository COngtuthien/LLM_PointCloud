#!/bin/bash
# Safely (re)start the Stage 09 controller after an interruption (server reboot, crash, halted on storage).
# Refuses to start a duplicate: if a controller or a Stage 09 trainer is alive it only reports the state.
# Completed runs are skipped, incomplete runs resume from their last.pth, FAILED runs stay FAILED.
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
cd "$R" || exit 1
if pgrep -u "$(id -u)" -f "m src.stage09.controller" >/dev/null; then
  echo "Stage 09 controller is already running - nothing to do."; bash scripts/status_stage09.sh; exit 0; fi
if pgrep -u "$(id -u)" -f "m src.stage09.train --run" >/dev/null; then
  echo "A Stage 09 trainer is alive without its controller - not starting a duplicate. Inspect with: pgrep -af src.stage09.train"; exit 1; fi
bash scripts/run_stage09.sh start
sleep 20
bash scripts/status_stage09.sh
