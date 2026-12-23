#!/bin/bash
# Stage 09 (PTv3 / LitePT baselines, TRAINING ONLY) - detached controller on the GPU server.
#   start   : create tmux session ${TMUX_SESSION:-lidar_Stage09} running the controller (refuses duplicates)
#   inner   : what runs inside tmux (environment activated explicitly; stdout/stderr persisted)
#   smoke R : preflight smoke test for run R (outputs/stage09/preflight/R)
#   tests   : Stage 09 unit tests
set -u
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
SESSION=${TMUX_SESSION:-lidar_Stage09}
cd "$R" || exit 1
source scripts/stage09_env.sh
mkdir -p research_logs/stage09 results/stage09 outputs/stage09
mode="${1:-start}"; shift || true
running() { pgrep -u "$(id -u)" -f "m src.stage09.controller" >/dev/null; }
case "$mode" in
  start)
    if ! mountpoint -q ${STORAGE_MOUNT:-<STORAGE_MOUNT>}; then echo "HDD not mounted"; exit 1; fi
    if running; then echo "Stage 09 controller already running - not starting a duplicate"; exit 0; fi
    if tmux has-session -t "$SESSION" 2>/dev/null; then tmux kill-session -t "$SESSION"; fi   # our own idle session only
    tmux new-session -d -s "$SESSION" -c "$R" "bash $R/scripts/run_stage09.sh inner"
    sleep 5
    if tmux has-session -t "$SESSION" 2>/dev/null && running; then echo "started $SESSION"; else echo "start FAILED"; exit 1; fi
    ;;
  inner)
    echo "===== $(date -Iseconds) Stage 09 controller (host $(hostname -s)) =====" >> research_logs/stage09/controller_stdout.log
    env -u OPENAI_API_KEY "$S09_PY" -u -W ignore::FutureWarning -m src.stage09.controller "$@" 2>&1 \
      | tee -a research_logs/stage09/controller_stdout.log
    echo "Stage 09 controller exited ($(date -Iseconds)). This window stays open for inspection; type exit to close."
    exec bash
    ;;
  smoke)
    "$S09_PY" -m src.stage09.train --run "$1" --smoke
    ;;
  tests)
    "$S09_PY" -m pytest -q tests/test_stage09.py "$@"
    ;;
  *) echo "usage: $0 [start|inner|smoke RUN|tests]"; exit 2;;
esac
