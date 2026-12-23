#!/bin/bash
# Stage 08 (comprehensive held-out evaluation, EVALUATION ONLY) — detached controller.
# No API: the key variables are removed from every environment and the controller blocks non-local sockets.
#   start [--until SXX] : create tmux session ${TMUX_SESSION:-lidar_Stage08} running the controller (refuses duplicates)
#   inner [args]        : what runs inside tmux
#   until SXX           : run the controller in the foreground up to step SXX
#   tests [args]        : Stage 08 tests (no key, no GPU)
set -u
set +x
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
SESSION=${TMUX_SESSION:-lidar_Stage08}
cd "$R" || exit 1
source scripts/env_vars.sh
mkdir -p research_logs/stage08
mode="${1:-start}"; shift || true
running() { pgrep -u "$(id -u)" -f "m src.stage08.controller" >/dev/null; }
case "$mode" in
  start)
    if ! mountpoint -q ${STORAGE_MOUNT:-<STORAGE_MOUNT>}; then echo "HDD not mounted"; exit 1; fi
    if running; then echo "Stage 08 controller already running"; exit 0; fi
    if tmux has-session -t "$SESSION" 2>/dev/null; then tmux kill-session -t "$SESSION"; fi   # our own idle session only
    tmux new-session -d -s "$SESSION" "TMUX_SESSION_NAME=$SESSION bash $R/scripts/run_stage08.sh inner $*"
    sleep 3; tmux ls | grep "$SESSION" && echo "started $SESSION"
    ;;
  inner)
    env -u OPENAI_API_KEY -u UGL_ALLOW_PAID_API UGL_OPENAI_KEY_FILE=/nonexistent "$ENV_PREFIX/bin/python" -W ignore \
      -m src.stage08.controller "$@" 2>&1 | tee -a research_logs/stage08/stdout.log
    echo "Stage 08 controller exited. This window stays open for inspection; type exit to close."
    exec bash
    ;;
  until)
    if running; then echo "controller already running"; exit 1; fi
    env -u OPENAI_API_KEY -u UGL_ALLOW_PAID_API UGL_OPENAI_KEY_FILE=/nonexistent "$ENV_PREFIX/bin/python" -W ignore \
      -m src.stage08.controller --until "$1" 2>&1 | tee -a research_logs/stage08/stdout.log
    ;;
  tests)
    env -u OPENAI_API_KEY -u UGL_ALLOW_PAID_API UGL_OPENAI_KEY_FILE=/nonexistent CUDA_VISIBLE_DEVICES= \
      "$ENV_PREFIX/bin/python" -W ignore -m tests.stage08.run_tests "$@"
    ;;
  *) echo "usage: $0 [start|inner|until SXX|tests]"; exit 2;;
esac
