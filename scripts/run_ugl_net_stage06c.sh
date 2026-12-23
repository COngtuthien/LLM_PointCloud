#!/bin/bash
# Stage 06C (exploratory teacher-complementarity analysis) — detached, CPU only, no API, no training.
#   start : creates tmux session ${TMUX_SESSION:-lidar_Stage06C} running the controller
#   inner : what runs inside tmux
#   tests : runs the Stage 06C tests
# No credential is read: OPENAI_API_KEY is unset and UGL_OPENAI_KEY_FILE points nowhere; CUDA is hidden.
set -u
set +x
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
SESSION=${TMUX_SESSION:-lidar_Stage06C}
cd "$R" || exit 1
source scripts/env_vars.sh
mkdir -p research_logs/ugl_net_stage06c
mode="${1:-start}"; shift || true
case "$mode" in
  start)
    if ! mountpoint -q ${STORAGE_MOUNT:-<STORAGE_MOUNT>}; then echo "HDD not mounted"; exit 1; fi
    if tmux has-session -t "$SESSION" 2>/dev/null; then
      if pgrep -f "src.ugl_net.stage06c" >/dev/null; then echo "Stage 06C already running"; exit 0; fi
      tmux kill-session -t "$SESSION"   # our own idle session from a previous run
    fi
    tmux new-session -d -s "$SESSION" "bash $R/scripts/run_ugl_net_stage06c.sh inner"
    sleep 2; tmux ls | grep "$SESSION" && echo "started $SESSION"
    ;;
  inner)
    env -u OPENAI_API_KEY -u UGL_ALLOW_PAID_API UGL_OPENAI_KEY_FILE=/nonexistent CUDA_VISIBLE_DEVICES= \
      nice -n 10 "$ENV_PREFIX/bin/python" -W ignore -m src.ugl_net.stage06c 2>&1 | tee -a research_logs/ugl_net_stage06c/stdout.log
    echo "Stage 06C controller exited. This window stays open for inspection; type exit to close."
    exec bash
    ;;
  tests)
    if [ $# -eq 0 ]; then set -- --only test_stage06c; fi
    env -u OPENAI_API_KEY -u UGL_ALLOW_PAID_API UGL_OPENAI_KEY_FILE=/nonexistent CUDA_VISIBLE_DEVICES= \
      "$ENV_PREFIX/bin/python" -m tests.ugl_net.run_tests "$@"
    ;;
  *) echo "usage: $0 [start|inner|tests]"; exit 2;;
esac
