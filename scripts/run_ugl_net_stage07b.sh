#!/bin/bash
# Stage 07B (Dynamic LG-CPAR) — detached controller. No API: the key is removed from every environment.
#   start [--until SXX] : creates tmux session ${TMUX_SESSION:-lidar_Stage07B} running the controller (refuses duplicates)
#   inner [--until SXX] : what runs inside tmux
#   until SXX           : run the controller in the foreground up to step SXX
#   tests [args]        : Stage 07B tests (no key, no GPU)
set -u
set +x
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
SESSION=${TMUX_SESSION:-lidar_Stage07B}
cd "$R" || exit 1
source scripts/env_vars.sh
mkdir -p research_logs/ugl_net_stage07b
mode="${1:-start}"; shift || true
running() { pgrep -u "$(id -u)" -f "m src.ugl_net.stage07b" >/dev/null; }
case "$mode" in
  start)
    if ! mountpoint -q ${STORAGE_MOUNT:-<STORAGE_MOUNT>}; then echo "HDD not mounted"; exit 1; fi
    if running; then echo "Stage 07B controller already running"; exit 0; fi
    if tmux has-session -t "$SESSION" 2>/dev/null; then tmux kill-session -t "$SESSION"; fi   # our own idle session
    tmux new-session -d -s "$SESSION" "TMUX_SESSION_NAME=$SESSION bash $R/scripts/run_ugl_net_stage07b.sh inner $*"
    sleep 3; tmux ls | grep "$SESSION" && echo "started $SESSION"
    ;;
  inner)
    env -u OPENAI_API_KEY -u UGL_ALLOW_PAID_API UGL_OPENAI_KEY_FILE=/nonexistent "$ENV_PREFIX/bin/python" -W ignore \
      -m src.ugl_net.stage07b "$@" 2>&1 | tee -a research_logs/ugl_net_stage07b/stdout.log
    echo "Stage 07B controller exited. This window stays open for inspection; type exit to close."
    exec bash
    ;;
  until)
    if running; then echo "controller already running"; exit 1; fi
    env -u OPENAI_API_KEY -u UGL_ALLOW_PAID_API UGL_OPENAI_KEY_FILE=/nonexistent "$ENV_PREFIX/bin/python" -W ignore \
      -m src.ugl_net.stage07b --until "$1" 2>&1 | tee -a research_logs/ugl_net_stage07b/stdout.log
    ;;
  tests)
    if [ $# -eq 0 ]; then set -- --only test_dynamic_modulation test_dynamic_model test_dynamic_gradients \
      test_dynamic_adaptive_training; fi
    env -u OPENAI_API_KEY -u UGL_ALLOW_PAID_API UGL_OPENAI_KEY_FILE=/nonexistent CUDA_VISIBLE_DEVICES= \
      "$ENV_PREFIX/bin/python" -W ignore -m tests.ugl_net.run_tests "$@"
    ;;
  *) echo "usage: $0 [start|inner|until SXX|tests]"; exit 2;;
esac
