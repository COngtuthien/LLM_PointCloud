#!/bin/bash
# Stage 07 Revised (LG-CPAR) — detached controller.
#   start [--until SXX] : creates tmux session ${TMUX_SESSION:-lidar_Stage07_Revised} running the controller (refuses duplicates)
#   inner [--until SXX] : what runs inside tmux
#   until SXX           : run the controller in the foreground up to step SXX (used to freeze banks before paid requests)
#   tests [args]        : CPAR tests (no key, no GPU)
# The API key is never passed on a command line or in the environment: the client reads it from the private key file.
# UGL_ALLOW_PAID_API=1 is set only for the controller process; training / test / analysis subprocesses get it removed.
set -u
set +x
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
SESSION=${TMUX_SESSION:-lidar_Stage07_Revised}
cd "$R" || exit 1
source scripts/env_vars.sh
mkdir -p research_logs/ugl_net_stage07_revised
mode="${1:-start}"; shift || true
running() { pgrep -u "$(id -u)" -f "m src.ugl_net.stage07_revised" >/dev/null; }
case "$mode" in
  start)
    if ! mountpoint -q ${STORAGE_MOUNT:-<STORAGE_MOUNT>}; then echo "HDD not mounted"; exit 1; fi
    if running; then echo "Stage 07 Revised controller already running"; exit 0; fi
    if tmux has-session -t "$SESSION" 2>/dev/null; then tmux kill-session -t "$SESSION"; fi   # our own idle session
    tmux new-session -d -s "$SESSION" "TMUX_SESSION_NAME=$SESSION bash $R/scripts/run_ugl_net_stage07_revised.sh inner $*"
    sleep 3; tmux ls | grep "$SESSION" && echo "started $SESSION"
    ;;
  inner)
    env -u OPENAI_API_KEY UGL_ALLOW_PAID_API=1 "$ENV_PREFIX/bin/python" -W ignore -m src.ugl_net.stage07_revised "$@" 2>&1 \
      | tee -a research_logs/ugl_net_stage07_revised/stdout.log
    echo "Stage 07 Revised controller exited. This window stays open for inspection; type exit to close."
    exec bash
    ;;
  until)
    if running; then echo "controller already running"; exit 1; fi
    env -u OPENAI_API_KEY -u UGL_ALLOW_PAID_API "$ENV_PREFIX/bin/python" -W ignore -m src.ugl_net.stage07_revised --until "$1" 2>&1 \
      | tee -a research_logs/ugl_net_stage07_revised/stdout.log
    ;;
  tests)
    if [ $# -eq 0 ]; then set -- --only test_cpar_feature_groups test_cpar_prior_bank test_cpar_modulation test_cpar_model \
      test_cpar_training test_cpar_semantic_generation; fi
    env -u OPENAI_API_KEY -u UGL_ALLOW_PAID_API UGL_OPENAI_KEY_FILE=/nonexistent CUDA_VISIBLE_DEVICES= \
      "$ENV_PREFIX/bin/python" -W ignore -m tests.ugl_net.run_tests "$@"
    ;;
  *) echo "usage: $0 [start|inner|until SXX|tests]"; exit 2;;
esac
