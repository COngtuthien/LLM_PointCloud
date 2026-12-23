#!/bin/bash
# Stage 06/07 (GPT-6.1 Terra offline teacher, E3, E2-Smooth) — detached sequential controller.
#   start [steps...]   : creates tmux session ${TMUX_SESSION:-lidar_Stage06_07} running the controller
#   inner [steps...]   : what runs inside tmux
#   mock               : SYNTHETIC end-to-end dry run of S06-S11 (no network, no key, no cost)
# Paid teacher requests happen ONLY if (a) configs/ugl_net/teacher_authorization.yaml authorises the dataset and
# confirms a private execution context, and (b) UGL_ALLOW_PAID_API=1 is exported by the operator before `start`.
# The API key is never passed on a command line, never put in the tmux environment and never logged: the
# controller reads the key file privately inside the Python process (src/ugl_net/llm_teacher/openai_client.py).
set -u
set +x
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
SESSION=${TMUX_SESSION:-lidar_Stage06_07}
cd "$R" || exit 1
source scripts/env_vars.sh
mkdir -p research_logs/ugl_net_stage06_07
mode="${1:-start}"; shift || true
case "$mode" in
  start)
    if ! mountpoint -q ${STORAGE_MOUNT:-<STORAGE_MOUNT>}; then echo "HDD not mounted"; exit 1; fi
    if tmux has-session -t "$SESSION" 2>/dev/null; then
      if pgrep -f "src.ugl_net.stage06_07" >/dev/null; then echo "Stage 06/07 already running"; exit 0; fi
      tmux kill-session -t "$SESSION"   # our own idle session from a previous run
    fi
    envopt=()
    if [ "${UGL_ALLOW_PAID_API:-0}" = "1" ]; then envopt=(-e UGL_ALLOW_PAID_API=1); fi
    tmux new-session -d "${envopt[@]}" -s "$SESSION" "bash $R/scripts/run_ugl_net_stage06_07.sh inner $*"
    sleep 2; tmux ls | grep "$SESSION" && echo "started $SESSION"
    ;;
  inner)
    unset OPENAI_API_KEY
    "$ENV_PREFIX/bin/python" -W ignore -m src.ugl_net.stage06_07 ${1:+--steps "$@"} 2>&1 | tee -a research_logs/ugl_net_stage06_07/stdout.log
    echo "Stage 06/07 controller exited. This window stays open for inspection; type exit to close."
    exec bash
    ;;
  mock)
    env -u OPENAI_API_KEY -u UGL_ALLOW_PAID_API UGL_OPENAI_KEY_FILE=/nonexistent \
      "$ENV_PREFIX/bin/python" -W ignore -m src.ugl_net.stage06_07 --mock-dry-run
    ;;
  *) echo "usage: $0 [start|inner|mock] [steps...]"; exit 2;;
esac
