#!/bin/bash
# Stage 06D (final spatially disjoint teacher pilot) — detached controller.
#   start : creates tmux session ${TMUX_SESSION:-lidar_Stage06D} running the controller (refuses duplicates)
#   inner : what runs inside tmux
#   tests : runs the Stage 06D tests (no key, no GPU)
# The API key is never passed on a command line or in the environment: the client reads it from the private key file.
# UGL_ALLOW_PAID_API=1 is set only for the controller process; training / test subprocesses get it removed.
set -u
set +x
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
SESSION=${TMUX_SESSION:-lidar_Stage06D}
cd "$R" || exit 1
source scripts/env_vars.sh
mkdir -p research_logs/ugl_net_stage06d
mode="${1:-start}"; shift || true
case "$mode" in
  start)
    if ! mountpoint -q ${STORAGE_MOUNT:-<STORAGE_MOUNT>}; then echo "HDD not mounted"; exit 1; fi
    if pgrep -u "$(id -u)" -f "src.ugl_net.stage06d$" >/dev/null || pgrep -u "$(id -u)" -f "m src.ugl_net.stage06d" >/dev/null; then
      echo "Stage 06D controller already running"; exit 0; fi
    if tmux has-session -t "$SESSION" 2>/dev/null; then tmux kill-session -t "$SESSION"; fi   # our own idle session
    tmux new-session -d -s "$SESSION" "bash $R/scripts/run_ugl_net_stage06d.sh inner"
    sleep 2; tmux ls | grep "$SESSION" && echo "started $SESSION"
    ;;
  inner)
    env -u OPENAI_API_KEY UGL_ALLOW_PAID_API=1 "$ENV_PREFIX/bin/python" -W ignore -m src.ugl_net.stage06d 2>&1 \
      | tee -a research_logs/ugl_net_stage06d/stdout.log
    echo "Stage 06D controller exited. This window stays open for inspection; type exit to close."
    exec bash
    ;;
  tests)
    if [ $# -eq 0 ]; then set -- --only test_stage06d_acceptance test_spatial_pilot_partition test_crossfit_label_isolation; fi
    env -u OPENAI_API_KEY -u UGL_ALLOW_PAID_API UGL_OPENAI_KEY_FILE=/nonexistent CUDA_VISIBLE_DEVICES= \
      "$ENV_PREFIX/bin/python" -W ignore -m tests.ugl_net.run_tests "$@"
    ;;
  *) echo "usage: $0 [start|inner|tests]"; exit 2;;
esac
