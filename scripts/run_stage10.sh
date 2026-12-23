#!/bin/bash
# Stage 10 (evaluation of the Stage 09 PTv3 / LitePT baselines; EVALUATION + REPORTING ONLY) on the GPU server.
#   start      : create tmux session ${TMUX_SESSION:-lidar_Stage10} running the controller (refuses duplicates)
#   inner      : what runs inside tmux (environment activated explicitly; stdout/stderr persisted)
#   inventory  : S00-S01 only (training audit + checkpoint inventory; CPU)
#   smoke      : S00-S02 (inventory + development-validation smoke test; no held-out data)
#   aggregate  : S05 only (re-aggregate completed job results; CPU)
#   report     : Stage 10 tables / figures / workbook / report data (CPU; after evaluation)
set -u
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
SESSION=${TMUX_SESSION:-lidar_Stage10}
cd "$R" || exit 1
source scripts/stage09_env.sh
export TMPDIR=$R/cache/stage10/tmp MPLCONFIGDIR=$R/cache/stage10/mpl
mkdir -p research_logs/stage10 results/stage10 outputs/stage10 "$TMPDIR" "$MPLCONFIGDIR"
mode="${1:-start}"; shift || true
running() { pgrep -u "$(id -u)" -f "m src.stage10.controller" >/dev/null; }
PY="env -u OPENAI_API_KEY $S09_PY -u -W ignore::FutureWarning -W ignore::UserWarning"
case "$mode" in
  start)
    if ! mountpoint -q ${STORAGE_MOUNT:-<STORAGE_MOUNT>}; then echo "HDD not mounted"; exit 1; fi
    if running; then echo "Stage 10 controller already running - not starting a duplicate"; exit 0; fi
    if tmux has-session -t "$SESSION" 2>/dev/null; then tmux kill-session -t "$SESSION"; fi   # our own idle session only
    tmux new-session -d -s "$SESSION" -c "$R" "bash $R/scripts/run_stage10.sh inner"
    sleep 5
    if tmux has-session -t "$SESSION" 2>/dev/null && running; then echo "started $SESSION"; else echo "start FAILED"; exit 1; fi
    ;;
  inner)
    echo "===== $(date -Iseconds) Stage 10 controller (host $(hostname -s)) =====" >> research_logs/stage10/controller_stdout.log
    $PY -m src.stage10.controller "$@" 2>&1 | tee -a research_logs/stage10/controller_stdout.log
    echo "Stage 10 controller exited ($(date -Iseconds)). This window stays open for inspection; type exit to close."
    exec bash
    ;;
  inventory) $PY -m src.stage10.controller --only inventory ;;
  smoke)     $PY -m src.stage10.controller --only smoke ;;
  aggregate) $PY -m src.stage10.controller --only aggregate ;;
  report)    $PY -m src.stage10.reporting "$@" ;;
  *) echo "usage: $0 [start|inner|inventory|smoke|aggregate|report]"; exit 2;;
esac
