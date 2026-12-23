#!/bin/bash
# Stage 09 training status (read-only).  From Windows:  ssh ${SSH_HOST:-<SSH_HOST>} "bash ${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}/scripts/status_stage09.sh"
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
cd "$R" || exit 1
source scripts/stage09_env.sh >/dev/null 2>&1
"$S09_PY" -W ignore -m src.stage09.status
