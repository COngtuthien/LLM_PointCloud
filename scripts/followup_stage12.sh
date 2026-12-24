#!/bin/bash
# Wait until the Stage 12 controller has ended by itself, then run the FAILED jobs once more (and their dependants, REPORT
# and VERIFY). Never stops or signals anything. Start detached:
#   tmux new-session -d -s lidar_Stage12_followup "bash <PROJECT_ROOT>/scripts/followup_stage12.sh"
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$PROJECT_ROOT" || exit 1
L=research_logs/stage12
say() { echo "$(date -Is) [followup] $*" | tee -a $L/FOLLOWUP.log; }
say "waiting for the controller"
until flock -n $L/.controller.lock true && grep -q '"phase": "finished"' $L/STATE.json; do sleep 60; done
if grep -q '"status": "FAILED"' $L/STATE.json; then
  say "controller finished with failed jobs; retrying them once"
  bash scripts/resume_stage12.sh --retry-failed | tee -a $L/FOLLOWUP.log
else
  say "controller finished without failed jobs"
fi
