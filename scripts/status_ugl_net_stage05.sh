#!/bin/bash
# Lightweight Stage 05 status (read-only).  Usage on the server:  bash scripts/status_ugl_net_stage05.sh
# From Windows:  ssh ${SSH_HOST:-<SSH_HOST>} "bash ${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}/scripts/status_ugl_net_stage05.sh"
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
SESSION=${TMUX_SESSION:-lidar_Stage05}
cd "$R" || exit 1
L=research_logs/ugl_net_stage05
echo "== tmux"; tmux ls 2>/dev/null | grep "$SESSION" || echo "session $SESSION NOT running"
echo "== queue process"; pgrep -af "src.ugl_net.run_queue" | grep -v pgrep || echo "no queue process"
echo "== trainer process"; pgrep -af "src.ugl_net.trainer" | grep -v pgrep || echo "no trainer process"
"$R/environments/lidar-pt24/bin/python" - <<'EOF'
import json, time, datetime, csv, os
L = "research_logs/ugl_net_stage05"
def j(p):
    try: return json.load(open(p))
    except Exception: return None
hb = j(f"{L}/HEARTBEAT.json")
if hb:
    age = time.time() - hb.get("epoch_s", 0)
    print(f"== heartbeat {hb['time']} ({age:.0f}s ago){'  <-- STALE' if age > 300 else ''}; stage {hb['stage']}; active {hb['active']}")
s = j(f"{L}/TRAINING_STATUS.json")
if s:
    print(f"== stage: {s['stage_status']} | {s.get('detail','')}")
    print(f"== runs: {s['n_completed']}/12 completed, {s['n_pending']} pending, {s['n_failed']} failed/blocked")
    a = s.get("active")
    if a:
        print(f"   active {a['run']}: epoch {a['epoch']}/{a['current_max_epoch']} val mIoU {a['current_val_mIoU']} "
              f"best {a['best_val_mIoU']}@{a['best_epoch']} ES counter {a['early_stopping_counter']} ext {a['extension_status']} "
              f"train {a['elapsed_training_seconds'] or 0:.0f}s")
    w = s.get("workload_estimate")
    if w:
        print(f"   remaining (from observed epoch times): {w['remaining_runs']} runs, "
              f"{w['remaining_hours_min_50_epochs']:.1f}-{w['remaining_hours_max_200_epochs']:.1f} h training "
              f"(50-200 epochs/run){'' if w['complete_estimate'] else ' [partial: not all datasets observed yet]'}")
r = j(f"{L}/EXPERIMENT_REGISTRY.json")
if r:
    print("== registry")
    for x in r["runs"]:
        print(f"   {x['name']:32s} {x['status']:22s} best_ep {str(x.get('best_epoch','')):>4s} mIoU {x.get('primary_mIoU') or ''}")
for p in ["outputs/ugl_net/feature_cache", "outputs/ugl_net/context_cache"]:
    if os.path.isdir(p):
        for ds in sorted(os.listdir(p)):
            if os.path.isdir(f"{p}/{ds}"):
                st = {sp: ("complete" if (j(f"{p}/{ds}/{sp}/manifest.json") or {}).get("complete") else "missing/partial")
                      for sp in ("train", "validation")}
                print(f"== {os.path.basename(p)} {ds}: {st}")
EOF
echo "== GPU"; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "== recent log"; tail -n 12 $L/MASTER_TRAINING.log 2>/dev/null
ACT=$(ls -t outputs/ugl_net/E*/*/seed*/training.log 2>/dev/null | head -1)
[ -n "$ACT" ] && { echo "== latest run log: $ACT"; tail -n 5 "$ACT"; }
