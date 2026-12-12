#!/bin/bash
# Human-readable queue status (usage: bash <PROJECT_ROOT>/scripts/status_report.sh, e.g. over ssh)
R=${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
python3 - "$R" <<'PY'
import json, sys
R = sys.argv[1]
s = json.load(open(f"{R}/research_logs/TRAINING_STATUS.json"))
print(f"pipeline: {s['pipeline_status']} | heartbeat: {s['last_heartbeat']} | runner pid {s['runner_pid']}")
print(f"completed {s['completed_count']} | failed {s['failed_count']} | remaining {s['remaining_count']}")
c = s.get("current_experiment")
if c:
    print(f"current: {c['dataset']}/{c['model']} [{c['status']}/{c.get('phase')}] epoch {c.get('current_epoch')}/{c.get('max_epochs')} "
          f"train_loss {c.get('latest_train_loss')} val_mIoU {c.get('latest_val_mIoU')} best {c.get('best_val_mIoU')} (exp heartbeat {c.get('experiment_heartbeat')})")
g = s.get("gpu_waiting", {})
if g.get("waiting"):
    print(f"WAITING FOR GPU since {g.get('since')} (max {g.get('max_wait_hours')} h)")
print("run dataset       model          status        best_val_mIoU  epochs  failure")
for e in s["experiments"]:
    b = e.get("best_val_mIoU")
    print(f"{e['run']:>3} {e['dataset']:<13} {e['model']:<14} {e['status']:<13} {('%.4f' % b) if b is not None else '-':<14} {str(e.get('epochs') or '-'):<7} {e.get('failure_reason') or ''}")
PY
