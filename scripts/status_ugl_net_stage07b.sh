#!/bin/bash
# Stage 07B status (read-only; prints no credential).
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
cd "$R" || exit 1
source scripts/env_vars.sh >/dev/null 2>&1
tmux has-session -t ${TMUX_SESSION:-lidar_Stage07B} 2>/dev/null && echo "tmux session       : ${TMUX_SESSION:-lidar_Stage07B} present" || echo "tmux session       : absent"
"$ENV_PREFIX/bin/python" - <<'PY'
import json, time, glob, os, csv
from pathlib import Path
L = Path("research_logs/ugl_net_stage07b")
ld = lambda p, d=None: json.load(open(p)) if Path(p).exists() else d
s = ld(L / "EXECUTION_STATUS.json", {}); hb = ld(L / "HEARTBEAT.json", {})
alive = os.system("pgrep -f 'm src.ugl_net.stage07b' >/dev/null") == 0
reg = ld(L / "EXPERIMENT_REGISTRY.json", {})
done = sum(v.get("status") == "COMPLETED" for v in reg.values())
print(f"controller running : {alive} (pid {s.get('controller_pid')})")
print(f"current step       : {s.get('current_step')}  final status: {s.get('final_status')}  outcome: {s.get('outcome')}")
print(f"completed runs     : {done}/18   API cost Stage 07B: USD {s.get('api_spend_usd', 0.0):.2f}")
print(f"dataset / run      : {hb.get('dataset')} / {hb.get('run')}")
for k, v in sorted(reg.items()):
    print(f"  {k:40s} {v.get('status'):10s} ep {v.get('epochs')} upd {v.get('updates')} best ep {v.get('best_epoch')} mIoU {v.get('val_mIoU')} stop {v.get('stop_reason')}")
for e in ("E5_Dynamic", "E6_Dynamic_Rule", "E6_Dynamic_LG"):
    for f in sorted(glob.glob(f"outputs/ugl_net/{e}/*/seed*/status.json")):
        st = json.load(open(f))
        if st.get("status") != "COMPLETED":
            d = Path(f).parent; h = d / "training_history.csv"; lr = es = None
            if h.exists():
                rows = list(csv.DictReader(open(h)))
                if rows: lr = rows[-1].get("lr")
            es = st.get("early_stopping_counter")
            cks = sorted(p.name for p in (d / "checkpoints").glob("*.pth")) if (d / "checkpoints").exists() else []
            print(f"  running {e}/{d.parent.name}/{d.name}: {st.get('status')} epoch {st.get('epoch')} updates {st.get('optimizer_updates')} "
                  f"best {st.get('best_val_mIoU')} @ {st.get('best_epoch')} ES counter {es} LR {lr} extension {st.get('extended')} ckpts {cks}")
if hb:
    print(f"heartbeat          : {hb.get('time')} ({time.time() - hb.get('epoch_s', 0):.0f} s ago) {hb.get('step')} {hb.get('detail')}")
for k, v in sorted(s.get("steps", {}).items()):
    print(f"  {k} {v['status']:8s} {v['name']}: {str(v['detail'])[:160]}")
PY
