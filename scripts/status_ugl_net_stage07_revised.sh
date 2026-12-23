#!/bin/bash
# Stage 07 Revised status (read-only; prints no credential).
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
cd "$R" || exit 1
source scripts/env_vars.sh >/dev/null 2>&1
tmux has-session -t ${TMUX_SESSION:-lidar_Stage07_Revised} 2>/dev/null && echo "tmux session       : ${TMUX_SESSION:-lidar_Stage07_Revised} present" || echo "tmux session       : absent"
"$ENV_PREFIX/bin/python" - <<'PY'
import json, time, glob, os
from pathlib import Path
L = Path("research_logs/ugl_net_stage07_revised")
ld = lambda p, d=None: json.load(open(p)) if Path(p).exists() else d
s = ld(L / "EXECUTION_STATUS.json", {}); hb = ld(L / "HEARTBEAT.json", {}); b = ld(L / "BUDGET_SUMMARY.json", {})
alive = os.system("pgrep -f 'm src.ugl_net.stage07_revised' >/dev/null") == 0
print(f"controller running : {alive} (pid {s.get('controller_pid')})")
print(f"current step       : {s.get('current_step')}  final status: {s.get('final_status')}  outcome: {s.get('outcome')}")
print(f"dataset / run      : {hb.get('dataset')} / {hb.get('run')}")
reg = ld(L / "EXPERIMENT_REGISTRY.json", {})
for k, v in sorted(reg.items()):
    print(f"  {k:32s} {v.get('status'):10s} ep {v.get('epochs')} upd {v.get('updates')} best {v.get('best_epoch')} mIoU {v.get('val_mIoU')} OA {v.get('val_OA')}")
for e in ("E3_CPAR", "E4_Rule", "E4_LG_CPAR"):
    for f in sorted(glob.glob(f"outputs/ugl_net/{e}/*/seed*/status.json")):
        st = json.load(open(f))
        if st.get("status") not in ("COMPLETED",):
            print(f"  running {f.split('/')[2]}/{f.split('/')[3]}/{f.split('/')[4]}: {st.get('status')} epoch {st.get('epoch')} best {st.get('best_val_mIoU')}")
for f in sorted(glob.glob("outputs/ugl_net/cpar_knowledge/*/batches/*.json")):
    j = json.load(open(f)); print(f"batch {j['key']:20s}: {j['phase']} provider={j.get('provider_status')} counts={j.get('request_counts')}")
kb = ld(L / "KNOWLEDGE_BANK_STATUS.json")
if kb:
    print(f"knowledge bank     : {json.dumps(kb.get('resolution', {}).get('total', kb.get('generation')))}")
if b:
    print(f"Stage 07R spend    : {b['stage07r_spent_usd']:.4f} USD (committed {b['stage07r_committed_usd']:.4f}, cap {b['stage_cap_usd']})")
    print(f"cumulative spend   : {b['cumulative_spend_usd']:.4f} USD (historical {b['historical_spend_usd']:.4f})")
    print(f"outstanding reserv.: {b['outstanding_reservations_usd']:.4f} USD; remaining safe budget {b['remaining_safe_application_budget_usd']:.4f} USD")
if hb:
    print(f"heartbeat          : {hb.get('time')} ({time.time() - hb.get('epoch_s', 0):.0f} s ago) {hb.get('step')} {hb.get('detail')}")
for k, v in sorted(s.get("steps", {}).items()):
    print(f"  {k} {v['status']:8s} {v['name']}: {str(v['detail'])[:160]}")
PY
