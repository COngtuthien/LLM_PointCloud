#!/bin/bash
# Stage 06D status (read-only; prints no credential).
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
cd "$R" || exit 1
source scripts/env_vars.sh >/dev/null 2>&1
"$ENV_PREFIX/bin/python" - <<'PY'
import json, time, glob, os
from pathlib import Path
L = Path("research_logs/ugl_net_stage06d")
ld = lambda p, d=None: json.load(open(p)) if Path(p).exists() else d
s = ld(L / "EXECUTION_STATUS.json", {}); hb = ld(L / "HEARTBEAT.json", {}); b = ld(L / "BUDGET_SUMMARY.json", {})
alive = os.system("pgrep -f 'm src.ugl_net.stage06d' >/dev/null") == 0
print(f"controller running : {alive} (tmux ${TMUX_SESSION:-lidar_Stage06D})")
print(f"current step       : {s.get('current_step')}  final status: {s.get('final_status')}")
print(f"dataset / run      : {hb.get('dataset')} / {hb.get('run')}")
for ds in ("Toronto3D", "ParisLille3D"):
    st = ld(f"outputs/ugl_net/E2_CrossFit/{ds}/seed42/status.json", {})
    if st:
        print(f"E2-CrossFit {ds:12s}: {st.get('status')} epoch {st.get('epoch')}/{st.get('max_epochs')} updates "
              f"{st.get('optimizer_updates')} val mIoU {st.get('current_val_mIoU')} best {st.get('best_val_mIoU')}@{st.get('best_epoch')}")
print(f"leakage audit      : {s.get('leakage_audit', 'not run')}")
n = 0
for ds in ("Toronto3D", "ParisLille3D"):
    m = Path(f"outputs/ugl_net/stage06d/manifests/{ds}/manifest_summary.json")
    if m.exists():
        j = json.load(open(m)); n += j["primary"]; print(f"pilot {ds:12s}     : {j['primary']} primary / {j['secondary']} secondary")
for f in sorted(glob.glob("outputs/ugl_net/stage06d/responses/*/batches/*.json")):
    j = json.load(open(f)); print(f"batch {j['key']:30s}: {j['phase']} provider={j.get('provider_status')} counts={j.get('request_counts')}")
for f in sorted(glob.glob("outputs/ugl_net/stage06d/responses/*/*_records_PRIVATE.jsonl")):
    print(f"responses          : {Path(f).parent.name}/{Path(f).name.split('_records')[0]} {sum(1 for _ in open(f))} records")
if b:
    print(f"Stage 06D spend    : {b['stage06d_spent_usd']:.4f} USD (committed {b['stage06d_committed_usd']:.4f}, cap {b['stage_cap_usd']})")
    print(f"cumulative spend   : {b['cumulative_spend_usd']:.4f} USD (historical {b['historical_spend_usd']:.4f})")
    print(f"outstanding reserv.: {b['outstanding_reservations_usd']:.4f} USD; remaining safe budget {b['remaining_safe_application_budget_usd']:.4f} USD")
if hb:
    print(f"heartbeat          : {hb.get('time')} ({time.time() - hb.get('epoch_s', 0):.0f} s ago) {hb.get('step')} {hb.get('detail')}")
for k, v in sorted(s.get("steps", {}).items()):
    print(f"  {k} {v['status']:8s} {v['name']}: {str(v['detail'])[:150]}")
PY
