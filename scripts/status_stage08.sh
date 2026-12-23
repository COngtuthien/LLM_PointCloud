#!/bin/bash
# Stage 08 status (read-only except research_logs/stage08/PRE_SHUTDOWN_REPORT.md; prints no credential).
R=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
cd "$R" || exit 1
source scripts/env_vars.sh >/dev/null 2>&1
"$ENV_PREFIX/bin/python" - <<'PY'
import json, os, shutil, subprocess, time
from pathlib import Path
L = Path("research_logs/stage08")
ld = lambda p, d=None: json.load(open(p)) if Path(p).exists() else d
s = ld(L / "EXECUTION_STATUS.json", {}); hb = ld(L / "HEARTBEAT.json", {}); reg = ld(L / "EVALUATION_REGISTRY.json", {})
inv = (ld(L / "CHECKPOINT_INVENTORY.json", {}) or {}).get("summary", {})
fails = ld(L / "FAILED_JOBS.json", {}) or {}
tm = subprocess.run(["tmux", "has-session", "-t", "${TMUX_SESSION:-lidar_Stage08}"], capture_output=True).returncode == 0
alive = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", "m src.stage08.controller"], capture_output=True).returncode == 0
gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
du = shutil.disk_usage("${STORAGE_MOUNT:-<STORAGE_MOUNT>}")
js = reg.get("summary", {})
lines = [
 f"tmux session        : {'${TMUX_SESSION:-lidar_Stage08} present' if tm else 'absent'}; controller running: {alive} (pid {s.get('controller_pid')})",
 f"current step        : {s.get('current_step')}   final status: {s.get('final_status', 'n/a (running or not finished)')}",
 f"active dataset      : {hb.get('dataset')}",
 f"active method       : {hb.get('method')}",
 f"active seed         : {hb.get('seed')}",
 f"active checkpoint   : {hb.get('checkpoint')}",
 f"checkpoint epoch    : {hb.get('epoch')}",
 f"inference config    : {hb.get('config')}",
 f"discovered files    : {inv.get('discovered_files')}",
 f"eligible files      : {inv.get('eligible_files')}",
 f"unique states       : {inv.get('unique_states')}   deduplicated aliases: {inv.get('deduplicated_aliases')}",
 f"evaluation jobs     : total {js.get('total_jobs')}  completed {js.get('completed')}  pending {js.get('pending')}  failed {len(fails)}",
 f"last heartbeat      : {hb.get('time')} ({time.time() - hb.get('epoch_s', time.time()):.0f} s ago) {str(hb.get('detail'))[:150]}",
 f"GPU (util, mem)     : {gpu}",
 f"HDD free            : {du.free / 2**40:.2f} TiB of {du.total / 2**40:.2f} TiB",
 f"additional API spend: USD {s.get('api_spend_usd', 0.0):.2f} (Stage 08 makes no API calls)",
 f"protocol sha256     : {s.get('protocol_sha256')}",
]
lines += [f"  {k} {v['status']:8s} {v['name']}: {str(v['detail'])[:150]}" for k, v in sorted(s.get("steps", {}).items())]
lines += [f"  FAILED job {k}: {v['error'].strip().splitlines()[-1][:150]}" for k, v in fails.items()]
print("\n".join(lines))
(L / "PRE_SHUTDOWN_REPORT.md").write_text("# Stage 08 — status snapshot (safe to shut down Windows: the controller runs "
    "in tmux on the server)\n\n" + time.strftime("%Y-%m-%d %H:%M:%S") + "\n\n```\n" + "\n".join(lines) + "\n```\n"
    "\nResume: `bash scripts/run_stage08.sh start` (completed steps and jobs are skipped).\n")
PY
