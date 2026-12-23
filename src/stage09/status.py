"""Print the Stage 09 training status (read-only). Used by scripts/status_stage09.sh."""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from datetime import datetime

from src.stage09.controller import MANIFEST, SESSION, STATUS, run_dir
from src.utils.common import read_json


def _age(ts):
    try:
        return f"{time.time() - datetime.fromisoformat(ts).timestamp():.0f} s ago"
    except Exception:
        return "n/a"


def f4(x):
    return "N/A" if x is None or (isinstance(x, (int, float)) and x < 0) else f"{x:.4f}"


def main():
    st = read_json(STATUS, {})
    man = read_json(MANIFEST, {"runs": []})
    tm = subprocess.run(["tmux", "has-session", "-t", SESSION], capture_output=True).returncode == 0
    alive = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", "m src.stage09.controller"],
                           capture_output=True).returncode == 0
    trainer = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", "m src.stage09.train --run"], capture_output=True,
                             text=True).stdout.split()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    du = shutil.disk_usage("<STORAGE_MOUNT>")
    runs = man.get("runs", [])
    n_ok = sum(r["status"] == "COMPLETED" for r in runs)
    print("=" * 100)
    print(f"Stage 09 (TRAINING ONLY; metrics = DEVELOPMENT VALIDATION; no held-out evaluation)")
    print(f"tmux session      : {SESSION} {'present' if tm else 'ABSENT'}; controller running: {alive}; "
          f"trainer pid(s): {' '.join(trainer) or 'none'}")
    print(f"progress          : {n_ok}/{len(runs)} runs completed; final status: {st.get('final_status') or 'not finished'}")
    print(f"controller update : {st.get('updated')} ({_age(st.get('updated'))})")
    cur = next((r for r in runs if r["status"] in ("RUNNING", "RESUMING", "WAITING_FOR_GPU")), None)
    for r in runs:
        d = run_dir(r["run"])
        rs = read_json(d / "status.json", {})
        ck = [p.name for p in sorted((d / "checkpoints").glob("*.pth"))] if (d / "checkpoints").exists() else []
        mark = ">>" if cur is r else "  "
        print(f"{mark} {r['id']} {r['run_name']:22s} {r['status']:15s} epoch {rs.get('epoch', 0)}/{rs.get('max_epochs', '-')}"
              f"  best dev-val mIoU {f4(rs.get('best_val_mIoU'))} @ {rs.get('best_epoch', '-')}  checkpoints: {','.join(ck) or 'none'}")
    if cur:
        rs = read_json(run_dir(cur["run"]) / "status.json", {})
        print("-" * 100)
        print(f"current run       : {cur['run_name']} ({cur['experiment']}, {cur['model']} / {cur['dataset']})")
        print(f"phase             : {rs.get('phase')} step {rs.get('step', '-')}/{rs.get('steps', '-')}  lr {rs.get('lr', '-')}")
        print(f"current epoch     : {rs.get('epoch', 0)} completed of {rs.get('max_epochs', '-')} planned (min 50, extension up to 200)")
        print(f"latest train loss : {f4(rs.get('latest_train_loss'))} (running {f4(rs.get('running_train_loss'))})")
        print(f"latest dev-val    : mIoU {f4(rs.get('latest_val_mIoU'))}  OA {f4(rs.get('latest_val_OA'))}")
        print(f"best dev-val mIoU : {f4(rs.get('best_val_mIoU'))} at epoch {rs.get('best_epoch')}")
        print(f"heartbeat         : {rs.get('heartbeat')} ({_age(rs.get('heartbeat'))}); last epoch {rs.get('latest_epoch_seconds', 0) or 0:.0f} s; "
              f"peak GPU mem {rs.get('peak_gpu_mem_gb') or 0:.1f} GB")
        log = run_dir(cur["run"]) / "training.log"
        if log.exists():
            tail = subprocess.run(["tail", "-n", "3", str(log)], capture_output=True, text=True).stdout.rstrip()
            print("training.log tail :\n  " + tail.replace("\n", "\n  "))
    print("-" * 100)
    print(f"GPU (util, used, total): {gpu}")
    print(f"HDD free          : {du.free / 2**40:.2f} TiB of {du.total / 2**40:.2f} TiB")
    print("=" * 100)


if __name__ == "__main__":
    main()
