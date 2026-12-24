"""Stage 11F job dispatcher: `python -m src.stage11f.jobs "<JOB_ID>"` runs ONE job in its own process.

  SPX|ds|seed              single-pass PointNet++ caches (features, logits, semantic context) + cross-checks   (GPU)
  ACC|ds|seed|SP|MP        accuracy of E0 and every available head, validation + held-out                       (GPU)
  EQUIV|ds|seed|SP|MP      Full vs Selective Context, level by level (CPU; bf16 production head path on GPU)
  EQUIVPIPE|ds|SP|MP       production in-memory pipeline Full vs Selective, seed 42                             (GPU)
  HEAD|ds, FWD|ds|arch, FIX|ds|method, WARM|ds|method, COLD|ds|method   controlled timing (src/stage11f/bench.py)
  REPORT_INTERIM, REPORT   aggregation, tables, figures, reports                                               (CPU)
Exit codes: 0 ok, 20 timing deferred (GPU contended / busy), 75 CUDA OOM, other = failure.
A per-job lock (research_logs/stage11f/locks) prevents the same job from running twice.
"""
from __future__ import annotations

import sys
import traceback

import torch

from src.stage11f.common import LOG, now

EXIT_OOM = 75


def log(msg):
    print(f"{now()} {msg}", flush=True)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run(jid):
    f = jid.split("|")
    k = f[0]
    if k == "SPX":
        from src.stage11f.spx import job_spx
        job_spx(f[1], int(f[2]), device(), log=log)
    elif k == "ACC":
        from src.stage11f.acc import job_acc
        job_acc(f[1], int(f[2]), f[3], device(), log=log)
    elif k == "EQUIV":
        from src.stage11f.equiv import job_equiv
        job_equiv(f[1], int(f[2]), f[3], device(), log=log)
    elif k == "EQUIVPIPE":
        from src.stage11f.equiv import job_equiv_pipe
        job_equiv_pipe(f[1], f[2], device(), log=log)
    elif k in ("HEAD", "FWD", "FIX", "WARM", "COLD"):
        from src.stage11f.bench import run_part
        return run_part(jid, log=log)
    elif k in ("REPORT", "REPORT_INTERIM"):
        from src.stage11f.report import build_all
        build_all(final=k == "REPORT", log=log)
    else:
        raise ValueError(jid)
    return 0


def main():
    import fcntl
    jid = sys.argv[1]
    (LOG / "locks").mkdir(parents=True, exist_ok=True)
    lock = open(LOG / "locks" / (jid.replace("|", "__").replace(":", "_") + ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"job {jid} is already running", file=sys.stderr)
        sys.exit(3)
    log(f"job {jid} start (pid via controller)")
    try:
        rc = run(jid)
    except torch.cuda.OutOfMemoryError:
        traceback.print_exc()
        sys.exit(EXIT_OOM)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    log(f"job {jid} end rc={rc}")
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
