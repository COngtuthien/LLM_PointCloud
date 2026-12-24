"""Stage 12 job registry (frozen manifest) and dispatcher: `python -m src.stage12.jobs "<JOB_ID>"` runs one job.

AUDIT | CACHE|ds|seed | EVAL|ds|seed|group | DESC|ds|seed | TRAIN|cfg|ds|seed | REPORT_INTERIM | QUAL|ds | REPORT | VERIFY
"""
from __future__ import annotations

import sys
import traceback

from src.stage12.common import CONFIGS, DATASETS_, LOG, SEEDS, head_dir12, needs_training, now

EXIT_OOM = 75
# measured peaks of the historical runs (GiB, allocated) rounded up; durations from the same runs
VRAM = {("TRAIN", "Toronto3D"): 6.5, ("TRAIN", "ParisLille3D"): 8.5, ("CACHE", None): 3.0, ("EVAL", None): 9.0, ("DESC", None): 9.0}
P2_ORDER = ["A1", "A2", "A3", "A4", "R0"]
P3_ORDER = ["A8", "A6", "A7", "AL015", "AL055", "AL075", "GA015", "GA045", "GA060"]
CPU_JOBS = ("AUDIT", "REPORT_INTERIM", "QUAL", "REPORT", "VERIFY")


def build_jobs():
    """Ordered list of job dicts (phase, id, dependencies, estimates)."""
    J = []

    def add(phase, jid, deps=(), minutes=2.0):
        k, f = jid.split("|")[0], jid.split("|")
        vram = VRAM.get((k, f[2] if k == "TRAIN" else None), 0.0)
        J.append({"id": jid, "phase": phase, "deps": list(deps), "est_vram_GiB": vram, "est_minutes": minutes})

    add("P1", "AUDIT", minutes=2)
    for ds in DATASETS_:
        for s in SEEDS:
            add("P1", f"EVAL|{ds}|{s}|REUSED", ["AUDIT"], 6)
    for ds in DATASETS_:
        for s in SEEDS:
            add("P1", f"DESC|{ds}|{s}", [f"EVAL|{ds}|{s}|REUSED"], 2)
    for ds in DATASETS_:
        for s in SEEDS:
            add("P2", f"CACHE|{ds}|{s}", ["AUDIT"], 3 if ds == "Toronto3D" else 8)
    for ph, order, grp in (("P2", P2_ORDER, "CORE"), ("P3", P3_ORDER, "SENS")):
        tr = {}
        for c in order:
            for ds in DATASETS_:
                for s in SEEDS:
                    if needs_training(c, ds, s):
                        add(ph, f"TRAIN|{c}|{ds}|{s}", [f"CACHE|{ds}|{s}"], 5.5)
                        tr.setdefault((ds, s), []).append(f"TRAIN|{c}|{ds}|{s}")
        for ds in DATASETS_:
            for s in SEEDS:
                add(ph, f"EVAL|{ds}|{s}|{grp}", tr[(ds, s)] + [f"EVAL|{ds}|{s}|REUSED"], 5)
        if ph == "P2":
            add("P2", "REPORT_INTERIM", [f"EVAL|{ds}|{s}|CORE" for ds in DATASETS_ for s in SEEDS], 3)
    for ds in DATASETS_:
        add("P4", f"QUAL|{ds}", [f"EVAL|{ds}|42|REUSED"], 5)
    add("P4", "REPORT", minutes=6)
    add("P4", "VERIFY", ["REPORT"], 5)
    return J


def log(msg):
    print(f"{now()} {msg}", flush=True)


def run(jid):
    import torch
    f = jid.split("|")
    k = f[0]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if k == "EVAL":
        from src.stage12.evaluate import run_eval
        run_eval(f[1], int(f[2]), f[3], dev, log)
    elif k == "DESC":
        from src.stage12.evaluate import descriptor_job
        descriptor_job(f[1], int(f[2]), dev, log)
    elif k == "CACHE":
        from src.stage12.cache import run_cache
        run_cache(f[1], int(f[2]), dev, log)
    elif k == "AUDIT":
        from src.stage12.audit import run_audit
        run_audit(log)
    elif k == "QUAL":
        from src.stage12.qualitative import run_qual
        run_qual(f[1], log)
    elif k in ("REPORT", "REPORT_INTERIM"):
        from src.stage12.report import build_all
        build_all(final=k == "REPORT", log=log)
    elif k == "VERIFY":
        from src.stage12.verify import run_verify
        return run_verify(log)
    else:
        raise ValueError(jid)
    return 0


def main():
    import fcntl
    import torch
    jid = sys.argv[1]
    if jid.startswith("TRAIN|"):
        from src.stage12 import train
        _, c, ds, s = jid.split("|")
        sys.argv = ["train", "--config", c, "--dataset", ds, "--seed", s]
        train.main()
        return
    (LOG / "locks").mkdir(parents=True, exist_ok=True)
    lock = open(LOG / "locks" / (jid.replace("|", "__") + ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"{jid} is already running", file=sys.stderr)
        sys.exit(6)
    log(f"job {jid} start")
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
