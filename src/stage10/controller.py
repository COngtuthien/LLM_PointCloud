"""Stage 10 detached evaluation controller (tmux <TMUX_SESSION>).

S00 environment + integrity snapshot (before)      S01 Stage 09 training audit + checkpoint inventory
S02 development-validation smoke test               S03 protocol freeze (before the first held-out metric)
S04 sequential evaluation jobs (canonical first; resume / skip completed; bounded retries; waits for a free GPU)
S05 aggregation (server-side tables)                S06 integrity snapshot (after) + final status

Restart-safe: rerunning the controller skips verified completed work. Status: results/stage10/EVALUATION_STATUS.json
(atomic). Offline only (no API, no network); evaluation only (no training, no weight update).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
import traceback

from src.stage08.common import block_network
from src.stage10.common import (LOG10, OUT8, OUT9, OUT10, PROJECT_ROOT, R8, R10, RUNS, job_file, load_json, now,
                                rel, save_json, sha256_file)

STATUS = R10 / "EVALUATION_STATUS.json"
PROTO = R10 / "FROZEN_STAGE10_PROTOCOL.json"
PROTO_SHA = R10 / "FROZEN_STAGE10_PROTOCOL.sha256.json"
INV = OUT10 / "INVENTORY.json"
MAX_RETRIES = 2
_lock = threading.Lock()
FROZEN_CODE = ["src/stage10/__init__.py", "src/stage10/common.py", "src/stage10/inventory.py", "src/stage10/evaluate.py",
               "src/stage10/controller.py", "src/stage08/metrics.py", "src/stage08/evaluate.py",
               "src/stage08/models.py", "src/stage08/common.py", "src/analysis/common.py", "src/training/trainer.py",
               "src/stage09/experiment.py", "src/stage09/data.py", "src/stage09/models/__init__.py",
               "src/stage09/models/ptv3.py", "src/stage09/models/litept.py", "src/stage09/models/structure.py",
               "src/datasets/dataset_info.py", "src/datasets/patch_dataset.py", "configs/default.yaml"]


def log(msg):
    LOG10.mkdir(parents=True, exist_ok=True)
    line = f"{now()} {msg}"
    print(line, flush=True)
    with open(LOG10 / "CONTROLLER.log", "a") as f:
        f.write(line + "\n")


def status():
    return load_json(STATUS, {})


def update(**kw):
    with _lock:
        s = status()
        s.update(kw)
        s["updated"] = now()
        s["controller_pid"] = os.getpid()
        save_json(STATUS, s)


def step(name, st, detail=""):
    with _lock:
        s = status()
        s.setdefault("steps", {})[name] = {"status": st, "detail": detail, "time": now()}
        s["updated"] = now()
        save_json(STATUS, s)
    log(f"[{name}] {st} {detail}")


def job_status(jid, **kw):
    with _lock:
        s = status()
        j = s.setdefault("jobs", {}).setdefault(jid, {})
        j.update(kw)
        j["time"] = now()
        s["updated"] = now()
        save_json(STATUS, s)


def _hb(stop):
    while not stop.wait(60):
        update(heartbeat=now())


def foreign_gpu():
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip()
    me = str(os.getpid())
    return [l for l in q.splitlines() if l.strip() and l.split(",")[0].strip() != me]


def wait_gpu(max_hours=24):
    t0 = time.time()
    while True:
        apps = foreign_gpu()
        if not apps:
            update(gpu_wait=None)
            return
        update(gpu_wait=f"foreign GPU processes {apps}; waiting since {time.strftime('%H:%M:%S', time.localtime(t0))}")
        log(f"waiting for the shared GPU (never interrupting other users): {apps}")
        if time.time() - t0 > max_hours * 3600:
            raise RuntimeError("GPU busy for too long")
        time.sleep(120)


# ------------------------------------------------------------------ integrity
def integrity_snapshot(ckpt_full_hash=True):
    """sha256 of every historical source artifact this stage must not change."""
    snap = {}
    pats = [(R8, "**/*"), (OUT8, "*/metrics/*.json"), (PROJECT_ROOT / "results/stage09", "**/*"),
            (OUT9, "*_seed42/*.*"), (OUT9, "*_seed42/metrics/*"), (PROJECT_ROOT / "outputs/previous_work", "*/*/config.yaml")]
    for root, pat in pats:
        for p in sorted(root.glob(pat)):
            if p.is_file() and p.name != ".train.lock":
                snap[rel(p)] = sha256_file(p)
    inode_hash = {}
    for p in sorted(OUT9.glob("*_seed42/checkpoints/*.pth")):
        st = p.stat()
        if ckpt_full_hash:
            if st.st_ino not in inode_hash:
                inode_hash[st.st_ino] = sha256_file(p)
            snap[rel(p)] = inode_hash[st.st_ino]
        else:
            snap[rel(p)] = f"size={st.st_size};mtime={st.st_mtime}"
    return snap


def compare(a, b):
    changed = sorted(k for k in a if k in b and a[k] != b[k])
    missing = sorted(k for k in a if k not in b)
    return {"n_before": len(a), "n_after": len(b), "changed": changed, "missing": missing,
            "unchanged": not changed and not missing}


# ------------------------------------------------------------------ steps
def s00():
    import torch
    block_network()
    env = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "hostname": platform.node(), "executable": sys.executable}
    for mod in ("spconv", "torch_scatter", "cumm", "addict", "numpy", "yaml"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception as e:  # pragma: no cover
            env[mod] = f"unavailable: {e}"
    try:
        env["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                            "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        env["hdd"] = subprocess.run(["findmnt", "<STORAGE_MOUNT>", "-o", "SOURCE,UUID,AVAIL", "-n"],
                                    capture_output=True, text=True).stdout.strip()
    except Exception:  # pragma: no cover
        pass
    save_json(OUT10 / "ENVIRONMENT.json", env)
    if "<STORAGE_UUID>" not in env.get("hdd", ""):
        raise RuntimeError(f"external HDD not mounted as expected: {env.get('hdd')}")
    f = OUT10 / "integrity_before.json"
    if not f.exists():
        snap = integrity_snapshot()
        save_json(f, {"created": now(), "files": snap})
        step("S00", "OK", f"environment recorded; integrity snapshot of {len(snap)} protected files")
    else:
        step("S00", "OK", "environment recorded; integrity snapshot (before) already present")


def s01():
    from src.stage10.inventory import run_inventory
    if INV.exists():
        step("S01", "OK", "inventory reused (written by an earlier controller pass)")
        return load_json(INV)
    inv = run_inventory(log)
    save_json(INV, inv)
    bad = [r["run_name"] for r in inv["runs"] if r["verified"] != "VALID_COMPLETED"]
    c = inv["counts"]
    update(counts=c, training_audit={r["run_name"]: r["verified"] for r in inv["runs"]})
    step("S01", "OK" if not bad else "PARTIAL",
         f"{c['discovered']} checkpoint files discovered ({c['official']} official, {c['preflight_excluded']} preflight "
         f"excluded); {c['unique_model_states']} unique model states -> {c['canonical_jobs']} canonical + "
         f"{c['exploratory_jobs']} exploratory jobs; invalid runs: {bad or 'none'}")
    return inv


def s02(inv, device):
    f = R10 / "SMOKE_TEST_REPORT.json"
    if load_json(f, {}).get("all_ok"):
        step("S02", "OK", "smoke test already passed")
        return
    from src.stage10.evaluate import smoke
    wait_gpu()
    rep = smoke(inv["jobs"], device, log=log)
    save_json(f, rep)
    if not rep["all_ok"]:
        step("S02", "FAILED", "validation smoke test failed")
        raise RuntimeError("smoke test failed")
    step("S02", "OK", "validation smoke test passed for all canonical checkpoints")


def code_hashes():
    return {p: sha256_file(PROJECT_ROOT / p) for p in FROZEN_CODE}


def s03(inv):
    if PROTO_SHA.exists():
        h = load_json(PROTO_SHA)["sha256"]
        if sha256_file(PROTO) != h:
            raise RuntimeError("FROZEN_STAGE10_PROTOCOL.json changed after freezing")
        cur = code_hashes()
        frozen = load_json(PROTO)["code_sha256"]
        diff = [k for k in frozen if frozen[k] != cur.get(k)]
        if diff:
            raise RuntimeError(f"frozen evaluation code changed after the freeze: {diff}")
        step("S03", "OK", f"protocol already frozen (sha256 {h[:8]})")
        return h
    jobs = inv["jobs"]
    proto = {
        "frozen": now(), "stage": "stage10",
        "note": "Frozen BEFORE the first held-out metric of any Stage 09 model. Canonical checkpoint = best.pth of each "
                "official run (max development-validation mIoU, selected during Stage 09 training without held-out "
                "data). Track B checkpoints are exploratory and can never replace the canonical result.",
        "canonical_selection": {j["run_name"]: {"checkpoint": j["checkpoint_path"], "sha256": j["checkpoint_sha256"],
                                                "model_state_sha256": j["model_state_sha256"], "epoch": j["epoch"],
                                                "val_mIoU_subsampled_training": j["val_mIoU_subsampled_training"]}
                                for j in jobs if j["track"] == "A"},
        "jobs": [{k: j[k] for k in ("job_id", "track", "checkpoint_path", "checkpoint_sha256", "model_state_sha256",
                                     "epoch", "aliases")} for j in jobs],
        "evaluation": {"procedure": "Stage 08 BASE (Experiment.infer coverage inference + raw-point metrics via "
                                    "raw_to_sub; cross-check with full_resolution_eval)",
                       "splits": ["validation (development, reproduction gate)", "heldout (Toronto-3D L002, "
                                  "Paris-Lille-3D Lille2)"],
                       "precision": "fp16 autocast (Stage 09 training precision)", "tta": "none",
                       "torch_seed_before_each_split": 42, "coverage_seed": 0,
                       "primary_metric": "raw-point mIoU (nanmean IoU, ignore 255)",
                       "reproduction_tolerance_abs_mIoU": 0.005, "reproduction_hard_stop_abs_mIoU": 0.02},
        "stage09_protocol_freeze_sha256": load_json(PROJECT_ROOT / "research_logs/stage09/PROTOCOL_FREEZE.json",
                                                    {}).get("aggregate_sha256"),
        "stage08_protocol_sha256": load_json(R8 / "FROZEN_STAGE08_PROTOCOL.sha256.json", {}).get("sha256"),
        "code_sha256": code_hashes()}
    save_json(PROTO, proto)
    h = sha256_file(PROTO)
    save_json(PROTO_SHA, {"sha256": h, "file": rel(PROTO), "frozen": proto["frozen"]})
    step("S03", "OK", f"protocol frozen sha256 {h[:8]} before any held-out metric")
    return h


def s04(inv, proto_hash, device):
    from src.stage10.evaluate import run_job
    jobs = inv["jobs"]
    update(jobs_total=len(jobs))
    failed = []
    for j in jobs:
        jid = j["job_id"]
        r = load_json(job_file(j["dataset"], jid), {})
        if r.get("status") == "COMPLETED" and r.get("protocol_sha256") == proto_hash:
            job_status(jid, status="COMPLETED", note="verified existing result (skipped)")
            continue
        for attempt in range(1, MAX_RETRIES + 2):
            try:
                wait_gpu()
                job_status(jid, status="RUNNING", attempt=attempt, started=now())
                t0 = time.time()
                res = run_job(j, proto_hash, device, progress=log)
                job_status(jid, status="COMPLETED", attempt=attempt, seconds=time.time() - t0,
                           heldout_mIoU=res["splits"]["heldout"]["settings"]["none"]["mIoU"],
                           validation_mIoU=res["splits"]["validation"]["settings"]["none"]["mIoU"],
                           reproduction=res["validation_reproduction"]["status"])
                break
            except Exception as e:  # noqa: BLE001
                tb = traceback.format_exc()
                LOG10.mkdir(parents=True, exist_ok=True)
                with open(LOG10 / "JOB_ERRORS.log", "a") as f:
                    f.write(f"{now()} {jid} attempt {attempt}\n{tb}\n")
                log(f"{jid} attempt {attempt} failed: {e!r}")
                import torch
                torch.cuda.empty_cache()
                fatal = "reproduction failed" in str(e) or "model state changed" in str(e)
                if attempt > MAX_RETRIES or fatal:
                    job_status(jid, status="FAILED", attempt=attempt, error=repr(e)[:500])
                    failed.append(jid)
                    break
                time.sleep(30)
    done_ = sum(1 for j in jobs if load_json(job_file(j["dataset"], j["job_id"]), {}).get("status") == "COMPLETED")
    update(jobs_completed=done_, jobs_failed=failed)
    step("S04", "OK" if not failed else "PARTIAL", f"{done_}/{len(jobs)} jobs completed; failed: {failed or 'none'}")
    return failed


def s05():
    from src.stage10.aggregate import aggregate
    try:
        info = aggregate(log)
        step("S05", "OK", f"aggregation written: {info}")
    except Exception as e:  # noqa: BLE001
        with open(LOG10 / "JOB_ERRORS.log", "a") as f:
            f.write(f"{now()} S05\n{traceback.format_exc()}\n")
        step("S05", "FAILED", repr(e)[:300])


def s06():
    before = load_json(OUT10 / "integrity_before.json", {}).get("files", {})
    after = integrity_snapshot()
    cmp_ = compare(before, after)
    save_json(OUT10 / "integrity_after.json", {"created": now(), "files": after, "comparison": cmp_})
    save_json(R10 / "INTEGRITY_VERIFICATION.json", {"created": now(), **cmp_})
    step("S06", "OK" if cmp_["unchanged"] else "FAILED",
         f"{cmp_['n_before']} protected files; changed {len(cmp_['changed'])}; missing {len(cmp_['missing'])}")
    return cmp_["unchanged"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["inventory", "smoke", "aggregate"], default=None)
    args = ap.parse_args()
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    R10.mkdir(parents=True, exist_ok=True)
    OUT10.mkdir(parents=True, exist_ok=True)
    if args.only == "aggregate":
        s05()
        return
    stop = threading.Event()
    threading.Thread(target=_hb, args=(stop,), daemon=True).start()
    update(stage="stage10", started=status().get("started") or now(), final_status="RUNNING", tmux=
           "<TMUX_SESSION>", scope="EVALUATION ONLY (no training / fine-tuning / API)")
    try:
        s00()
        inv = s01()
        if args.only == "inventory":
            return
        s02(inv, device)
        if args.only == "smoke":
            return
        h = s03(inv)
        failed = s04(inv, h, device)
        s05()
        ok = s06()
        bad_runs = [r["run_name"] for r in inv["runs"] if r["verified"] != "VALID_COMPLETED"]
        final = "STAGE10_EVALUATION_COMPLETED" if not failed and ok and not bad_runs else "STAGE10_EVALUATION_PARTIAL"
        update(final_status=final, finished=now())
        log(f"FINAL: {final}")
    except Exception as e:  # noqa: BLE001
        with open(LOG10 / "JOB_ERRORS.log", "a") as f:
            f.write(f"{now()} controller\n{traceback.format_exc()}\n")
        update(final_status="STAGE10_EVALUATION_STOPPED_WITH_ERROR", error=repr(e)[:500], finished=now())
        log(f"controller stopped with error: {e!r}")
        raise
    finally:
        stop.set()


if __name__ == "__main__":
    main()
