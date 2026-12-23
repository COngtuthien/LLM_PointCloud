"""Stage 11 job dispatcher: `python -m src.stage11.jobs "<JOB_ID>"` runs ONE job in its own process.

JOB ids (fields separated by '|'):
  AUDIT                          Stage 00-10 audit, integrity snapshot, protocol freeze (CPU)
  GEOM|ds|split                  shared geometric context descriptors (CPU)
  EXTRACT|arch|ds|seed           backbone features + logits (native protocol / R2), semantic context, normalisation,
                                 cross-checks (PointNet++ seed 42: bit-level vs historical caches; others: top-1 vs BASE)
  BASE|arch|ds|seed              11B evaluation of a backbone checkpoint (seed 42: ingest Stage 08/10 results)
  SMOKE_TRAIN|arch               training preflight (--smoke) of one architecture with seed 123 (outputs/stage11/smoke)
  TRAIN|arch|ds|seed             11B backbone training, historical protocol, seed the only change
  HEAD|arch|ds|seed|variant      11C LG-CPAR (LG) or neutral-prior control (NEUTRAL) head training
  HEVAL|arch|ds|seed             11C evaluation (matched reference, LG, NEUTRAL) on validation + held-out
  CLEAN|arch|ds|seed             delete the TRAIN-split Stage 11 caches of a finished combination (disk)
  ROB|ds|kind                    11D corruption robustness, all levels x corruption seeds of one kind
  LAT|part                       11A latency part (head | fixed | e2e_warm | e2e_cold)
  REPORT                         aggregation, tables, figures, reports, verification
Exit codes: 0 ok, 10 skipped-valid-existing, 75 CUDA OOM, other = failure.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import traceback

import numpy as np
import torch

from src.stage11.common import (CLASSIC, ENV_CLASSIC, ENV_S09, LOG11, MODERN, OUT11, PROJECT_ROOT, S09_RUN,
                                baseline_ckpt, baseline_dir, head_dir, load_json, now, rel, save_json)

EXIT_SKIPPED, EXIT_OOM = 10, 75


def log(msg):
    print(f"{now()} {msg}", flush=True)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ jobs
def job_geom(ds, split):
    from src.stage11.caches import build_geometry
    build_geometry(ds, split, log=log)


def job_extract(arch, ds, seed):
    from src.stage11 import caches as C11
    from src.stage11.backbones import extract_native, extract_r2, load_backbone
    from src.stage11.common import FEATURE_TAP
    from src.stage11.evaluate import base_top1
    from src.datasets.patch_dataset import SplitCloud
    import time
    splits = ("validation", "heldout") if (arch == "PointNet2_MSG" and seed == 42) else ("train", "validation", "heldout")
    dev = device()
    ex = info = None
    report = {"arch": arch, "dataset": ds, "seed": seed, "splits": {}, "started": now()}
    for split in splits:
        fd = C11.feat_dir(arch, ds, seed, split)
        if not C11.complete(fd, C11.SCHEMA_F):
            if ex is None:
                ex, info = load_backbone(arch, ds, seed, dev, runtime_name=f"extract__{arch}__{ds}__seed{seed}")
                report["backbone"] = info
            t0 = time.time()
            if arch == "PointNet2_MSG":
                arrs, xi = extract_r2(ex.model, ex.cfg, SplitCloud(ds, split), dev, log=log)
            else:
                arrs, xi = extract_native(ex, arch, split, log=log)
            xi["total_seconds"] = time.time() - t0
            meta = {"arch": arch, "seed": seed, "backbone_checkpoint": rel(baseline_ckpt(arch, ds, seed)),
                    "backbone_checkpoint_sha256": info["checkpoint_sha256"], "backbone_state_sha256": info["state_sha256"],
                    "feature_tap": FEATURE_TAP[arch]}
            C11.save_feature_arrays(fd, ds, split, arrs, xi, meta)
            del arrs
            ex._clouds.pop(split, None)
            ex._coverage.pop(split, None)
        C11.build_semantic(arch, ds, seed, split, log=log)
    if "train" in splits:
        C11.compute_normalization(arch, ds, seed)
    # ---- cross-checks
    for split in ("validation", "heldout"):
        fd = C11.feat_dir(arch, ds, seed, split)
        man = C11.load_feature_split(fd)
        top1 = np.concatenate([np.load(fd / f"{s}_top3_idx.npy")[:, 0] for s in man["scenes"]])
        chk = {"voxels": int(len(top1))}
        if arch == "PointNet2_MSG" and seed == 42:
            chk.update(compare_historical_pn2(ds, split, man["scenes"]))
        else:
            ref = base_top1(arch, ds, seed, split)
            if ref is None:
                chk["base_top1_agreement"] = None
                chk["note"] = "no stored BASE prediction for this split"
            else:
                chk["base_top1_agreement"] = float((ref.astype(np.int64) == top1).mean())
                chk["base_top1_mismatches"] = int((ref.astype(np.int64) != top1).sum())
        report["splits"][split] = chk
        log(f"[extract-check] {arch} {ds} seed{seed} {split}: {chk}")
    report["finished"] = now()
    save_json(C11.cache_root(arch, ds, seed) / "EXTRACTION_REPORT.json", report)


def compare_historical_pn2(ds, split, scenes):
    from src.stage11 import caches as C11
    hf = PROJECT_ROOT / ("outputs/ugl_net/feature_cache" if split == "validation" else "outputs/stage08/feature_cache") / ds / split
    hc = PROJECT_ROOT / ("outputs/ugl_net/context_cache" if split == "validation" else "outputs/stage08/context_cache") / ds / split
    fd, sd, gd = C11.feat_dir("PointNet2_MSG", ds, 42, split), C11.sem_dir("PointNet2_MSG", ds, 42, split), C11.geo_dir(ds, split)
    out = {"historical_feature_cache": rel(hf), "historical_context_cache": rel(hc), "scenes": {}}
    for s in scenes:
        a = {k: np.load(fd / f"{s}_{k}.npy") for k in ("logits", "top3_idx", "features", "sub_index")}
        b = {k: np.load(hf / f"{s}_{k}.npy") for k in ("logits", "top3_idx", "features", "sub_index")}
        ctx_new = np.concatenate([np.load(gd / f"{s}_geo.npy"), np.load(sd / f"{s}_sem.npy")], 1)
        ctx_old = np.load(hc / f"{s}_context.npy", mmap_mode="r")
        d_ctx = np.abs(ctx_new - np.asarray(ctx_old))
        out["scenes"][s] = {
            "sub_index_equal": bool(np.array_equal(a["sub_index"], b["sub_index"])),
            "top3_mismatch_voxels": int((a["top3_idx"] != b["top3_idx"]).any(1).sum()),
            "top1_mismatch_voxels": int((a["top3_idx"][:, 0] != b["top3_idx"][:, 0]).sum()),
            "logits_max_abs_diff": float(np.abs(a["logits"] - b["logits"]).max()),
            "features_max_abs_diff": float(np.abs(a["features"].astype(np.float32) - b["features"].astype(np.float32)).max()),
            "features_exact_fraction": float((a["features"] == b["features"]).mean()),
            "context_max_abs_diff": float(d_ctx.max()), "context_exact_fraction": float((d_ctx == 0).mean())}
    return out


def job_base(arch, ds, seed):
    from src.stage11.evaluate import run_base
    r = run_base(arch, ds, seed, device(), log=log)
    return EXIT_SKIPPED if r.get("status") == "SKIPPED_VALID_EXISTING" else 0


def train_cmd(arch, ds, seed, overrides=()):
    out = baseline_dir(arch, ds, seed)
    if arch in CLASSIC:
        cmd = [str(ENV_CLASSIC), "-u", "-m", "src.training.train", "--dataset", ds, "--model", arch, "--seed", str(seed),
               "--output-dir", str(out)]
    else:
        run = S09_RUN[(arch, ds)]
        cmd = [str(ENV_S09), "-u", "-m", "src.stage09.train", "--run", run, "--override", f"seed={seed}",
               "--override", f"run_name={run}_seed{seed}", "--output-dir", str(out)]
    for o in overrides:
        cmd += ["--override", o]
    return cmd, out


def job_train(arch, ds, seed):
    if seed == 42:
        raise RuntimeError("seed-42 runs are historical and never retrained")
    st = load_json(baseline_dir(arch, ds, seed) / "status.json", {})
    if st.get("status") == "COMPLETED" and baseline_ckpt(arch, ds, seed).exists():
        return 0
    rec = OUT11 / "baselines" / "_attempts" / f"{arch}__{ds}__seed{seed}.json"
    att = load_json(rec, {"attempts": []})
    overrides = att.get("overrides", [])
    cmd, out = train_cmd(arch, ds, seed, overrides)
    out.mkdir(parents=True, exist_ok=True)
    log("TRAIN " + " ".join(cmd))
    with open(out / "train_stdout.log", "a") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(PROJECT_ROOT))
    att["attempts"].append({"time": now(), "cmd": cmd, "rc": rc})
    if rc == EXIT_OOM:
        # historical recovery policy (src/training/run_queue.py): halve batch, double accumulation (effective batch
        # kept), max 2 reductions; recorded as a documented adjustment
        from src.utils.common import load_yaml
        cfgp = out / "config.yaml"
        mc = load_yaml(cfgp)["model_cfg"] if cfgp.exists() else {"batch_size": None, "accum_steps": 1}
        n_red = len([o for o in overrides if o.startswith("model_cfg.batch_size=")])
        if mc.get("batch_size") and n_red < 2:
            b, a = int(mc["batch_size"]), int(mc.get("accum_steps", 1))
            overrides = [o for o in overrides if not o.startswith(("model_cfg.batch_size=", "model_cfg.accum_steps="))]
            overrides += [f"model_cfg.batch_size={max(1, b // 2)}", f"model_cfg.accum_steps={a * 2}"]
            att["overrides"] = overrides
    save_json(rec, att)
    return rc


def job_smoke_train(arch):
    ds, seed = "Toronto3D", 123
    out = OUT11 / "smoke" / "train" / arch
    if arch in CLASSIC:
        code = ("import json,sys; from src.training.train import run_smoke; "
                f"r=run_smoke('Toronto3D','{arch}','cuda',r'{out}',['seed={seed}']); "
                "print(json.dumps({k:v for k,v in r.items() if k!='traceback'},default=str)); "
                "print(r.get('traceback','')); sys.exit(0 if r['passed'] else (75 if r.get('oom') else 1))")
        py = ENV_CLASSIC
    else:
        run = S09_RUN[(arch, ds)]
        code = ("import json,sys; from src.stage09.train import run_smoke; "
                f"r=run_smoke('{run}','cuda',r'{out}',['seed={seed}','run_name={run}_seed{seed}_smoke']); "
                "print(json.dumps({k:v for k,v in r.items() if k!='traceback'},default=str)); "
                "print(r.get('traceback','')); sys.exit(0 if r['passed'] else (75 if r.get('oom') else 1))")
        py = ENV_S09
    return subprocess.call([str(py), "-u", "-c", code], cwd=str(PROJECT_ROOT))


def job_head(arch, ds, seed, variant):
    if arch == "PointNet2_MSG" and seed == 42:
        from src.stage11.common import VARIANTS, historical_head_dir
        hd = historical_head_dir(VARIANTS[variant], ds, 42)
        st = load_json(hd / "status.json", {})
        if st.get("status") != "COMPLETED" or not (hd / "checkpoints/best.pth").exists():
            raise RuntimeError(f"historical head {hd} not valid")
        save_json(head_dir(arch, ds, seed, variant) / "REUSED_HISTORICAL.json",
                  {"source": rel(hd), "status": st.get("status"), "config_hash": st.get("config_hash"),
                   "reason": "PointNet++ seed-42 backbone + seed-42 head = existing Stage 07 Revised run (identical "
                             "backbone checkpoint, identical cache, identical protocol)", "created": now()})
        return EXIT_SKIPPED
    cmd = [sys.executable, "-u", "-m", "src.stage11.head_train", "--arch", arch, "--dataset", ds, "--seed", str(seed),
           "--variant", variant]
    return subprocess.call(cmd, cwd=str(PROJECT_ROOT))


def job_heval(arch, ds, seed):
    from src.stage11.evaluate import run_heval
    run_heval(arch, ds, seed, device(), log=log)


def job_clean(arch, ds, seed):
    from src.stage11 import caches as C11
    freed = 0
    for d in (C11.feat_dir(arch, ds, seed, "train"), C11.sem_dir(arch, ds, seed, "train")):
        if d.exists():
            freed += sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            shutil.rmtree(d)
    save_json(C11.cache_root(arch, ds, seed) / "TRAIN_CACHE_REMOVED.json",
              {"freed_bytes": freed, "reason": "training-split caches are only needed for head training; heads "
               "finished and evaluated; validation/held-out caches and normalisation kept for re-evaluation",
               "created": now()})


def job_rob(ds, kind):
    from src.stage11.robustness import run_kind
    run_kind(ds, kind, device(), log=log)


def job_lat(part):
    from src.stage11.latency import run_all
    run_all(device(), part, log=log)


def job_audit():
    from src.stage11.audit import run_audit
    run_audit(log=log)


def job_report():
    from src.stage11.report import build_all
    build_all(log=log)


def dispatch(jid):
    f = jid.split("|")
    k = f[0]
    if k == "AUDIT":
        return job_audit()
    if k == "GEOM":
        return job_geom(f[1], f[2])
    if k == "EXTRACT":
        return job_extract(f[1], f[2], int(f[3]))
    if k == "BASE":
        return job_base(f[1], f[2], int(f[3]))
    if k == "SMOKE_TRAIN":
        return job_smoke_train(f[1])
    if k == "TRAIN":
        return job_train(f[1], f[2], int(f[3]))
    if k == "HEAD":
        return job_head(f[1], f[2], int(f[3]), f[4])
    if k == "HEVAL":
        return job_heval(f[1], f[2], int(f[3]))
    if k == "CLEAN":
        return job_clean(f[1], f[2], int(f[3]))
    if k == "ROB":
        return job_rob(f[1], f[2])
    if k == "LAT":
        return job_lat(f[1])
    if k == "REPORT":
        return job_report()
    raise ValueError(jid)


def main():
    jid = sys.argv[1]
    log(f"=== job {jid} start (pid {__import__('os').getpid()})")
    try:
        rc = dispatch(jid) or 0
    except torch.cuda.OutOfMemoryError:
        traceback.print_exc()
        rc = EXIT_OOM
    except Exception:
        traceback.print_exc()
        rc = 1
    log(f"=== job {jid} exit {rc}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
