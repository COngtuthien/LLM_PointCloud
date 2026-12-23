"""S01 - Stage 09 training audit and checkpoint inventory (read-only).

Every .pth below outputs/stage09 is discovered. Preflight (smoke / profile) checkpoints are listed and excluded.
Official checkpoints are hashed (file sha256, once per inode: final/last/epoch_100 are hard links) and loaded on the
CPU to read their training state and to hash the model state (sorted keys, fp32 bytes); identical model states are
deduplicated into one evaluation job whose aliases are all recorded.
"""
from __future__ import annotations

import ast
import csv
import math
import re
from collections import OrderedDict

import torch
import yaml

from src.datasets.dataset_info import DATASETS
from src.stage10.common import (ALIAS_PRIORITY, OUT9, PROJECT_ROOT, R10, RUNS, load_json, now, rel, sha256_file,
                                state_hash)
from src.utils.common import config_hash


def _load(path):
    # the project's own Stage 09 checkpoints (dict incl. numpy RNG state) need weights_only=False; read-only
    with open(path, "rb") as f:
        return torch.load(f, map_location="cpu", weights_only=False)


def _history(run_dir):
    with open(run_dir / "training_history.csv") as f:
        return list(csv.DictReader(f))


def _finite(rows, cols):
    bad = []
    for r in rows:
        for c in cols:
            try:
                if not math.isfinite(float(r[c])):
                    bad.append((r["epoch"], c))
            except (TypeError, ValueError):
                bad.append((r.get("epoch"), c))
    return bad


def _scenes_from_log(run_dir):
    out = {}
    for line in open(run_dir / "training.log", errors="replace"):
        m = re.search(r"loaded (\w+) split: scenes=(\[.*?\])", line)
        if m:
            out.setdefault(m.group(1), set()).update(ast.literal_eval(m.group(2)))
    return {k: sorted(v) for k, v in out.items()}


def audit_run(run_id, run, model, ds, log=print):
    d = OUT9 / run
    st = load_json(d / "status.json", {})
    summ = load_json(d / "model_summary.json", {})
    vm = load_json(d / "metrics/validation_metrics.json", {})
    cfg_yaml = yaml.safe_load(open(d / "config.yaml"))
    hist = _history(d)
    ck_dir = d / "checkpoints"
    files = sorted(p.name for p in ck_dir.glob("*.pth"))
    best = _load(ck_dir / "best.pth")
    fin = _load(ck_dir / "final.pth") if (ck_dir / "final.pth").exists() else None
    bs, fs = best["state"], (fin["state"] if fin else {})
    scenes = _scenes_from_log(d)
    spec = DATASETS[ds]
    heldout = set(spec["heldout"])
    used = set().union(*scenes.values()) if scenes else set()
    checks = OrderedDict()
    checks["status_completed"] = st.get("status") == "COMPLETED"
    checks["training_finished_flag"] = bool(fs.get("training_finished"))
    checks["stop_reason_valid"] = (fs.get("stop_reason") is not None and (fs.get("stop_reason").startswith(
        "early_stopping") or fs.get("stop_reason").startswith("max_epochs"))) or (
        fs.get("epoch") == fs.get("max_epochs"))
    checks["required_checkpoints_present"] = {"best.pth", "last.pth", "final.pth"} <= set(files)
    checks["history_rows_equal_epochs"] = len(hist) == fs.get("epoch")
    checks["history_metrics_finite"] = not _finite(hist, ["train_loss", "val_loss", "val_mIoU", "val_OA"])
    checks["validation_metrics_present"] = bool(vm.get("validation_full_resolution"))
    checks["best_epoch_consistent"] = (bs["epoch"] == bs["best_epoch"] == st.get("best_epoch") == vm.get("best_epoch")
                                       == fs.get("best_epoch"))
    hb = max(hist, key=lambda r: float(r["val_mIoU"]))
    checks["best_epoch_is_history_argmax"] = int(hb["epoch"]) == bs["best_epoch"]
    checks["config_hash_matches"] = (best["config_hash"] == config_hash(best["config"]) == summ.get("config_hash")
                                     == config_hash(cfg_yaml))
    checks["config_yaml_equals_checkpoint_config"] = cfg_yaml == best["config"]
    checks["not_smoke_run"] = (not best["config"].get("smoke")) and "preflight" not in str(d) and fs.get("epoch", 0) >= 50
    checks["stage_tag_stage09"] = best.get("stage") == "stage09"
    checks["model_and_dataset_match"] = best["config"]["model"] == model and best["config"]["dataset"] == ds
    checks["seed_42"] = best["config"]["seed"] == 42
    checks["no_heldout_scene_in_training_log"] = not (used & heldout)
    checks["train_validation_scenes_within_train_pool"] = used <= set(spec["train_pool"])
    checks["no_heldout_artifacts"] = not (d / "predictions/heldout").exists() and \
        not (d / "metrics/heldout_metrics.json").exists()
    checks["export_splits_validation_only"] = best["config"].get("export", {}).get("splits") == ["validation"]
    ok = all(checks.values())
    row = OrderedDict(
        run_id=run_id, run_name=run, model=model, dataset=ds, seed=best["config"]["seed"],
        status=st.get("status"), verified="VALID_COMPLETED" if ok else "INVALID",
        epochs_trained=fs.get("epoch"), max_epochs=fs.get("max_epochs"), stop_reason=fs.get("stop_reason"),
        best_epoch=bs["best_epoch"], best_val_mIoU_subsampled=bs["best_score"],
        val_OA_subsampled_at_best=float(hb["val_OA"]),
        final_val_mIoU_full_resolution=vm["validation_full_resolution"]["mIoU"],
        final_val_OA_full_resolution=vm["validation_full_resolution"]["OA"],
        final_val_mAcc_full_resolution=vm["validation_full_resolution"]["mAcc"],
        trainable_parameters=summ.get("trainable_parameters"), total_parameters=summ.get("total_parameters"),
        optimizer_updates=fs.get("optimizer_updates"), amp_skipped_steps=fs.get("amp_skipped_steps"),
        nonfinite_loss_batches=fs.get("nonfinite_loss_batches"), train_hours=fs.get("train_seconds", 0) / 3600,
        peak_gpu_GB=max(float(r["gpu_peak_mem_gb"]) for r in hist),
        config_hash=best["config_hash"], checkpoints=";".join(files),
        train_scenes_in_log=";".join(scenes.get("train", [])),
        validation_scenes_in_log=";".join(scenes.get("validation", [])),
        failed_checks=";".join(k for k, v in checks.items() if not v) or "none")
    log(f"audit {run}: {row['verified']} (epochs {row['epochs_trained']}, best {row['best_epoch']}, "
        f"stop {row['stop_reason']})")
    del best, fin
    return row, checks, hist


def discover(log=print):
    """All checkpoint files (official + preflight) with dedup by inode (sha256) and by model state."""
    files, sha_by_inode = [], {}
    for p in sorted(OUT9.rglob("*.pth")):
        r = rel(p)
        pre = "/preflight/" in "/" + r
        st = p.stat()
        rec = OrderedDict(path=r, file=p.name, run_name=p.parent.parent.name if not pre else p.parts[-3],
                          bytes=st.st_size, inode=st.st_ino, n_links=st.st_nlink,
                          mtime=st.st_mtime, scope="preflight" if pre else "official")
        if pre:
            rec.update(eligible=False, exclusion_reason="Stage 09 preflight smoke/profile run (outputs/stage09/"
                                                       "preflight): not an official training run")
        else:
            if st.st_ino not in sha_by_inode:
                log(f"sha256 {r} ...")
                sha_by_inode[st.st_ino] = sha256_file(p)
            rec["sha256"] = sha_by_inode[st.st_ino]
            rec.update(eligible=True, exclusion_reason="")
        files.append(rec)
    # model-state hashes for official checkpoints (once per inode)
    state_by_inode, meta_by_inode = {}, {}
    for rec in files:
        if rec["scope"] != "official":
            continue
        if rec["inode"] not in state_by_inode:
            ck = _load(PROJECT_ROOT / rec["path"])
            s = ck["state"]
            state_by_inode[rec["inode"]] = state_hash(ck["model"])
            meta_by_inode[rec["inode"]] = dict(epoch=s["epoch"], best_epoch_at_save=s["best_epoch"],
                                               best_score_at_save=s["best_score"],
                                               training_finished=s["training_finished"],
                                               config_hash=ck["config_hash"], saved_at=ck["saved_at"],
                                               stage=ck.get("stage"), n_tensors=len(ck["model"]))
            del ck
        rec["model_state_sha256"] = state_by_inode[rec["inode"]]
        rec.update(meta_by_inode[rec["inode"]])
    return files


def build_jobs(files, run_rows, hist_by_run):
    """One job per unique (run, model state). Representative = highest-priority alias."""
    groups = OrderedDict()
    for rec in files:
        if not rec.get("eligible"):
            continue
        groups.setdefault((rec["run_name"], rec["model_state_sha256"]), []).append(rec)
    runs = {r[1]: r for r in RUNS}
    jobs = []
    for (run, sh), recs in groups.items():
        recs.sort(key=lambda r: ALIAS_PRIORITY.index(r["file"]) if r["file"] in ALIAS_PRIORITY else 99)
        rep = recs[0]
        rid, _, model, ds = runs[run]
        aliases = [r["file"] for r in recs]
        canonical = "best.pth" in aliases
        ep = rep["epoch"]
        h = {int(r["epoch"]): r for r in hist_by_run[run]}.get(ep, {})
        name = rep["file"].replace(".pth", "")
        jobs.append(OrderedDict(
            job_id=f"S10|{run}|{name}", run_id=rid, run_name=run, model=model, dataset=ds, seed=42,
            checkpoint=rep["file"], checkpoint_path=rep["path"], aliases=";".join(aliases),
            checkpoint_sha256=rep["sha256"], model_state_sha256=sh, checkpoint_bytes=rep["bytes"],
            config_hash=rep["config_hash"], epoch=ep,
            val_mIoU_subsampled_training=float(h["val_mIoU"]) if h else None,
            val_OA_subsampled_training=float(h["val_OA"]) if h else None,
            role="CANONICAL (Track A, validation-selected best.pth)" if canonical else "EXPLORATORY (Track B)",
            track="A" if canonical else "B",
            evaluation_config="Stage 08 BASE procedure: Experiment.infer coverage inference (KNN patches M=N=32768, "
                              "coverage_seed 0, mean over patches), fp16 autocast, torch seed 42 before each split, "
                              "no TTA; raw-point metrics via raw_to_sub (src.stage08.metrics)",
            expected_output=rel(PROJECT_ROOT / "outputs/stage10" / ds / "metrics" /
                                (f"S10|{run}|{name}".replace("|", "__") + ".json")),
            execution_status="PENDING"))
    jobs.sort(key=lambda j: (j["track"], j["run_id"], j["epoch"]))
    return jobs


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def run_inventory(log=print):
    rows, checks, hists = [], {}, {}
    for rid, run, model, ds in RUNS:
        row, ch, hist = audit_run(rid, run, model, ds, log)
        rows.append(row)
        checks[run] = ch
        hists[run] = hist
    files = discover(log)
    jobs = build_jobs(files, rows, hists)
    write_csv(R10 / "STAGE09_RUN_STATUS.csv", rows)
    alias_rows = [OrderedDict((k, f.get(k, "")) for k in
                              ("path", "run_name", "scope", "file", "bytes", "inode", "n_links", "sha256",
                               "model_state_sha256", "epoch", "best_epoch_at_save", "training_finished",
                               "eligible", "exclusion_reason")) for f in files]
    rep_of = {}
    for j in jobs:
        for a in j["aliases"].split(";"):
            rep_of[(j["run_name"], a)] = j["job_id"]
    for a in alias_rows:
        a["evaluation_job"] = rep_of.get((a["run_name"], a["file"]), "") if a["eligible"] else ""
    write_csv(R10 / "CHECKPOINT_ALIAS_MANIFEST.csv", alias_rows)
    write_csv(R10 / "EVALUATION_JOB_MANIFEST.csv", jobs)
    inv = {"created": now(), "runs": rows, "checks": checks, "files": files, "jobs": jobs,
           "counts": {"discovered": len(files), "official": sum(f["scope"] == "official" for f in files),
                      "preflight_excluded": sum(f["scope"] == "preflight" for f in files),
                      "eligible": sum(bool(f.get("eligible")) for f in files),
                      "unique_inodes_official": len({f["inode"] for f in files if f["scope"] == "official"}),
                      "unique_model_states": len(jobs),
                      "canonical_jobs": sum(j["track"] == "A" for j in jobs),
                      "exploratory_jobs": sum(j["track"] == "B" for j in jobs)}}
    return inv
