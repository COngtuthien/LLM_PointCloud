"""S05 - aggregate the Stage 10 job results (Stage 10 models only; integration with the historical methods is done
by src.stage10.reporting). Writes results/stage10/{ALL_CHECKPOINT_RESULTS_LONG, CANONICAL_BASELINE_RESULTS,
EVALUATION_SUMMARY, TRAINING_SUMMARY}.csv and per-job confusion matrices."""
from __future__ import annotations

import csv
from collections import OrderedDict

import numpy as np

from src.stage10.common import OUT10, R9, R10, class_names, job_file, load_json, save_json
from src.stage10.inventory import write_csv


def flat(job, res, split):
    e = res["splits"][split]
    m = e["settings"]["none"]
    names = class_names(job["dataset"])
    r = OrderedDict(
        job_id=job["job_id"], model=job["model"], dataset=job["dataset"], run_name=job["run_name"], seed=42,
        checkpoint=job["checkpoint"], aliases=job["aliases"], track=job["track"],
        role="canonical" if job["track"] == "A" else "exploratory", epoch=int(job["epoch"]),
        val_mIoU_subsampled_training=job["val_mIoU_subsampled_training"], split=split,
        mIoU=m["mIoU"], OA=m["OA"], mAcc=m["mAcc"], macro_F1=m["macro_F1"], weighted_F1=m["weighted_F1"],
        macro_precision=m["macro_precision"], voxel_mIoU=m["voxel_level"]["mIoU"], voxel_OA=m["voxel_level"]["OA"],
        top2_coverage=m.get("top2_coverage"), top3_coverage=m.get("top3_coverage"),
        mIoU_7class_excl_Road_marking=m.get("mIoU_7class_excl_Road_marking"),
        n_classes_in_mIoU=m["n_classes_in_mIoU"], raw_points_evaluated=m["n_points"],
        raw_points_ignored=e["coverage"]["raw_points_ignored_label"],
        raw_points_in_split=e["coverage"]["raw_points_in_split"],
        raw_prediction_coverage=e["coverage"]["raw_prediction_coverage"],
        voxels=e["voxels"], voxel_prediction_coverage=e["coverage"]["voxel_prediction_coverage"],
        subsampled_mIoU=e["subsampled_voxel_metrics_historical"].get("mIoU"),
        inference_seconds=e["inference_seconds"], peak_gpu_GB=e["peak_gpu_GB"],
        forward_points_per_second=(e.get("latency") or {}).get("points_per_second"),
        forward_ms_per_batch=(e.get("latency") or {}).get("ms_per_batch_mean"),
        crosscheck_cm_equal=m.get("crosscheck_historical_full_resolution_cm_equal"),
        reproduction=(e.get("validation_reproduction") or {}).get("status"),
        n_parameters=res["n_parameters_total"], checkpoint_bytes=job["checkpoint_bytes"],
        checkpoint_sha256=job["checkpoint_sha256"], model_state_sha256=job["model_state_sha256"],
        parameters_unchanged=res["parameters_unchanged"])
    for n in names:
        pc = m["per_class"][n]
        r[f"IoU__{n}"] = pc["IoU"]
        r[f"acc__{n}"] = pc["recall"]
        r[f"precision__{n}"] = pc["precision"]
        r[f"F1__{n}"] = pc["F1"]
        r[f"support__{n}"] = pc["support"]
    return r


def aggregate(log=print):
    inv = load_json(OUT10 / "INVENTORY.json")
    jobs = inv["jobs"]
    long, summ, canon = [], [], []
    (R10 / "tables").mkdir(parents=True, exist_ok=True)
    for j in jobs:
        res = load_json(job_file(j["dataset"], j["job_id"]), {})
        st = res.get("status", "MISSING")
        s = OrderedDict(job_id=j["job_id"], model=j["model"], dataset=j["dataset"], checkpoint=j["checkpoint"],
                        aliases=j["aliases"], epoch=j["epoch"], track=j["track"], status=st)
        if st == "COMPLETED":
            v, h = flat(j, res, "validation"), flat(j, res, "heldout")
            long += [v, h]
            s.update(val_mIoU=v["mIoU"], val_OA=v["OA"], heldout_mIoU=h["mIoU"], heldout_OA=h["OA"],
                     heldout_mAcc=h["mAcc"], gap_mIoU_pp=100 * (v["mIoU"] - h["mIoU"]),
                     reproduction=v["reproduction"], crosscheck_cm_equal=h["crosscheck_cm_equal"],
                     inference_seconds_heldout=h["inference_seconds"], peak_gpu_GB_heldout=h["peak_gpu_GB"])
            names = class_names(j["dataset"])
            cm = np.asarray(res["splits"]["heldout"]["settings"]["none"]["confusion_matrix"], dtype=np.int64)
            with open(R10 / "tables" / f"confusion_heldout__{j['run_name']}__{j['checkpoint'].replace('.pth', '')}.csv",
                      "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["true\\pred"] + names)
                for i, n in enumerate(names):
                    w.writerow([n] + cm[i].tolist())
            if j["track"] == "A":
                canon.append(h)
        summ.append(s)
    # exploratory best-held-out flag (reported separately; never replaces the canonical result)
    for ds_run in {j["run_name"] for j in jobs}:
        rows = [r for r in long if r["run_name"] == ds_run and r["split"] == "heldout"]
        if rows:
            b = max(rows, key=lambda r: r["mIoU"])
            for r in rows:
                r["is_best_heldout_checkpoint_EXPLORATORY"] = r is b
            vb = max((r for r in long if r["run_name"] == ds_run and r["split"] == "validation"), key=lambda r: r["mIoU"])
            for r in long:
                if r["run_name"] == ds_run:
                    r["is_best_validation_rawpoint_checkpoint"] = r["job_id"] == vb["job_id"]
    write_csv(R10 / "ALL_CHECKPOINT_RESULTS_LONG.csv", long)
    write_csv(R10 / "EVALUATION_SUMMARY.csv", summ)
    canon.sort(key=lambda r: (r["model"] != "PTv3", r["dataset"] != "Toronto3D"))
    write_csv(R10 / "CANONICAL_BASELINE_RESULTS.csv", canon)
    # training summary = Stage 09 training summary + Stage 10 audit verdict
    with open(R9 / "TRAINING_SUMMARY.csv") as f:
        ts = list(csv.DictReader(f))
    aud = {r["run_name"]: r for r in inv["runs"]}
    for r in ts:
        a = aud.get(r["run_name"], {})
        r["stage10_audit"] = a.get("verified")
        r["stop_reason"] = a.get("stop_reason")
        r["failed_checks"] = a.get("failed_checks")
    write_csv(R10 / "TRAINING_SUMMARY.csv", ts)
    n_ok = sum(s["status"] == "COMPLETED" for s in summ)
    save_json(R10 / "report_data" / "STAGE10_JOB_RESULTS_COMPACT.json",
              {"jobs": summ, "canonical": canon, "n_completed": n_ok, "n_jobs": len(summ)})
    return f"{n_ok}/{len(summ)} jobs aggregated; {len(canon)} canonical"
