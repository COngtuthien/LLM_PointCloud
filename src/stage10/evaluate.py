"""Stage 10 evaluation of one Stage 09 checkpoint = the Stage 08 "BASE" procedure for the four historical baselines.

Identical to src.stage08.evaluate.run_baseline (PointNet++ MSG / DGCNN / RandLA-Net / KPConv):
  * coverage inference `Experiment.infer` (inherited unchanged by Stage09Experiment): deterministic KNN coverage
    patches (coverage_seed 0), logits averaged over patches on the 0.06 m voxel cloud of the split; no TTA;
  * raw-point metrics: every labelled raw point inherits its voxel prediction via raw_to_sub
    (src.stage08.metrics.full_metrics on the W count matrix; ignore label 255 excluded); voxel-level secondary;
  * cross-check: the historical `full_resolution_eval` must give the identical raw-point confusion matrix.
Architecture-specific (documented): Stage09Experiment.forward uses fp16 autocast (Stage 09 training precision;
historical baselines bf16); PTv3 / LitePT shuffle their serialization orders with the CPU torch RNG on every
forward pass, so torch is re-seeded (42) before each split pass for bit-reproducible results.
Validation is evaluated FIRST; its reproduction of the Stage 09 training-time validation metric gates the held-out
pass. Model weights are hashed before/after; no optimizer exists in the computation, gradients are disabled.
"""
from __future__ import annotations

import numpy as np
import torch

from src.analysis.common import voxel_counts
from src.stage08 import metrics as M
from src.stage08.evaluate import Truth, evaluate_prediction
from src.stage08.models import frozen_hash, torch_load
from src.stage10.common import (EVAL_TORCH_SEED, OUT9, OUT10, PROJECT_ROOT, REPRO_HARD_STOP, REPRO_TOL_FULL, SPLITS,
                                class_names, job_file, load_json, now, pred_file, save_json, tiles_file, timer)


def seed_all(s=EVAL_TORCH_SEED):
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def build(job, device):
    from src.stage09.experiment import Stage09Experiment
    path = PROJECT_ROOT / job["checkpoint_path"]
    ck = torch_load(path, "cpu")
    cfg = ck["config"]
    ex = Stage09Experiment(cfg, OUT10 / "runtime" / job["run_name"], device=str(device), log_to_console=False)
    res = ex.model.load_state_dict(ck["model"], strict=True)       # raises on any missing / unexpected key
    ex.model.eval()
    for p in ex.model.parameters():
        p.requires_grad_(False)
    ex.optimizer = None                                             # no optimizer can ever be stepped
    info = {"missing_keys": list(res.missing_keys), "unexpected_keys": list(res.unexpected_keys),
            "saved_epoch": ck["state"]["epoch"], "best_epoch_at_save": ck["state"]["best_epoch"],
            "config_hash": ck["config_hash"], "n_parameters_total": ex.n_params_total,
            "n_parameters_trainable_in_training": ex.n_params}
    del ck
    return ex, info


def run_job(job, proto_hash, device, progress=print):
    ds, jid = job["dataset"], job["job_id"]
    names = class_names(ds)
    ex, info = build(job, device)
    h0 = frozen_hash(ex.model)
    if h0 != job["model_state_sha256"]:
        raise RuntimeError(f"{jid}: model state hash after load differs from the inventory hash")
    res = {"job_id": jid, "kind": "stage10_baseline", "dataset": ds, "method": job["model"], "run_name": job["run_name"],
           "checkpoint": job["checkpoint"], "aliases": job["aliases"].split(";"), "track": job["track"],
           "role": job["role"], "checkpoint_path": job["checkpoint_path"], "checkpoint_sha256": job["checkpoint_sha256"],
           "procedure": "Stage 08 BASE: Experiment.infer (coverage KNN patches, mean over patches) + raw_to_sub "
                        "full-resolution reprojection; fp16 autocast; torch seed 42 before each split; no TTA",
           "started": now(), "splits": {}, **info}
    s9val = load_json(OUT9 / job["run_name"] / "metrics/validation_metrics.json", {})
    tiles = None
    for split in SPLITS:
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        seed_all()
        t = timer()
        logits, lat = ex.infer(split, measure_latency=split == "heldout")
        t_inf = t()
        cloud = ex.cloud(split)
        tr = Truth(ds, split, cloud.scenes)
        for si in range(len(cloud.scenes)):
            if not np.array_equal(cloud.index[si], tr.index[si]):
                raise RuntimeError("voxel order mismatch between SplitCloud and voxel_counts")
        L = torch.cat(logits)
        if not torch.isfinite(L).all():
            raise FloatingPointError(f"{jid} {split}: non-finite logits")
        top3 = L.topk(3, 1)[1].numpy().astype(np.int64)
        t = timer()
        met, tl = evaluate_prediction(tr, top3[:, 0], names, tiles=split == "heldout")
        t_met = t()
        met.update(M.top_k_coverage(tr.W, top3))
        if ds == "Toronto3D":
            met["mIoU_7class_excl_Road_marking"] = M.miou_excluding(met["confusion_matrix"], names.index("Road_marking"))
        vc = [voxel_counts(ds, split, s) for s in cloud.scenes]
        n_raw_split = int(sum(v["n_raw_split"] for v in vc))
        n_raw_ign = int(sum(v["n_raw_ignored"] for v in vc))
        cov = {"voxels_in_split": int(sum(len(i) for i in tr.index)), "voxels_predicted": int(len(top3)),
               "voxel_prediction_coverage": float(len(top3) / sum(len(i) for i in tr.index)),
               "raw_points_in_split": n_raw_split, "raw_points_ignored_label": n_raw_ign,
               "raw_points_evaluated": float(met["n_points"]),
               "raw_prediction_coverage": float(met["n_points"] / max(n_raw_split - n_raw_ign, 1)),
               "scenes": list(cloud.scenes)}
        sub, _ = ex.evaluate_sub(split, logits)
        entry = {"settings": {"none": met}, "inference_seconds": t_inf, "metric_seconds": t_met, "latency": lat,
                 "voxels": int(len(top3)), "coverage": cov,
                 "subsampled_voxel_metrics_historical": {k: sub[k] for k in ("mIoU", "OA", "mAcc") if k in sub},
                 "peak_gpu_GB": torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else None}
        if split == "validation":
            rep = {}
            if job["checkpoint"] == "best.pth" and s9val:
                ref_full = s9val["validation_full_resolution"]["mIoU"]
                rep["stage09_final_validation_full_mIoU"] = ref_full
                rep["stage09_final_validation_sub_mIoU"] = s9val["validation_subsampled"]["mIoU"]
                rep["abs_diff_full"] = abs(met["mIoU"] - ref_full)
            if job.get("val_mIoU_subsampled_training") not in (None, ""):
                rep["training_history_val_sub_mIoU"] = float(job["val_mIoU_subsampled_training"])
                rep["abs_diff_sub_vs_history"] = abs(sub["mIoU"] - float(job["val_mIoU_subsampled_training"]))
            d = max(rep.get("abs_diff_full", 0.0), rep.get("abs_diff_sub_vs_history", 0.0))
            rep["max_abs_diff"] = d
            rep["status"] = "REPRODUCED" if d <= REPRO_TOL_FULL else ("DEVIATION" if d <= REPRO_HARD_STOP else "FAILED")
            entry["validation_reproduction"] = rep
            res["validation_reproduction"] = rep
            progress(f"{jid} validation: raw mIoU {met['mIoU']:.4f} OA {met['OA']:.4f} sub mIoU {sub['mIoU']:.4f} "
                     f"reproduction {rep['status']} (max |d| {d:.4f})")
            if rep["status"] == "FAILED":
                raise RuntimeError(f"{jid}: validation reproduction failed (|d|={d:.4f}); held-out pass not run")
            np.savez_compressed(pred_file(ds, jid, split), top3=top3.astype(np.uint8))
        else:
            tiles = tl
            _, cm_ref = ex.full_resolution_eval(split, logits)    # historical implementation (cross-check)
            met["crosscheck_historical_full_resolution_cm_equal"] = bool(np.array_equal(cm_ref, met["confusion_matrix"]))
            if not met["crosscheck_historical_full_resolution_cm_equal"]:
                raise RuntimeError(f"{jid}: raw-point confusion differs from full_resolution_eval")
            np.savez_compressed(pred_file(ds, jid, split), logits=L.numpy().astype(np.float16),
                                top3=top3.astype(np.uint8))
            progress(f"{jid} heldout: raw mIoU {met['mIoU']:.4f} OA {met['OA']:.4f} ({t_inf:.0f}s)")
        res["splits"][split] = entry
        del logits, L
    h1 = frozen_hash(ex.model)
    grads = any(p.grad is not None for p in ex.model.parameters())
    res.update(model_state_sha256_before=h0, model_state_sha256_after=h1, parameters_unchanged=h0 == h1,
               any_gradient_present=grads)
    if h0 != h1 or grads:
        raise RuntimeError(f"{jid}: model state changed / gradients present during inference")
    if tiles is not None:
        np.savez_compressed(tiles_file(ds, jid), none=tiles)
    res.update(status="COMPLETED", protocol_sha256=proto_hash, finished=now())
    save_json(job_file(ds, jid), res)
    del ex
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def smoke(jobs, device, n_batches=2, log=print):
    """Development-validation smoke test of every canonical checkpoint: strict load, forward on a few coverage
    patches, output shape / finiteness, seeded determinism, unchanged weights. No held-out data is touched."""
    from src.stage09.models import count_parameters
    out = {"created": now(), "split": "validation (development)", "batches_per_model": n_batches, "runs": {}}
    for job in jobs:
        if job["track"] != "A":
            continue
        ex, info = build(job, device)
        h0 = frozen_hash(ex.model)
        cov = ex.coverage("validation")
        loader = torch.utils.data.DataLoader(cov, batch_size=ex.mcfg.get("eval_batch_size", ex.mcfg["batch_size"]),
                                             shuffle=False, num_workers=0, collate_fn=ex.collate)
        r = {"strict_load": True, **info, "batches": []}
        it = iter(loader)
        with torch.no_grad():
            for _ in range(n_batches):
                b = next(it)
                from src.training.trainer import to_device
                b = to_device(b, ex.device)
                seed_all()
                a = ex.forward(b)
                seed_all()
                a2 = ex.forward(b)
                lab = b["labels"].reshape(-1)
                m = lab != 255
                r["batches"].append({"points": int(sum(b["lengths"])), "voxels": int(b["v_coord"].shape[0]),
                                     "logits_shape": list(a.shape), "finite": bool(torch.isfinite(a).all()),
                                     "seeded_repeat_max_abs_diff": float((a - a2).abs().max()),
                                     "acc_on_labelled_points": float((a.argmax(1)[m] == lab[m]).float().mean())})
        r["shape_ok"] = all(x["logits_shape"] == [x["points"], ex.C] for x in r["batches"])
        r["finite_ok"] = all(x["finite"] for x in r["batches"])
        r["weights_unchanged"] = frozen_hash(ex.model) == h0
        r["parameters_counted"] = count_parameters(ex.model, trainable_only=False)
        r["ok"] = r["shape_ok"] and r["finite_ok"] and r["weights_unchanged"] and not info["missing_keys"] \
            and not info["unexpected_keys"]
        out["runs"][job["run_name"]] = r
        log(f"smoke {job['run_name']}: ok={r['ok']} acc={[round(x['acc_on_labelled_points'], 3) for x in r['batches']]}"
            f" repeat|d|={[x['seeded_repeat_max_abs_diff'] for x in r['batches']]}")
        del ex
        torch.cuda.empty_cache()
    out["all_ok"] = all(r["ok"] for r in out["runs"].values())
    return out
