"""Task 02/03/05/06 — verification of the eight previous-work runs (read-only, CPU only).

Writes results/analysis/verification/*.json and results/verified_experiment_inventory.json.
Nothing under outputs/previous_work is modified.

Usage: python -m src.analysis.verify_runs [--skip-ckpt] [--skip-protocol]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import os
import re
import time

import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree
from sklearn import metrics as skm

from src.analysis.common import (ANA, DATASETS_, RES, RUNS, class_names, confusion_w, derive, exp_dir,
                                 load_json, load_run_split, metrics_cm, save_json, split_scenes, voxel_counts)
from src.datasets.dataset_info import DATASETS, IGNORE, PREPROCESS, SPLIT_TRAIN, SPLIT_VAL
from src.utils.common import PROJECT_ROOT, config_hash, now

VER = ANA / "verification"
TOL = 1e-9


# ----------------------------------------------------------------------------- history replay

def read_history(ds, m):
    with open(exp_dir(ds, m) / "training_history.csv") as f:
        rows = list(csv.DictReader(f))
    return [{k: float(v) for k, v in r.items()} for r in rows]


def replay_stopping(hist, T):
    """Independent replay of the frozen early-stopping / extension rules on the logged val mIoU."""
    best, best_ep, ref, since, max_ep, ext = -1.0, -1, -1.0, 0, T["max_epochs"], False
    stop_ep, reason, ext_info = None, None, None
    for i, r in enumerate(hist):
        ep, s = i + 1, r["val_mIoU"]
        if s > best:
            best, best_ep = s, ep
        if s > ref + T["min_delta"]:
            ref, since = s, 0
        else:
            since += 1
        if ep == max_ep and not ext and max_ep < T["extension_max_epochs"]:
            w = T["ext_window"]
            prev = max((h["val_mIoU"] for h in hist[:ep - w]), default=-1.0)
            ext_info = {"at_epoch": ep, "best_epoch": best_ep, "best": best, "best_before_window": prev,
                        "gain": best - prev, "required_gain": T["ext_min_gain"],
                        "best_in_last_window": best_ep > ep - w}
            if best_ep > ep - w and best - prev >= T["ext_min_gain"]:
                max_ep, ext = T["extension_max_epochs"], True
            ext_info["extended"] = ext
        if T["early_stopping"] and ep >= T["min_epochs"] and since >= T["patience"]:
            stop_ep, reason = ep, "early_stopping"
            break
        if ep >= max_ep:
            stop_ep, reason = ep, "max_epochs"
            break
    return {"best_epoch": best_ep, "best": best, "stop_epoch": stop_ep, "reason": reason, "extended": ext,
            "max_epochs": max_ep, "extension_check": ext_info}


def history_checks(hist):
    ep = [int(r["epoch"]) for r in hist]
    tl = np.array([r["train_loss"] for r in hist])
    vl = np.array([r["val_loss"] for r in hist])
    vm = np.array([r["val_mIoU"] for r in hist])
    vo = np.array([r["val_OA"] for r in hist])
    d = np.diff(vm)
    ratio = tl[1:] / np.maximum(tl[:-1], 1e-12)
    return {"epochs_contiguous": ep == list(range(1, len(ep) + 1)),
            "losses_finite": bool(np.isfinite(tl).all() and np.isfinite(vl).all()),
            "val_metrics_in_range": bool(((vm >= 0) & (vm <= 1)).all() and ((vo >= 0) & (vo <= 1)).all()),
            "max_abs_epoch_delta_val_mIoU": float(np.abs(d).max()) if len(d) else 0.0,
            "epoch_of_max_val_mIoU_drop": int(np.argmin(d) + 2) if len(d) else None,
            "max_val_mIoU_drop": float(d.min()) if len(d) else 0.0,
            "max_train_loss_increase_ratio": float(ratio.max()) if len(ratio) else 1.0,
            "train_loss_first_last": [float(tl[0]), float(tl[-1])],
            "val_loss_min_epoch": int(np.argmin(vl) + 1),
            "val_loss_at_best_mIoU_vs_min": None}


# ----------------------------------------------------------------------------- checkpoints

def check_checkpoints(ds, m, n_params_expected):
    from src.models import build_model, count_parameters
    out = {}
    for name in ("best.pth", "last.pth"):
        p = exp_dir(ds, m) / "checkpoints" / name
        r = {"path": str(p), "size_bytes": p.stat().st_size}
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            st = ck["state"]
            model = build_model(m, len(class_names(ds)), ck["config"]["model_cfg"])
            model.load_state_dict(ck["model"], strict=True)
            finite = all(bool(torch.isfinite(t).all()) for t in ck["model"].values() if t.is_floating_point())
            r.update(readable=True, strict_load=True, all_tensors_finite=finite,
                     trainable_parameters=count_parameters(model),
                     state_epoch=st["epoch"], state_best_epoch=st["best_epoch"], state_best_score=st["best_score"],
                     stop_reason=st.get("stop_reason"), extended=st.get("extended"),
                     optimizer_updates=st.get("optimizer_updates"), adjustments=st.get("adjustments"),
                     seed=ck["config"]["seed"], config_hash=ck.get("config_hash"), saved_at=ck.get("saved_at"),
                     history_len=len(st.get("history", [])))
            r["params_match_summary"] = r["trainable_parameters"] == n_params_expected
            del ck, model
        except Exception as e:  # pragma: no cover
            r.update(readable=False, error=f"{type(e).__name__}: {e}")
        out[name] = r
    return out


# ----------------------------------------------------------------------------- metrics (independent)

def sk_metrics(W, pred, C):
    """Independent recomputation with scikit-learn (sample weights = raw-point counts)."""
    v, c = np.nonzero(W)
    w = W[v, c].astype(np.float64)
    yt, yp = c, pred[v]
    cm = skm.confusion_matrix(yt, yp, labels=list(range(C)), sample_weight=w)
    p, r, f, _ = skm.precision_recall_fscore_support(yt, yp, labels=list(range(C)), sample_weight=w,
                                                     zero_division=0)
    iou = skm.jaccard_score(yt, yp, labels=list(range(C)), sample_weight=w, average=None, zero_division=0)
    return {"OA": float(skm.accuracy_score(yt, yp, sample_weight=w)), "mIoU": float(iou.mean()),
            "mAcc": float(r.mean()), "macro_F1": float(f.mean()), "IoU": iou, "precision": p, "recall": r,
            "F1": f}, np.rint(cm).astype(np.int64)


def compare(a: dict, b: dict, keys=("OA", "mIoU", "mAcc", "macro_F1")):
    return {k: float(abs(a[k] - b[k])) for k in keys}


def verify_predictions(ds, m, split):
    C = len(class_names(ds))
    d = exp_dir(ds, m)
    man = load_json(d / f"predictions/{split}/manifest.json")
    R = load_run_split(ds, m, split)  # raises if sub_index != split voxels
    W, P = R["W"], R["P"]
    der = derive(P, W)
    res = {"split": split, "manifest_checkpoint": man["checkpoint"], "scenes": R["scenes"],
           "n_voxels": int(len(W)), "n_raw_labelled": int(W.sum())}
    # alignment checks
    res["sub_index_equals_split_voxels"] = True
    res["no_duplicate_indices"] = bool(len(np.unique(R["sub_index"].astype(np.int64) + R["scene"].astype(np.int64) * 10 ** 9)) == len(W))
    lab_saved = np.concatenate([np.load(d / f"predictions/{split}/{s}_labels.npy") for s in R["scenes"]])
    res["labels_equal_sub_labels"] = bool(np.array_equal(lab_saved, R["sub_labels"]))
    lg_finite = all(bool(np.isfinite(np.load(d / f"predictions/{split}/{s}_logits.npy", mmap_mode="r")).all())
                    for s in R["scenes"])
    res["logits_finite"] = lg_finite
    # fp16 reconstruction
    pred_saved = R["pred_saved"].astype(np.int64)
    agree = der["pred"] == pred_saved
    res["fp16_argmax_agreement_voxels"] = float(agree.mean())
    res["fp16_argmax_disagree_voxels"] = int((~agree).sum())
    mp_saved = np.concatenate([np.load(d / f"predictions/{split}/{s}_max_prob.npy") for s in R["scenes"]]).astype(np.float32)
    res["fp16_max_prob_abs_diff_max"] = float(np.abs(mp_saved - der["conf"]).max())
    res["fp16_max_prob_abs_diff_mean"] = float(np.abs(mp_saved - der["conf"]).mean())
    t3 = np.concatenate([np.load(d / f"predictions/{split}/{s}_top3_idx.npy") for s in R["scenes"]]).astype(np.int64)
    res["fp16_top3_set_agreement_voxels"] = float((np.sort(t3, 1) == np.sort(der["top3"], 1)).all(1).mean())
    # sub-resolution confusion (saved pred vs saved labels)
    lab = lab_saved.astype(np.int64)
    mk = lab != IGNORE
    cm_sub = np.bincount(lab[mk] * C + pred_saved[mk], minlength=C * C).reshape(C, C)
    # full-resolution confusion (independent: raw-count matrix x saved pred)
    cm_full = confusion_w(W, pred_saved, C)
    cm_full_fp16 = confusion_w(W, der["pred"], C)
    if split == "validation":
        off_full = np.load(d / "metrics/confusion_matrix.npy")
        off_sub = np.load(d / "metrics/validation_subsampled_confusion_matrix.npy")
        js = load_json(d / "metrics/validation_metrics.json")
        jf, jsb = js["validation_full_resolution"], js["validation_subsampled"]
    else:
        off_full = np.load(d / "metrics/heldout_confusion_matrix.npy")
        off_sub = None
        js = load_json(d / "metrics/heldout_metrics.json")
        jf, jsb = js["heldout_full_resolution"], js["heldout_subsampled"]
    res["cm_full_exact_match"] = bool(np.array_equal(cm_full, off_full))
    res["cm_full_max_abs_diff"] = int(np.abs(cm_full - off_full).max())
    if off_sub is not None:
        res["cm_sub_exact_match"] = bool(np.array_equal(cm_sub, off_sub))
    mine_full = metrics_cm(cm_full)
    sk_full, sk_cm = sk_metrics(W, pred_saved, C)
    res["sklearn_cm_equals_official"] = bool(np.array_equal(sk_cm, off_full))
    res["diff_independent_vs_official_full"] = compare(mine_full, jf)
    res["diff_sklearn_vs_official_full"] = compare(sk_full, jf)
    res["diff_sub_independent_vs_official"] = compare(metrics_cm(cm_sub), jsb)
    f16 = metrics_cm(cm_full_fp16)
    res["fp16_reconstructed_full_metrics"] = {k: f16[k] for k in ("OA", "mIoU", "mAcc", "macro_F1")}
    res["diff_fp16_vs_official_full"] = compare(f16, jf)
    # top-k
    top2 = (W[np.arange(len(W)), t3[:, 0]] + W[np.arange(len(W)), t3[:, 1]]).sum() / W.sum()
    top3 = (top2 * W.sum() + W[np.arange(len(W)), t3[:, 2]].sum()) / W.sum()
    res["diff_top2_full"] = float(abs(top2 - jf["top2_acc"]))
    res["diff_top3_full"] = float(abs(top3 - jf["top3_acc"]))
    res["n_points_match"] = int(W.sum()) == int(jf["n_points"])
    res["official_full"] = {k: jf[k] for k in ("OA", "mIoU", "mAcc", "macro_F1", "top2_acc", "top3_acc", "n_points")}
    res["official_sub"] = {k: jsb[k] for k in ("OA", "mIoU", "mAcc", "macro_F1", "n_points")}
    # predicted-class distribution (collapse check)
    pr = cm_full.sum(0) / cm_full.sum()
    res["predicted_class_share_full"] = pr
    res["all_classes_predicted"] = bool((cm_full.sum(0) > 0).all())
    res["max_predicted_class_share"] = float(pr.max())
    res["cm_full"] = cm_full
    res["passed"] = bool(res["cm_full_exact_match"] and res["labels_equal_sub_labels"] and res["logits_finite"]
                         and res["n_points_match"] and max(res["diff_sklearn_vs_official_full"].values()) < 1e-9
                         and res["no_duplicate_indices"])
    return res


def verify_train_export(ds, m):
    C = len(class_names(ds))
    d = exp_dir(ds, m) / "predictions/train"
    man = load_json(d / "manifest.json")
    cm = np.zeros((C, C), np.int64)
    idx_ok = True
    n = 0
    for s in man["files"]:
        sp = np.load(PROJECT_ROOT / "datasets/processed" / ds / s / "split.npy")
        idx = np.load(d / f"{s}_sub_index.npy").astype(np.int64)
        idx_ok &= bool(np.array_equal(idx, np.flatnonzero(sp == SPLIT_TRAIN)))
        lab = np.load(d / f"{s}_labels.npy").astype(np.int64)
        pr = np.load(d / f"{s}_pred.npy").astype(np.int64)
        mk = lab != IGNORE
        cm += np.bincount(lab[mk] * C + pr[mk], minlength=C * C).reshape(C, C)
        n += len(idx)
    tm = load_json(exp_dir(ds, m) / "metrics/train_metrics_subsampled.json")
    mine = metrics_cm(cm)
    return {"sub_index_equals_train_voxels": idx_ok, "n_voxels": n, "diff_vs_official": compare(mine, tm),
            "train_sub_metrics": {k: mine[k] for k in ("OA", "mIoU", "mAcc", "macro_F1")},
            "train_sub_IoU": mine["IoU"]}


# ----------------------------------------------------------------------------- timings

def parse_ts(s):
    return dt.datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")


def timings(ds, m, hist):
    d = exp_dir(ds, m)
    log = open(d / "training.log").read().splitlines()
    fe = [l for l in log if "final evaluation with best.pth" in l]
    t_final = parse_ts(fe[-1]) if fe else None
    t_end = dt.datetime.fromtimestamp(os.path.getmtime(d / "summary.md"))
    ep_s = np.array([r["epoch_seconds"] for r in hist])
    best_ep = int(np.argmax([r["val_mIoU"] for r in hist]) + 1)
    return {"training_wall_hours": float(ep_s.sum() / 3600), "mean_epoch_seconds": float(ep_s.mean()),
            "mean_train_seconds_per_epoch": float(np.mean([r["train_seconds"] for r in hist])),
            "mean_val_seconds_per_epoch": float(np.mean([r["val_seconds"] for r in hist])),
            "hours_to_best_epoch": float(ep_s[:best_ep].sum() / 3600),
            "final_evaluation_minutes": (t_end - t_final).total_seconds() / 60 if t_final else None,
            "peak_gpu_mem_gb": float(max(r["gpu_peak_mem_gb"] for r in hist))}


# ----------------------------------------------------------------------------- dataset / protocol

def protocol_checks(ds):
    spec = DATASETS[ds]
    C = len(spec["class_names"])
    root = PROJECT_ROOT / "datasets/processed" / ds
    st = load_json(root / "dataset_statistics.json")
    out = {"dataset": ds, "class_names": spec["class_names"], "raw_to_train": spec["raw_to_train"],
           "train_pool": spec["train_pool"], "heldout": spec["heldout"], "unlabeled_test": spec["unlabeled_test"],
           "preprocess": PREPROCESS, "scenes": {}}
    tr_counts = np.zeros(C, np.int64)
    for s in spec["train_pool"] + spec["heldout"] + spec["unlabeled_test"]:
        meta = load_json(root / s / "meta.json")
        r = {"role": meta["role"], "n_raw": meta["n_raw"], "n_sub": meta["n_sub"], "grid_size": meta["grid_size"],
             "fields_used": meta["fields_used"], "ignored_raw": meta["ignored_raw"],
             "raw_label_value_counts": meta["raw_label_value_counts"],
             "split_counts_sub": meta["split_counts_sub"], "split_counts_raw": meta["split_counts_raw"],
             "class_counts_by_split_raw": meta.get("class_counts_by_split_raw"),
             "class_counts_by_split_sub": meta.get("class_counts_by_split_sub"),
             "points_per_voxel_mean": meta["points_per_voxel_mean"]}
        r2s = np.load(root / s / "raw_to_sub.npy", mmap_mode="r")
        sp = np.load(root / s / "split.npy")
        r["raw_to_sub_len_ok"] = len(r2s) == meta["n_raw"]
        r["raw_to_sub_range_ok"] = bool(int(np.max(r2s)) < meta["n_sub"] and int(np.min(r2s)) >= 0)
        r["xyz_only"] = set(meta["fields_used"]) <= {"x", "y", "z", spec["label_field"]}
        if meta["role"] == "train_pool":
            tr_counts += np.array(meta["class_counts_by_split_sub"]["train"])
            xyz = np.load(root / s / "sub_xyz.npy", mmap_mode="r")
            val = np.asarray(xyz[np.flatnonzero(sp == SPLIT_VAL)])
            trn = np.asarray(xyz[np.flatnonzero(sp == SPLIT_TRAIN)])
            dmin, _ = cKDTree(val).query(trn, k=1, distance_upper_bound=20.0, workers=8)
            r["min_train_val_distance_m"] = float(dmin.min())
            r["train_voxels_within_5m_of_val"] = int((dmin < 5.0).sum())
            sinfo = meta["split_protocol"]
            r["val_window_t"] = sinfo["val_t_interval"]
            r["val_window_start_quantile"] = sinfo["window_start_quantile"]
            # voxel purity ceilings on validation (full-resolution)
            vc = voxel_counts(ds, "validation", s)
            W = vc["W"]
            r["val_voxel_majority_ceiling_OA"] = float(W.max(1).sum() / W.sum())
            sl = vc["sub_labels"].astype(np.int64)
            ok = sl != IGNORE
            r["val_sub_label_ceiling_OA"] = float(W[np.flatnonzero(ok), sl[ok]].sum() / W.sum())
            r["val_raw_labelled"] = int(W.sum())
        out["scenes"][s] = r
    freq = tr_counts / tr_counts.sum()
    w = 1.0 / np.sqrt(freq + 1e-6)
    w = w / (w * freq).sum()
    out["class_weights_recomputed_from_train_only"] = bool(np.allclose(w, st["ce_class_weights_inv_sqrt_freq"]))
    out["ce_class_weights"] = st["ce_class_weights_inv_sqrt_freq"]
    # dataset-level validation ceilings
    Ws = [voxel_counts(ds, "validation", s)["W"] for s in spec["train_pool"]]
    Wall = np.concatenate(Ws)
    cm = confusion_w(Wall, Wall.argmax(1), C)
    mc = metrics_cm(cm)
    out["val_voxel_majority_ceiling"] = {"OA": mc["OA"], "mIoU": mc["mIoU"], "IoU": mc["IoU"]}
    Wh = np.concatenate([voxel_counts(ds, "heldout", s)["W"] for s in spec["heldout"]])
    mh = metrics_cm(confusion_w(Wh, Wh.argmax(1), C))
    out["heldout_voxel_majority_ceiling"] = {"OA": mh["OA"], "mIoU": mh["mIoU"]}
    return out


def dense_propagation_oracle(ds, M=16384, N=4096, seed=0):
    """Reconstruct the coverage/propagation path of the N<M pipelines (PointNet++, DGCNN) with one-hot
    ground truth as logits (CPU only, identical patch centres and random subsets as the final eval)."""
    from src.datasets.patch_dataset import CoveragePatches, SplitCloud
    C = len(class_names(ds))
    cloud = SplitCloud(ds, "validation")
    cov = CoveragePatches(cloud, M, N, seed=seed)
    acc = [np.zeros((n, C), np.float32) for n in cloud.sizes]
    for i in range(len(cov)):
        b = cov[i]
        si = b["scene"]
        lab = b["labels"].copy()
        lab[lab == IGNORE] = 0
        oh = np.eye(C, dtype=np.float32)[lab] * 10
        np.add.at(acc[si], b["nbr"], oh[b["prop"]])
    preds = [a.argmax(1) for a in acc]
    cm_sub = np.zeros((C, C), np.int64)
    Wl, pl = [], []
    for si, s in enumerate(cloud.scenes):
        lab = cloud.labels[si].astype(np.int64)
        mk = lab != IGNORE
        cm_sub += np.bincount(lab[mk] * C + preds[si][mk], minlength=C * C).reshape(C, C)
        Wl.append(voxel_counts(ds, "validation", s)["W"])
        pl.append(preds[si])
    ms = metrics_cm(cm_sub)
    mf = metrics_cm(confusion_w(np.concatenate(Wl), np.concatenate(pl), C))
    return {"n_patches": len(cov), "M": M, "N": N, "oracle_sub_OA": ms["OA"], "oracle_sub_mIoU": ms["mIoU"],
            "oracle_full_OA": mf["OA"], "oracle_full_mIoU": mf["mIoU"], "oracle_full_IoU": mf["IoU"]}


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ckpt", action="store_true")
    ap.add_argument("--skip-protocol", action="store_true")
    ap.add_argument("--runs", nargs="*")
    args = ap.parse_args()
    torch.set_num_threads(4)
    t0 = time.time()
    if not args.skip_protocol:
        prot = {}
        for ds in DATASETS_:
            print("protocol", ds, flush=True)
            prot[ds] = protocol_checks(ds)
            print("dense oracle", ds, flush=True)
            prot[ds]["dense_pipeline_oracle_validation"] = dense_propagation_oracle(ds)
        prot["smoke_oracle_reference"] = load_json(PROJECT_ROOT / "research_logs/smoke_tests.json")
        save_json(VER / "protocol_checks.json", prot)
    from src.training.trainer import load_config
    registry = load_json(PROJECT_ROOT / "research_logs/experiment_registry.json")["experiments"]
    for ds, m in RUNS:
        if args.runs and f"{ds}/{m}" not in args.runs:
            continue
        print("run", ds, m, flush=True)
        d = exp_dir(ds, m)
        cfg = yaml.safe_load(open(d / "config.yaml"))
        fresh = load_config(ds, m)
        st = load_json(d / "status.json")
        summ = load_json(d / "model_summary.json")
        hist = read_history(ds, m)
        rep = replay_stopping(hist, cfg["train"])
        r = {"dataset": ds, "model": m, "status_json": st, "registry": registry[f"{ds}/{m}"],
             "config": {"seed": cfg["seed"], "dataset": cfg["dataset"], "model": cfg["model"],
                        "input": cfg["input"], "train": cfg["train"], "model_cfg": cfg["model_cfg"],
                        "augmentation": cfg["augmentation"],
                        "config_hash_run": config_hash(cfg), "config_hash_frozen_now": config_hash(fresh),
                        "matches_frozen_config": config_hash(cfg) == config_hash(fresh)},
             "model_summary": summ, "history_len": len(hist), "history_checks": history_checks(hist),
             "replay": rep, "timings": timings(ds, m, hist)}
        r["consistency"] = {
            "replay_best_epoch_matches": rep["best_epoch"] == st["best_epoch"],
            "replay_best_score_matches": abs(rep["best"] - st["best_val_mIoU"]) < TOL,
            "replay_stop_epoch_matches": rep["stop_epoch"] == st["epoch"] == len(hist),
            "seed_is_42": cfg["seed"] == 42,
            "no_resume_or_adjustment": (r["registry"]["oom_reductions"] == 0 and r["registry"]["crash_retries"] == 0
                                        and "resumed" not in open(d / "training.log").read()),
            "final_eval_reproduces_best_score": abs(
                load_json(d / "metrics/validation_metrics.json")["validation_subsampled"]["mIoU"]
                - st["best_val_mIoU"]) < 1e-9,
        }
        if not args.skip_ckpt:
            r["checkpoints"] = check_checkpoints(ds, m, summ["trainable_parameters"])
            b = r["checkpoints"]["best.pth"]
            la = r["checkpoints"]["last.pth"]
            r["consistency"].update(
                best_ckpt_epoch_matches=b.get("state_best_epoch") == st["best_epoch"],
                last_ckpt_epoch_matches=la.get("state_epoch") == len(hist),
                ckpt_history_len_matches=la.get("history_len") == len(hist),
                checkpoints_readable=bool(b.get("readable") and la.get("readable")),
                checkpoints_finite=bool(b.get("all_tensors_finite") and la.get("all_tensors_finite")))
        r["validation"] = verify_predictions(ds, m, "validation")
        r["heldout"] = verify_predictions(ds, m, "heldout")
        r["train_export"] = verify_train_export(ds, m)
        r["all_checks_passed"] = bool(all(r["consistency"].values()) and r["validation"]["passed"]
                                      and r["heldout"]["passed"]
                                      and r["train_export"]["sub_index_equals_train_voxels"])
        save_json(VER / f"run_{ds}_{m}.json", r)
        print("  passed:", r["all_checks_passed"], {k: v for k, v in r["consistency"].items() if not v},
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
