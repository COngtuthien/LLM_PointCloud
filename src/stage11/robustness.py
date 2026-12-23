"""Stage 11D - LiDAR corruption robustness of the PointNet++ seed-42 family (E0, E1, E2, E3-CPAR, LG-CPAR).

No training. Each condition (dataset, corruption, level, corruption seed) corrupts the RAW held-out scene, re-voxelises
it with the frozen preprocessing (0.06 m grid_subsample), recomputes every dependent quantity with
src.stage11.pipeline.Family (backbone R2 -> context -> gate -> heads; nothing reused from clean caches) and evaluates
at raw-point level on the retained points. Every model sees the identical corrupted input.

Evaluation support: degradation compares clean and corrupted predictions on the SAME retained labelled raw points (the
clean prediction of a retained point = its clean-cloud voxel prediction), so class-composition changes caused by point
removal cannot inflate or deflate the degradation. mIoU = nanmean over classes present in the retained ground truth or
predicted (historical convention); classes absent from the retained ground truth are listed per condition.
"""
from __future__ import annotations

import numpy as np
import torch

from src.analysis.common import metrics_cm
from src.datasets.dataset_info import DATASETS, PREPROCESS
from src.datasets.preprocess import grid_subsample
from src.stage11.common import CORRUPTIONS, OUT11, class_names, load_json, now, save_json, timer
from src.stage11.corruption import corrupt, load_raw_scene
from src.stage11.pipeline import METHODS, Family, MemCloud, clean_heldout_cloud, heldout_raw_mapping

ROB = OUT11 / "robustness"


def cm_raw(lab, pred, C):
    m = lab != 255
    return np.bincount(lab[m].astype(np.int64) * C + pred[m].astype(np.int64), minlength=C * C).reshape(C, C)


def summarise(cm, names):
    m = metrics_cm(cm)
    return {"mIoU": m["mIoU"], "OA": m["OA"], "mAcc": m["mAcc"], "macro_F1": m["macro_F1"],
            "IoU": dict(zip(names, m["IoU"])), "support": dict(zip(names, m["support"])), "n": m["n"],
            "confusion_matrix": cm.tolist()}


def clean_path(ds):
    return ROB / ds / "clean_raw_predictions.npz"


def run_clean(ds, device, fam=None, log=print):
    out = ROB / ds / "CLEAN.json"
    if load_json(out, {}).get("status") == "COMPLETED" and clean_path(ds).exists():
        return load_json(out)
    fam = fam or Family(ds, device)
    names = class_names(ds)
    C = len(names)
    scene = DATASETS[ds]["heldout"][0]
    t = timer()
    cloud = clean_heldout_cloud(ds)
    preds, T, arrs = fam.run(cloud)
    pos = heldout_raw_mapping(ds, scene)
    lab = load_raw_scene_labels(ds, scene)
    raw = {m: preds[m][pos].astype(np.uint8) for m in METHODS}
    ROB.joinpath(ds).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(clean_path(ds), **raw)
    res = {"dataset": ds, "scene": scene, "condition": "clean (severity 0)", "n_raw": int(len(lab)),
           "n_voxels": int(cloud.sizes.sum()), "methods": {}, "timings": {k: v for k, v in T.items() if k != "backbone_info"},
           "seconds": t()}
    for m in METHODS:
        res["methods"][m] = summarise(cm_raw(lab, raw[m], C), names)
    res.update(status="COMPLETED", finished=now(), cross_check_note="E0/LG-CPAR clean mIoU are compared with "
               "the Stage 08/11C held-out results by the verifier")
    save_json(out, res)
    log(f"[11D] {ds} clean: " + " ".join(f"{m} {res['methods'][m]['mIoU']:.4f}" for m in METHODS))
    return res


def load_raw_scene_labels(ds, scene):
    from src.stage11.common import PROJECT_ROOT
    return np.load(PROJECT_ROOT / "datasets/processed" / ds / scene / "raw_labels.npy")


def cond_path(ds, kind, level, cseed):
    return ROB / ds / kind / f"{kind}_{level:g}_cs{cseed}.json"


def run_kind(ds, kind, device, log=print):
    """All levels x corruption seeds of one corruption type on one dataset (resumable per condition)."""
    names = class_names(ds)
    C = len(names)
    scene = DATASETS[ds]["heldout"][0]
    fam = Family(ds, device)
    run_clean(ds, device, fam, log)
    clean = np.load(clean_path(ds))
    clean = {m: clean[m] for m in METHODS}
    xyz, lab = load_raw_scene(ds, scene)
    done = 0
    for lv in CORRUPTIONS[kind]["levels"]:
        for cs in (42, 123, 2027):
            p = cond_path(ds, kind, lv, cs)
            if load_json(p, {}).get("status") == "COMPLETED":
                continue
            t = timer()
            xc, ret, info = corrupt(xyz, kind, lv, cs)
            lc = lab[ret]
            t_c = t()
            sub_xyz, sub_lab, inv, cnt = grid_subsample(xc, lc, PREPROCESS["grid_size"], C)
            del xc
            cloud = MemCloud(ds, "heldout", [scene], [sub_xyz], [sub_lab])
            t_v = t() - t_c
            preds, T, _ = fam.run(cloud)
            inv = inv.astype(np.int64)
            res = {"dataset": ds, "scene": scene, "kind": kind, "level": lv, "corruption_seed": cs, "corruption": info,
                   "n_raw_retained": int(len(ret)), "n_raw_labelled_retained": int((lc != 255).sum()),
                   "n_voxels_corrupted": int(len(sub_xyz)),
                   "n_voxels_clean": load_json(ROB / ds / "CLEAN.json", {}).get("n_voxels"),
                   "timings": {k: v for k, v in T.items() if k != "backbone_info"}, "corruption_seconds": t_c,
                   "voxelisation_seconds": t_v, "methods": {}}
            for m in METHODS:
                rc = preds[m][inv]
                res["methods"][m] = {"corrupted": summarise(cm_raw(lc, rc, C), names),
                                     "clean_same_support": summarise(cm_raw(lc, clean[m][ret], C), names)}
            gt_present = [names[i] for i in range(C) if (lc == i).any()]
            res["classes_present_retained"] = gt_present
            res["classes_absent_retained"] = [n for n in names if n not in gt_present]
            res.update(status="COMPLETED", finished=now(), seconds=t())
            save_json(p, res)
            done += 1
            log(f"[11D] {ds} {kind} {lv:g} cs{cs}: E0 {res['methods']['E0']['corrupted']['mIoU']:.4f} "
                f"LG {res['methods']['LG_CPAR']['corrupted']['mIoU']:.4f} ({t():.0f}s)")
            del cloud, preds, sub_xyz, sub_lab, inv
            torch.cuda.empty_cache()
    return done
