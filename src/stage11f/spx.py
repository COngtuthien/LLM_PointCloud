"""SPX|ds|seed : single-pass (SP) feature / logit caches of a frozen PointNet++ MSG checkpoint + semantic context.

Single-pass = src.stage11.backbones.extract_native(ex, "PointNet2_MSG", split), i.e. the unchanged Experiment.infer
coverage procedure of the run's frozen config (the procedure that produced every historical PointNet++ BASE result) with
the read-only fp1 feature tap averaged by the same NN propagation and counts. Logits, top-3 (torch.topk on fp32 CPU
logits), softmax margin / entropy and features are all recomputed from the SP outputs; nothing multipass-derived is
reused. The semantic context descriptors are recomputed from the SP probabilities with the historical recipe
(src.stage11.context.semantic_scene, all voxels, split-restricted KD-tree); the geometric descriptors depend only on XYZ
and are the shared Stage 11 geometry cache.

Cross-checks written to EXTRACTION_REPORT.json:
  * top-1 agreement with the stored BASE predictions of the same checkpoint (seed 42: Stage 08 BASE held-out /
    previous-work validation export; seeds 123 / 2027: Stage 11B BASE) - the SP cache must reproduce them;
  * SP vs MP shift diagnostics (top-1 agreement, feature differences, margin, Jaccard of the 5 % gates).
"""
from __future__ import annotations

import shutil
import time

import numpy as np

from src.stage11f.common import (class_names, geo_dir, load_json, mp_feat_dir, now, rel, save_json, sp_cache_root,
                                 sp_feat_dir, sp_sem_dir)

SPLITS = ("validation", "heldout")


def build_semantic_sp(ds, seed, split, workers=8, log=print):
    from src.datasets.patch_dataset import SplitCloud
    from src.stage11 import caches as C11
    from src.stage11 import context as ctxm
    from src.ugl_net.context_features import feature_names
    d = sp_sem_dir(ds, seed, split)
    if C11.complete(d, C11.SCHEMA_S):
        return load_json(d / "manifest.json")
    fd = sp_feat_dir(ds, seed, split)
    fman = C11.load_feature_split(fd)
    C = len(class_names(ds))
    cloud = SplitCloud(ds, split)
    if cloud.scenes != fman["scenes"]:
        raise RuntimeError("scene order differs between SplitCloud and SP feature cache")
    part = d.with_name(d.name + ".partial")
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True)
    info, t0 = {}, time.time()
    for si, scene in enumerate(cloud.scenes):
        ts = time.time()
        if not np.array_equal(np.load(fd / f"{scene}_sub_index.npy"), cloud.index[si]):
            raise RuntimeError(f"{scene}: voxel order mismatch")
        s, nb = ctxm.semantic_scene(cloud.points[si], cloud.trees[si], np.load(fd / f"{scene}_logits.npy"),
                                    np.load(fd / f"{scene}_top3_idx.npy"), np.load(fd / f"{scene}_margin.npy"),
                                    np.load(fd / f"{scene}_entropy.npy"), C, workers)
        np.save(part / f"{scene}_sem.npy", s)
        info[scene] = {"n_voxels": int(len(s)), "seconds": time.time() - ts, "nonfinite_replaced": nb}
        log(f"[semantic-SP] {ds}/{split}/{scene}: {time.time() - ts:.0f}s")
    _, sn = feature_names(C, class_names(ds))
    man = {"schema": C11.SCHEMA_S, "dataset": ds, "split": split, "arch": "PointNet2_MSG", "seed": seed,
           "protocol": "single_pass", "scenes": cloud.scenes, "sizes": [int(x) for x in cloud.sizes],
           "feature_names": sn, "uses_ground_truth": False, "source_feature_cache_created": fman["created"],
           "complete": True, "scene_info": info, "construction_seconds": time.time() - t0, "created": now(),
           "disk_bytes": sum(f.stat().st_size for f in part.iterdir())}
    C11._commit(part, d, man)
    return man


def shift_diagnostics(ds, seed, split):
    """SP vs MP outputs of the same checkpoint on the same voxels (label-free)."""
    from src.ugl_net.uncertainty_gate import scene_ranks, select
    a, b = sp_feat_dir(ds, seed, split), mp_feat_dir(ds, seed, split)
    ma, mb = load_json(a / "manifest.json"), load_json(b / "manifest.json")
    if ma["scenes"] != mb["scenes"] or ma["sizes"] != mb["sizes"]:
        raise RuntimeError("SP / MP cache layout differs")
    t1a, t1b, mga, mgb, fd_abs, cos, n = [], [], [], [], 0.0, 0.0, 0
    fa_m, fb_m = 0.0, 0.0
    for s in ma["scenes"]:
        if not np.array_equal(np.load(a / f"{s}_sub_index.npy"), np.load(b / f"{s}_sub_index.npy")):
            raise RuntimeError("voxel order differs")
        t1a.append(np.load(a / f"{s}_top3_idx.npy")[:, :2].astype(np.int64))
        t1b.append(np.load(b / f"{s}_top3_idx.npy")[:, :2].astype(np.int64))
        mga.append(np.load(a / f"{s}_margin.npy"))
        mgb.append(np.load(b / f"{s}_margin.npy"))
        Fa = np.load(a / f"{s}_features.npy", mmap_mode="r")
        Fb = np.load(b / f"{s}_features.npy", mmap_mode="r")
        for c in range(0, len(Fa), 1_000_000):
            x = np.asarray(Fa[c:c + 1_000_000], np.float32)
            y = np.asarray(Fb[c:c + 1_000_000], np.float32)
            fd_abs += float(np.abs(x - y).mean(1).sum())
            nx, ny = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
            cos += float(((x * y).sum(1) / np.maximum(nx * ny, 1e-12)).sum())
            fa_m += float(nx.sum())
            fb_m += float(ny.sum())
            n += len(x)
    A, B = np.concatenate(t1a), np.concatenate(t1b)
    ga, gb = np.concatenate(mga), np.concatenate(mgb)
    off = np.concatenate([[0], np.cumsum(ma["sizes"])]).astype(np.int64)
    sa, sb = select(scene_ranks(ga, off), off, 0.05), select(scene_ranks(gb, off), off, 0.05)
    inter, union = int((sa & sb).sum()), int((sa | sb).sum())
    return {"voxels": int(len(A)), "top1_agreement_SP_vs_MP": float((A[:, 0] == B[:, 0]).mean()),
            "top2_pair_agreement_SP_vs_MP": float(((A[:, 0] == B[:, 0]) & (A[:, 1] == B[:, 1])).mean()),
            "feature_mean_abs_diff": fd_abs / n, "feature_cosine_mean": cos / n,
            "feature_norm_mean_SP": fa_m / n, "feature_norm_mean_MP": fb_m / n,
            "margin_mean_SP": float(ga.mean()), "margin_mean_MP": float(gb.mean()),
            "margin_median_SP": float(np.median(ga)), "margin_median_MP": float(np.median(gb)),
            "gate05_voxels_SP": int(sa.sum()), "gate05_voxels_MP": int(sb.sum()),
            "gate05_jaccard_SP_vs_MP": inter / union if union else None,
            "note": "label-free comparison of the same checkpoint's SP and MP outputs (distribution-shift diagnostic)"}


def job_spx(ds, seed, device, log=print):
    from src.stage11 import caches as C11
    from src.stage11.backbones import extract_native, load_backbone
    from src.stage11.common import FEATURE_TAP, baseline_ckpt
    from src.stage11.evaluate import base_top1
    rep_path = sp_cache_root(ds, seed) / "EXTRACTION_REPORT.json"
    rep = {"job": f"SPX|{ds}|{seed}", "arch": "PointNet2_MSG", "dataset": ds, "seed": seed, "protocol": "single_pass",
           "procedure": "src.stage11.backbones.extract_native (Experiment.infer coverage inference, frozen config, "
                        "bf16 autocast, NN propagation + mean over blocks; fp1 tap averaged identically)",
           "started": now(), "splits": {}}
    ex = info = None
    for split in SPLITS:
        fd = sp_feat_dir(ds, seed, split)
        if not C11.complete(fd, C11.SCHEMA_F):
            if ex is None:
                ex, info = load_backbone("PointNet2_MSG", ds, seed, device,
                                         runtime_name=f"s11f_spx__PointNet2_MSG__{ds}__seed{seed}")
                rep["backbone"] = info
            t0 = time.time()
            arrs, xi = extract_native(ex, "PointNet2_MSG", split, log=log)
            xi["total_seconds"] = time.time() - t0
            meta = {"arch": "PointNet2_MSG", "seed": seed, "protocol": "single_pass",
                    "backbone_checkpoint": rel(baseline_ckpt("PointNet2_MSG", ds, seed)),
                    "backbone_checkpoint_sha256": info["checkpoint_sha256"],
                    "backbone_state_sha256": info["state_sha256"], "feature_tap": FEATURE_TAP["PointNet2_MSG"]}
            C11.save_feature_arrays(fd, ds, split, arrs, xi, meta)
            del arrs
            ex._clouds.pop(split, None)
            ex._coverage.pop(split, None)
        build_semantic_sp(ds, seed, split, log=log)
        if not (geo_dir(ds, split) / "manifest.json").exists():
            raise RuntimeError(f"shared geometry cache missing for {ds}/{split}")
    if ex is not None:
        from src.stage11.common import state_hash
        if state_hash(ex.model.state_dict()) != info["state_sha256"]:
            raise RuntimeError("backbone state changed during extraction")
    for split in SPLITS:
        fd = sp_feat_dir(ds, seed, split)
        man = C11.load_feature_split(fd)
        top1 = np.concatenate([np.load(fd / f"{s}_top3_idx.npy")[:, 0] for s in man["scenes"]]).astype(np.int64)
        chk = {"voxels": int(len(top1)), "extraction": man.get("extraction", {})}
        ref = base_top1("PointNet2_MSG", ds, seed, split)
        if ref is None:
            chk["base_top1_agreement"] = None
            chk["note"] = "no stored BASE prediction for this split"
        else:
            ref = ref.astype(np.int64)
            chk["base_top1_agreement"] = float((ref == top1).mean())
            chk["base_top1_mismatches"] = int((ref != top1).sum())
            chk["base_reference"] = ("Stage 08 BASE / previous-work export (seed 42)" if seed == 42
                                     else "Stage 11B BASE predictions")
        chk["shift_vs_multipass"] = shift_diagnostics(ds, seed, split)
        rep["splits"][split] = chk
        log(f"[SPX-check] {ds} seed{seed} {split}: BASE agreement {chk['base_top1_agreement']} "
            f"(mismatch {chk.get('base_top1_mismatches')}); SP-vs-MP top-1 "
            f"{chk['shift_vs_multipass']['top1_agreement_SP_vs_MP']:.4f}")
    rep["finished"] = now()
    rep["status"] = "COMPLETED"
    save_json(rep_path, rep)
    return rep
