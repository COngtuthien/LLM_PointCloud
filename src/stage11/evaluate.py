"""Stage 11 evaluation jobs.

BASE (11B): one backbone checkpoint, validation then held-out, with the Stage 08/10 BASE procedure (Experiment.infer
  coverage inference of the run's own frozen config; PTv3/LitePT: torch re-seeded 42 before each split pass) and the
  Stage 08 raw-point metrics (src.stage08.metrics.full_metrics on the W count matrix; ignore 255 excluded). Seed-42
  checkpoints are not re-run: their Stage 08 / Stage 10 BASE results (same code) are ingested unchanged.
HEVAL (11C): matched unrefined reference + LG-CPAR + neutral-prior control of one (backbone, dataset, seed) on
  validation and held-out, from the SAME Stage 11 cache (identical base logits, coverage and protocol for the three).
"""
from __future__ import annotations

import numpy as np
import torch

from src.stage08 import metrics as M
from src.stage08.evaluate import Truth, evaluate_prediction
from src.stage11.common import (ARCHS, CLASSIC, CANONICAL, MODERN, OUT11, PROJECT_ROOT, S09_RUN, VARIANTS,
                                baseline_ckpt, class_names, head_dir, historical_head_dir, load_json, now, rel,
                                save_json, sha256_file, state_hash, timer)

SPLITS = ("validation", "heldout")
OPS = {"P": (0.05, 0.5), "b02": (0.02, 0.5), "b10": (0.10, 0.5), "all": (None, 0.5)}


def base_json(arch, ds, seed):
    return OUT11 / "eval" / "base" / ds / f"BASE__{arch}__seed{seed}.json"


def heval_json(arch, ds, seed):
    return OUT11 / "eval" / "heads" / ds / f"HEVAL__{arch}__seed{seed}.json"


def historical_base(arch, ds):
    if arch in CLASSIC:
        p = PROJECT_ROOT / f"outputs/stage08/{ds}/metrics/BASE__{ds}__{arch}__best.json"
    else:
        p = PROJECT_ROOT / f"outputs/stage10/{ds}/metrics/S10__{S09_RUN[(arch, ds)]}_seed42__best.json"
    return p


def historical_base_pred(arch, ds, split):
    if arch in CLASSIC:
        if split == "heldout":
            return PROJECT_ROOT / f"outputs/stage08/{ds}/predictions/BASE__{ds}__{arch}__best_heldout.npz"
        return None
    return PROJECT_ROOT / f"outputs/stage10/{ds}/predictions/S10__{S09_RUN[(arch, ds)]}_seed42__best_{split}.npz"


def _slim(met):
    out = {k: v for k, v in met.items() if k != "confusion_matrix"}
    out["confusion_matrix"] = np.asarray(met["confusion_matrix"]).tolist()
    return out


def run_base(arch, ds, seed, device, log=print):
    out = base_json(arch, ds, seed)
    if seed == 42:
        h = load_json(historical_base(arch, ds))
        if not h or h.get("status") != "COMPLETED":
            raise RuntimeError(f"historical BASE result missing for {arch}/{ds}")
        res = {"job": f"BASE|{arch}|{ds}|42", "status": "SKIPPED_VALID_EXISTING", "arch": arch, "dataset": ds,
               "seed": 42, "source": rel(historical_base(arch, ds)), "source_sha256": sha256_file(historical_base(arch, ds)),
               "checkpoint": rel(baseline_ckpt(arch, ds, 42)), "checkpoint_sha256": sha256_file(baseline_ckpt(arch, ds, 42)),
               "procedure": h.get("procedure"), "splits": {}}
        for sp in SPLITS:
            s = h["splits"][sp]
            res["splits"][sp] = {"metrics": s["settings"]["none"], "inference_seconds": s.get("inference_seconds"),
                                 "latency": s.get("latency"), "voxels": s.get("voxels"), "peak_gpu_GB": s.get("peak_gpu_GB")}
        res["finished"] = now()
        save_json(out, res)
        return res
    from src.stage11.backbones import load_backbone, seed_all
    names = class_names(ds)
    ex, info = load_backbone(arch, ds, seed, device, runtime_name=f"base__{arch}__{ds}__seed{seed}")
    h0 = state_hash(ex.model.state_dict())
    res = {"job": f"BASE|{arch}|{ds}|{seed}", "arch": arch, "dataset": ds, "seed": seed, **{"backbone": info},
           "procedure": "Stage 08/10 BASE: Experiment.infer (coverage KNN patches, mean over patches) + raw_to_sub "
                        "full-resolution reprojection" + ("; torch seed 42 before each split" if arch in MODERN else ""),
           "started": now(), "splits": {}}
    pdir = OUT11 / "eval" / "base" / ds / "predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        if arch in MODERN:
            seed_all()
        t = timer()
        with torch.inference_mode():
            logits, lat = ex.infer(split, measure_latency=split == "heldout")
        t_inf = t()
        cloud = ex.cloud(split)
        tr = Truth(ds, split, cloud.scenes)
        for si in range(len(cloud.scenes)):
            if not np.array_equal(cloud.index[si], tr.index[si]):
                raise RuntimeError("voxel order mismatch between SplitCloud and voxel_counts")
        L = torch.cat(logits)
        if not torch.isfinite(L).all():
            raise FloatingPointError("non-finite logits")
        top3 = L.topk(3, 1)[1].numpy().astype(np.int64)
        met, _ = evaluate_prediction(tr, top3[:, 0], names)
        met.update(M.top_k_coverage(tr.W, top3))
        if split == "heldout":
            _, cm_ref = ex.full_resolution_eval(split, logits)
            met["crosscheck_historical_full_resolution_cm_equal"] = bool(np.array_equal(cm_ref, met["confusion_matrix"]))
        np.savez_compressed(pdir / f"BASE__{arch}__seed{seed}_{split}.npz", logits=L.numpy().astype(np.float16),
                            top3=top3.astype(np.uint8))
        res["splits"][split] = {"metrics": _slim(met), "inference_seconds": t_inf, "latency": lat,
                                "voxels": int(len(top3)),
                                "peak_gpu_GB": torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else None}
        log(f"BASE {arch} {ds} seed{seed} {split}: mIoU {met['mIoU']:.4f} OA {met['OA']:.4f} ({t_inf:.0f}s)")
        del logits, L
    h1 = state_hash(ex.model.state_dict())
    if h0 != h1:
        raise RuntimeError("model state changed during evaluation")
    res.update(status="COMPLETED", parameters_unchanged=True, model_state_sha256=h0, finished=now())
    save_json(out, res)
    return res


def base_top1(arch, ds, seed, split):
    """Stored BASE top-1 voxel predictions of a checkpoint (for the extraction cross-check), or None."""
    if seed == 42:
        p = historical_base_pred(arch, ds, split)
        if p is None:
            if arch in CLASSIC:
                from src.datasets.dataset_info import DATASETS
                d = PROJECT_ROOT / f"outputs/previous_work/{ds}/{arch}/predictions/{split}"
                scenes = DATASETS[ds]["train_pool"] if split != "heldout" else DATASETS[ds]["heldout"]
                return np.concatenate([np.load(d / f"{s}_top3_idx.npy")[:, 0] for s in scenes])
            return None
    else:
        p = OUT11 / "eval" / "base" / ds / "predictions" / f"BASE__{arch}__seed{seed}_{split}.npz"
    if not p.exists():
        return None
    return np.load(p)["top3"][:, 0]


# ------------------------------------------------------------------ 11C head evaluation
def head_ckpt(arch, ds, seed, variant):
    if arch == "PointNet2_MSG" and seed == 42:
        return historical_head_dir(VARIANTS[variant], ds, 42) / "checkpoints/best.pth"
    return head_dir(arch, ds, seed, variant) / "checkpoints/best.pth"


def load_head(arch, ds, seed, variant, device):
    from src.stage11.backbones import torch_load
    p = head_ckpt(arch, ds, seed, variant)
    ck = torch_load(p, "cpu")
    if arch == "PointNet2_MSG" and seed == 42:
        from src.stage08.models import build_refiner_from_ckpt
        m = build_refiner_from_ckpt(ck, device)
    else:
        from src.stage11.refiner import build_from_ckpt
        m = build_from_ckpt(ck, device)
    return m, ck, p


def apply_op(prob, top1, top2, sel_by_budget, op):
    b, thr = OPS[op]
    sw = prob > thr
    sel = None if b is None else sel_by_budget[b]
    final = np.where(sw & (True if sel is None else sel), top2, top1)
    return final, sel


def run_heval(arch, ds, seed, device, log=print, variants=("LG", "NEUTRAL")):
    from src.stage11.caches import S11CachedSplit, load_json as lj, feat_dir, sem_dir
    from src.ugl_net.evaluation import predict_switch_prob
    from src.ugl_net.uncertainty_gate import select
    names = class_names(ds)
    res = {"job": f"HEVAL|{arch}|{ds}|{seed}", "arch": arch, "dataset": ds, "seed": seed, "started": now(),
           "operating_point": "P = scene-wise 5 % lowest-margin voxels, SWITCH iff P(SWITCH) > 0.5 (canonical)",
           "reference": "matched unrefined reference = top-1 of the SAME cached base logits", "splits": {},
           "heads": {}}
    pdir = OUT11 / "eval" / "heads" / ds / "predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    models = {}
    for v in variants:
        if not head_ckpt(arch, ds, seed, v).exists():
            res["heads"][v] = {"status": "MISSING"}
            continue
        m, ck, p = load_head(arch, ds, seed, v, device)
        models[v] = m
        res["heads"][v] = {"status": "OK", "checkpoint": rel(p), "checkpoint_sha256": sha256_file(p),
                           "experiment": ck["experiment"], "saved_epoch": ck["epoch"], "head_seed": ck["seed"],
                           "parameters_total": int(sum(q.numel() for q in m.parameters())),
                           "adapter_parameters": int(m.adapter_parameters()) if hasattr(m, "adapter_parameters") else 0,
                           "modulator_parameters": int(sum(q.numel() for q in m.modulator.parameters())),
                           "state_sha256": state_hash(m.state_dict())}
    for split in SPLITS:
        t = timer()
        data = S11CachedSplit(arch, ds, seed, split, device, pool="all", with_counts=True)
        t_load = t()
        W = data.W
        top3 = data.top3_np
        top1, top2 = top3[:, 0], top3[:, 1]
        off = data.offsets_full
        sel = {b: select(data.rank, off, b) for b in (0.02, 0.05, 0.10)}
        tr = Truth(ds, split, data.scenes)
        if not np.array_equal(tr.W, W):
            raise RuntimeError("count-matrix mismatch")
        ref, _ = evaluate_prediction(tr, top1, names)
        ref.update(M.top_k_coverage(W, top3))
        orc, _ = M.oracle(W, top1, top2, sel[0.05], names)
        orc_all, _ = M.oracle(W, top1, top2, None, names)
        entry = {"voxels": int(data.n), "load_seconds": t_load, "reference": _slim(ref),
                 "oracle_top2_budget05": orc, "oracle_top2_unrestricted": orc_all,
                 "gate_stats": M.refinement_stats(W, top1, top2, top1, sel[0.05]), "heads": {}}
        for v, m in models.items():
            with torch.inference_mode():
                prob_t, secs = predict_switch_prob(m, data, amp=True)
                _, secs2 = predict_switch_prob(m, data, amp=True)
            prob = prob_t.cpu().numpy()
            np.savez_compressed(pdir / f"HEVAL__{arch}__seed{seed}__{v}_{split}.npz", switch_prob=prob.astype(np.float16))
            hv = {"head_seconds_first": secs, "head_seconds_warm": secs2, "ops": {}}
            for op in OPS:
                final, s = apply_op(prob, top1, top2, sel, op)
                met, _ = evaluate_prediction(tr, final, names)
                met["refinement"] = M.refinement_stats(W, top1, top2, final, s)
                hv["ops"][op] = _slim(met)
            entry["heads"][v] = hv
            log(f"HEVAL {arch} {ds} s{seed} {split} {v}: ref {ref['mIoU']:.4f} -> {hv['ops']['P']['mIoU']:.4f} "
                f"(net {hv['ops']['P']['refinement']['net_corrected_raw']:+.0f})")
        res["splits"][split] = entry
        del data
        torch.cuda.empty_cache()
    for split in SPLITS:
        fm = lj(feat_dir(arch, ds, seed, split) / "manifest.json")
        sm = lj(sem_dir(arch, ds, seed, split) / "manifest.json")
        res["splits"][split]["cache_costs"] = {"feature_extraction_seconds": fm.get("extraction_seconds_total"),
                                               "semantic_context_seconds": sm.get("construction_seconds"),
                                               "feature_cache_bytes": fm.get("disk_bytes"),
                                               "semantic_cache_bytes": sm.get("disk_bytes"),
                                               "extraction": fm.get("extraction")}
    res.update(status="COMPLETED", finished=now())
    save_json(heval_json(arch, ds, seed), res)
    return res
