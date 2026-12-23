"""S07-S12 — inference + metric jobs. Every job is restart-safe: a job whose result JSON exists (with matching protocol
hash) is never repeated. Inference and metric computation are separated: model inputs never contain labels (cached
features / XYZ only); W (raw-point label counts) and voxel majority labels are read only by the metric functions.

Job ids
  BASE|<ds>|<model>|<best|last>   original coverage inference (src.training.trainer.Experiment.infer), held-out + val
  R2|<ds>|PointNet2_MSG|<best|last>   frozen Stage 03 multipass_r2 (best = the held-out/validation caches)
  REF|<state_id>                  refinement head on the cached frozen-backbone features, all operating points
  REFS|<ds>                       E0 references, Top-k coverage and Oracle diagnostics (label-aware, diagnostic)
"""
from __future__ import annotations

import time

import numpy as np
import torch

from src.analysis.common import voxel_counts
from src.stage08 import metrics as M
from src.stage08.common import (OPS, OUT8, OUT_PW, PROJECT_ROOT, class_names, load_json, now, op_params, save_json,
                                timer)
from src.stage08.models import build_baseline_from_ckpt, build_refiner_from_ckpt, frozen_hash, torch_load

SPLITS = ["heldout", "validation"]
PAIR_OPS = ("P", "S", "all")


def job_path(ds, job_id):
    safe = job_id.replace("|", "__").replace("/", "_")
    return OUT8 / ds / "metrics" / f"{safe}.json"


def tiles_path(ds, job_id):
    p = job_path(ds, job_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p.with_name(p.stem + "_tiles_heldout.npz")


def pred_path(ds, job_id, split):
    d = OUT8 / ds / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    return d / (job_path(ds, job_id).stem + f"_{split}.npz")


def done(ds, job_id, proto_hash):
    j = load_json(job_path(ds, job_id))
    return bool(j and j.get("status") == "COMPLETED" and j.get("protocol_sha256") == proto_hash)


# ------------------------------------------------------------------ ground-truth side (metric stage only)
class Truth:
    """Raw-point count matrices, voxel majority labels and fixed spatial tiles of one split (scene order)."""

    def __init__(self, ds, split, scenes):
        Ws, SL, X, idx = [], [], [], []
        for s in scenes:
            vc = voxel_counts(ds, split, s)
            Ws.append(vc["W"])
            SL.append(vc["sub_labels"])
            X.append(vc["xyz"])
            idx.append(vc["index"])
        self.W = np.concatenate(Ws)
        self.sub_labels = np.concatenate(SL)
        self.index = idx
        self.scenes = scenes
        off = np.concatenate([[0], np.cumsum([len(w) for w in Ws])])
        tid, base = [], 0
        for i, x in enumerate(X):   # tiles never cross scenes
            t = M.tile_ids(x)
            tid.append(t + base)
            base += int(t.max()) + 1
        self.tile = np.concatenate(tid)
        self.n_tiles = base
        self.offsets = off
        self.raw_points_labelled = float(self.W.sum())


def evaluate_prediction(truth, pred, names, tiles=False):
    met, cm = M.full_metrics(truth.W, pred, names, truth.sub_labels)
    met["confusion_matrix"] = cm
    t = M.tile_confusions(truth.W, pred, truth.tile, len(names)) if tiles else None
    return met, t


# ------------------------------------------------------------------ baselines (original procedure)
def run_baseline(ds, model, proto_hash, device, progress=print):
    from src.training.trainer import Experiment
    from src.stage08.models import baseline_cfg
    jobs = [(n, f"BASE|{ds}|{model}|{n}") for n in ("best", "last")]
    if all(done(ds, j, proto_hash) for _, j in jobs):
        return
    names = class_names(ds)
    cfg = baseline_cfg(ds, model)
    ex = Experiment(ds, model, cfg, OUT8 / ds / "baseline_runtime" / model, device=str(device), log_to_console=False)
    truths = {}
    for n, jid in jobs:
        if done(ds, jid, proto_hash):
            continue
        path = OUT_PW / ds / model / "checkpoints" / f"{n}.pth"
        progress(f"{jid}: loading {path.name}")
        ck = torch_load(path, "cpu")
        ex.model.load_state_dict(ck["model"], strict=True)
        ex.model.eval()
        for p in ex.model.parameters():
            p.requires_grad_(False)
        h0 = frozen_hash(ex.model)
        res = {"job_id": jid, "kind": "baseline", "dataset": ds, "method": model, "checkpoint": n,
               "checkpoint_path": str(path.relative_to(PROJECT_ROOT)), "saved_epoch": ck["state"]["epoch"],
               "procedure": "Experiment.infer (coverage blocks, N-subset, NN propagation, mean over blocks) + "
                            "raw_to_sub full-resolution reprojection", "splits": {}}
        tiles = None
        for split in SPLITS:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t = timer()
            with torch.inference_mode():
                logits, lat = ex.infer(split, measure_latency=split == "heldout")
            t_inf = t()
            cloud = ex.cloud(split)
            if split not in truths:
                truths[split] = Truth(ds, split, cloud.scenes)
            tr = truths[split]
            for si in range(len(cloud.scenes)):
                if not np.array_equal(cloud.index[si], tr.index[si]):
                    raise RuntimeError("voxel order mismatch between SplitCloud and voxel_counts")
            L = torch.cat(logits)
            top3 = L.topk(3, 1)[1].numpy().astype(np.int64)
            t = timer()
            met, tl = evaluate_prediction(tr, top3[:, 0], names, tiles=split == "heldout")
            t_met = t()
            met.update(M.top_k_coverage(tr.W, top3))
            entry = {"none": met}
            if split == "heldout":
                tiles = tl
                _, cm_ref = ex.full_resolution_eval(split, logits)    # historical implementation (cross-check)
                met["crosscheck_historical_full_resolution_cm_equal"] = bool(np.array_equal(cm_ref, met["confusion_matrix"]))
                np.savez_compressed(pred_path(ds, jid, split), logits=L.numpy().astype(np.float16),
                                    top3=top3.astype(np.uint8))
            res["splits"][split] = {"settings": entry, "inference_seconds": t_inf, "metric_seconds": t_met,
                                    "latency": lat, "voxels": int(len(top3)),
                                    "peak_gpu_GB": torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else None}
            progress(f"{jid} {split}: mIoU {met['mIoU']:.4f} OA {met['OA']:.4f} ({t_inf:.0f}s)")
            del logits, L
        h1 = frozen_hash(ex.model)
        res.update(model_state_sha256_before=h0, model_state_sha256_after=h1, parameters_unchanged=h0 == h1,
                   n_parameters=int(sum(p.numel() for p in ex.model.parameters())))
        if h0 != h1:
            raise RuntimeError(f"{jid}: model state changed during inference")
        _finish(ds, jid, res, tiles, {"none": tiles}, proto_hash)
    del ex
    torch.cuda.empty_cache()


def _finish(ds, jid, res, _unused, tiles_by_op, proto_hash):
    if tiles_by_op and any(v is not None for v in tiles_by_op.values()):
        np.savez_compressed(tiles_path(ds, jid), **{k: v for k, v in tiles_by_op.items() if v is not None})
    res.update(status="COMPLETED", protocol_sha256=proto_hash, finished=now())
    save_json(job_path(ds, jid), res)


# ------------------------------------------------------------------ PointNet++ R2 (frozen Stage 03 protocol)
def run_r2(ds, proto_hash, device, progress=print):
    from src.inference.multipass import run_inference
    from src.stage08.caches import split_arrays
    names = class_names(ds)
    for n in ("best", "last"):
        jid = f"R2|{ds}|PointNet2_MSG|{n}"
        if done(ds, jid, proto_hash):
            continue
        path = OUT_PW / ds / "PointNet2_MSG" / "checkpoints" / f"{n}.pth"
        ck = torch_load(path, "cpu")
        res = {"job_id": jid, "kind": "r2", "dataset": ds, "method": "E0" if n == "best" else "E0_last",
               "checkpoint": n, "checkpoint_path": str(path.relative_to(PROJECT_ROOT)),
               "saved_epoch": ck["state"]["epoch"], "procedure": "multipass_r2 (Stage 03 frozen)", "splits": {}}
        tiles = None
        model = cfg = None
        for split in SPLITS:
            t = timer()
            if n == "best":   # the refinement backbone: logits come from the R2 caches (identical protocol)
                A = split_arrays(ds, split)
                L = torch.from_numpy(A["logits"].astype(np.float32))
                scenes = A["manifest"]["scenes"]
                comp = {"source": "Stage 08 held-out cache" if split == "heldout" else "historical validation cache",
                        "extraction_seconds_total": A["manifest"].get("extraction_seconds_total")}
            else:
                if model is None:
                    model, cfg = build_baseline_from_ckpt(ds, "PointNet2_MSG", ck, device)
                    h0 = frozen_hash(model)
                with torch.inference_mode():
                    cloud, lg, _, _, bcov, comp = run_inference(ds, split, "multipass_r2", cfg, model, device)
                L = torch.cat(lg)
                scenes = cloud.scenes
                comp.update(bcov)
            t_inf = t()
            tr = Truth(ds, split, scenes)
            top3 = L.topk(3, 1)[1].numpy().astype(np.int64)
            met, tl = evaluate_prediction(tr, top3[:, 0], names, tiles=split == "heldout")
            met.update(M.top_k_coverage(tr.W, top3))
            if split == "heldout":
                tiles = tl
                if n == "last":
                    np.savez_compressed(pred_path(ds, jid, split), logits=L.numpy().astype(np.float16),
                                        top3=top3.astype(np.uint8))
            res["splits"][split] = {"settings": {"none": met}, "inference_seconds": t_inf, "compute": comp,
                                    "voxels": int(len(top3))}
            progress(f"{jid} {split}: mIoU {met['mIoU']:.4f} OA {met['OA']:.4f}")
        if model is not None:
            h1 = frozen_hash(model)
            res.update(model_state_sha256_before=h0, model_state_sha256_after=h1, parameters_unchanged=h0 == h1)
            if h0 != h1:
                raise RuntimeError("R2 model changed")
            del model
        _finish(ds, jid, res, None, {"none": tiles}, proto_hash)
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ refinement heads
class SplitCtx:
    def __init__(self, ds, split, device):
        from src.stage08.caches import load_split, split_arrays
        from src.ugl_net.uncertainty_gate import select
        self.data = load_split(ds, split, device)
        d = self.data
        self.top1, self.top2 = d.top3_np[:, 0], d.top3_np[:, 1]
        self.truth = Truth(ds, split, d.scenes)
        if not np.array_equal(self.truth.W, d.W):
            raise RuntimeError("count-matrix mismatch")
        self.sel = {b: select(d.rank, d.offsets_full, b) for b in (0.02, 0.05, 0.10)}
        self.arr = split_arrays(ds, split)
        self.split = split


def apply_op(ctx, prob, op, ds):
    b, thr, rule = op_params(op, ds)
    sw = prob >= thr if rule == ">=" else prob > thr
    sel = None if b is None else ctx.sel[b]
    final = np.where(sw & (True if sel is None else sel), ctx.top2, ctx.top1)
    return final, sel


def evaluate_probs(ctx, prob, ds, names, tiles=False, pairs=True):
    out, tl = {}, {}
    for op in OPS:
        final, sel = apply_op(ctx, prob, op, ds)
        met, t = evaluate_prediction(ctx.truth, final, names, tiles=tiles)
        met["refinement"] = M.refinement_stats(ctx.truth.W, ctx.top1, ctx.top2, final, sel)
        if ds == "Toronto3D":
            met["mIoU_7class_excl_Road_marking"] = M.miou_excluding(met["confusion_matrix"], names.index("Road_marking"))
        if pairs and op in PAIR_OPS:
            met["pairs"] = M.pair_table(ctx.truth.W, ctx.top1, ctx.top2, final, names, sel)
        out[op] = met
        tl[op] = t
    return out, tl


def run_refinement_states(ds, states, rows_by_id, proto_hash, device, progress=print, hist_metrics=None):
    from src.ugl_net.evaluation import predict_switch_prob
    todo = [s for s in states if not done(ds, f"REF|{s['state_id']}", proto_hash)]
    if not todo:
        return 0
    names = class_names(ds)
    ctxs = {sp: SplitCtx(ds, sp, device) for sp in SPLITS}
    n = 0
    for s in todo:
        jid = f"REF|{s['state_id']}"
        rep = rows_by_id[s["representative"]]
        progress(f"{jid}: {s['representative']} ({len(s['aliases'])} aliases)", rep)
        ck = torch_load(PROJECT_ROOT / rep["path"], "cpu")
        model = build_refiner_from_ckpt(ck, device)
        h0 = frozen_hash(model)
        res = {"job_id": jid, "kind": "refinement", "dataset": ds, "state_id": s["state_id"],
               "methods": s["methods"], "aliases": s["aliases"], "representative": s["representative"],
               "architecture": s["architecture"], "experiment": ck["experiment"], "seed": ck["seed"],
               "saved_epoch": ck["epoch"], "backbone_sha256": ck["backbone"]["sha256"],
               "n_parameters": int(sum(p.numel() for p in model.parameters())), "splits": {}}
        tiles = None
        for sp in SPLITS:
            ctx = ctxs[sp]
            with torch.inference_mode():
                prob_t, secs = predict_switch_prob(model, ctx.data, amp=True)
            prob = prob_t.cpu().numpy()
            t = timer()
            ev, tl = evaluate_probs(ctx, prob, ds, names, tiles=sp == "heldout")
            res["splits"][sp] = {"settings": ev, "head_seconds": secs, "metric_seconds": t(), "voxels": int(len(prob)),
                                 "prob_stats": {"mean": float(prob.mean()), "frac_gt_0.5": float((prob > 0.5).mean())}}
            if sp == "heldout":
                tiles = tl
            np.savez_compressed(pred_path(ds, jid, sp), switch_prob=prob.astype(np.float16))
        h1 = frozen_hash(model)
        res.update(model_state_sha256_before=h0, model_state_sha256_after=h1, parameters_unchanged=h0 == h1)
        if h0 != h1:
            raise RuntimeError(f"{jid}: refinement state changed during inference")
        # reproduction of the historical validation metric (validation_best aliases only)
        if hist_metrics is not None:
            res["validation_reproduction"] = hist_metrics(s, res)
        _finish(ds, jid, res, None, tiles, proto_hash)
        sp_ = "heldout" if "heldout" in res["splits"] else SPLITS[-1]
        p = res["splits"][sp_]["settings"]["P"]
        progress(f"{jid} done: {sp_} P mIoU {p['mIoU']:.4f} OA {p['OA']:.4f}", rep)
        del model
        n += 1
    del ctxs
    torch.cuda.empty_cache()
    return n


def run_references(ds, proto_hash, device, progress=print):
    """E0 (frozen R2 backbone) reference arrays, Top-k coverage and Oracle diagnostics for held-out and validation."""
    jid = f"REFS|{ds}"
    if done(ds, jid, proto_hash):
        return
    names = class_names(ds)
    res = {"job_id": jid, "kind": "references", "dataset": ds, "splits": {},
           "oracle_note": "THEORETICAL / DIAGNOSTIC — ground-truth-informed; never used by any model"}
    tiles = {}
    for sp in SPLITS:
        ctx = SplitCtx(ds, sp, "cpu")
        tr = ctx.truth
        e0, cm = M.full_metrics(tr.W, ctx.top1, names, tr.sub_labels)
        e0["confusion_matrix"] = cm
        e0.update(M.top_k_coverage(tr.W, ctx.data.top3_np))
        if ds == "Toronto3D":
            e0["mIoU_7class_excl_Road_marking"] = M.miou_excluding(cm, names.index("Road_marking"))
        orc = {}
        for key, sel in (("budget_0.05", ctx.sel[0.05]), ("budget_0.02", ctx.sel[0.02]),
                         ("budget_0.10", ctx.sel[0.10]), ("unrestricted", None)):
            o, opred = M.oracle(tr.W, ctx.top1, ctx.top2, sel, names)
            orc[key] = o
            if sp == "heldout":
                tiles[f"oracle_{key}"] = M.tile_confusions(tr.W, opred, tr.tile, len(names))
        gate = {}
        for b in (0.02, 0.05, 0.10):
            sel = ctx.sel[b]
            n_tot = tr.W.sum(1).astype(np.float64)
            c1 = tr.W[np.arange(len(tr.W)), ctx.top1].astype(np.float64)
            c2 = tr.W[np.arange(len(tr.W)), ctx.top2].astype(np.float64)
            E = (n_tot - c1).sum()
            gate[str(b)] = {"selected_voxels": int(sel.sum()), "selected_raw_fraction": float(n_tot[sel].sum() / n_tot.sum()),
                            "E0_error_capture": float((n_tot - c1)[sel].sum() / E),
                            "top2_recoverable_capture": float(c2[sel].sum() / c2.sum()),
                            "error_rate_inside_gate": float((n_tot - c1)[sel].sum() / max(n_tot[sel].sum(), 1))}
        e0_pairs = M.pair_table(tr.W, ctx.top1, ctx.top2, ctx.top1, names, ctx.sel[0.05])
        support = {n: float(tr.W[:, i].sum()) for i, n in enumerate(names)}
        res["splits"][sp] = {"E0": e0, "oracle": orc, "gate": gate, "e0_gate_pairs_5pct": e0_pairs,
                             "class_support_raw": support, "voxels": int(len(tr.W)), "tiles": tr.n_tiles,
                             "raw_points_labelled": tr.raw_points_labelled, "scenes": tr.scenes}
        if sp == "heldout":
            tiles["E0"] = M.tile_confusions(tr.W, ctx.top1, tr.tile, len(names))
        # structural predictions stored ONCE per split (refinement jobs store only their switch probabilities)
        pp = OUT8 / ds / "predictions" / f"E0_structural_{sp}.npz"
        pp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pp, top3=ctx.data.top3_np.astype(np.uint8), margin=ctx.arr["margin"],
                            uncertainty_rank=ctx.data.rank.astype(np.int32), offsets=ctx.data.offsets_full,
                            sub_index=np.concatenate(tr.index), tile=tr.tile.astype(np.int32))
        progress(f"{jid} {sp}: E0 mIoU {e0['mIoU']:.4f}; voxel oracle 5% {orc['budget_0.05']['voxel_oracle']['mIoU']:.4f}")
        del ctx
    _finish(ds, jid, res, None, tiles, proto_hash)
