"""Stage 07 Revised post-hoc analysis (VALIDATION split only; no held-out data, no API).

For every model (historical E2 x 3 seeds and the 18 new runs) the validation P(SWITCH) is recomputed from the saved
best.pth exactly as in trainer.final_evaluation (bf16 autocast, fp32 output) and checked against the run's metrics.json.
Then: primary + secondary fixed operating points, per-class metrics, beneficial/harmful raw-point corrections, candidate
pair corrections, Toronto Road / Road_marking diagnostics, 20 m spatial-block confusion matrices (for the paired block
bootstrap), effective modulation weights, inference-only prior interventions (LLM models), feature-group masking
sensitivity (all CPAR models) and computational efficiency.

Outputs: outputs/ugl_net/stage07_revised/analysis/ (private arrays) + ANALYSIS.json (aggregates only).
"""
from __future__ import annotations

import time

import numpy as np
import torch
import yaml

from src.models.ugl_net import build_refiner
from src.ugl_net import feature_cache as fc
from src.ugl_net.common import (CFG_DIR, DATASETS_, OUT, PROJECT_ROOT, SEEDS, class_names, load_json, run_dir,
                                save_json)
from src.ugl_net.cpar.feature_groups import G, GROUP_IDS
from src.ugl_net.cpar.model import build_cpar
from src.ugl_net.cpar.prior_bank import load_bank, shuffled, to_tensor
from src.ugl_net.cpar.trainer import EXPERIMENTS, bank_path
from src.ugl_net.dataset import CachedSplit
from src.ugl_net.evaluation import FastMIoU, metrics_from_pred, predict_switch_prob, refinement_metrics
from src.ugl_net.uncertainty_gate import select
from src.utils.common import now

A = OUT / "stage07_revised" / "analysis"
METHODS = ["E2"] + EXPERIMENTS


def available_methods(ds):
    """Methods whose three seed runs are COMPLETED (E4_LG_CPAR may be blocked)."""
    ok = []
    for m in METHODS:
        if all((load_json(run_dir(m, ds, s) / "status.json", {}) or {}).get("status") == "COMPLETED" and
               (run_dir(m, ds, s) / "checkpoints/best.pth").exists() for s in SEEDS):
            ok.append(m)
    return ok


def cfg():
    return yaml.safe_load(open(CFG_DIR / "stage07_revised.yaml"))


def secondary_points():
    p = load_json(PROJECT_ROOT / "results/ugl_net_stage05b/SELECTED_E2_PROTOCOL.json")
    return {ds: p["datasets"][ds]["calibrated"] for ds in DATASETS_}


def load_model(exp, ds, seed, dev, ckname="best.pth"):
    ck = torch.load(run_dir(exp, ds, seed) / "checkpoints" / ckname, map_location="cpu", weights_only=False)  # own
    C = len(class_names(ds))
    st = ck["model"]
    if exp == "E2":
        m = build_refiner(C, ck["ctx_dim"], ck["config"]["model"])
    else:
        m = build_cpar(C, ck["ctx_dim"], ck["config"]["model"], st["column_group"].tolist(), G, st["pair_prior"], seed)
    m.load_state_dict(st, strict=True)
    return m.to(dev).eval(), ck


class Val:
    def __init__(self, ds, dev, block_m=20.0):
        self.ds, self.dev = ds, dev
        self.va = CachedSplit(ds, "validation", dev, pool="all", with_counts=True)
        va = self.va
        self.C, self.names = len(class_names(ds)), class_names(ds)
        self.W, self.sub = va.W, va.labels_np
        self.t1, self.t2, self.off = va.top3_np[:, 0], va.top3_np[:, 1], va.offsets_full
        fd = fc.cache_dir(ds, "validation")
        blk = []
        base = 0
        for si, s in enumerate(va.scenes):
            idx = np.load(fd / f"{s}_sub_index.npy")
            xyz = np.load(PROJECT_ROOT / "datasets/processed" / ds / s / "sub_xyz.npy", mmap_mode="r")[idx]
            k = np.floor(np.asarray(xyz[:, :2], np.float64) / block_m).astype(np.int64)
            k -= k.min(0)
            key = k[:, 0] * (k[:, 1].max() + 1) + k[:, 1]
            _, inv = np.unique(key, return_inverse=True)
            blk.append(inv.ravel() + base)
            base += int(inv.max()) + 1
        self.block = np.concatenate(blk)
        self.n_blocks = base
        self.fast = FastMIoU(self.W, dev)
        self.sel = {}

    def selection(self, b):
        if b not in self.sel:
            self.sel[b] = select(self.va.rank, self.off, b)
        return self.sel[b]

    def final(self, prob, b, thr):
        return np.where((prob > thr) & self.selection(b), self.t2, self.t1)

    def block_cm(self, pred):
        B, C = self.n_blocks, self.C
        cm = np.zeros((B, C, C))
        key = self.block * C + pred
        for c in range(C):
            cm[:, c, :] = np.bincount(key, weights=self.W[:, c], minlength=B * C).reshape(B, C)
        return cm

    def pair_corrections(self, final):
        S = final != self.t1
        ar = np.flatnonzero(S)
        C = self.C
        key = self.t1[ar] * C + self.t2[ar]
        cor = np.bincount(key, weights=self.W[ar, self.t2[ar]], minlength=C * C).reshape(C, C)
        bad = np.bincount(key, weights=self.W[ar, self.t1[ar]], minlength=C * C).reshape(C, C)
        cnt = np.bincount(key, minlength=C * C).reshape(C, C)
        return cor, bad, cnt


def evaluate(V: Val, prob, b, thr):
    final = V.final(prob, b, thr)
    met, cm = metrics_from_pred(V.W, final, V.C, V.names, V.sub)
    ref = refinement_metrics(V.W, V.t1, V.t2, final, V.selection(b), V.sub, V.names)
    cor, bad, cnt = V.pair_corrections(final)
    iou = {n: met["per_class"][n]["IoU"] for n in V.names}
    out = {"mIoU": met["mIoU"], "OA": met["OA"], "mAcc": met["mAcc"], "macro_F1": met["macro_F1"],
           "per_class": met["per_class"], "IoU": iou, "voxel_level": met["voxel_level"],
           "switch_rate_voxels": ref["switch_rate_voxels"], "switch_rate_raw": ref["switch_rate_raw"],
           "switched_voxels": ref["switched_voxels"], "corrected": ref["corrected"], "corrupted": ref["corrupted"],
           "net_corrected_points": ref["net_corrected_points"], "ECR": ref["ECR"], "HCR": ref["HCR"],
           "voxel_corrected": ref["voxel_level"]["corrected"], "voxel_corrupted": ref["voxel_level"]["corrupted"],
           "per_class_corrections": ref["per_class"], "confusion_matrix": cm.tolist(),
           "pair_corrected": cor.tolist(), "pair_corrupted": bad.tolist(), "pair_switched_voxels": cnt.tolist()}
    if V.ds == "Toronto3D":
        out["mIoU_7class_excl_Road_marking"] = float(np.mean([v for k, v in iou.items() if k != "Road_marking"]))
    return out, final


def effective_modulation(m):
    """Effective group weights for every ordered candidate pair (i != j): learned part, prior part, total."""
    C = m.pair_prior.shape[0]
    i, j = np.meshgrid(np.arange(C), np.arange(C), indexing="ij")
    keep = i != j
    t1 = torch.as_tensor(i[keep], device=m.pair_prior.device)
    t2 = torch.as_tensor(j[keep], device=m.pair_prior.device)
    with torch.no_grad():
        w, a = m.group_weights(t1, t2)
        learned = torch.tanh(a.float())
        learned = (learned - learned.mean(-1, keepdim=True)) * m.learned_coef
        prior = m.prior_coef * m.pair_prior[t1, t2].float()
    return {"pairs": [[int(x), int(y)] for x, y in zip(i[keep], j[keep])], "learned_log_weight": learned.cpu().numpy(),
            "prior_log_weight": prior.cpu().numpy(), "total_log_weight": torch.log(w).cpu().numpy()}


def run_all(dev="cuda", log=print):
    c = cfg()
    A.mkdir(parents=True, exist_ok=True)
    sec = secondary_points()
    prim = c["evaluation"]["primary"]
    out = {"created": now(), "primary": prim, "secondary": sec, "datasets": {}}
    for ds in DATASETS_:
        t0 = time.time()
        V = Val(ds, dev, c["comparison"]["block_bootstrap"]["block_m"])
        log(f"[analysis] {ds}: {V.va.n} validation voxels, {V.n_blocks} blocks ({time.time() - t0:.0f}s)")
        D = {"n_voxels": int(V.va.n), "n_blocks": int(V.n_blocks), "classes": V.names, "runs": {}, "E0": None}
        e0, _ = metrics_from_pred(V.W, V.t1, V.C, V.names, V.sub)
        D["E0"] = {"mIoU": e0["mIoU"], "OA": e0["OA"], "mAcc": e0["mAcc"], "macro_F1": e0["macro_F1"],
                   "IoU": {n: e0["per_class"][n]["IoU"] for n in V.names}}
        if ds == "Toronto3D":
            D["E0"]["mIoU_7class_excl_Road_marking"] = float(np.mean([v for k, v in D["E0"]["IoU"].items()
                                                                       if k != "Road_marking"]))
        blocks = {}
        methods = available_methods(ds)
        D["methods"] = methods
        banks = {k: load_bank(bank_path(k, ds)) for k in ("neutral", "rule")}
        if "E4_LG_CPAR" in methods:
            banks["llm"] = load_bank(bank_path("llm", ds))
            banks["shuffled_llm"] = shuffled(banks["llm"], c["interventions"]["shuffle_seed"])
            D["shuffled_llm_fixed_points"] = banks["shuffled_llm"]["meta"]["fixed_points"]
        for exp in methods:
            for s in SEEDS:
                key = f"{exp}_seed{s}"
                m, ck = load_model(exp, ds, s, dev)
                prob_t, _ = predict_switch_prob(m, V.va, amp=True)
                prob = prob_t.cpu().numpy()
                r = {"best_epoch": ck["epoch"]}
                r["primary"], fin = evaluate(V, prob, prim["budget"], prim["threshold"])
                r["secondary"], _ = evaluate(V, prob, sec[ds]["budget"], sec[ds]["threshold"])
                r["secondary"] = {k: v for k, v in r["secondary"].items() if k not in ("confusion_matrix",)}
                blocks[key] = V.block_cm(fin)
                mj = load_json(run_dir(exp, ds, s) / "metrics.json")
                r["metrics_json_primary_mIoU"] = mj["primary"]["mIoU"]
                r["recompute_abs_diff_mIoU"] = abs(mj["primary"]["mIoU"] - r["primary"]["mIoU"])
                r["epochs_trained"], r["optimizer_updates"] = mj["epochs_trained"], mj["optimizer_updates"]
                if exp != "E2":
                    em = effective_modulation(m)
                    np.savez(A / f"modulation_{ds}_{key}.npz", **{k: np.asarray(v) for k, v in em.items()})
                    lw = em["total_log_weight"]
                    r["modulation"] = {"mean_abs_total_log_weight": float(np.abs(lw).mean()),
                                       "mean_abs_learned_log_weight": float(np.abs(em["learned_log_weight"]).mean()),
                                       "mean_abs_prior_log_weight": float(np.abs(em["prior_log_weight"]).mean()),
                                       "corr_learned_vs_prior": _corr(em["learned_log_weight"], em["prior_log_weight"]),
                                       "max_weight": float(np.exp(lw).max()), "min_weight": float(np.exp(lw).min()),
                                       "mean_total_log_weight_per_group": dict(zip(GROUP_IDS, lw.mean(0).tolist()))}
                    # feature-group masking sensitivity (diagnostic only)
                    base_mi, base_oa = _fast(V, m, prim)
                    r["masking"] = {"base_mIoU": base_mi, "base_OA": base_oa, "groups": {}}
                    for gi, g in enumerate(GROUP_IDS):
                        mask = torch.ones(G, device=dev)
                        mask[gi] = 0.0
                        m.group_mask = mask
                        mi, oa = _fast(V, m, prim)
                        r["masking"]["groups"][g] = {"mIoU": mi, "OA": oa, "delta_mIoU_pp": 100 * (mi - base_mi)}
                    m.group_mask = None
                if exp == "E4_LG_CPAR":
                    r["interventions"] = {}
                    orig = m.pair_prior.clone()
                    for bk in c["interventions"]["banks"]:
                        m.pair_prior.copy_(torch.as_tensor(to_tensor(banks[bk]), device=dev))
                        p2, _ = predict_switch_prob(m, V.va, amp=True)
                        ev, _ = evaluate(V, p2.cpu().numpy(), prim["budget"], prim["threshold"])
                        r["interventions"][bk] = {k: ev[k] for k in ("mIoU", "OA", "corrected", "corrupted",
                                                                       "net_corrected_points", "switch_rate_voxels")}
                    m.pair_prior.copy_(orig)
                D["runs"][key] = {"method": exp, "seed": s, **r}
                log(f"[analysis] {ds} {key}: mIoU {r['primary']['mIoU']:.4f} OA {r['primary']['OA']:.4f} "
                    f"(recompute diff {r['recompute_abs_diff_mIoU']:.2e})")
                del m
                torch.cuda.empty_cache()
        np.savez_compressed(A / f"block_cm_{ds}.npz", **blocks)
        D["bootstrap"] = block_bootstrap(blocks, c["comparison"]["block_bootstrap"])
        out["datasets"][ds] = D
        del V
        torch.cuda.empty_cache()
    save_json(A / "ANALYSIS.json", out)
    return out


def _corr(a, b):
    a, b = np.ravel(a), np.ravel(b)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _fast(V, m, prim):
    prob, _ = predict_switch_prob(m, V.va, amp=True)
    sel = torch.from_numpy(V.selection(prim["budget"])).to(prob.device)
    sw = (prob > prim["threshold"]) & sel
    pred = torch.where(sw, V.va.top2.to(prob.device), V.va.top1.to(prob.device))
    return V.fast(pred)


def miou_from_cm(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    gt, pr = cm.sum(-1), cm.sum(-2)
    un = gt + pr - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(un > 0, tp / np.maximum(un, 1e-12), np.nan)
    return np.nanmean(iou, -1)


COMPARISONS = {"A_E3_minus_E2": ("E3_CPAR", "E2"), "B_Rule_minus_E3": ("E4_Rule", "E3_CPAR"),
               "C_LG_minus_E3": ("E4_LG_CPAR", "E3_CPAR"), "D_LG_minus_Rule": ("E4_LG_CPAR", "E4_Rule")}


def block_bootstrap(blocks, bc):
    """Paired 20 m spatial-block bootstrap of the seed-mean mIoU difference (same resampled blocks for both methods
    and all seeds). Captures spatial evaluation uncertainty only, not seed variability."""
    rng = np.random.default_rng(bc["seed"])
    nb = next(iter(blocks.values())).shape[0]
    reps = int(bc["reps"])
    counts = np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(reps)]).astype(np.float64)
    out = {}
    for name, (a, b) in COMPARISONS.items():
        if f"{a}_seed{SEEDS[0]}" not in blocks or f"{b}_seed{SEEDS[0]}" not in blocks:
            out[name] = None
            continue
        d = np.zeros(reps)
        point = 0.0
        for s in SEEDS:
            ca, cb = blocks[f"{a}_seed{s}"], blocks[f"{b}_seed{s}"]
            point += (miou_from_cm(ca.sum(0)) - miou_from_cm(cb.sum(0))) / len(SEEDS)
            ra = np.tensordot(counts, ca, axes=(1, 0))
            rb = np.tensordot(counts, cb, axes=(1, 0))
            d += (miou_from_cm(ra) - miou_from_cm(rb)) / len(SEEDS)
        out[name] = {"point_pp": 100 * point, "ci_low_pp": float(100 * np.percentile(d, 2.5)),
                     "ci_high_pp": float(100 * np.percentile(d, 97.5)), "reps": reps, "blocks": int(nb),
                     "block_m": bc["block_m"], "seed": bc["seed"]}
    return out


def efficiency(dev, ec, log=print):
    """Parameters, analytic MACs per voxel, cached refinement-head latency (CUDA-synchronised, warm-up) and
    end-to-end estimate; identical conditions for E2 and the three CPAR variants (seed 42, Toronto3D + Paris)."""
    res = {}
    for ds in DATASETS_:
        va = CachedSplit(ds, "validation", dev, pool="all")
        fman = load_json(fc.cache_dir(ds, "validation") / "manifest.json")
        from src.ugl_net import context_features as cfm
        cman = load_json(cfm.cache_dir(ds, "validation") / "manifest.json")
        res[ds] = {"voxels": int(va.n)}
        for exp in available_methods(ds):
            m, _ = load_model(exp, ds, 42, dev)
            for _ in range(ec["warmup_iters"]):
                predict_switch_prob(m, va, amp=True)
            ts = [predict_switch_prob(m, va, amp=True)[1] for _ in range(ec["timed_iters"])]
            D = va.ctx_dim
            mods = {k: sum(p.numel() for p in mm.parameters()) for k, mm in m.named_children()}
            macs = D * 128 + 128 * 64 + (192 + 32) * 256 + 256 * 128 + 128
            if exp != "E2":
                macs += 32 * 32 + 32 * G + D
            head = float(np.median(ts))
            e2e = fman["extraction_seconds_total"] + cman["construction_seconds"] + head
            res[ds][exp] = {"trainable_parameters": sum(p.numel() for p in m.trainable_parameters()),
                            "per_module_parameters": mods, "buffer_bytes": int(sum(b.numel() * b.element_size()
                                                                                   for b in m.buffers())),
                            "prior_buffer_bytes": int(m.pair_prior.numel() * 4) if exp != "E2" else 0,
                            "macs_per_voxel_estimate": macs, "head_seconds_median": head,
                            "head_seconds_all": ts, "head_voxels_per_second": va.n / head,
                            "end_to_end_seconds_estimate": e2e, "end_to_end_voxels_per_second": va.n / e2e,
                            "backbone_r2_seconds": fman["extraction_seconds_total"],
                            "context_seconds": cman["construction_seconds"],
                            "training_peak_vram_GB_seed42": load_json(run_dir(exp, ds, 42) / "status.json", {}).get("gpu_peak_mem_GB"),
                            "training_seconds_seed42": load_json(run_dir(exp, ds, 42) / "status.json", {}).get("train_seconds")}
            log(f"[efficiency] {ds} {exp}: head {head:.3f}s ({va.n / head / 1e6:.1f} M voxel/s)")
            del m
        del va
        torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    run_all()
