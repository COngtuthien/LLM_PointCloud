"""Stage 07 GPU smoke tests (pre-main). Uses a SYNTHETIC teacher cache (random scores on random training-pool rows,
flagged synthetic=True; the trainer refuses it outside smoke mode). Nothing here is research data.

Checks: (1) E3 with KD weight 0 reproduces the E2 smoke run (loss trajectory + final weights) -> the hooks leave the
E2 code path unchanged; (2) E3 / E2-Smooth with weight 0.30 run, finite losses, teacher hits observed, KD columns
logged, final-budget checkpoint written, identical initial state to E2; (3) interrupt + resume; (4) supervised vs KD
gradient magnitudes on a few batches.
Usage: python -m src.ugl_net.distillation_smoke --dataset Toronto3D
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil

import numpy as np
import torch

from src.ugl_net.common import SMOKE_DIR, load_cfg, save_json, state_hash
from src.ugl_net.error_diagnostics import _load_split_arrays
from src.ugl_net.uncertainty_gate import scene_ranks, select
from src.utils.common import now


def synthetic_cache(ds, path, n=3000, max_rows=50000, seed=7):
    a = _load_split_arrays(ds, "train")
    pool = select(scene_ranks(a["margin"], a["offsets"]), a["offsets"], 0.10) & (a["labels"] != 255)
    sid = np.searchsorted(a["offsets"], np.arange(len(pool)), side="right") - 1
    loc = np.arange(len(pool)) - a["offsets"][sid]
    cand = np.flatnonzero(pool & (loc < max_rows))
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(cand, min(n, len(cand)), replace=False))
    y = rng.integers(0, 2, len(pick))
    q = np.clip(np.where(y == 1, rng.uniform(0.5, 1, len(pick)), rng.uniform(0, 0.5, len(pick))), 0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, scene_id=sid[pick], voxel_local=loc[pick], q_teacher=q.astype(np.float32),
             q_smooth=np.where(y == 1, 0.75, 0.25).astype(np.float32), gt_binary=y.astype(np.int8),
             pair=np.array(["SYNTHETIC"] * len(pick)), sample_id=np.array([f"synthetic{i}" for i in range(len(pick))]),
             synthetic=np.array(True))
    return len(pick)


def hist(rd):
    with open(rd / "training_history.csv") as f:
        return list(csv.DictReader(f))


def final_state(rd):
    ck = torch.load(rd / "checkpoints/last.pth", map_location="cpu", weights_only=False)  # own smoke checkpoint
    return ck["model"]


def grad_magnitudes(ds, cache, steps=5, seed=42):
    """Norm of d L_sup / d theta and d (0.3 L_KD) / d theta on a few E2-stream batches (initial weights)."""
    from src.datasets.patch_dataset import load_class_weights
    from src.models.ugl_net import build_refiner
    from src.ugl_net.dataset import CachedSplit, epoch_indices, load_normalization
    from src.ugl_net.distillation import kd_loss, pool_target_vector
    from src.ugl_net.losses import candidate_loss
    from src.ugl_net.trainer import seed_all
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_cfg("E3", ds, seed)
    tr = CachedSplit(ds, "train", dev, pool=0.10, max_rows=50000)
    z = np.load(cache)
    vec, _ = pool_target_vector(tr.pool_index, tr.offsets_full, z["scene_id"], z["voxel_local"], z["q_teacher"])
    vec = torch.from_numpy(vec).to(dev)
    seed_all(seed)
    m = build_refiner(tr.C, tr.ctx_dim, cfg["model"]).to(dev)
    n = load_normalization(ds)
    m.set_normalization(n["struct_mean"], n["struct_std"], n["ctx_mean"], n["ctx_std"])
    cw = torch.tensor(load_class_weights(ds), dtype=torch.float32, device=dev)
    idx_all = epoch_indices(seed, 1, tr.n, steps, 65536)
    out = []
    for s in range(steps):
        idx = idx_all[s].to(dev)
        st, c, t1, t2, lb = tr.batch(idx)
        zz = m(st, c, t1, t2)
        sup, _, valid = candidate_loss(zz, lb, t1, t2, cw)
        q = vec[idx]
        lkd, hits = kd_loss(zz, q, valid & ~torch.isnan(q))
        g1 = torch.autograd.grad(sup, m.trainable_parameters(), retain_graph=True)
        g2 = torch.autograd.grad(0.3 * lkd, m.trainable_parameters(), allow_unused=True)
        nrm = lambda g: float(torch.sqrt(sum((x.float() ** 2).sum() for x in g if x is not None)))  # noqa: E731
        out.append({"hits": int(hits), "grad_sup": nrm(g1), "grad_kd_weighted": nrm(g2)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Toronto3D")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    from src.ugl_net.distillation_trainer import DistillationRun
    from src.ugl_net.trainer import Run
    ds, seed = a.dataset, a.seed
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    root = SMOKE_DIR / "stage07" / ds
    if root.exists():
        shutil.rmtree(root)
    cache = root / "SYNTHETIC_teacher_cache.npz"
    nsyn = synthetic_cache(ds, cache)
    rep = {"dataset": ds, "seed": seed, "synthetic_targets": nsyn, "created": now(),
           "note": "SYNTHETIC teacher cache: smoke test only, not research data"}
    r = Run("E2", ds, seed, dev, smoke=True, rd=root / "E2", console=False)
    rep["E2"] = r.execute()
    r0 = DistillationRun("E3", ds, seed, dev, smoke=True, rd=root / "E3_w0", console=False, teacher_cache=cache, kd_weight=0.0)
    rep["E3_w0"] = r0.execute()
    h2, h0 = hist(root / "E2"), hist(root / "E3_w0")
    rep["w0_max_abs_loss_diff"] = max(abs(float(x["train_loss"]) - float(y["train_loss"])) for x, y in zip(h2, h0))
    rep["w0_max_abs_val_mIoU_diff"] = max(abs(float(x["val_mIoU"]) - float(y["val_mIoU"])) for x, y in zip(h2, h0))
    s2, s0 = final_state(root / "E2"), final_state(root / "E3_w0")
    rep["w0_max_abs_weight_diff"] = max(float((s2[k].float() - s0[k].float()).abs().max()) for k in s2)
    rep["w0_identical_state_hash"] = state_hash(s2) == state_hash(s0)
    rep["w0_kd_hits_logged"] = [float(x["kd_hits"]) for x in h0]
    for exp in ("E3", "E2_Smooth"):
        rr = DistillationRun(exp, ds, seed, dev, smoke=True, rd=root / exp, console=False, teacher_cache=cache,
                             stop_after_epoch=1)
        first = rr.execute()
        rr2 = DistillationRun(exp, ds, seed, dev, smoke=True, rd=root / exp, console=False, teacher_cache=cache)
        res = rr2.execute()
        h = hist(root / exp)
        man = json.load(open(root / exp / "distillation_manifest.json"))
        rep[exp] = {"first_call": first, "after_resume": res, "epochs": len(h),
                    "loss_finite": all(np.isfinite(float(x["train_loss"])) for x in h),
                    "kd_hits_per_step": [float(x["kd_hits_per_step"]) for x in h],
                    "loss_sup": [float(x["train_loss_supervised"]) for x in h],
                    "loss_kd": [float(x["train_loss_kd"]) for x in h],
                    "kd_weighted_share": [float(x["kd_weighted_share"]) for x in h],
                    "final_budget_ckpt": (root / exp / "checkpoints/final_budget.pth").exists(),
                    "identical_initial_state_to_E2": man["identical_initial_state_to_E2"],
                    "trainable_parameters": man["trainable_parameters"], "E2_trainable_parameters": man["E2_trainable_parameters"],
                    "join_report": man["join_report"]}
    rep["grad_magnitudes"] = grad_magnitudes(ds, cache, seed=seed)
    ok = (rep["E2"] == "COMPLETED" and rep["E3_w0"] == "COMPLETED" and rep["w0_max_abs_loss_diff"] < 1e-4
          and all(rep[e]["after_resume"] == "COMPLETED" and rep[e]["first_call"] == "INTERRUPTED_RESUMABLE"
                  and rep[e]["loss_finite"] and rep[e]["final_budget_ckpt"] and rep[e]["identical_initial_state_to_E2"]
                  and rep[e]["trainable_parameters"] == rep[e]["E2_trainable_parameters"]
                  and min(rep[e]["kd_hits_per_step"]) > 0 for e in ("E3", "E2_Smooth")))
    rep["SMOKE_OK"] = bool(ok)
    save_json(root / "smoke_report.json", rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "grad_magnitudes"}, indent=1, default=str)[:6000])
    print("grad:", rep["grad_magnitudes"])
    print("SMOKE_OK" if ok else "SMOKE_FAILED")


if __name__ == "__main__":
    main()
