"""Stage 03 — deterministic multi-pass coverage inference for PointNet++ MSG (frozen weights, NO training).

Protocols (all use the identical greedy coverage blocks of the original pipeline: CoveragePatches with
coverage_seed from the run's frozen config, block = M = 16,384 nearest voxels of the block centre, model input
= N = 4,096 points with XYZ relative to the block centre, bf16 autocast, eval mode, no gradients):

  single_pass   reference = the original evaluation (src/training/trainer.py::Experiment.infer): one random
                N-subset per block; logits of the N predicted points are propagated to all M block points by
                nearest-neighbour assignment; mean over overlapping blocks.
  multipass_rR  for every block, R label-independent random permutations (numpy default_rng([seed, block, r]))
                of the block points are each split into ceil(M/N) disjoint subsets of N points; every subset is
                one forward pass, so every block point receives R *direct* predictions per block. No propagation.
                Incomplete blocks (k < M) / last partial subsets are filled up to N points with already-used block
                points; those fill-ups are forwarded (to keep the input size) but NOT aggregated.
                Aggregation: arithmetic mean of logits over all direct predictions of a voxel (all subsets,
                permutations and overlapping blocks) — label-independent.

Resolution: predictions are made for 0.06 m voxels ("subsampled scene level"); raw points inherit the
prediction of their voxel through raw_to_sub (reprojection, NOT direct raw-point inference).

Outputs: outputs/inference_refinement/PointNet2_MSG/<dataset>/<protocol>/<split>/ (arrays + metrics).
Usage:  python -m src.inference.multipass --dataset Toronto3D --split validation --protocols single_pass multipass_r1
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import time

import numpy as np
import torch
import yaml

from src.analysis.common import class_names, confusion_w, derive, metrics_cm, save_json, softmax_np, voxel_counts
from src.analysis.uncertainty_analysis import calibration, weighted_auc_ap
from src.datasets.dataset_info import IGNORE
from src.datasets.patch_dataset import CoveragePatches, SplitCloud, collate_dense, worker_init
from src.evaluation.metrics import confusion
from src.models import build_model
from src.utils.common import PROJECT_ROOT, environment_info, hdd_ok, now

MODEL = "PointNet2_MSG"
SRC_RUN = PROJECT_ROOT / "outputs/previous_work"
OUT_ROOT = PROJECT_ROOT / "outputs/inference_refinement" / MODEL
FORWARD_BATCH = 16          # model inputs per forward call (= the original eval batch size)
WARMUP_BATCHES = 5
PARTITION_SEED = 20261212   # seed of the label-independent block partitions (multi-pass only)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def state_dict_hash(model) -> str:
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def load_frozen(ds, device):
    d = SRC_RUN / ds / MODEL
    cfg = yaml.safe_load(open(d / "config.yaml"))
    C = len(class_names(ds))
    model = build_model(MODEL, C, cfg["model_cfg"]).to(device)
    ck = torch.load(d / "checkpoints/best.pth", map_location=device, weights_only=False)  # own checkpoint
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return cfg, model, {"best_epoch": ck["state"]["best_epoch"], "best_score_voxel_mIoU": ck["state"]["best_score"]}


# ----------------------------------------------------------------------------- multi-pass blocks

def partition_block(k: int, N: int, R: int, seed: int, block: int):
    """Label-independent partition of k block points into R permutations x ceil(k/N) subsets of N.

    Returns order (R*S, N) indices into the block and agg (R*S, N) bool (True = aggregate this prediction).
    Every block index appears exactly R times with agg=True."""
    S = max(1, math.ceil(k / N))
    orders, aggs = [], []
    for r in range(R):
        perm = np.random.default_rng([seed, block, r]).permutation(k)
        fill = S * N - k
        o = np.concatenate([perm, np.resize(perm, fill)]) if fill else perm
        a = np.zeros(S * N, bool)
        a[:k] = True
        orders.append(o.reshape(S, N))
        aggs.append(a.reshape(S, N))
    return np.concatenate(orders), np.concatenate(aggs)


class MultiPassPatches(torch.utils.data.Dataset):
    def __init__(self, cloud, items, M: int, N: int, R: int, seed: int = PARTITION_SEED):
        self.cloud, self.items, self.M, self.N, self.R, self.seed = cloud, items, M, N, R, seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        si, center = self.items[i]
        pts = self.cloud.points[si]
        k = min(self.M, len(pts))
        _, nbr = self.cloud.trees[si].query(pts[center], k=k)
        nbr = np.atleast_1d(nbr).astype(np.int64)
        order, agg = partition_block(k, self.N, self.R, self.seed, i)
        pidx = nbr[order]
        return {"xyz": (pts[pidx] - pts[center]).astype(np.float32), "pidx": pidx, "agg": agg, "scene": si,
                "nbr": nbr}


class PropagatedEnsemble(torch.utils.data.Dataset):
    """POST-HOC COMPUTE-MATCHED CONTROL (validation only): K independent random N-subsets per block, each
    propagated to all block points by nearest neighbour exactly like the reference, logits averaged. Same number
    of forward passes as multipass_r{K/4} but WITHOUT guaranteed direct coverage."""

    def __init__(self, cloud, items, M: int, N: int, K: int, seed: int = PARTITION_SEED + 1):
        self.cloud, self.items, self.M, self.N, self.K, self.seed = cloud, items, M, N, K, seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from scipy.spatial import cKDTree
        si, center = self.items[i]
        pts = self.cloud.points[si]
        k = min(self.M, len(pts))
        _, nbr = self.cloud.trees[si].query(pts[center], k=k)
        nbr = np.atleast_1d(nbr).astype(np.int64)
        pidx, prop = [], []
        for r in range(self.K):
            sel = np.random.default_rng([self.seed, i, r]).choice(k, min(self.N, k), replace=False)
            if len(sel) < self.N:
                sel = np.resize(sel, self.N)
            pidx.append(nbr[sel])
            prop.append(cKDTree(pts[nbr[sel]]).query(pts[nbr], k=1)[1].astype(np.int64))
        pidx = np.stack(pidx)
        return {"xyz": (pts[pidx] - pts[center]).astype(np.float32), "pidx": pidx, "prop": np.stack(prop),
                "agg": np.ones_like(pidx, bool), "scene": si, "nbr": nbr}


def collate_multi(batch):
    return {"xyz": torch.from_numpy(np.concatenate([b["xyz"] for b in batch])),
            "pidx": [b["pidx"] for b in batch], "agg": [b["agg"] for b in batch],
            "scene": [b["scene"] for b in batch], "nbr": [b["nbr"] for b in batch],
            "n_inputs": [len(b["pidx"]) for b in batch], "prop": [b.get("prop") for b in batch]}


def accumulate(acc, cnt, pidx, agg, lg):
    """acc[pidx[agg]] += lg[agg]; cnt[pidx[agg]] += 1 (index_add handles repeated indices correctly)."""
    p = pidx[agg]
    acc.index_add_(0, p, lg[agg])
    cnt.index_add_(0, p, torch.ones(len(p), device=acc.device))


# ----------------------------------------------------------------------------- inference

@torch.no_grad()
def run_inference(ds, split, protocol, cfg, model, device, num_workers=6, max_blocks=None):
    """Returns per-scene logits (CPU float32), per-scene direct/total counts, block coverage, compute stats."""
    C = len(class_names(ds))
    p = cfg["model_cfg"]["patch"]
    M, N = p["M"], p["N"]
    cloud = SplitCloud(ds, split)
    t0 = time.time()
    cov = CoveragePatches(cloud, M, N, seed=cfg["eval"]["coverage_seed"])
    t_cov = time.time() - t0
    if max_blocks:
        cov.items = cov.items[:max_blocks]
    if protocol == "single_pass":
        dset, coll, per_batch = cov, collate_dense, FORWARD_BATCH
    elif protocol.startswith("propagated_x"):
        K = int(protocol.split("_x")[1])
        dset = PropagatedEnsemble(cloud, cov.items, M, N, K)
        coll = collate_multi
        per_batch = max(1, FORWARD_BATCH // K)
    else:
        R = int(protocol.split("_r")[1])
        dset = MultiPassPatches(cloud, cov.items, M, N, R)
        coll = collate_multi
        per_batch = max(1, FORWARD_BATCH // (R * math.ceil(M / N)))
    loader = torch.utils.data.DataLoader(dset, batch_size=per_batch, shuffle=False, num_workers=num_workers,
                                         collate_fn=coll, worker_init_fn=worker_init, pin_memory=True,
                                         prefetch_factor=4 if num_workers else None)
    acc = [torch.zeros(n, C, device=device) for n in cloud.sizes]
    cnt = [torch.zeros(n, device=device) for n in cloud.sizes]
    dcnt = [torch.zeros(n, device=device) for n in cloud.sizes]
    block_cov, fwd_t, n_inputs, n_calls = [], [], 0, 0
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    for bi, batch in enumerate(loader):
        xyz = batch["xyz"].to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model({"xyz": xyz})
        logits = out.float()  # (B, N, C)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if bi >= WARMUP_BATCHES:
            fwd_t.append((time.perf_counter() - t, xyz.shape[0] * xyz.shape[1]))
        n_inputs += xyz.shape[0]
        n_calls += 1
        if protocol == "single_pass":
            for j in range(xyz.shape[0]):
                si = batch["scene"][j]
                nbr = torch.from_numpy(batch["nbr"][j]).to(device)
                prop = torch.from_numpy(batch["prop"][j]).to(device)
                pidx = torch.from_numpy(batch["pidx"][j]).to(device)
                acc[si].index_add_(0, nbr, logits[j][prop])
                cnt[si].index_add_(0, nbr, torch.ones(len(nbr), device=device))
                dcnt[si].index_add_(0, pidx, torch.ones(len(pidx), device=device))
                block_cov.append(len(np.unique(batch["pidx"][j])) / len(np.unique(batch["nbr"][j])))
        elif protocol.startswith("propagated_x"):
            off = 0
            for j, ni in enumerate(batch["n_inputs"]):
                si = batch["scene"][j]
                nbr = torch.from_numpy(batch["nbr"][j]).to(device)
                for r in range(ni):
                    prop = torch.from_numpy(batch["prop"][j][r]).to(device)
                    pid = torch.from_numpy(batch["pidx"][j][r]).to(device)
                    acc[si].index_add_(0, nbr, logits[off + r][prop])
                    cnt[si].index_add_(0, nbr, torch.ones(len(nbr), device=device))
                    dcnt[si].index_add_(0, pid, torch.ones(len(pid), device=device))
                off += ni
                block_cov.append(len(np.unique(batch["pidx"][j])) / len(batch["nbr"][j]))
        else:
            off = 0
            for j, ni in enumerate(batch["n_inputs"]):
                si = batch["scene"][j]
                lg = logits[off:off + ni].reshape(-1, C)
                off += ni
                pidx = torch.from_numpy(batch["pidx"][j].reshape(-1)).to(device)
                agg = torch.from_numpy(batch["agg"][j].reshape(-1)).to(device)
                accumulate(acc[si], cnt[si], pidx, agg, lg)
                dcnt[si].index_add_(0, pidx[agg], torch.ones(int(agg.sum()), device=device))
                block_cov.append(len(np.unique(batch["pidx"][j][batch["agg"][j]])) / len(batch["nbr"][j]))
    if device.type == "cuda":
        torch.cuda.synchronize()
    wall = time.time() - t_start
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else None
    logits_out, cnts, dcnts = [], [], []
    for a, c, d in zip(acc, cnt, dcnt):
        if max_blocks is None:
            assert bool((c > 0).all()), "inference left points without prediction"
        logits_out.append((a / c.clamp(min=1).unsqueeze(1)).cpu())
        cnts.append(c.cpu().numpy().astype(np.int32))
        dcnts.append(d.cpu().numpy().astype(np.int32))
    secs = np.array([f[0] for f in fwd_t]) if fwd_t else np.array([np.nan])
    pts = np.array([f[1] for f in fwd_t]) if fwd_t else np.array([np.nan])
    compute = {"blocks": len(dset), "forward_inputs": n_inputs, "forward_calls": n_calls,
               "forward_inputs_per_block": n_inputs / max(len(dset), 1), "points_per_input": N,
               "gpu_forward_seconds_total_after_warmup": float(np.nansum(secs)),
               "gpu_forward_ms_per_call_mean": float(np.nanmean(secs) * 1000),
               "gpu_forward_points_per_second": float(np.nansum(pts) / np.nansum(secs)),
               "end_to_end_seconds": wall, "coverage_block_construction_seconds": t_cov,
               "voxels_per_second_end_to_end": float(cloud.sizes.sum() / wall),
               "peak_gpu_memory_GB": peak, "forward_batch_inputs": FORWARD_BATCH,
               "protocol_note": "GPU forward timed with torch.cuda.synchronize (bf16 autocast) after "
                                f"{WARMUP_BATCHES} warm-up calls; end-to-end includes KNN block extraction "
                                f"and data loading ({num_workers} workers); shared RTX 3090"}
    bc = np.array(block_cov)
    return cloud, logits_out, cnts, dcnts, {"block_direct_coverage_mean": float(bc.mean()),
                                            "block_direct_coverage_min": float(bc.min()),
                                            "block_direct_coverage_max": float(bc.max())}, compute


# ----------------------------------------------------------------------------- evaluation

def evaluate(ds, split, cloud, logits_list, cnts, dcnts):
    names = class_names(ds)
    C = len(names)
    Ws, Ls, Ds, Ts, SL = [], [], [], [], []
    n_raw_split = n_raw_ign = 0
    for si, scene in enumerate(cloud.scenes):
        vc = voxel_counts(ds, split, scene)
        if not np.array_equal(vc["index"], cloud.index[si]):
            raise RuntimeError(f"{ds}/{split}/{scene}: voxel index mismatch")
        Ws.append(vc["W"])
        Ls.append(logits_list[si].numpy())
        Ds.append(dcnts[si])
        Ts.append(cnts[si])
        SL.append(cloud.labels[si])
        n_raw_split += vc["n_raw_split"]
        n_raw_ign += vc["n_raw_ignored"]
    W, L, Dc, Tc, sub_lab = (np.concatenate(x) for x in (Ws, Ls, Ds, Ts, SL))
    P = softmax_np(L)
    # class ranking = torch.topk of the fp32 logits on CPU, identical to the official full-resolution evaluation
    # (bf16 model outputs create exact logit ties for ~0.04 % of voxels; tie-breaking must match the reference)
    D = derive(P, W, order=torch.from_numpy(L).topk(3, 1)[1].numpy())
    cm = confusion_w(W, D["pred"], C)
    met = metrics_cm(cm)
    tot, E = float(W.sum()), float(D["n_err"].sum())
    r2, r3 = float(D["n_rank2"].sum()), float(D["n_rank3"].sum())
    cal = calibration(D["conf"], D["n_tot"], D["n_cor"])
    auc = {k: weighted_auc_ap(s, D["n_err"], D["n_cor"])[0] for k, s in
           (("confidence", 1 - D["conf"]), ("margin", 1 - D["margin"]), ("entropy", D["nentropy"]))}
    cm_sub = confusion(sub_lab, D["pred"], C)
    met_sub = metrics_cm(cm_sub)
    labelled = W.sum(1) > 0
    coverage = {
        "voxels_in_split": int(len(W)),
        "voxel_direct_coverage": float((Dc > 0).mean()),
        "voxel_direct_coverage_labelled_voxels": float((Dc[labelled] > 0).mean()),
        "voxel_any_prediction_coverage": float((Tc > 0).mean()),
        "direct_predictions_per_voxel_mean": float(Dc.mean()), "direct_predictions_per_voxel_min": int(Dc.min()),
        "direct_predictions_per_voxel_p50": float(np.median(Dc)),
        "raw_points_labelled": tot, "raw_points_in_split_incl_ignored": n_raw_split,
        "raw_point_share_whose_voxel_was_directly_predicted": float(W[Dc > 0].sum() / tot),
        "raw_note": "raw points are never predicted directly; they inherit the prediction of their 0.06 m voxel "
                    "(raw_to_sub reprojection)"}
    out = {"full_resolution": {"OA": met["OA"], "mIoU": met["mIoU"], "mAcc": met["mAcc"], "macro_F1": met["macro_F1"],
                               "IoU": dict(zip(names, met["IoU"])), "recall": dict(zip(names, met["recall"])),
                               "F1": dict(zip(names, met["F1"])), "n_points": tot},
           "voxel_level_majority": {"OA": met_sub["OA"], "mIoU": met_sub["mIoU"], "IoU": dict(zip(names, met_sub["IoU"]))},
           "topk": {"top1_acc": (tot - E) / tot, "top2_acc": (tot - E + r2) / tot, "top3_acc": (tot - E + r2 + r3) / tot,
                    "error_rate": E / tot, "top2_recovery_among_errors": r2 / E, "top3_recovery_among_errors": (r2 + r3) / E},
           "calibration": {"ECE_15": cal["ECE"], "MCE_15": cal["MCE"], "overconfidence_part": cal["ECE_overconfidence_part"],
                           "mean_confidence": float((D["conf"] * D["n_tot"]).sum() / tot)},
           "error_detection_AUROC": auc, "coverage": coverage}
    arrays = {"W": W, "L": L, "D": D, "Dc": Dc, "Tc": Tc}
    return out, cm, cm_sub, arrays


def export(out_dir, ds, split, protocol, cloud, logits_list, cnts, dcnts):
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for si, scene in enumerate(cloud.scenes):
        lg = logits_list[si]
        P = torch.softmax(lg, 1)
        ti = lg.topk(3, 1)[1]  # ranking by fp32 logits (official evaluation convention)
        tp = P.gather(1, ti)
        ent = -(P * torch.log(P.clamp_min(1e-12))).sum(1)
        lab = cloud.labels[si]
        pred = ti[:, 0].numpy()
        arrays = {"sub_index": cloud.index[si].astype(np.int32), "logits": lg.numpy().astype(np.float16),
                  "labels": lab.astype(np.uint8), "pred": pred.astype(np.uint8),
                  "top3_idx": ti.numpy().astype(np.uint8), "top3_prob": tp.numpy().astype(np.float16),
                  "max_prob": tp[:, 0].numpy().astype(np.float16),
                  "margin_top2": (tp[:, 0] - tp[:, 1]).numpy().astype(np.float16),
                  "entropy": ent.numpy().astype(np.float16),
                  "correct": np.where(lab == IGNORE, 255, (pred == lab).astype(np.uint8)).astype(np.uint8),
                  "direct_count": np.minimum(dcnts[si], 65535).astype(np.uint16),
                  "aggregated_count": np.minimum(cnts[si], 65535).astype(np.uint16)}
        for k, a in arrays.items():
            np.save(out_dir / f"{scene}_{k}.npy", a)
        files[scene] = {k: {"shape": list(a.shape), "dtype": str(a.dtype)} for k, a in arrays.items()}
    save_json(out_dir / "manifest.json", {
        "dataset": ds, "model": MODEL, "split": split, "protocol": protocol,
        "checkpoint": str(SRC_RUN / ds / MODEL / "checkpoints/best.pth"), "class_order": class_names(ds),
        "ignore_label": IGNORE, "files": files,
        "resolution": "0.06 m voxels of this split; sub_index indexes datasets/processed/<ds>/<scene>/sub_xyz.npy",
        "probabilities": "softmax(logits.astype(float32)); pred/top3_idx = torch.topk of the fp32 logits",
        "direct_count": "number of direct (non-propagated) model predictions aggregated for the voxel",
        "aggregated_count": "number of logit vectors averaged (single_pass: incl. nearest-neighbour propagated ones)",
        "created": now()})


def write_cm(path, cm, names):
    np.save(path.with_suffix(".npy"), cm)
    with open(path.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + names)
        for c, row in zip(names, cm):
            w.writerow([c] + row.tolist())


def run(ds, split, protocol, device, export_arrays=True, num_workers=6):
    ok, msg = hdd_ok()
    if not ok:
        raise RuntimeError(msg)
    cfg, model, ck = load_frozen(ds, device)
    h_before = state_dict_hash(model)
    cloud, lg, cnts, dcnts, bcov, comp = run_inference(ds, split, protocol, cfg, model, device, num_workers)
    h_after = state_dict_hash(model)
    assert h_before == h_after, "model weights changed during inference"
    met, cm, cm_sub, _ = evaluate(ds, split, cloud, lg, cnts, dcnts)
    met["coverage"].update(bcov)
    od = OUT_ROOT / ds / protocol / split
    od.mkdir(parents=True, exist_ok=True)
    names = class_names(ds)
    write_cm(od / "confusion_matrix_full_resolution", cm, names)
    write_cm(od / "confusion_matrix_voxel_majority", cm_sub, names)
    if export_arrays:
        export(od / "predictions", ds, split, protocol, cloud, lg, cnts, dcnts)
    res = {"dataset": ds, "split": split, "protocol": protocol, "model": MODEL, "checkpoint": ck,
           "model_state_sha256_before": h_before, "model_state_sha256_after": h_after,
           "config": {"M": cfg["model_cfg"]["patch"]["M"], "N": cfg["model_cfg"]["patch"]["N"],
                      "coverage_seed": cfg["eval"]["coverage_seed"], "partition_seed": PARTITION_SEED,
                      "aggregation": "mean of logits" + (" (incl. NN-propagated)" if not protocol.startswith("multipass")
                                                         else " over direct predictions only"),
                      "precision": "bf16 autocast, fp32 accumulation", "forward_batch_inputs": FORWARD_BATCH},
           "scenes": cloud.scenes, "metrics": met, "compute": comp, "environment": environment_info(), "created": now()}
    save_json(od / "metrics.json", res)
    print(f"{ds} {split} {protocol}: mIoU {met['full_resolution']['mIoU']:.4f} OA {met['full_resolution']['OA']:.4f} "
          f"voxel-direct {met['coverage']['voxel_direct_coverage']:.4f} e2e {comp['end_to_end_seconds']:.1f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="validation", choices=["validation", "heldout"])
    ap.add_argument("--protocols", nargs="+", default=["single_pass", "multipass_r1"])
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for pr in args.protocols:
        run(args.dataset, args.split, pr, dev, export_arrays=not args.no_export)


if __name__ == "__main__":
    main()
