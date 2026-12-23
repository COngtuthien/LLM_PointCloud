"""Structural feature cache — frozen PointNet++ MSG under the frozen Stage 03 `multipass_r2` protocol.

Protocol (identical to src/inference/multipass.py, reused verbatim: CoveragePatches with the run's coverage_seed,
blocks of M = 16,384 nearest voxels, R = 2 label-independent permutations per block (numpy default_rng(
[20261212, block_id, r])), each split into 4 disjoint 4,096-point inputs, bf16 autocast, eval mode, no gradients,
2 blocks (= 16 inputs) per forward call). Extended to the TRAINING split for Stage 05; held-out is never processed.

Aggregation per voxel (label-independent, deterministic set of predictions):
  * logits   = arithmetic mean (fp32 accumulation) of the logits of all DIRECT predictions of the voxel
               (exactly the R2 aggregation of Stage 03);
  * features = arithmetic mean (fp32 accumulation) of the 128-D fp1 feature vectors of the SAME direct
               predictions. NB: head(mean feature) != mean(head(feature)); the cached logits are the R2 E0
               logits, the cached features are the refinement input.
  * ranking  = torch.topk(k=3) of the fp32 mean logits on CPU (official evaluation convention, consistent
               tie handling); probabilities = softmax of fp32 logits; margin = p_top1 - p_top2; entropy (nats).

Storage per scene (outputs/ugl_net/feature_cache/<ds>/<split>/): features fp16 (n,128) [quantisation checked],
logits fp32 (n,C), top3_idx uint8, top3_prob fp32, margin fp32, entropy fp32, direct_count uint16, sub_index
int64 (voxel ids of processed/<ds>/<scene>/sub_xyz.npy), labels uint8 (ground truth: SUPERVISION/EVALUATION ONLY,
never an input feature). The cache is written to <split>.partial/ and renamed when complete.

Usage: python -m src.ugl_net.feature_cache --dataset Toronto3D --splits train validation
"""
from __future__ import annotations

import argparse
import math
import shutil
import time

import numpy as np
import torch

from src.datasets.patch_dataset import CoveragePatches, SplitCloud, worker_init
from src.inference.multipass import FORWARD_BATCH, PARTITION_SEED, MultiPassPatches, collate_multi
from src.ugl_net.common import (FEATURE_CACHE, class_names, load_json, save_json, sha256_bytes)
from src.ugl_net.structural_branch import checkpoint_sha256, load_backbone
from src.utils.common import config_hash, hdd_ok, now

SCHEMA = "ugl_feature_cache_v1"
R = 2
FEAT_DIM = 128
FIELDS = ["features", "logits", "top3_idx", "top3_prob", "margin", "entropy", "direct_count", "sub_index", "labels"]


def inference_config(cfg) -> dict:
    p = cfg["model_cfg"]["patch"]
    return {"protocol": "multipass_r2", "M": p["M"], "N": p["N"], "R": R, "coverage_seed": cfg["eval"]["coverage_seed"],
            "partition_seed": PARTITION_SEED, "forward_batch_inputs": FORWARD_BATCH, "precision": "bf16 autocast",
            "aggregation_logits": "mean over direct predictions (fp32)",
            "aggregation_features": "mean over the same direct predictions (fp32), stored fp16",
            "ranking": "torch.topk of fp32 mean logits (CPU)"}


def cache_dir(ds, split, root=FEATURE_CACHE):
    return root / ds / split


def is_complete(ds, split, root=FEATURE_CACHE) -> bool:
    m = load_json(cache_dir(ds, split, root) / "manifest.json")
    return bool(m and m.get("complete") and m.get("schema") == SCHEMA)


@torch.no_grad()
def extract_split(ds, split, device, num_workers=6, max_blocks=None, root=FEATURE_CACHE, log=print):
    assert split in ("train", "validation"), "Stage 05 never processes held-out scenes"
    ok, msg = hdd_ok()
    if not ok:
        raise RuntimeError(msg)
    C = len(class_names(ds))
    cfg, model, binfo = load_backbone(ds, device)
    icfg = inference_config(cfg)
    M, N = icfg["M"], icfg["N"]
    t_all = time.time()
    cloud = SplitCloud(ds, split)
    t0 = time.time()
    cov = CoveragePatches(cloud, M, N, seed=icfg["coverage_seed"])
    t_cov = time.time() - t0
    dset = MultiPassPatches(cloud, cov.items, M, N, R)
    per_batch = max(1, FORWARD_BATCH // (R * math.ceil(M / N)))
    final = cache_dir(ds, split, root)
    part = final.with_name(split + ".partial")
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    scene_info, fwd_inputs, t_fwd = {}, 0, 0.0
    quant = []
    for si, scene in enumerate(cloud.scenes):
        idxs = [i for i, (s, _) in enumerate(cov.items) if s == si]
        if max_blocks:
            idxs = idxs[:max_blocks]
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dset, idxs), batch_size=per_batch, shuffle=False,
                                             num_workers=num_workers, collate_fn=collate_multi,
                                             worker_init_fn=worker_init, pin_memory=device.type == "cuda",
                                             prefetch_factor=4 if num_workers else None)
        n = int(cloud.sizes[si])
        accL = torch.zeros(n, C, device=device)
        accF = torch.zeros(n, FEAT_DIM, device=device)
        cnt = torch.zeros(n, device=device)
        ts = time.time()
        for batch in loader:
            xyz = batch["xyz"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lg, ft = model({"xyz": xyz}, return_features=True)
            lg, ft = lg.float(), ft.float()
            fwd_inputs += xyz.shape[0]
            off = 0
            for j, ni in enumerate(batch["n_inputs"]):
                L = lg[off:off + ni].reshape(-1, C)
                F_ = ft[off:off + ni].reshape(-1, FEAT_DIM)
                off += ni
                pidx = torch.from_numpy(batch["pidx"][j].reshape(-1)).to(device)
                agg = torch.from_numpy(batch["agg"][j].reshape(-1)).to(device)
                pa = pidx[agg]
                accL.index_add_(0, pa, L[agg])
                accF.index_add_(0, pa, F_[agg])
                cnt.index_add_(0, pa, torch.ones(len(pa), device=device))
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_fwd += time.time() - ts
        if max_blocks is None and not bool((cnt > 0).all()):
            raise RuntimeError(f"{ds}/{split}/{scene}: voxels without direct prediction")
        c = cnt.clamp(min=1).unsqueeze(1)
        logits = (accL / c).cpu()
        feats32 = accF / c
        del accL, accF
        feats16 = feats32.half()
        # quantisation check on a fixed random subset (label-independent)
        g = torch.Generator().manual_seed(si)
        sub = torch.randperm(n, generator=g)[:min(n, 200_000)].to(device)
        f32, f16 = feats32[sub], feats16[sub].float()
        head = model.head
        p32 = head(f32.unsqueeze(-1)).squeeze(-1).argmax(1)
        p16 = head(f16.unsqueeze(-1)).squeeze(-1).argmax(1)
        quant.append({"scene": scene, "n_checked": int(len(sub)), "max_abs_err": float((f32 - f16).abs().max()),
                      "mean_abs_err": float((f32 - f16).abs().mean()),
                      "mean_rel_err": float(((f32 - f16).abs() / f32.abs().clamp_min(1e-3)).mean()),
                      "max_abs_value": float(f32.abs().max()),
                      "head_argmax_agreement_fp16_vs_fp32": float((p32 == p16).float().mean())})
        del feats32, f32, f16
        feats16 = feats16.cpu().numpy()
        ti = logits.topk(3, 1)[1]
        P = torch.softmax(logits, 1)
        tp = P.gather(1, ti)
        ent = -(P * torch.log(P.clamp_min(1e-12))).sum(1)
        dc = cnt.cpu().numpy()
        arrays = {"features": feats16, "logits": logits.numpy().astype(np.float32),
                  "top3_idx": ti.numpy().astype(np.uint8), "top3_prob": tp.numpy().astype(np.float32),
                  "margin": (tp[:, 0] - tp[:, 1]).numpy().astype(np.float32),
                  "entropy": ent.numpy().astype(np.float32),
                  "direct_count": np.minimum(dc, 65535).astype(np.uint16),
                  "sub_index": cloud.index[si].astype(np.int64), "labels": cloud.labels[si].astype(np.uint8)}
        for k, a in arrays.items():
            np.save(part / f"{scene}_{k}.npy", a)
        lab = arrays["labels"]
        m = lab != 255
        pred = arrays["top3_idx"][:, 0]
        scene_info[scene] = {"n_voxels": n, "blocks": len(idxs), "direct_count_min": int(dc.min()),
                             "direct_count_mean": float(dc.mean()), "valid_fraction": float((dc > 0).mean()),
                             "voxel_error_rate_labelled": float((pred[m] != lab[m]).mean()),
                             "voxel_top2_acc_labelled": float((arrays["top3_idx"][m, :2] == lab[m, None]).any(1).mean()),
                             "forward_seconds": time.time() - ts}
        log(f"[cache] {ds}/{split}/{scene}: {n} voxels, {len(idxs)} blocks, {time.time() - ts:.1f}s, "
            f"voxel err {scene_info[scene]['voxel_error_rate_labelled']:.4f}")
        del logits, cnt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    disk = sum(f.stat().st_size for f in part.iterdir())
    man = {"schema": SCHEMA, "dataset": ds, "split": split, "scenes": cloud.scenes,
           "sizes": [int(x) for x in cloud.sizes], "num_classes": C, "class_names": class_names(ds),
           "feature_dim": FEAT_DIM, "fields": FIELDS,
           "dtypes": {"features": "float16", "logits": "float32", "top3_prob": "float32", "margin": "float32",
                      "entropy": "float32", "top3_idx": "uint8", "direct_count": "uint16", "sub_index": "int64",
                      "labels": "uint8 (ground truth - supervision/evaluation only)"},
           "source_checkpoint": binfo["checkpoint"], "source_checkpoint_sha256": checkpoint_sha256(ds),
           "backbone_state_sha256": binfo["state_sha256"], "inference_config": icfg,
           "inference_config_hash": config_hash(icfg),
           "split_identity": {"scenes": cloud.scenes, "voxels": [int(x) for x in cloud.sizes],
                              "sub_index_sha256": sha256_bytes(b"".join(ix.astype(np.int64).tobytes()
                                                                        for ix in cloud.index))},
           "complete": max_blocks is None, "smoke_max_blocks": max_blocks, "scene_info": scene_info,
           "quantization_check": quant, "forward_inputs": fwd_inputs, "disk_bytes": disk,
           "coverage_construction_seconds": t_cov, "forward_and_aggregation_seconds": t_fwd,
           "extraction_seconds_total": time.time() - t_all,
           "peak_gpu_memory_GB": torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else None,
           "note": "training-split structural predictions are in-sample for the backbone (it was trained on this "
                   "split); no augmentation is applied because the backbone is frozen", "created": now()}
    save_json(part / "manifest.json", man)
    if final.exists():
        shutil.rmtree(final)
    part.rename(final)
    return man


# ----------------------------------------------------------------------------- loading

def load_split(ds, split, fields=FIELDS, root=FEATURE_CACHE, mmap=True):
    """Concatenate per-scene cache arrays in manifest scene order. Returns dict + 'scene_id' + 'offsets'."""
    d = cache_dir(ds, split, root)
    man = load_json(d / "manifest.json")
    if man is None:
        raise FileNotFoundError(d / "manifest.json")
    out = {k: [] for k in fields}
    sid = []
    for i, s in enumerate(man["scenes"]):
        for k in fields:
            out[k].append(np.load(d / f"{s}_{k}.npy", mmap_mode="r" if mmap else None))
        sid.append(np.full(man["sizes"][i], i, np.int16))
    res = {k: (np.concatenate(v) if len(v) > 1 else np.asarray(v[0])) for k, v in out.items()}
    res["scene_id"] = np.concatenate(sid)
    res["offsets"] = np.concatenate([[0], np.cumsum(man["sizes"])]).astype(np.int64)
    res["manifest"] = man
    return res


def validate_against_stage03(ds, root=FEATURE_CACHE):
    """Compare the validation cache with the stored Stage 03 multipass_r2 validation predictions."""
    from src.ugl_net.common import E0_R2_DIR
    d = cache_dir(ds, "validation", root)
    man = load_json(d / "manifest.json")
    ref = E0_R2_DIR[ds] / "predictions"
    rep = {"scenes": {}}
    tot = mism = top3_mism = 0
    max_abs = 0.0
    for s in man["scenes"]:
        lg = np.load(d / f"{s}_logits.npy")
        rl = np.load(ref / f"{s}_logits.npy").astype(np.float32)
        si = np.load(d / f"{s}_sub_index.npy")
        rsi = np.load(ref / f"{s}_sub_index.npy").astype(np.int64)
        if not np.array_equal(si, rsi):
            raise RuntimeError(f"{ds}/{s}: voxel order differs from Stage 03")
        pred = np.load(d / f"{s}_top3_idx.npy")[:, 0]
        rpred = np.load(ref / f"{s}_pred.npy")
        rt3 = np.load(ref / f"{s}_top3_idx.npy")
        t3 = np.load(d / f"{s}_top3_idx.npy")
        diff = np.abs(lg - rl)
        tol = np.abs(rl) * 2 ** -10 + 1e-3  # fp16 storage of the reference
        rep["scenes"][s] = {"n": len(lg), "pred_mismatch": int((pred != rpred).sum()),
                            "top3_mismatch": int((t3 != rt3).any(1).sum()),
                            "logit_max_abs_diff_vs_fp16_reference": float(diff.max()),
                            "logit_frac_outside_fp16_tolerance": float((diff > tol).mean())}
        tot += len(lg)
        mism += int((pred != rpred).sum())
        top3_mism += int((t3 != rt3).any(1).sum())
        max_abs = max(max_abs, float(diff.max()))
    rep.update(n_voxels=tot, pred_mismatch=mism, pred_mismatch_rate=mism / tot, top3_mismatch=top3_mism,
               logit_max_abs_diff=max_abs,
               note="reference logits are stored in fp16 (Stage 03 export); differences below fp16 resolution are "
                    "storage rounding; prediction mismatches can only arise from GPU atomic-add ordering or ties")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "validation"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--num-workers", type=int, default=6)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for sp in a.splits:
        if is_complete(a.dataset, sp) and not a.force:
            print(f"{a.dataset}/{sp}: cache complete, skipping")
            continue
        extract_split(a.dataset, sp, dev, num_workers=a.num_workers)


if __name__ == "__main__":
    main()
