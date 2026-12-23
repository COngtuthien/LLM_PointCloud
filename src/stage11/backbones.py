"""Stage 11C/11D backbone interface: load a frozen backbone checkpoint and extract point-aligned learned features
together with the logits of the backbone's OWN established inference protocol.

Protocols (never forced into a common configuration):
  * PointNet++ MSG  -> frozen Stage 03 `multipass_r2` (the canonical E0 of LG-CPAR). `extract_r2` is the body of
                       src.ugl_net.feature_cache.extract_split (historical) with the split cloud passed in, so a
                       corrupted cloud (Stage 11D) can use the identical computation; validated bit-for-bit against
                       the historical caches (tests + audit).
  * DGCNN, RandLA-Net, KPConv, PTv3, LitePT -> their native coverage inference = Experiment.infer (Stage 08/10
                       BASE procedure): deterministic KNN coverage patches, NN propagation of the N predicted points
                       to the M patch points, mean of the logits over overlapping patches. Features are averaged with
                       exactly the same propagation and the same counts. PTv3/LitePT re-seed torch (42) before every
                       split pass, as Stage 10 did (serialization-order shuffle), and keep one loader over the whole
                       split so the RNG sequence equals the Stage 10 pass.

Feature taps are read-only forward hooks (no module is replaced, no output is altered): see FEATURE_TAP in common.py.
The classifier applied to the tapped feature reproduces the logits (unit test), which proves point alignment.
Ground truth is never read here except to be stored as `labels` for the metric stage (as in the historical caches).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import yaml

from src.datasets.patch_dataset import CoveragePatches, worker_init
from src.stage11.common import (CLASSIC, FEATURE_TAP, MODERN, OUT11, baseline_ckpt, baseline_dir, class_names,
                                sha256_file, state_hash)

EVAL_TORCH_SEED = 42


def torch_load(path, device="cpu"):
    with open(path, "rb") as f:   # project's own checkpoints (pickled dicts incl. RNG states); opened read-only
        return torch.load(f, map_location=device, weights_only=False)


def seed_all(s=EVAL_TORCH_SEED):
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def load_backbone(arch, ds, seed, device, ckpt=None, runtime_name=None):
    """Returns (Experiment-like object with the frozen model loaded strictly, info dict)."""
    path = ckpt or baseline_ckpt(arch, ds, seed)
    ck = torch_load(path, "cpu")
    rt = OUT11 / "runtime" / (runtime_name or f"{arch}__{ds}__seed{seed}")
    if arch in CLASSIC:
        from src.training.trainer import Experiment
        cfg = yaml.safe_load(open(baseline_dir(arch, ds, seed) / "config.yaml"))
        ex = Experiment(ds, arch, cfg, rt, device=str(device), log_to_console=False)
    else:
        from src.stage09.experiment import Stage09Experiment
        cfg = ck["config"]
        ex = Stage09Experiment(cfg, rt, device=str(device), log_to_console=False)
    res = ex.model.load_state_dict(ck["model"], strict=True)
    ex.model.eval()
    for p in ex.model.parameters():
        p.requires_grad_(False)
    ex.optimizer = None
    if hasattr(ex, "scaler"):
        ex.scaler = None
    info = {"arch": arch, "dataset": ds, "seed": seed, "checkpoint": str(path), "checkpoint_sha256": sha256_file(path),
            "saved_epoch": ck["state"]["epoch"], "best_epoch": ck["state"]["best_epoch"],
            "best_val_score_at_save": ck["state"]["best_score"], "config_seed": cfg.get("seed"),
            "missing_keys": list(res.missing_keys), "unexpected_keys": list(res.unexpected_keys),
            "n_parameters": int(sum(p.numel() for p in ex.model.parameters())),
            "state_sha256": state_hash(ex.model.state_dict())}
    del ck
    return ex, info


class FeatureTap:
    """Read-only forward hook on the pre-classification layer; `per_point(batch)` returns (P, D) float32 rows in the
    exact order of Experiment.forward's logits rows."""

    def __init__(self, model, arch):
        self.arch, self.value = arch, None
        if arch == "DGCNN":
            self.h = model.conv8.register_forward_hook(self._out)
        elif arch == "KPConv":
            self.h = model.head[0].register_forward_hook(self._out)
        elif arch == "RandLANet":
            self.h = model.head[1].register_forward_hook(self._out)
        elif arch in MODERN:
            self.h = model.seg_head.register_forward_pre_hook(self._inp)
        elif arch == "PointNet2_MSG":
            self.h = model.fp1.register_forward_hook(self._out)
        else:
            raise ValueError(arch)
        self.dim = FEATURE_TAP[arch]["dim"]

    def _out(self, _m, _i, o):
        self.value = o

    def _inp(self, _m, i):
        self.value = i[0]

    def per_point(self, batch):
        v = self.value
        if self.arch == "DGCNN":
            f = v.transpose(1, 2).reshape(-1, self.dim)
        elif self.arch == "RandLANet":
            f = v.squeeze(-1).transpose(1, 2).reshape(-1, self.dim)
        elif self.arch == "KPConv":
            f = v
        elif self.arch == "PointNet2_MSG":
            f = v.reshape(-1, self.dim)
        else:
            f = v[batch["v_inverse"]]
        self.value = None
        return f.float()

    def classifier(self, model):
        """Classifier mapping the tapped feature to logits (unit-test of point alignment)."""
        if self.arch == "DGCNN":
            return lambda f: model.conv9(f.t().unsqueeze(0)).squeeze(0).t()
        if self.arch == "KPConv":
            return lambda f: model.head[1](f)
        if self.arch == "RandLANet":
            return lambda f: model.head[3](f.t().unsqueeze(0).unsqueeze(-1)).squeeze(-1).squeeze(0).t()
        if self.arch in MODERN:
            return lambda f: model.seg_head(f)
        return lambda f: model.head(f.t().unsqueeze(0)).squeeze(0).t()

    def remove(self):
        self.h.remove()


def _finalize(logits, feats, cnt):
    """Historical cache derivation (src/ugl_net/feature_cache.py): topk on fp32 logits (CPU), softmax, margin, entropy."""
    ti = logits.topk(3, 1)[1]
    P = torch.softmax(logits, 1)
    tp = P.gather(1, ti)
    ent = -(P * torch.log(P.clamp_min(1e-12))).sum(1)
    return {"features": feats.half().numpy(), "logits": logits.numpy().astype(np.float32),
            "top3_idx": ti.numpy().astype(np.uint8), "top3_prob": tp.numpy().astype(np.float32),
            "margin": (tp[:, 0] - tp[:, 1]).numpy().astype(np.float32), "entropy": ent.numpy().astype(np.float32),
            "direct_count": np.minimum(cnt, 65535).astype(np.uint16)}


@torch.no_grad()
def extract_native(ex, arch, split, log=print, cloud=None):
    """Native coverage inference of a non-PointNet++ backbone (Experiment.infer) + averaged tapped features.
    Returns ({scene: arrays}, info)."""
    from src.training.trainer import to_device
    dev = ex.device
    ex.model.eval()
    tap = FeatureTap(ex.model, arch)
    C, D = ex.C, tap.dim
    cloud = cloud or ex.cloud(split)
    t0 = time.time()
    cov = ex.coverage(split) if cloud is ex.cloud(split) else CoveragePatches(
        cloud, ex.mcfg["patch"]["M"], ex.mcfg["patch"]["N"], seed=ex.cfg["eval"]["coverage_seed"])
    t_cov = time.time() - t0
    nw = ex.mcfg["num_workers"]
    bs = ex.mcfg.get("eval_batch_size", ex.mcfg["batch_size"])
    if arch in MODERN:      # one loader over the split (identical RNG sequence to the Stage 10 BASE pass)
        groups = [list(range(len(cov.items)))]
    else:                   # per scene (bounds host memory); eval-mode outputs are per-sample independent
        groups = [[i for i, (s, _) in enumerate(cov.items) if s == si] for si in range(len(cloud.scenes))]
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out, info = {}, {"coverage_patches": len(cov.items), "coverage_seconds": t_cov, "scenes": {}}
    t_fwd = 0.0
    if arch in MODERN:
        seed_all()
    for g in groups:
        sis = sorted({cov.items[i][0] for i in g})
        accL = {si: torch.zeros(int(cloud.sizes[si]), C, device=dev) for si in sis}
        cnt = {si: torch.zeros(int(cloud.sizes[si]), device=dev) for si in sis}
        accF = {si: torch.zeros(int(cloud.sizes[si]), D) for si in sis}
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(cov, g), batch_size=bs, shuffle=False,
                                             num_workers=nw, collate_fn=ex.collate, worker_init_fn=worker_init,
                                             pin_memory=dev.type == "cuda", prefetch_factor=4 if nw > 0 else None)
        ts = time.time()
        for batch in loader:
            batch = to_device(batch, dev)
            logits = ex.forward(batch)
            feats = tap.per_point(batch)
            if feats.shape[0] != logits.shape[0]:
                raise RuntimeError(f"feature rows {feats.shape[0]} != logit rows {logits.shape[0]}")
            off = 0
            for j, L in enumerate(batch["lengths"]):
                lg, ft = logits[off:off + L], feats[off:off + L]
                off += L
                si = batch["scene"][j]
                nbr = torch.from_numpy(batch["nbr"][j]).to(dev)
                prop = torch.from_numpy(batch["prop"][j]).to(dev)
                accL[si].index_add_(0, nbr, lg[prop])
                cnt[si].index_add_(0, nbr, torch.ones_like(nbr, dtype=torch.float32))
                accF[si].index_add_(0, nbr.cpu(), ft[prop].cpu())
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_fwd += time.time() - ts
        for si in sis:
            c = cnt[si]
            if not bool((c > 0).all()):
                raise RuntimeError(f"{cloud.scenes[si]}: coverage inference left voxels without prediction")
            lg = (accL[si] / c.unsqueeze(1)).cpu()
            cc = c.cpu()
            F_ = accF.pop(si)
            F_.div_(cc.unsqueeze(1))                       # in place (bounds host memory)
            ft = torch.empty(F_.shape, dtype=torch.float16)
            for a in range(0, len(F_), 1_000_000):
                ft[a:a + 1_000_000] = F_[a:a + 1_000_000].half()
            del F_
            arr = _finalize(lg, ft, cc.numpy())
            arr["sub_index"] = cloud.index[si].astype(np.int64)
            arr["labels"] = cloud.labels[si].astype(np.uint8)
            out[cloud.scenes[si]] = arr
            info["scenes"][cloud.scenes[si]] = {"n_voxels": int(cloud.sizes[si]), "count_min": float(cc.min()),
                                                "count_mean": float(cc.mean())}
            log(f"[extract] {arch} {split} {cloud.scenes[si]}: {int(cloud.sizes[si])} voxels")
        del accL, accF, cnt
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    tap.remove()
    info.update(forward_and_aggregation_seconds=t_fwd,
                peak_gpu_memory_GB=torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else None,
                protocol="native coverage inference (Experiment.infer: coverage_seed %d, M=%d, N=%d, mean over "
                         "patches, NN propagation)" % (ex.cfg["eval"]["coverage_seed"], ex.mcfg["patch"]["M"],
                                                       ex.mcfg["patch"]["N"]))
    return out, info


@torch.no_grad()
def extract_r2(model, cfg, cloud, device, num_workers=6, log=print):
    """Frozen Stage 03 multipass_r2 on any SplitCloud; body = src/ugl_net/feature_cache.extract_split (historical)."""
    from src.inference.multipass import FORWARD_BATCH, MultiPassPatches, collate_multi
    from src.ugl_net.feature_cache import FEAT_DIM, R, inference_config
    C = cfg_classes = len(class_names(cloud.dataset))
    icfg = inference_config(cfg)
    M, N = icfg["M"], icfg["N"]
    t0 = time.time()
    cov = CoveragePatches(cloud, M, N, seed=icfg["coverage_seed"])
    t_cov = time.time() - t0
    dset = MultiPassPatches(cloud, cov.items, M, N, R)
    per_batch = max(1, FORWARD_BATCH // (R * math.ceil(M / N)))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out, info, t_fwd, fwd_inputs = {}, {"scenes": {}}, 0.0, 0
    for si, scene in enumerate(cloud.scenes):
        idxs = [i for i, (s, _) in enumerate(cov.items) if s == si]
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
        if not bool((cnt > 0).all()):
            raise RuntimeError(f"{scene}: voxels without direct prediction")
        c = cnt.clamp(min=1).unsqueeze(1)
        logits = (accL / c).cpu()
        feats = (accF / c).cpu()
        del accL, accF
        arr = _finalize(logits, feats, cnt.cpu().numpy())
        arr["sub_index"] = cloud.index[si].astype(np.int64)
        arr["labels"] = cloud.labels[si].astype(np.uint8)
        out[scene] = arr
        info["scenes"][scene] = {"n_voxels": n, "blocks": len(idxs), "forward_seconds": time.time() - ts}
        log(f"[r2] {cloud.dataset} {scene}: {n} voxels, {len(idxs)} blocks, {time.time() - ts:.1f}s")
        del cnt, logits, feats
        if device.type == "cuda":
            torch.cuda.empty_cache()
    info.update(coverage_seconds=t_cov, forward_and_aggregation_seconds=t_fwd, forward_inputs=fwd_inputs,
                peak_gpu_memory_GB=torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else None,
                protocol="multipass_r2 (Stage 03 frozen)", inference_config=icfg)
    del cfg_classes
    return out, info
