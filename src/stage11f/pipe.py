"""In-memory inference pipelines of Stage 11F (the measured pipeline is the evaluated pipeline).

Backbone stage
  native_infer  single-pass coverage inference of ANY backbone on any voxel cloud: the body of
                src.stage11.backbones.extract_native (= Experiment.infer: CoveragePatches with the run's frozen M, N and
                coverage seed, the run's collate / forward, NN propagation of the N predictions to the M block voxels,
                mean over overlapping blocks; PTv3 / LitePT: torch re-seeded 42 and one loader over the cloud). The
                coverage patches are ALWAYS rebuilt for the given cloud (part of preprocessing, timed separately). The
                optional fp1 tap (PointNet++) is accumulated on the GPU (the cache extraction accumulates it on the CPU:
                same values up to float summation order).
  r2_infer      frozen Stage 03 multipass_r2 (src.stage11.backbones.extract_r2, unchanged).
Refinement stages (PointNet++ family, seed-42 historical heads): gate (scene-wise 5 % lowest margin) -> context
(all voxels = Full Context, or the gated candidates only = Selective Context; support = the complete cloud) -> head
(bf16, 1M-row batches, candidates only; E1: every voxel) -> final labels -> raw-point reconstruction (raw_to_sub).
Timing boundaries are CUDA-synchronised (torch.cuda.synchronize before every perf_counter read).
"""
from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
import torch

from src.stage11 import context as ctxm
from src.stage11f.common import BUDGET, HEADS, MODERN, THRESHOLD, class_names, historical_head_dir, rel

FAMILY = ["E0", "E1", "E2", "E3_CPAR", "LG_FULL", "LG_SEL"]
HEAD_OF = {"E1": "E1", "E2": "E2", "E3_CPAR": "E3_CPAR", "LG_FULL": "LG", "LG_SEL": "LG"}


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def tick(dev):
    sync(dev)
    return time.perf_counter()


# ------------------------------------------------------------------ backbone
@torch.no_grad()
def native_infer(ex, arch, cloud, workers=None, tap=False):
    from src.datasets.patch_dataset import CoveragePatches, worker_init
    from src.stage11.backbones import FeatureTap, seed_all
    from src.training.trainer import to_device
    dev = ex.device
    ex.model.eval()
    C = ex.C
    t0 = tick(dev)
    cov = CoveragePatches(cloud, ex.mcfg["patch"]["M"], ex.mcfg["patch"]["N"], seed=ex.cfg["eval"]["coverage_seed"])
    t_cov = time.perf_counter() - t0
    nw = ex.mcfg["num_workers"] if workers is None else workers
    bs = ex.mcfg.get("eval_batch_size", ex.mcfg["batch_size"])
    ft = FeatureTap(ex.model, arch) if tap else None
    if arch in MODERN:
        groups = [list(range(len(cov.items)))]
        seed_all()
    else:
        groups = [[i for i, (s, _) in enumerate(cov.items) if s == si] for si in range(len(cloud.scenes))]
    accL = [torch.zeros(int(n), C, device=dev) for n in cloud.sizes]
    cnt = [torch.zeros(int(n), device=dev) for n in cloud.sizes]
    accF = [torch.zeros(int(n), ft.dim, device=dev) for n in cloud.sizes] if tap else None
    calls = samples = in_pts = proc_pts = 0
    t1 = tick(dev)
    for g in groups:
        if not g:
            continue
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(cov, g), batch_size=bs, shuffle=False,
                                             num_workers=nw, collate_fn=ex.collate, worker_init_fn=worker_init,
                                             pin_memory=dev.type == "cuda", prefetch_factor=4 if nw > 0 else None)
        for batch in loader:
            batch = to_device(batch, dev)
            logits = ex.forward(batch)
            feats = ft.per_point(batch) if tap else None
            calls += 1
            samples += len(batch["lengths"])
            in_pts += int(sum(batch["lengths"]))
            proc_pts += int(sum(batch["v_lengths"])) if "v_lengths" in batch else int(sum(batch["lengths"]))
            off = 0
            for j, L in enumerate(batch["lengths"]):
                lg = logits[off:off + L]
                si = batch["scene"][j]
                nbr = torch.from_numpy(batch["nbr"][j]).to(dev)
                prop = torch.from_numpy(batch["prop"][j]).to(dev)
                accL[si].index_add_(0, nbr, lg[prop].float())
                cnt[si].index_add_(0, nbr, torch.ones_like(nbr, dtype=torch.float32))
                if tap:
                    accF[si].index_add_(0, nbr, feats[off:off + L][prop])
                off += L
    t_fwd = tick(dev) - t1
    if tap:
        ft.remove()
    t2 = time.perf_counter()
    arrs = {}
    for si, scene in enumerate(cloud.scenes):
        c = cnt[si]
        if not bool((c > 0).all()):
            raise RuntimeError(f"{scene}: coverage inference left voxels without prediction")
        lg = (accL[si] / c.unsqueeze(1)).cpu()
        a = finalize(lg)
        if tap:
            a["features"] = (accF[si] / c.unsqueeze(1)).half().cpu().numpy()
        arrs[scene] = a
    del accL, cnt, accF
    t_fin = time.perf_counter() - t2
    info = {"protocol": "single_pass", "coverage_seconds": t_cov, "forward_seconds": t_fwd, "finalize_seconds": t_fin,
            "forward_calls": calls, "forward_samples": samples, "input_points": in_pts, "processed_points": proc_pts,
            "coverage_blocks": len(cov.items), "batch_size": bs, "workers": nw,
            "points_per_sample": ex.mcfg["patch"]["N"], "block_points": ex.mcfg["patch"]["M"]}
    return arrs, info


def finalize(lg):
    """Historical cache derivation: torch.topk on fp32 CPU logits, softmax, margin, entropy."""
    ti = lg.topk(3, 1)[1]
    P = torch.softmax(lg, 1)
    tp = P.gather(1, ti)
    ent = -(P * torch.log(P.clamp_min(1e-12))).sum(1)
    return {"logits": lg.numpy().astype(np.float32), "top3_idx": ti.numpy().astype(np.uint8),
            "margin": (tp[:, 0] - tp[:, 1]).numpy().astype(np.float32), "entropy": ent.numpy().astype(np.float32)}


@torch.no_grad()
def r2_infer(ex, cloud, workers=6):
    from src.inference.multipass import FORWARD_BATCH
    from src.stage11.backbones import extract_r2
    from src.ugl_net.feature_cache import R
    dev = ex.device
    t0 = tick(dev)
    arrs, info = extract_r2(ex.model, ex.cfg, cloud, dev, num_workers=workers, log=lambda *_: None)
    total = tick(dev) - t0
    M, N = info["inference_config"]["M"], info["inference_config"]["N"]
    per_block = R * math.ceil(M / N)
    per_batch = max(1, FORWARD_BATCH // per_block)
    blocks = sum(v["blocks"] for v in info["scenes"].values())
    out = {"protocol": "multipass_r2", "coverage_seconds": info["coverage_seconds"],
           "forward_seconds": total - info["coverage_seconds"], "forward_samples": info["forward_inputs"],
           "forward_calls": int(sum(math.ceil(v["blocks"] / per_batch) for v in info["scenes"].values())),
           "input_points": info["forward_inputs"] * N, "processed_points": info["forward_inputs"] * N,
           "coverage_blocks": blocks, "batch_size": per_batch * per_block, "workers": workers,
           "points_per_sample": N, "block_points": M, "passes_per_block": per_block,
           "note": "forward_seconds includes finalisation (topk/softmax) inside extract_r2"}
    return arrs, out


class Backbone:
    def __init__(self, arch, ds, device, seed=42):
        from src.stage11.backbones import load_backbone
        self.arch, self.ds, self.device = arch, ds, device
        self.ex, self.info = load_backbone(arch, ds, seed, device, runtime_name=f"s11f__{arch}__{ds}__seed{seed}")
        self.parameters = self.info["n_parameters"]

    def run(self, cloud, protocol="SP", workers=None, tap=False):
        if protocol == "MP":
            if self.arch != "PointNet2_MSG":
                raise ValueError("multipass_r2 is defined for PointNet++ only")
            return r2_infer(self.ex, cloud, 6 if workers is None else workers)
        return native_infer(self.ex, self.arch, cloud, workers, tap)


# ------------------------------------------------------------------ refinement family
class Family:
    """PointNet++ seed-42 backbone + historical seed-42 heads (E1, E2, E3-CPAR, LG-CPAR), loaded once."""

    def __init__(self, ds, device, heads=("E1", "E2", "E3_CPAR", "LG")):
        from src.stage08.models import build_refiner_from_ckpt
        from src.stage11.backbones import torch_load
        self.ds, self.device, self.C = ds, device, len(class_names(ds))
        self.bb = Backbone("PointNet2_MSG", ds, device)
        self.heads, self.head_info = {}, {}
        for h in heads:
            exp = HEADS[h][0]
            p = historical_head_dir(exp, ds, 42) / "checkpoints/best.pth"
            ck = torch_load(p, "cpu")
            self.heads[h] = build_refiner_from_ckpt(ck, device)
            self.head_info[h] = {"checkpoint": rel(p), "parameters": int(sum(q.numel() for q in
                                                                             self.heads[h].parameters()))}

    def parameters(self, method):
        n = self.bb.parameters
        if method in HEAD_OF:
            n += self.head_info[HEAD_OF[method]]["parameters"]
        return n

    def context(self, cloud, arrs, centres=None, workers=8):
        out = []
        for si, s in enumerate(cloud.scenes):
            a = arrs[s]
            cen = None if centres is None else centres[si]
            g, _ = ctxm.geometry_scene(cloud.points[si], cloud.trees[si], workers, centres=cen)
            sm, _ = ctxm.semantic_scene(cloud.points[si], cloud.trees[si], a["logits"], a["top3_idx"], a["margin"],
                                        a["entropy"], self.C, workers, centres=cen)
            out.append(np.concatenate([g, sm], 1))
        return np.concatenate(out)

    def head(self, h, struct, ctx, top1, top2):
        from src.ugl_net.evaluation import predict_switch_prob
        d = SimpleNamespace(n=len(top1), struct=torch.from_numpy(np.ascontiguousarray(struct)).to(self.device),
                            ctx=torch.from_numpy(ctx.astype(np.float16)).to(self.device),
                            top1=torch.from_numpy(top1.astype(np.int64)).to(self.device),
                            top2=torch.from_numpy(top2.astype(np.int64)).to(self.device))
        with torch.inference_mode():
            prob, _ = predict_switch_prob(self.heads[h], d, amp=True)
        return prob.cpu().numpy()

    def refine(self, cloud, arrs, method, T, ctx_workers=8):
        """Gate -> context -> head -> final voxel labels from backbone arrays (timed into T)."""
        dev = self.device
        scenes = cloud.scenes
        top3 = np.concatenate([arrs[s]["top3_idx"] for s in scenes]).astype(np.int64)
        top1, top2 = top3[:, 0], top3[:, 1]
        if method == "E0":
            T.update(gate_s=0.0, context_s=0.0, head_s=0.0, candidates=0, context_rows=0)
            return top1.copy(), {}
        from src.ugl_net.uncertainty_gate import scene_ranks, select
        t = tick(dev)
        margin = np.concatenate([arrs[s]["margin"] for s in scenes])
        offsets = np.concatenate([[0], np.cumsum([len(arrs[s]["margin"]) for s in scenes])]).astype(np.int64)
        sel = select(scene_ranks(margin, offsets), offsets, BUDGET)
        cand = np.flatnonzero(sel)
        T["gate_s"] = tick(dev) - t
        t = tick(dev)
        if method == "LG_SEL":
            cen = [np.flatnonzero(sel[offsets[i]:offsets[i + 1]]) for i in range(len(scenes))]
            ctx = self.context(cloud, arrs, cen, ctx_workers)
            crow = np.arange(len(cand))
            T["context_rows"] = int(len(cand))
        else:
            ctx = self.context(cloud, arrs, None, ctx_workers)
            crow = cand
            T["context_rows"] = int(len(top1))
        T["context_s"] = tick(dev) - t
        t = tick(dev)
        struct = np.concatenate([arrs[s]["features"] for s in scenes])
        h = HEAD_OF[method]
        if method == "E1":
            prob = self.head(h, struct, ctx, top1, top2)
            final = np.where(prob > THRESHOLD, top2, top1)
            T["candidates"] = int(len(top1))
        else:
            prob = self.head(h, struct[cand], ctx[crow], top1[cand], top2[cand])
            final = top1.copy()
            sw = prob > THRESHOLD
            final[cand[sw]] = top2[cand[sw]]
            T["candidates"] = int(len(cand))
        T["head_s"] = tick(dev) - t
        return final, {"candidates": cand, "prob": prob, "sel": sel}


def heldout_raw_positions(ds):
    from src.datasets.dataset_info import DATASETS
    from src.stage11.pipeline import heldout_raw_mapping
    return [heldout_raw_mapping(ds, s) for s in DATASETS[ds]["heldout"]]
