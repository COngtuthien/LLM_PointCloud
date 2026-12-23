"""In-memory end-to-end inference of the PointNet++ seed-42 refinement family (E0, E1, E2, E3-CPAR, LG-CPAR) on any
voxel cloud (clean held-out SplitCloud or a corrupted held-out cloud). Shared by Stage 11A (runtime) and 11D
(robustness), so the measured pipeline is the evaluated pipeline.

Stages (each can be timed with CUDA synchronisation at its boundary):
  backbone   frozen PointNet++ MSG, multipass_r2 (Stage 03 protocol; logits + fp1 features averaged over direct passes)
  context    geometric + semantic context descriptors (historical recipe), all voxels ("all", historical) or only the
             gated candidates ("gated", output-identical for the candidates)
  gate       scene-wise 5 % lowest-margin voxels (label-free)
  head       refinement head on the candidates (E1: all voxels, canonical E1 operating mode)
  final      final voxel label = top-2 where (selected and P(SWITCH) > 0.5) else top-1
  reconstruct  raw-point labels through raw_to_sub
No ground truth is read by any stage (labels are only carried for the metric stage). No LLM is called: the semantic
prior is the frozen (C, C, G) buffer stored in the LG-CPAR checkpoint.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import cKDTree

from src.stage11 import context as ctxm
from src.stage11.common import PROJECT_ROOT, class_names, historical_head_dir
from src.ugl_net.uncertainty_gate import scene_ranks, select

HEAD_METHODS = {"E1": ("E1", None), "E2": ("E2", 0.05), "E3_CPAR": ("E3_CPAR", 0.05), "LG_CPAR": ("E4_LG_CPAR", 0.05)}
METHODS = ["E0", "E1", "E2", "E3_CPAR", "LG_CPAR"]


class MemCloud:
    """SplitCloud-compatible container of voxelised points (one entry per scene)."""

    def __init__(self, dataset, split, scenes, points, labels):
        self.dataset, self.split, self.scenes = dataset, split, list(scenes)
        self.points = [np.ascontiguousarray(p, dtype=np.float32) for p in points]
        self.labels = [np.ascontiguousarray(l) for l in labels]
        self.index = [np.arange(len(p), dtype=np.int64) for p in self.points]
        self.trees = [cKDTree(p, leafsize=32, balanced_tree=False) for p in self.points]
        self.sizes = np.array([len(p) for p in self.points], np.int64)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


class Family:
    """Frozen PointNet++ (seed 42) + the historical seed-42 heads, loaded once."""

    def __init__(self, ds, device, methods=METHODS):
        from src.stage08.models import build_refiner_from_ckpt
        from src.stage11.backbones import load_backbone, torch_load
        self.ds, self.device, self.C = ds, device, len(class_names(ds))
        self.ex, self.binfo = load_backbone("PointNet2_MSG", ds, 42, device, runtime_name=f"pipeline__{ds}")
        self.heads, self.head_info = {}, {}
        for m in methods:
            if m == "E0":
                continue
            exp, _ = HEAD_METHODS[m]
            p = historical_head_dir(exp, ds, 42) / "checkpoints/best.pth"
            ck = torch_load(p, "cpu")
            self.heads[m] = build_refiner_from_ckpt(ck, device)
            self.head_info[m] = {"checkpoint": str(p.relative_to(PROJECT_ROOT)), "experiment": ck["experiment"],
                                 "parameters": int(sum(q.numel() for q in self.heads[m].parameters()))}

    # ---------------------------------------------------------------- stages
    def backbone(self, cloud, workers=6):
        from src.stage11.backbones import extract_r2
        arrs, info = extract_r2(self.ex.model, self.ex.cfg, cloud, self.device, num_workers=workers, log=lambda *_: None)
        return arrs, info

    def context(self, cloud, arrs, centres_by_scene=None, workers=8):
        out = []
        for si, s in enumerate(cloud.scenes):
            a = arrs[s]
            cen = None if centres_by_scene is None else centres_by_scene[si]
            g, _ = ctxm.geometry_scene(cloud.points[si], cloud.trees[si], workers, centres=cen)
            sm, _ = ctxm.semantic_scene(cloud.points[si], cloud.trees[si], a["logits"], a["top3_idx"], a["margin"],
                                        a["entropy"], self.C, workers, centres=cen)
            out.append(np.concatenate([g, sm], 1))
        return np.concatenate(out)

    @staticmethod
    def gate(arrs, scenes, budget):
        margin = np.concatenate([arrs[s]["margin"] for s in scenes])
        offsets = np.concatenate([[0], np.cumsum([len(arrs[s]["margin"]) for s in scenes])]).astype(np.int64)
        rank = scene_ranks(margin, offsets)
        return select(rank, offsets, budget), offsets

    def head(self, method, struct, ctx, top1, top2):
        from src.ugl_net.evaluation import predict_switch_prob
        d = SimpleNamespace(n=len(top1), struct=torch.from_numpy(struct).to(self.device),
                            ctx=torch.from_numpy(ctx.astype(np.float16)).to(self.device),
                            top1=torch.from_numpy(top1.astype(np.int64)).to(self.device),
                            top2=torch.from_numpy(top2.astype(np.int64)).to(self.device))
        with torch.inference_mode():
            prob, _ = predict_switch_prob(self.heads[method], d, amp=True)
        return prob.cpu().numpy()

    # ---------------------------------------------------------------- full run
    def run(self, cloud, methods=METHODS, context_scope="all", timed=False):
        """Returns {method: voxel predictions (concatenated over scenes)}, timings, base arrays."""
        dev = self.device
        T = {}

        def tick():
            sync(dev)
            return time.perf_counter()
        t0 = tick()
        arrs, binfo = self.backbone(cloud)
        T["backbone_s"] = tick() - t0
        scenes = cloud.scenes
        top3 = np.concatenate([arrs[s]["top3_idx"] for s in scenes]).astype(np.int64)
        top1, top2 = top3[:, 0], top3[:, 1]
        preds = {"E0": top1.copy()}
        heads = [m for m in methods if m != "E0"]
        if heads:
            t = tick()
            sel05, offsets = self.gate(arrs, scenes, 0.05)
            T["gate_s"] = tick() - t
            gated_only = context_scope == "gated" and all(HEAD_METHODS[m][1] is not None for m in heads)
            t = tick()
            if gated_only:
                cen = [np.flatnonzero(sel05[offsets[i]:offsets[i + 1]]) for i in range(len(scenes))]
                rows = np.flatnonzero(sel05)
                ctx = self.context(cloud, arrs, cen)
            else:
                rows = np.arange(len(top1))
                ctx = self.context(cloud, arrs)
            T["context_s"] = tick() - t
            T["context_rows"] = int(len(rows))
            struct = np.concatenate([arrs[s]["features"] for s in scenes])
            for m in heads:
                b = HEAD_METHODS[m][1]
                t = tick()
                if b is None:   # E1: every voxel
                    r = np.arange(len(top1))
                    prob = self.head(m, struct[r], ctx if not gated_only else None, top1[r], top2[r])
                    final = np.where(prob > 0.5, top2, top1)
                    n_cand = len(r)
                else:
                    cand = np.flatnonzero(sel05)
                    cpos = cand if not gated_only else np.arange(len(cand))
                    prob = self.head(m, struct[cand], ctx[cpos], top1[cand], top2[cand])
                    final = top1.copy()
                    sw = prob > 0.5
                    final[cand[sw]] = top2[cand[sw]]
                    n_cand = len(cand)
                T[f"head_{m}_s"] = tick() - t
                T[f"candidates_{m}"] = int(n_cand)
                preds[m] = final
        T["backbone_info"] = binfo
        return preds, T, arrs


def reconstruct(raw_to_sub, voxel_pred):
    """Raw-point labels: label of the voxel each raw point falls into."""
    return voxel_pred[raw_to_sub]


def clean_heldout_cloud(ds):
    from src.datasets.patch_dataset import SplitCloud
    return SplitCloud(ds, "heldout")


def heldout_raw_mapping(ds, scene):
    """raw point -> position in the held-out voxel list of the scene (all held-out raw points; ignored labels kept)."""
    from src.datasets.dataset_info import SPLIT_HELDOUT
    root = PROJECT_ROOT / "datasets/processed" / ds / scene
    sp = np.load(root / "split.npy")
    idx = np.flatnonzero(sp == SPLIT_HELDOUT)
    pos = np.full(len(sp), -1, np.int64)
    pos[idx] = np.arange(len(idx))
    r2s = np.load(root / "raw_to_sub.npy")
    m = pos[r2s]
    if (m < 0).any():
        raise RuntimeError(f"{ds}/{scene}: held-out raw point outside the held-out split")
    return m
