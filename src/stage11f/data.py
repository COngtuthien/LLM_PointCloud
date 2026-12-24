"""Cached split of one (protocol, dataset, backbone seed, split) for evaluation and verification.

Semantics = src.stage11.caches.S11CachedSplit(pool="all", with_counts=True) (historical CachedSplit: margin ranks per
scene, uint8 top-3 order from torch.topk on fp32 logits, context = concat(geometry, semantic) stored as fp16 on the
device, structural features fp16), parameterised by the protocol's cache directories. Ground truth (W count matrix,
voxel majority labels) is only used by the metric stage.
"""
from __future__ import annotations

import numpy as np
import torch

from src.stage11f.common import dirs, load_json

ROW_CHUNK = 1_000_000


class Split:
    def __init__(self, protocol, ds, seed, split, device, load_device_arrays=True):
        from src.analysis.common import voxel_counts
        from src.ugl_net.uncertainty_gate import scene_ranks, select
        fd, sd, gd = dirs(protocol, ds, seed, split)
        fman, sman, gman = (load_json(d / "manifest.json") for d in (fd, sd, gd))
        if not (fman and sman and gman and fman.get("complete") and sman.get("complete") and gman.get("complete")):
            raise RuntimeError(f"incomplete caches for {protocol}/{ds}/seed{seed}/{split}")
        if not (fman["scenes"] == sman["scenes"] == gman["scenes"] and fman["sizes"] == sman["sizes"] == gman["sizes"]):
            raise RuntimeError("feature / context cache mismatch")
        self.protocol, self.ds, self.seed, self.split, self.device = protocol, ds, seed, split, device
        self.fd, self.sd, self.gd = fd, sd, gd
        self.scenes, self.sizes, self.C = fman["scenes"], fman["sizes"], fman["num_classes"]
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)]).astype(np.int64)
        self.n = int(self.offsets[-1])
        self.margin = np.concatenate([np.load(fd / f"{s}_margin.npy") for s in self.scenes])
        self.entropy = np.concatenate([np.load(fd / f"{s}_entropy.npy") for s in self.scenes])
        self.top3 = np.concatenate([np.load(fd / f"{s}_top3_idx.npy") for s in self.scenes]).astype(np.int64)
        self.top1, self.top2 = self.top3[:, 0], self.top3[:, 1]
        self.rank = scene_ranks(self.margin, self.offsets)
        self.sel = {b: select(self.rank, self.offsets, b) for b in (0.02, 0.05, 0.10)}
        Ws, SL = [], []
        for s in self.scenes:
            vc = voxel_counts(ds, split, s)
            if not np.array_equal(vc["index"], np.load(fd / f"{s}_sub_index.npy")):
                raise RuntimeError(f"{ds}/{split}/{s}: raw-count voxel order mismatch")
            Ws.append(vc["W"])
            SL.append(vc["sub_labels"])
        self.W = np.concatenate(Ws)
        self.sub_labels = np.concatenate(SL)
        self.ctx_dim = len(gman["feature_names"]) + len(sman["feature_names"])
        self.struct_dim = int(fman["feature_dim"])
        if load_device_arrays:
            self.struct = torch.empty(self.n, self.struct_dim, dtype=torch.float16, device=device)
            self.ctx = torch.empty(self.n, self.ctx_dim, dtype=torch.float16, device=device)
            pos = 0
            for s in self.scenes:
                F = np.load(fd / f"{s}_features.npy", mmap_mode="r")
                G = np.load(gd / f"{s}_geo.npy", mmap_mode="r")
                S = np.load(sd / f"{s}_sem.npy", mmap_mode="r")
                for c0 in range(0, len(F), ROW_CHUNK):
                    m = min(ROW_CHUNK, len(F) - c0)
                    self.struct[pos:pos + m] = torch.from_numpy(np.ascontiguousarray(F[c0:c0 + m])).to(device)
                    X = np.concatenate([np.asarray(G[c0:c0 + m]), np.asarray(S[c0:c0 + m])], 1)
                    self.ctx[pos:pos + m] = torch.from_numpy(X.astype(np.float16)).to(device)
                    pos += m
            self.t1 = torch.from_numpy(self.top1).to(device)
            self.t2 = torch.from_numpy(self.top2).to(device)

    def predict(self, model, rows=None, batch=1_000_000):
        """P(SWITCH) (np.float32) for `rows` (None = every voxel), bf16 autocast exactly as predict_switch_prob."""
        dev = self.struct.device
        idx = None if rows is None else torch.from_numpy(np.asarray(rows, np.int64)).to(dev)
        n = self.n if idx is None else len(idx)
        out = torch.empty(n, dtype=torch.float32, device=dev)
        with torch.inference_mode():
            for a in range(0, n, batch):
                b = min(a + batch, n)
                if idx is None:
                    xs = (self.struct[a:b], self.ctx[a:b], self.t1[a:b], self.t2[a:b])
                else:
                    ii = idx[a:b]
                    xs = (self.struct[ii], self.ctx[ii], self.t1[ii], self.t2[ii])
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    z = model(*xs)
                out[a:b] = torch.sigmoid(z.float())
        return out.cpu().numpy()

    def free(self):
        for k in ("struct", "ctx", "t1", "t2"):
            if hasattr(self, k):
                delattr(self, k)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
