"""PointNet++ MSG semantic segmentation (Qi et al., NeurIPS 2017).

Adapted from yanx27/Pointnet_Pointnet2_pytorch (MIT licence), models/pointnet2_sem_seg_msg.py and
models/pointnet2_utils.py. Kept: farthest point sampling, multi-scale grouping with radius
neighbourhoods, shared-MLP PointNet per scale + max pooling, 4 set-abstraction levels,
inverse-distance (3-NN) feature propagation with skip links, point-wise head with dropout 0.5.

Deviations (documented in results/architecture_reproduction.md):
  * radii are scaled x5 for metric outdoor patches (~8 m wide) instead of 1 m normalized S3DIS
    blocks: [0.25,0.5], [0.5,1.0], [1.0,2.0], [2.0,4.0] m;
  * ball query returns the nearest `nsample` points inside the radius (top-k + radius mask,
    padded with the nearest point) instead of the first `nsample` in memory order; this is the
    common GPU-friendly equivalent without custom CUDA kernels;
  * input features are XYZ only (in_channel = 3) instead of XYZ+RGB+normalized XYZ (9).

Upstream copyright notice and MIT licence text: licenses/LICENSE-Pointnet_Pointnet2_pytorch-MIT.txt (see THIRD_PARTY_NOTICES.md).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def square_distance(src, dst):
    return (src.pow(2).sum(-1, keepdim=True) - 2 * src @ dst.transpose(1, 2)
            + dst.pow(2).sum(-1).unsqueeze(1)).clamp_min(0)


def index_points(points, idx):
    # torch.gather (scatter-add backward) rather than advanced indexing
    B, _, C = points.shape
    out = torch.gather(points, 1, idx.reshape(B, -1, 1).expand(-1, -1, C))
    return out.view(*idx.shape, C)


@torch.no_grad()
def farthest_point_sample(xyz, npoint, random_start=True):
    B, N, _ = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=xyz.device)
    distance = torch.full((B, N), 1e10, device=xyz.device)
    farthest = (torch.randint(0, N, (B,), device=xyz.device) if random_start
                else torch.zeros(B, dtype=torch.long, device=xyz.device))
    bidx = torch.arange(B, device=xyz.device)
    for i in range(npoint):
        centroids[:, i] = farthest
        c = xyz[bidx, farthest].unsqueeze(1)
        d = ((xyz - c) ** 2).sum(-1)
        distance = torch.minimum(distance, d)
        farthest = distance.argmax(-1)
    return centroids


@torch.no_grad()
def query_ball_point(radius, nsample, xyz, new_xyz):
    sqr = square_distance(new_xyz, xyz)  # B,S,N
    k = min(nsample, xyz.shape[1])
    d, idx = sqr.topk(k, dim=-1, largest=False)
    first = idx[..., :1].expand_as(idx)
    idx = torch.where(d > radius ** 2, first, idx)
    if k < nsample:
        idx = torch.cat([idx, idx[..., :1].expand(-1, -1, nsample - k)], -1)
    return idx


class SetAbstractionMsg(nn.Module):
    def __init__(self, npoint, radii, nsamples, in_channel, mlps):
        super().__init__()
        self.npoint, self.radii, self.nsamples = npoint, radii, nsamples
        self.blocks = nn.ModuleList()
        for mlp in mlps:
            layers, last = [], in_channel + 3
            for c in mlp:
                layers += [nn.Conv2d(last, c, 1), nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
                last = c
            self.blocks.append(nn.Sequential(*layers))

    def forward(self, xyz, points):
        # xyz: B,N,3 ; points: B,N,C
        with torch.autocast("cuda", enabled=False):
            xyzf = xyz.float()
            S = min(self.npoint, xyz.shape[1])
            fps = farthest_point_sample(xyzf, S, random_start=self.training)
            new_xyz = index_points(xyzf, fps)
            groups = [query_ball_point(r, ns, xyzf, new_xyz) for r, ns in zip(self.radii, self.nsamples)]
        outs = []
        for gidx, block in zip(groups, self.blocks):
            g_xyz = index_points(xyz, gidx) - new_xyz.unsqueeze(2).to(xyz.dtype)
            g = torch.cat([index_points(points, gidx), g_xyz], -1) if points is not None else g_xyz
            g = block(g.permute(0, 3, 2, 1))  # B,C,ns,S
            outs.append(g.max(2)[0])
        return new_xyz, torch.cat(outs, 1).transpose(1, 2)


class FeaturePropagation(nn.Module):
    def __init__(self, in_channel, mlp):
        super().__init__()
        layers, last = [], in_channel
        for c in mlp:
            layers += [nn.Conv1d(last, c, 1), nn.BatchNorm1d(c), nn.ReLU(inplace=True)]
            last = c
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz1, xyz2, points1, points2):
        B, N, _ = xyz1.shape
        S = xyz2.shape[1]
        if S == 1:
            interp = points2.expand(-1, N, -1)
        else:
            with torch.autocast("cuda", enabled=False):
                d = square_distance(xyz1.float(), xyz2.float())
                d, idx = d.topk(3, dim=-1, largest=False)
                w = 1.0 / (d + 1e-8)
                w = w / w.sum(-1, keepdim=True)
            interp = (index_points(points2, idx) * w.unsqueeze(-1).to(points2.dtype)).sum(2)
        new = torch.cat([points1, interp], -1) if points1 is not None else interp
        return self.mlp(new.transpose(1, 2)).transpose(1, 2)


class PointNet2MSG(nn.Module):
    def __init__(self, num_classes, in_channel=3, radii_scale=5.0, npoints=(1024, 256, 64, 16),
                 dropout=0.5):
        super().__init__()
        s = radii_scale
        r = [[0.05 * s, 0.1 * s], [0.1 * s, 0.2 * s], [0.2 * s, 0.4 * s], [0.4 * s, 0.8 * s]]
        self.sa1 = SetAbstractionMsg(npoints[0], r[0], [16, 32], in_channel, [[16, 16, 32], [32, 32, 64]])
        self.sa2 = SetAbstractionMsg(npoints[1], r[1], [16, 32], 32 + 64, [[64, 64, 128], [64, 96, 128]])
        self.sa3 = SetAbstractionMsg(npoints[2], r[2], [16, 32], 128 + 128, [[128, 196, 256], [128, 196, 256]])
        self.sa4 = SetAbstractionMsg(npoints[3], r[3], [16, 32], 256 + 256, [[256, 256, 512], [256, 384, 512]])
        self.fp4 = FeaturePropagation(512 + 512 + 256 + 256, [256, 256])
        self.fp3 = FeaturePropagation(128 + 128 + 256, [256, 256])
        self.fp2 = FeaturePropagation(32 + 64 + 256, [256, 128])
        self.fp1 = FeaturePropagation(128, [128, 128, 128])
        self.head = nn.Sequential(nn.Conv1d(128, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Conv1d(128, num_classes, 1))

    def forward(self, batch, return_features: bool = False):
        """Returns logits (B, N, C). With return_features=True returns (logits, point_features) where
        point_features (B, N, 128) is the fp1 output fed to the segmentation head (Stage 05 structural
        branch). The default path is unchanged, so existing checkpoints and evaluations are unaffected."""
        xyz = batch["xyz"]
        l0_points = xyz  # XYZ-only input features
        l1_xyz, l1 = self.sa1(xyz, l0_points)
        l2_xyz, l2 = self.sa2(l1_xyz, l1)
        l3_xyz, l3 = self.sa3(l2_xyz, l2)
        l4_xyz, l4 = self.sa4(l3_xyz, l3)
        l3 = self.fp4(l3_xyz, l4_xyz, l3, l4)
        l2 = self.fp3(l2_xyz, l3_xyz, l2, l3)
        l1 = self.fp2(l1_xyz, l2_xyz, l1, l2)
        l0 = self.fp1(xyz, l1_xyz, None, l1)
        logits = self.head(l0.transpose(1, 2)).transpose(1, 2)  # B,N,C
        if return_features:
            return logits, l0  # l0: B,N,128 point-wise structural features
        return logits
