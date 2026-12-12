"""KPConv / KPFCNN segmentation network, RIGID variant (Thomas et al., ICCV 2019).

Re-implemented after HuguesTHOMAS/KPConv-PyTorch (MIT licence: models/blocks.py,
models/architectures.py, kernels/kernel_points.py). Kept: kernel point convolution with
K = 15 kernel points (one fixed at the centre) positioned by repulsion/attraction energy
optimisation, linear influence function max(0, 1 - d / sigma) with sigma = KP_extent * dl,
radius neighbourhoods of conv_radius * dl, normalisation by the neighbour count,
KPFCNN encoder 'simple, resnetb, resnetb_strided, (resnetb, resnetb, resnetb_strided) x3, resnetb'
with bottleneck residual blocks, strided KPConv + max-pool shortcut between layers (grid
subsampling, dl doubling), first_features_dim = 128, nearest upsampling decoder with skip
concatenation and unary blocks, LeakyReLU(0.1).

Deviations: rigid kernels only (no deformable blocks, the standard "KPConv rigid" result in the
paper); neighbour count normalisation uses the valid (non-shadow) neighbour count; the kernel
dispositions are generated at start-up with a fixed seed instead of loaded from the cached .ply
files; input features are [1, x, y, z] (constant + centred XYZ; no colour).

Upstream copyright notice and MIT licence text: licenses/LICENSE-KPConv-PyTorch-MIT.txt (see THIRD_PARTY_NOTICES.md).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn


def kernel_point_disposition(K=15, seed=0, iters=2000):
    """Kernel points in the unit ball: centre fixed, others minimise a repulsive 1/d potential
    plus a quadratic attraction to the centre (as in KPConv's kernel_point_optimization)."""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < K - 1:
        p = rng.uniform(-1, 1, 3)
        if np.linalg.norm(p) < 1:
            pts.append(p)
    p = np.concatenate([np.zeros((1, 3)), np.array(pts)])
    step = 0.01
    for it in range(iters):
        diff = p[:, None] - p[None]
        d = np.linalg.norm(diff, axis=-1) + np.eye(K)
        rep = (diff / d[..., None] ** 3).sum(1)
        g = rep - 1.0 * p
        g[0] = 0
        gn = np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
        p = p + step * g / gn * np.minimum(gn, 1.0)
        nrm = np.linalg.norm(p, axis=1, keepdims=True)
        p = np.where(nrm > 1, p / np.maximum(nrm, 1e-9), p)
        step = 0.01 * (1 - it / iters) + 1e-4
    p = p / np.linalg.norm(p, axis=1).max()
    return p.astype(np.float32)


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]], np.float32)


_KP_CACHE = {}


class KPConv(nn.Module):
    _counter = 0

    def __init__(self, in_c, out_c, radius, KP_extent, K=15, kernel_ratio=0.66):
        super().__init__()
        if K not in _KP_CACHE:
            _KP_CACHE[K] = kernel_point_disposition(K)
        KPConv._counter += 1
        rot = random_rotation(np.random.default_rng(1000 + KPConv._counter))
        kp = (_KP_CACHE[K] @ rot.T) * kernel_ratio * radius
        self.register_buffer("kernel_points", torch.from_numpy(kp))
        self.KP_extent, self.radius, self.K = KP_extent, radius, K
        self.weights = nn.Parameter(torch.empty(K, in_c, out_c))
        nn.init.kaiming_uniform_(self.weights, a=math.sqrt(5))

    def forward(self, q_pts, s_pts, neighb_inds, x):
        Ns = s_pts.shape[0]
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            valid = neighb_inds < Ns
            # shadow neighbours (radius not filled) are redirected to the closest neighbour and get
            # an influence weight of exactly 0 -> identical result, no atomic contention on one row
            first = neighb_inds[:, :1].clamp_max(Ns - 1)
            safe = torch.where(valid, neighb_inds, first)
            nb = s_pts.float().index_select(0, safe.reshape(-1)).view(*safe.shape, 3) - q_pts.float().unsqueeze(1)
            d = (nb.unsqueeze(2) - self.kernel_points.view(1, 1, self.K, 3)).norm(dim=-1)  # Nq,H,K
            w = (1 - d / self.KP_extent).clamp_min_(0) * valid.unsqueeze(-1)
            w = w.transpose(1, 2)  # Nq,K,H
            n_valid = valid.sum(1).clamp_min(1)
        # gather in fp32: backward index_add uses native fp32 atomics (bf16 atomics are CAS loops)
        nx = x.float().index_select(0, safe.reshape(-1)).view(*safe.shape, x.shape[1])  # Nq,H,C
        wf = torch.matmul(w.to(nx.dtype), nx)  # Nq,K,C
        out = wf.reshape(wf.shape[0], -1) @ self.weights.reshape(-1, self.weights.shape[-1]).to(wf.dtype)
        return out / n_valid.unsqueeze(1).to(out.dtype)


class Unary(nn.Module):
    def __init__(self, i, o, relu=True, bn=True):
        super().__init__()
        self.lin = nn.Linear(i, o, bias=not bn)
        self.bn = nn.BatchNorm1d(o, momentum=0.02) if bn else None
        self.relu = nn.LeakyReLU(0.1) if relu else None

    def forward(self, x):
        x = self.lin(x)
        if self.bn is not None:
            x = self.bn(x)
        return self.relu(x) if self.relu is not None else x


def max_pool(x, inds):
    """Max over (radius) neighbours; shadow neighbours count as zero features, as in KPConv-PyTorch."""
    Ns = x.shape[0]
    valid = inds < Ns
    safe = torch.where(valid, inds, inds[:, :1].clamp_max(Ns - 1))
    out = x.float().index_select(0, safe.reshape(-1)).view(*inds.shape, x.shape[1]).max(1)[0].to(x.dtype)
    has_shadow = (~valid).any(1, keepdim=True)
    return torch.where(has_shadow, out.clamp_min(0), out)


class SimpleBlock(nn.Module):
    def __init__(self, i, o, r, ext):
        super().__init__()
        self.kp = KPConv(i, o // 2, r, ext)
        self.bn = nn.BatchNorm1d(o // 2, momentum=0.02)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x, b, layer):
        return self.act(self.bn(self.kp(b["points"][layer], b["points"][layer], b["neighbors"][layer], x)))


class ResnetBottleneck(nn.Module):
    def __init__(self, i, o, r, ext, strided=False):
        super().__init__()
        self.strided = strided
        self.unary1 = Unary(i, o // 4) if i != o // 4 else nn.Identity()
        self.kp = KPConv(o // 4, o // 4, r, ext)
        self.bn = nn.BatchNorm1d(o // 4, momentum=0.02)
        self.act = nn.LeakyReLU(0.1)
        self.unary2 = Unary(o // 4, o, relu=False)
        self.shortcut = Unary(i, o, relu=False) if i != o else nn.Identity()

    def forward(self, x, b, layer):
        if self.strided:
            q, s, nb = b["points"][layer + 1], b["points"][layer], b["pools"][layer]
        else:
            q, s, nb = b["points"][layer], b["points"][layer], b["neighbors"][layer]
        f = self.unary1(x)
        f = self.act(self.bn(self.kp(q, s, nb, f)))
        f = self.unary2(f)
        sc = max_pool(x, nb) if self.strided else x
        return self.act(f + self.shortcut(sc))


class KPFCNN(nn.Module):
    def __init__(self, num_classes, in_dim=4, first_dim=128, dl0=0.06, conv_radius=2.5, KP_extent=1.2,
                 num_layers=5):
        super().__init__()
        self.num_layers = num_layers
        self.enc = nn.ModuleList()
        self.enc_meta = []  # (layer, record_skip_before)
        r, ext, o, layer = conv_radius * dl0, KP_extent * dl0, first_dim, 0
        self.enc.append(SimpleBlock(in_dim, o, r, ext)); self.enc_meta.append((0, False))
        d = o // 2
        skip_dims = []
        for layer in range(num_layers):
            n_res = 1 if layer in (0, num_layers - 1) else 2
            for _ in range(n_res):
                self.enc.append(ResnetBottleneck(d, o, r, ext)); self.enc_meta.append((layer, False)); d = o
            if layer < num_layers - 1:
                skip_dims.append(d)
                self.enc.append(ResnetBottleneck(d, o, r, ext, strided=True))
                self.enc_meta.append((layer, True))
                r, ext, o = r * 2, ext * 2, o * 2
        self.dec = nn.ModuleList()
        for layer in range(num_layers - 2, -1, -1):
            o = o // 2
            self.dec.append(Unary(d + skip_dims[layer], o))
            d = o
        self.head = nn.Sequential(Unary(d, first_dim), Unary(first_dim, num_classes, relu=False, bn=False))

    def forward(self, b):
        x = b["features"]
        skips = []
        for blk, (layer, strided) in zip(self.enc, self.enc_meta):
            if strided:
                skips.append(x)
            x = blk(x, b, layer)
        for j, dec in enumerate(self.dec):
            layer = self.num_layers - 2 - j
            x = x.index_select(0, b["upsamples"][layer][:, 0])
            x = dec(torch.cat([x, skips[layer]], 1))
        return self.head(x)  # (sum N_0, C) stacked
