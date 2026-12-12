"""RandLA-Net (Hu et al., CVPR 2020) — PyTorch port of the official TensorFlow model
(QingyongHu/RandLA-Net, RandLANet.py; CC BY-NC-SA 4.0), Semantic3D / Toronto-3D configuration.

Kept exactly: fc0 (d_in -> 8), 5 dilated residual blocks with d_out = [16, 64, 128, 256, 512],
Local Spatial Encoding (10-d relative position encoding: [||p_i-p_k||, p_i-p_k, p_i, p_k]),
two LocSE + Attentive Pooling units per block, shortcut MLP, random sampling with sub-sampling
ratios [4, 4, 4, 4, 2] (random order + first n/r points, neighbour max-pooling of features),
nearest-neighbour upsampling with skip concatenation (1x1 transposed conv == 1x1 conv),
head 64 -> 32 -> dropout 0.5 -> classes, k = 16.

Deviations: XYZ-only input features (d_in = 3; the Toronto-3D reference used XYZ+RGB);
BatchNorm momentum 0.01 (== TF decay 0.99).

`forward(batch, return_features=True)` additionally returns the per-point decoder feature (32-d)
and the encoder pyramid so that a future structural branch can reuse them.

This file is an adaptation of CC BY-NC-SA 4.0 material and is distributed under the same licence (ShareAlike;
non-commercial use only); licence text: licenses/LICENSE-RandLA-Net-CC-BY-NC-SA-4.0.md (see THIRD_PARTY_NOTICES.md).
"""
from __future__ import annotations

import torch
import torch.nn as nn

BN_MOM = 0.01


class SharedMLP(nn.Module):
    def __init__(self, i, o, bn=True, act="relu"):
        super().__init__()
        self.conv = nn.Conv2d(i, o, 1, bias=not bn)
        self.bn = nn.BatchNorm2d(o, momentum=BN_MOM, eps=1e-6) if bn else None
        self.act = {"relu": nn.ReLU(inplace=True), "leaky": nn.LeakyReLU(0.2, inplace=True),
                    None: None}[act]

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        return self.act(x) if self.act is not None else x


def gather_neighbour(feat, idx):
    # feat: B,d,N,1 ; idx: B,M,K -> B,d,M,K
    B, d, N, _ = feat.shape
    M, K = idx.shape[1], idx.shape[2]
    f = feat.squeeze(-1)
    out = torch.gather(f, 2, idx.reshape(B, 1, M * K).expand(-1, d, -1))
    return out.reshape(B, d, M, K)


class AttentivePooling(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.score_fn = nn.Linear(d_in, d_in, bias=False)
        self.mlp = SharedMLP(d_in, d_out)

    def forward(self, x):  # B,d,N,K
        scores = torch.softmax(self.score_fn(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2), dim=-1)
        return self.mlp((x * scores).sum(-1, keepdim=True))


class LocalFeatureAggregation(nn.Module):  # "building_block"
    def __init__(self, d_out):
        super().__init__()
        self.mlp1 = SharedMLP(10, d_out // 2)
        self.att1 = AttentivePooling(d_out, d_out // 2)
        self.mlp2 = SharedMLP(d_out // 2, d_out // 2)
        self.att2 = AttentivePooling(d_out, d_out)

    @staticmethod
    def relative_pos_encoding(xyz, neigh_idx):
        # xyz: B,N,3 -> B,10,N,K
        with torch.autocast("cuda", enabled=False):
            xyz = xyz.float()
            nb = gather_neighbour(xyz.transpose(1, 2).unsqueeze(-1), neigh_idx)  # B,3,N,K
            tile = xyz.transpose(1, 2).unsqueeze(-1).expand_as(nb)
            rel = tile - nb
            dist = rel.pow(2).sum(1, keepdim=True).sqrt()
            return torch.cat([dist, rel, tile, nb], 1)

    def forward(self, xyz, feat, neigh_idx):
        f_xyz = self.mlp1(self.relative_pos_encoding(xyz, neigh_idx).to(feat.dtype))
        f = torch.cat([gather_neighbour(feat, neigh_idx), f_xyz], 1)
        f = self.att1(f)
        f_xyz = self.mlp2(f_xyz)
        f = torch.cat([gather_neighbour(f, neigh_idx), f_xyz], 1)
        return self.att2(f)


class DilatedResBlock(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.mlp1 = SharedMLP(d_in, d_out // 2)
        self.lfa = LocalFeatureAggregation(d_out)
        self.mlp2 = SharedMLP(d_out, d_out * 2, act=None)
        self.shortcut = SharedMLP(d_in, d_out * 2, act=None)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, feat, xyz, neigh_idx):
        f = self.lfa(xyz, self.mlp1(feat), neigh_idx)
        return self.act(self.mlp2(f) + self.shortcut(feat))


def random_sample(feat, pool_idx):
    return gather_neighbour(feat, pool_idx).max(-1, keepdim=True)[0]  # B,d,Ns,1


def nearest_interpolation(feat, interp_idx):
    return gather_neighbour(feat, interp_idx)  # B,d,N,1


class RandLANet(nn.Module):
    def __init__(self, num_classes, d_in=3, d_out=(16, 64, 128, 256, 512), dropout=0.5):
        super().__init__()
        self.fc0 = nn.Sequential(nn.Linear(d_in, 8))
        self.bn0 = nn.BatchNorm2d(8, momentum=BN_MOM, eps=1e-6)
        self.act0 = nn.LeakyReLU(0.2)
        self.encoder = nn.ModuleList()
        d = 8
        enc_dims = []
        for do in d_out:
            self.encoder.append(DilatedResBlock(d, do))
            d = 2 * do
            enc_dims.append(d)
        self.decoder_0 = SharedMLP(d, d)
        skip_dims = [enc_dims[0]] + enc_dims[:-1]  # f_encoder_list[-j-2] dims
        self.decoder = nn.ModuleList()
        for j in range(len(d_out)):
            skip = skip_dims[-j - 1]
            self.decoder.append(SharedMLP(skip + d, skip))
            d = skip
        self.head = nn.Sequential(SharedMLP(d, 64), SharedMLP(64, 32), nn.Dropout(dropout),
                                  SharedMLP(32, num_classes, bn=False, act=None))

    def forward(self, batch, return_features=False):
        f = self.fc0(batch["features"])  # B,N,8
        f = self.act0(self.bn0(f.transpose(1, 2).unsqueeze(-1)))  # B,8,N,1
        enc = []
        for i, blk in enumerate(self.encoder):
            fe = blk(f, batch["xyz"][i], batch["neigh_idx"][i])
            fs = random_sample(fe, batch["sub_idx"][i])
            f = fs
            if i == 0:
                enc.append(fe)
            enc.append(fs)
        f = self.decoder_0(enc[-1])
        for j, dec in enumerate(self.decoder):
            fi = nearest_interpolation(f, batch["interp_idx"][-j - 1])
            f = dec(torch.cat([enc[-j - 2], fi], 1))
        feat32 = self.head[1](self.head[0](f))
        logits = self.head[3](self.head[2](feat32)).squeeze(-1).transpose(1, 2)  # B,N,C
        if return_features:
            return logits, {"point_features": feat32.squeeze(-1).transpose(1, 2), "encoder": enc}
        return logits
