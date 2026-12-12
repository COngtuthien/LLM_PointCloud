"""DGCNN semantic segmentation (Wang et al., ACM TOG 2019).

Adapted from WangYueFt/dgcnn (pytorch/model.py, DGCNN_semseg as released for S3DIS; MIT licence).
Kept: dynamic k-NN graph recomputed in feature space at every EdgeConv layer, EdgeConv edge
features [x_j - x_i, x_i], two-layer edge MLP + max aggregation, three EdgeConv stages,
1024-d global feature (max pooling) concatenated with the local features, point-wise head
(512 -> 256 -> dropout 0.5 -> classes), LeakyReLU(0.2), k = 20.

Deviations: XYZ-only input (3 channels instead of 9); the first graph is built on XYZ as in the
original (which used the normalized-XYZ channels); k-NN distances are computed in fp32 even under
mixed precision.

Upstream copyright notice and MIT licence text: licenses/LICENSE-dgcnn-MIT.txt (see THIRD_PARTY_NOTICES.md).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def knn(x, k):
    # x: B,C,N  -> idx B,N,k  (fp32, includes the point itself as in the original)
    with torch.autocast("cuda", enabled=False):
        x = x.float()
        inner = -2 * torch.matmul(x.transpose(2, 1), x)
        xx = (x ** 2).sum(1, keepdim=True)
        pd = -xx - inner - xx.transpose(2, 1)
        return pd.topk(k=k, dim=-1)[1]


def get_graph_feature(x, k):
    B, C, N = x.shape
    idx = knn(x, k)
    idx = (idx + torch.arange(B, device=x.device).view(-1, 1, 1) * N).reshape(-1)
    xt = x.transpose(2, 1).contiguous()
    feat = xt.reshape(B * N, -1).index_select(0, idx).view(B, N, k, C)
    xc = xt.view(B, N, 1, C).expand(-1, -1, k, -1)
    return torch.cat([feat - xc, xc], 3).permute(0, 3, 1, 2).contiguous()  # B,2C,N,k


def _c2(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))


def _c1(i, o):
    return nn.Sequential(nn.Conv1d(i, o, 1, bias=False), nn.BatchNorm1d(o), nn.LeakyReLU(0.2))


class DGCNNSemSeg(nn.Module):
    def __init__(self, num_classes, in_channel=3, k=20, emb_dims=1024, dropout=0.5):
        super().__init__()
        self.k = k
        self.conv1, self.conv2 = _c2(in_channel * 2, 64), _c2(64, 64)
        self.conv3, self.conv4 = _c2(128, 64), _c2(64, 64)
        self.conv5 = _c2(128, 64)
        self.conv6 = _c1(192, emb_dims)
        self.conv7, self.conv8 = _c1(emb_dims + 192, 512), _c1(512, 256)
        self.dp = nn.Dropout(dropout)
        self.conv9 = nn.Conv1d(256, num_classes, 1, bias=False)

    def forward(self, batch):
        x = batch["xyz"].transpose(1, 2)  # B,3,N
        N = x.shape[2]
        x1 = self.conv2(self.conv1(get_graph_feature(x, self.k))).max(-1)[0]
        x2 = self.conv4(self.conv3(get_graph_feature(x1, self.k))).max(-1)[0]
        x3 = self.conv5(get_graph_feature(x2, self.k)).max(-1)[0]
        loc = torch.cat([x1, x2, x3], 1)
        g = self.conv6(loc).max(-1, keepdim=True)[0].expand(-1, -1, N)
        x = self.conv8(self.conv7(torch.cat([g, loc], 1)))
        return self.conv9(self.dp(x)).transpose(1, 2)  # B,N,C
