"""Shared building blocks of the Stage 09 PTv3 / LitePT baselines.

Adapted from Pointcept (https://github.com/Pointcept/Pointcept, commit 77f87abe; MIT licence,
Copyright (c) 2023 Pointcept) and LitePT (https://github.com/prs-eth/LitePT, commit 436d0480; MIT licence,
Copyright (c) 2025 Photogrammetry and Remote Sensing Lab, ETH Zurich):
  * `Point`, `PointModule`, `PointSequential`, offset helpers: verbatim logic of
    pointcept/models/utils/structure.py, pointcept/models/modules.py and litept/model.py
    (octree / ocnn support removed, not used);
  * `serialized_padding`: verbatim logic of `get_padding_and_inverse` (shared by both repositories);
  * `DropPath`: same semantics as timm.layers.DropPath (timm is not installed in the Stage 09 environment
    because it would pull a second torchvision); applied to (N, C) point features it drops whole rows,
    exactly like the official code;
  * `varlen_attention`: replaces `flash_attn.flash_attn_varlen_qkvpacked_func` (FlashAttention is not
    installed: building it needs a CUDA toolkit matching torch). It computes the same block-diagonal
    attention over the serialized patches with torch.nn.functional.scaled_dot_product_attention
    (PyTorch's FlashAttention-2 / memory-efficient kernels), so the patch size of 1024 is kept.
"""
from __future__ import annotations

import sys
from collections import OrderedDict

import spconv.pytorch as spconv
import torch
import torch.nn as nn
import torch.nn.functional as F
from addict import Dict

from .serialization import encode


@torch.no_grad()
def offset2bincount(offset):
    return torch.diff(offset, prepend=torch.tensor([0], device=offset.device, dtype=torch.long))


@torch.no_grad()
def offset2batch(offset):
    bincount = offset2bincount(offset)
    return torch.arange(len(bincount), device=offset.device, dtype=torch.long).repeat_interleave(bincount)


@torch.no_grad()
def batch2offset(batch):
    return torch.cumsum(batch.bincount(), dim=0).long()


class Point(Dict):
    """Pointcept point structure: coord, grid_coord, feat, offset/batch (+ serialization / sparse tensors)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if "batch" not in self.keys() and "offset" in self.keys():
            self["batch"] = offset2batch(self.offset)
        elif "offset" not in self.keys() and "batch" in self.keys():
            self["offset"] = batch2offset(self.batch)

    def serialization(self, order="z", depth=None, shuffle_orders=False):
        self["order"] = order
        assert "batch" in self.keys()
        if "grid_coord" not in self.keys():
            assert {"grid_size", "coord"}.issubset(self.keys())
            self["grid_coord"] = torch.div(self.coord - self.coord.min(0)[0], self.grid_size,
                                           rounding_mode="trunc").int()
        if depth is None:
            depth = int(self.grid_coord.max() + 1).bit_length()
        self["serialized_depth"] = depth
        assert depth * 3 + len(self.offset).bit_length() <= 63
        assert depth <= 16
        code = torch.stack([encode(self.grid_coord, self.batch, depth, order=o) for o in order])
        order_ = torch.argsort(code)
        inverse = torch.zeros_like(order_).scatter_(
            dim=1, index=order_, src=torch.arange(0, code.shape[1], device=order_.device).repeat(code.shape[0], 1))
        if shuffle_orders:
            perm = torch.randperm(code.shape[0])
            code, order_, inverse = code[perm], order_[perm], inverse[perm]
        self["serialized_code"] = code
        self["serialized_order"] = order_
        self["serialized_inverse"] = inverse

    def sparsify(self, pad=96):
        assert {"feat", "batch"}.issubset(self.keys())
        if "grid_coord" not in self.keys():
            assert {"grid_size", "coord"}.issubset(self.keys())
            self["grid_coord"] = torch.div(self.coord - self.coord.min(0)[0], self.grid_size,
                                           rounding_mode="trunc").int()
        if "sparse_shape" in self.keys():
            sparse_shape = self.sparse_shape
        else:
            sparse_shape = torch.add(torch.max(self.grid_coord, dim=0).values, pad).tolist()
        self["sparse_shape"] = sparse_shape
        self["sparse_conv_feat"] = spconv.SparseConvTensor(
            features=self.feat,
            indices=torch.cat([self.batch.unsqueeze(-1).int(), self.grid_coord.int()], dim=1).contiguous(),
            spatial_shape=sparse_shape, batch_size=self.batch[-1].tolist() + 1)


class PointModule(nn.Module):
    """Marker base class: subclasses take and return a Point inside PointSequential."""


class PointSequential(PointModule):
    def __init__(self, *args, **kwargs):
        super().__init__()
        if len(args) == 1 and isinstance(args[0], OrderedDict):
            for key, module in args[0].items():
                self.add_module(key, module)
        else:
            for idx, module in enumerate(args):
                self.add_module(str(idx), module)
        for name, module in kwargs.items():
            if sys.version_info < (3, 6):
                raise ValueError("kwargs only supported in py36+")
            if name in self._modules:
                raise ValueError("name exists.")
            self.add_module(name, module)

    def __len__(self):
        return len(self._modules)

    def add(self, module, name=None):
        if name is None:
            name = str(len(self._modules))
            if name in self._modules:
                raise KeyError("name exists")
        self.add_module(name, module)

    def forward(self, input):
        for _, module in self._modules.items():
            if isinstance(module, PointModule):
                input = module(input)
            elif spconv.modules.is_spconv_module(module):
                if isinstance(input, Point):
                    input.sparse_conv_feat = module(input.sparse_conv_feat)
                    input.feat = input.sparse_conv_feat.features
                else:
                    input = module(input)
            else:
                if isinstance(input, Point):
                    input.feat = module(input.feat)
                    if "sparse_conv_feat" in input.keys():
                        input.sparse_conv_feat = input.sparse_conv_feat.replace_feature(input.feat)
                elif isinstance(input, spconv.SparseConvTensor):
                    if input.indices.shape[0] != 0:
                        input = input.replace_feature(module(input.features))
                else:
                    input = module(input)
        return input


class DropPath(nn.Module):
    """Stochastic depth per row of the input (timm.layers.DropPath semantics, scale_by_keep=True)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep

    def extra_repr(self):
        return f"drop_prob={round(self.drop_prob, 3):0.3f}"


@torch.no_grad()
def serialized_padding(point, patch_size):
    """Pad every cloud of the batch to a multiple of `patch_size` (by repeating its last serialized points)
    and return (pad, unpad, cu_seqlens); clouds with <= patch_size points form one shorter patch.
    Verbatim logic of Pointcept/LitePT `get_padding_and_inverse`; cached per patch size on the Point."""
    key = f"pad_{patch_size}"
    if key in point.keys():
        return point[key]
    offset = point.offset
    bincount = offset2bincount(offset)
    bincount_pad = torch.div(bincount + patch_size - 1, patch_size, rounding_mode="trunc") * patch_size
    mask_pad = bincount > patch_size
    bincount_pad = ~mask_pad * bincount + mask_pad * bincount_pad
    _offset = F.pad(offset, (1, 0))
    _offset_pad = F.pad(torch.cumsum(bincount_pad, dim=0), (1, 0))
    pad = torch.arange(_offset_pad[-1], device=offset.device)
    unpad = torch.arange(_offset[-1], device=offset.device)
    cu_seqlens = []
    for i in range(len(offset)):
        unpad[_offset[i]: _offset[i + 1]] += _offset_pad[i] - _offset[i]
        if bincount[i] != bincount_pad[i]:
            pad[_offset_pad[i + 1] - patch_size + (bincount[i] % patch_size): _offset_pad[i + 1]] = pad[
                _offset_pad[i + 1] - 2 * patch_size + (bincount[i] % patch_size): _offset_pad[i + 1] - patch_size]
        pad[_offset_pad[i]: _offset_pad[i + 1]] -= _offset_pad[i] - _offset[i]
        cu_seqlens.append(torch.arange(_offset_pad[i], _offset_pad[i + 1], step=patch_size, dtype=torch.int32,
                                       device=offset.device))
    cu = F.pad(torch.concat(cu_seqlens), (0, 1), value=_offset_pad[-1])
    point[key] = (pad, unpad, cu)
    return point[key]


def varlen_attention(qkv, cu_seqlens, scale, dropout_p=0.0):
    """Block-diagonal self-attention over consecutive variable-length segments.

    qkv: (T, 3, H, D) packed tokens; cu_seqlens: (n+1,) int segment boundaries (as for
    flash_attn_varlen_qkvpacked_func). Returns (T, H*D). When all segments have the same length
    (the usual case: every cloud is padded to a multiple of the patch size) the segments are reshaped
    into a batch and no mask is needed; otherwise segments are padded and padded keys are masked."""
    T, _, H, D = qkv.shape
    cu = cu_seqlens.long()
    lens = cu[1:] - cu[:-1]
    n = lens.numel()
    L = int(lens.max())
    if bool((lens == L).all()):
        x = qkv.reshape(n, L, 3, H, D).permute(2, 0, 3, 1, 4)  # (3, n, H, L, D)
        out = F.scaled_dot_product_attention(x[0], x[1], x[2], dropout_p=dropout_p, scale=scale)
        return out.transpose(1, 2).reshape(T, H * D)
    pos = torch.arange(L, device=qkv.device)
    valid = pos[None] < lens[:, None]  # (n, L)
    idx = torch.where(valid, cu[:-1, None] + pos[None], torch.zeros_like(pos[None]))
    x = qkv[idx].permute(2, 0, 3, 1, 4)  # (3, n, H, L, D)
    mask = valid[:, None, None, :]
    out = F.scaled_dot_product_attention(x[0], x[1], x[2], attn_mask=mask, dropout_p=dropout_p, scale=scale)
    out = out.transpose(1, 2)[valid]  # (T, H, D) in segment order
    return out.reshape(T, H * D)


def attention_dtype(t: torch.Tensor):
    """dtype for the attention kernel: the autocast dtype on CUDA (fp16 in Stage 09), else the input dtype."""
    if t.is_cuda and torch.is_autocast_enabled():
        return torch.get_autocast_gpu_dtype()
    return t.dtype
