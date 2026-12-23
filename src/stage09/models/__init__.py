"""Stage 09 model registry: PTv3 (`PTv3`, experiment name ptv3_approx) and LitePT (`LitePT`, litept_approx).

Both are sparse-voxel backbones wrapped by `SparseSegmentor`, which turns the project's patch batch
(points of a KNN patch, XYZ relative to the patch centre) into a voxel batch, runs the backbone, applies
the linear segmentation head of Pointcept's DefaultSegmentorV2 and maps the voxel logits back to every
input point (points sharing a voxel share its prediction), so the output is (sum of patch sizes, C) in the
exact order of the input points, as for the four previous-work baselines.
"""
from __future__ import annotations

import torch
import torch.nn as nn

S09_MODELS = ("PTv3", "LitePT")


class SparseSegmentor(nn.Module):
    def __init__(self, backbone: nn.Module, backbone_out_channels: int, num_classes: int, grid_size: float):
        super().__init__()
        self.backbone = backbone
        self.seg_head = nn.Linear(backbone_out_channels, num_classes)
        self.grid_size = grid_size

    def train(self, mode: bool = True):
        """Keep spconv convolutions on their training-mode code path. spconv 2.3.6's inference-mode
        implicit-GEMM tuner finds no fp16 kernel for these layers on sm_86 ("can't find suitable algorithm"),
        whereas the training-mode path works; for submanifold convolutions the flag only selects the
        kernel / stores backward indices, the output is the same (verified in the Stage 09 preflight).
        BatchNorm, DropPath and dropout follow `mode` as usual."""
        super().train(mode)
        from spconv.pytorch.conv import SparseConvolution
        for mod in self.modules():
            if isinstance(mod, SparseConvolution):
                mod.training = True
        return self

    def forward(self, batch):
        coord = batch["v_coord"]
        data = {"coord": coord, "grid_coord": batch["v_grid"], "feat": coord, "offset": batch["v_offset"],
                "grid_size": self.grid_size}
        point = self.backbone(data)
        logits = self.seg_head(point.feat)
        return logits[batch["v_inverse"]]


def build_s09_model(name: str, num_classes: int, mcfg: dict) -> SparseSegmentor:
    a = dict(mcfg["arch"])
    out_ch = a.pop("backbone_out_channels")
    gs = mcfg["pipeline"]["grid_size"]
    if name == "PTv3":
        from .ptv3 import PointTransformerV3
        bb = PointTransformerV3(**a)
    elif name == "LitePT":
        from .litept import LitePT
        bb = LitePT(**a)
    else:
        raise ValueError(name)
    return SparseSegmentor(bb, out_ch, num_classes, gs)


def count_parameters(model, trainable_only=True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
