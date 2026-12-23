"""Structural Branch = the frozen previous-work PointNet++ MSG (seed 42) of each dataset.

The backbone is never trained in Stage 05:
  * loaded with strict=True from outputs/previous_work/<ds>/PointNet2_MSG/checkpoints/best.pth (read-only);
  * every parameter has requires_grad=False; the module is put in eval() mode (frozen BatchNorm running
    statistics, dropout disabled) and `train()` is overridden so that it can never leave eval mode;
  * point_features = output of fp1 (B, N, 128), the input of the segmentation head.
"""
from __future__ import annotations

import torch
import yaml

from src.models import build_model
from src.ugl_net.common import BACKBONE, BACKBONE_CFG, BACKBONE_CKPT, class_names, sha256_file, state_hash


class FrozenStructuralBranch(torch.nn.Module):
    def __init__(self, backbone: torch.nn.Module):
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True):  # noqa: D401 - backbone stays in eval mode whatever the caller does
        super().train(False)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, batch):
        logits, feats = self.backbone(batch, return_features=True)
        return logits, feats


def load_backbone(ds: str, device="cpu"):
    """Returns (cfg, frozen PointNet2MSG, info). Raises if the checkpoint does not load strictly."""
    cfg = yaml.safe_load(open(BACKBONE_CFG[ds]))
    model = build_model(BACKBONE, len(class_names(ds)), cfg["model_cfg"]).to(device)
    ck = torch.load(BACKBONE_CKPT[ds], map_location=device, weights_only=False)  # project's own checkpoint
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    info = {"checkpoint": str(BACKBONE_CKPT[ds]), "best_epoch": ck["state"]["best_epoch"],
            "best_score_voxel_mIoU": ck["state"]["best_score"], "state_sha256": state_hash(model.state_dict()),
            "n_params": sum(p.numel() for p in model.parameters())}
    return cfg, model, info


def checkpoint_sha256(ds: str) -> str:
    return sha256_file(BACKBONE_CKPT[ds])
