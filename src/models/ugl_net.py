"""UGL-Net student (Stage 05, E1/E2): frozen Structural Branch features + Context Branch + Top-2 Refinement Head.

The frozen PointNet++ MSG is not part of this module: its 128-D point features and R2 logits are cached
(src/ugl_net/feature_cache.py). This module holds ONLY the trainable refinement modules plus the frozen,
training-split normalisation statistics (registered buffers, saved with every checkpoint).

  struct (128, standardised) ----------------------------------+
  context descriptors (D, standardised) -> ContextBranch -> 64 -+-> concat 192 -> Top2RefinementHead -> z
  original top-1 / top-2 class ids -> embeddings ---------------------------------^
  final class = top-2 if sigmoid(z) > threshold (and the point is selected, E2) else top-1.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.ugl_net.context_branch import ContextBranch
from src.ugl_net.refinement_head import Top2RefinementHead

CLIP = 8.0


class UGLNetRefiner(nn.Module):
    def __init__(self, num_classes: int, ctx_dim: int, struct_dim: int = 128, ctx_out: int = 64,
                 ctx_hidden: int = 128, emb_dim: int = 16, hidden=(256, 128), dropout: float = 0.1,
                 init_bias: float = -2.0):
        super().__init__()
        self.register_buffer("struct_mean", torch.zeros(struct_dim))
        self.register_buffer("struct_std", torch.ones(struct_dim))
        self.register_buffer("ctx_mean", torch.zeros(ctx_dim))
        self.register_buffer("ctx_std", torch.ones(ctx_dim))
        self.context = ContextBranch(ctx_dim, ctx_hidden, ctx_out)
        self.head = Top2RefinementHead(num_classes, struct_dim + ctx_out, emb_dim, hidden, dropout, init_bias)

    def set_normalization(self, struct_mean, struct_std, ctx_mean, ctx_std):
        for name, v in (("struct_mean", struct_mean), ("struct_std", struct_std), ("ctx_mean", ctx_mean),
                        ("ctx_std", ctx_std)):
            getattr(self, name).copy_(torch.as_tensor(v, dtype=torch.float32))

    def normalize(self, struct, ctx):
        s = ((struct.float() - self.struct_mean) / self.struct_std).clamp(-CLIP, CLIP)
        c = ((ctx.float() - self.ctx_mean) / self.ctx_std).clamp(-CLIP, CLIP)
        return s, c

    def forward(self, struct, ctx, top1, top2):
        s, c = self.normalize(struct, ctx)
        fused = torch.cat([s, self.context(c)], -1)
        return self.head(fused, top1.long(), top2.long())

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


def build_refiner(num_classes: int, ctx_dim: int, mcfg: dict) -> UGLNetRefiner:
    return UGLNetRefiner(num_classes, ctx_dim, struct_dim=mcfg.get("struct_dim", 128),
                         ctx_out=mcfg.get("context_dim", 64), ctx_hidden=mcfg.get("context_hidden", 128),
                         emb_dim=mcfg.get("class_embedding_dim", 16), hidden=tuple(mcfg.get("head_hidden", (256, 128))),
                         dropout=mcfg.get("dropout", 0.1), init_bias=mcfg.get("init_bias", -2.0))
