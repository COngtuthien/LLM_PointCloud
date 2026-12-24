"""Ablated LG-CPAR heads. No new architecture: each variant is the historical head with one component removed.

  context = full         historical AdaptedCPARRefiner; alpha / gamma as configured
  context = no_geometry  the 36 geometric descriptor columns are removed from the input (context MLP input shrinks)
  context = no_semantic  the neighbourhood-prediction columns are removed (semantic_context, candidate_support and the
                         two neighbourhood control columns); the four centre-confidence controls stay
  context = none         no context descriptors, context MLP, modulator or prior; head input = 128 structural + embeddings
alpha = 0 removes the modulator module (it could never receive a gradient), so parameter counts are honest and the
alpha = gamma = 0 head is exactly the historical E2 module. In no_geometry / no_semantic the 10-way modulator and the
prior vectors are unchanged; weights of removed groups simply have no column to act on.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.models.ugl_net import CLIP
from src.stage11.refiner import AdaptedCPARRefiner
from src.stage12.common import NEIGHBOUR_CONTROLS, SEM_GROUPS
from src.ugl_net.cpar.feature_groups import GROUP_IDS, group_of
from src.ugl_net.refinement_head import Top2RefinementHead


def kept_columns(context, names):
    geo = [i for i, n in enumerate(names) if n.startswith(("g", "col"))]
    if context == "full":
        return list(range(len(names)))
    if context == "no_geometry":
        return [i for i in range(len(names)) if i not in set(geo)]
    if context == "no_semantic":
        return [i for i, n in enumerate(names) if group_of(n) not in SEM_GROUPS and n not in NEIGHBOUR_CONTROLS]
    if context == "none":
        return []
    raise ValueError(context)


class AblatedCPARRefiner(AdaptedCPARRefiner):
    def __init__(self, num_classes, keep, column_group, n_groups, prior_tensor, *, seed, prior_coef, learned_coef, **kw):
        cg = np.asarray(column_group)[np.asarray(keep)]
        super().__init__(num_classes, len(keep), cg, n_groups, prior_tensor, seed=seed, native_dim=128,
                         prior_coef=prior_coef, learned_coef=learned_coef, **kw)
        self.register_buffer("ctx_keep", torch.as_tensor(keep, dtype=torch.long))
        self.all_columns = len(keep) == len(column_group)
        if self.learned_coef == 0.0:
            self.modulator = None

    def set_normalization(self, struct_mean, struct_std, ctx_mean, ctx_std):
        k = self.ctx_keep.cpu().numpy()
        super().set_normalization(struct_mean, struct_std, np.asarray(ctx_mean)[k], np.asarray(ctx_std)[k])

    def normalize(self, struct, ctx):
        return super().normalize(struct, ctx if self.all_columns else ctx.index_select(1, self.ctx_keep))

    def group_weights(self, top1, top2):
        if self.modulator is not None:
            return super().group_weights(top1, top2)
        return torch.exp(self.prior_coef * self.pair_prior[top1.long(), top2.long()].float()), None


class NoContextRefiner(nn.Module):
    """A4: structural features + ordered candidate embeddings -> the same Top-2 head (input 128 instead of 192)."""

    def __init__(self, num_classes, struct_dim=128, emb_dim=16, hidden=(256, 128), dropout=0.1, init_bias=-2.0):
        super().__init__()
        self.register_buffer("struct_mean", torch.zeros(struct_dim))
        self.register_buffer("struct_std", torch.ones(struct_dim))
        self.head = Top2RefinementHead(num_classes, struct_dim, emb_dim, hidden, dropout, init_bias)

    def set_normalization(self, struct_mean, struct_std, ctx_mean, ctx_std):
        self.struct_mean.copy_(torch.as_tensor(struct_mean, dtype=torch.float32))
        self.struct_std.copy_(torch.as_tensor(struct_std, dtype=torch.float32))

    def forward(self, struct, ctx, top1, top2):
        s = ((struct.float() - self.struct_mean) / self.struct_std).clamp(-CLIP, CLIP)
        return self.head(s, top1.long(), top2.long())

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def adapter_parameters(self):
        return 0


def build_ablated(num_classes, names, mcfg, column_group, n_groups, prior, seed, context, alpha, gamma):
    hd = dict(emb_dim=mcfg.get("class_embedding_dim", 16), hidden=tuple(mcfg.get("head_hidden", (256, 128))),
              dropout=mcfg.get("dropout", 0.1), init_bias=mcfg.get("init_bias", -2.0))
    if context == "none":
        return NoContextRefiner(num_classes, mcfg.get("struct_dim", 128), **hd)
    c = mcfg["cpar"]
    return AblatedCPARRefiner(num_classes, kept_columns(context, names), column_group, n_groups, prior, seed=seed,
                              prior_coef=gamma, learned_coef=alpha, mod_hidden=c["modulator_hidden"],
                              init_seed_offset=c.get("modulator_init_seed_offset", 7919),
                              struct_dim=mcfg.get("struct_dim", 128), ctx_out=mcfg.get("context_dim", 64),
                              ctx_hidden=mcfg.get("context_hidden", 128), **hd)


def build_from_ckpt12(ck, device="cpu"):
    from src.stage08.models import schema
    from src.stage12.common import class_names
    ds, d = ck["dataset"], ck["config"]["stage12"]
    sch, C = schema(ds), len(class_names(ds))
    prior = np.zeros((C, C, len(GROUP_IDS)), np.float32)          # replaced by the stored buffer (strict load)
    m = build_ablated(C, sch["column_names"], ck["config"]["model"], sch["column_group"], sch["n_groups"], prior,
                      int(ck["seed"]), d["context"], d["alpha"], d["gamma"])
    m.load_state_dict(ck["model"], strict=True)
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m
