"""CPAR refiner = the unchanged E2 UGLNetRefiner + a PairModulator inserted between the existing context normalisation
and the Context Branch. Common modules are built FIRST with the global RNG exactly as in E2 (same seed -> identical
initial common weights as historical E2); the modulator is initialised afterwards from a private torch.Generator, so the
global CPU/CUDA RNG streams (dropout) are untouched. Buffers (not trainable): normalisation, column_group, pair_prior.
"""
from __future__ import annotations

import torch

from src.models.ugl_net import UGLNetRefiner
from src.ugl_net.cpar.modulation import PairModulator, expand, group_log_weights


class CPARRefiner(UGLNetRefiner):
    def __init__(self, num_classes, ctx_dim, column_group, n_groups, prior_tensor, *, seed: int, prior_coef=0.30,
                 learned_coef=0.35, mod_hidden=32, init_seed_offset=7919, **kw):
        super().__init__(num_classes, ctx_dim, **kw)
        emb_dim = self.head.emb1.embedding_dim
        g = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(init_seed_offset))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=g)))
            self.modulator = PairModulator(emb_dim, n_groups, mod_hidden)
        self.register_buffer("column_group", torch.as_tensor(column_group, dtype=torch.long))
        self.register_buffer("pair_prior", torch.as_tensor(prior_tensor, dtype=torch.float32))
        self.prior_coef, self.learned_coef, self.n_groups = float(prior_coef), float(learned_coef), int(n_groups)
        self.group_mask = None      # diagnostic only (feature-group masking sensitivity); never set during training
        if self.pair_prior.shape != (num_classes, num_classes, n_groups):
            raise ValueError("prior tensor shape mismatch")
        if int(self.column_group.max()) != n_groups or len(self.column_group) != ctx_dim:
            raise ValueError("column_group mapping mismatch")

    def group_weights(self, top1, top2):
        e1, e2 = self.head.emb1(top1.long()), self.head.emb2(top2.long())
        a = self.modulator(e1, e2)
        logw = group_log_weights(a, self.pair_prior[top1.long(), top2.long()], self.learned_coef, self.prior_coef)
        return torch.exp(logw), a

    def forward(self, struct, ctx, top1, top2):
        s, c = self.normalize(struct, ctx)
        if self.group_mask is not None:   # sensitivity test: masked groups set to the training mean (0 after z-score)
            c = c * expand(self.group_mask.expand(c.shape[0], -1).to(c.dtype), self.column_group)
        w, _ = self.group_weights(top1, top2)
        c = c * expand(w, self.column_group).to(c.dtype)
        fused = torch.cat([s, self.context(c)], -1)
        return self.head(fused, top1.long(), top2.long())

    def common_state(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith(("modulator.", "column_group",
                                                                                "pair_prior"))}

    def modulator_state(self):
        return {k: v for k, v in self.state_dict().items() if k.startswith("modulator.")}


def build_cpar(num_classes, ctx_dim, mcfg, column_group, n_groups, prior_tensor, seed):
    c = mcfg["cpar"]
    return CPARRefiner(num_classes, ctx_dim, column_group, n_groups, prior_tensor, seed=seed,
                       prior_coef=c["prior_coef"], learned_coef=c["learned_coef"], mod_hidden=c["modulator_hidden"],
                       init_seed_offset=c.get("modulator_init_seed_offset", 7919),
                       struct_dim=mcfg.get("struct_dim", 128), ctx_out=mcfg.get("context_dim", 64),
                       ctx_hidden=mcfg.get("context_hidden", 128), emb_dim=mcfg.get("class_embedding_dim", 16),
                       hidden=tuple(mcfg.get("head_hidden", (256, 128))), dropout=mcfg.get("dropout", 0.1),
                       init_bias=mcfg.get("init_bias", -2.0))
