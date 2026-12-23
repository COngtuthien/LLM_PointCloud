"""Dynamic CPAR refiner = the unchanged E2 UGLNetRefiner + a DynamicModulator between the existing context
normalisation and the Context Branch. As in static CPAR, the common E2 modules are built first with the global RNG
(same seed -> identical initial common weights as historical E2) and the modulator is initialised afterwards from a
private generator (global CPU/CUDA RNG untouched). Buffers (not trainable): normalisation, column_group, pair_prior.
"""
from __future__ import annotations

import torch

from src.models.ugl_net import UGLNetRefiner
from src.ugl_net.cpar.dynamic_modulation import DynamicModulator, dynamic_log_weights
from src.ugl_net.cpar.modulation import expand


class DynamicCPARRefiner(UGLNetRefiner):
    def __init__(self, num_classes, ctx_dim, column_group, n_groups, prior_tensor, *, seed: int, prior_coef=0.30,
                 learned_coef=0.35, enc_hidden=(64, 32), gate_init=0.5, init_seed_offset=104729, **kw):
        super().__init__(num_classes, ctx_dim, **kw)
        emb_dim = self.head.emb1.embedding_dim
        g = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(init_seed_offset))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=g)))
            self.modulator = DynamicModulator(ctx_dim, emb_dim, n_groups, enc_hidden, gate_init)
        self.register_buffer("column_group", torch.as_tensor(column_group, dtype=torch.long))
        self.register_buffer("pair_prior", torch.as_tensor(prior_tensor, dtype=torch.float32))
        self.prior_coef, self.learned_coef, self.n_groups = float(prior_coef), float(learned_coef), int(n_groups)
        self.gate_init = float(gate_init)
        self.gate_override = None   # diagnostic only (inference interventions); never set during training
        if self.pair_prior.shape != (num_classes, num_classes, n_groups):
            raise ValueError("prior tensor shape mismatch")
        if int(self.column_group.max()) != n_groups or len(self.column_group) != ctx_dim:
            raise ValueError("column_group mapping mismatch")

    def terms(self, c, top1, top2):
        """Per-voxel modulation terms from the NORMALISED context c (B, D)."""
        top1, top2 = top1.long(), top2.long()
        e1, e2 = self.head.emb1(top1), self.head.emb2(top2)
        a, gate = self.modulator(c.to(e1.dtype), e1, e2)
        if self.gate_override is not None:
            gate = torch.full_like(gate, float(self.gate_override))
        logw, learned, semantic = dynamic_log_weights(a, gate, self.pair_prior[top1, top2], self.learned_coef,
                                                      self.prior_coef)
        return {"a": a, "gate": gate, "learned": learned, "semantic": semantic, "log_w": logw}

    def modulate(self, c, top1, top2):
        t = self.terms(c, top1, top2)
        return c * expand(torch.exp(t["log_w"]), self.column_group).to(c.dtype), t

    def forward(self, struct, ctx, top1, top2):
        s, c = self.normalize(struct, ctx)
        c, _ = self.modulate(c, top1, top2)
        fused = torch.cat([s, self.context(c)], -1)
        return self.head(fused, top1.long(), top2.long())

    def common_state(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith(("modulator.", "column_group",
                                                                                "pair_prior"))}

    def modulator_state(self):
        return {k: v for k, v in self.state_dict().items() if k.startswith("modulator.")}


def build_dynamic(num_classes, ctx_dim, mcfg, column_group, n_groups, prior_tensor, seed):
    c = mcfg["dynamic"]
    return DynamicCPARRefiner(num_classes, ctx_dim, column_group, n_groups, prior_tensor, seed=seed,
                              prior_coef=c["prior_coef"], learned_coef=c["learned_coef"],
                              enc_hidden=tuple(c["encoder_hidden"]), gate_init=c["gate_init"],
                              init_seed_offset=c["init_seed_offset"],
                              struct_dim=mcfg.get("struct_dim", 128), ctx_out=mcfg.get("context_dim", 64),
                              ctx_hidden=mcfg.get("context_hidden", 128), emb_dim=mcfg.get("class_embedding_dim", 16),
                              hidden=tuple(mcfg.get("head_hidden", (256, 128))), dropout=mcfg.get("dropout", 0.1),
                              init_bias=mcfg.get("init_bias", -2.0))
