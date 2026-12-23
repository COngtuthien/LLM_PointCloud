"""LG-CPAR refiner for any backbone = the unchanged CPARRefiner (Stage 07 Revised) + the smallest structural adapter.

  native structural feature (D) -> training-split z-score (D-dim buffers), clip +-8   [historical normalisation]
                                -> adapter: identity if D == 128, else ONE learnable nn.Linear(D, 128)
                                -> (128-D) fused with the 64-D context embedding exactly as in LG-CPAR

Every other module, buffer and constant (context branch, pair modulator, frozen prior bank, Top-2 head, coefficients
0.35 / 0.30, init bias -2) is the historical code. Initialisation: the common modules are built first with the global
RNG exactly as in E2/LG-CPAR (seed_all(seed) before construction), the modulator from its historical private generator,
and the adapter from a second private generator (seed * 1_000_003 + 104729), so for D == 128 the initial state equals
the historical LG-CPAR initial state of the same seed and the global RNG stream (dropout) is never consumed.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.ugl_net import CLIP
from src.ugl_net.cpar.model import CPARRefiner

ADAPTER_SEED_OFFSET = 104729


class AdaptedCPARRefiner(CPARRefiner):
    def __init__(self, num_classes, ctx_dim, column_group, n_groups, prior_tensor, *, seed, native_dim, **kw):
        super().__init__(num_classes, ctx_dim, column_group, n_groups, prior_tensor, seed=seed, **kw)
        struct_dim = self.struct_mean.numel()
        self.native_dim = int(native_dim)
        if self.native_dim != struct_dim:
            # replace the (struct_dim) normalisation buffers by native-dimension buffers
            self.struct_mean = torch.zeros(self.native_dim)
            self.struct_std = torch.ones(self.native_dim)
            g = torch.Generator().manual_seed(int(seed) * 1_000_003 + ADAPTER_SEED_OFFSET)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=g)))
                self.adapter = nn.Linear(self.native_dim, struct_dim)
        else:
            self.adapter = None

    def normalize(self, struct, ctx):
        s = ((struct.float() - self.struct_mean) / self.struct_std).clamp(-CLIP, CLIP)
        if self.adapter is not None:
            s = self.adapter(s)
        c = ((ctx.float() - self.ctx_mean) / self.ctx_std).clamp(-CLIP, CLIP)
        return s, c

    def adapter_parameters(self):
        return 0 if self.adapter is None else sum(p.numel() for p in self.adapter.parameters())


def build_adapted(num_classes, ctx_dim, mcfg, column_group, n_groups, prior_tensor, seed, native_dim):
    c = mcfg["cpar"]
    return AdaptedCPARRefiner(num_classes, ctx_dim, column_group, n_groups, prior_tensor, seed=seed,
                              native_dim=native_dim, prior_coef=c["prior_coef"], learned_coef=c["learned_coef"],
                              mod_hidden=c["modulator_hidden"], init_seed_offset=c.get("modulator_init_seed_offset", 7919),
                              struct_dim=mcfg.get("struct_dim", 128), ctx_out=mcfg.get("context_dim", 64),
                              ctx_hidden=mcfg.get("context_hidden", 128), emb_dim=mcfg.get("class_embedding_dim", 16),
                              hidden=tuple(mcfg.get("head_hidden", (256, 128))), dropout=mcfg.get("dropout", 0.1),
                              init_bias=mcfg.get("init_bias", -2.0))


def build_from_ckpt(ck, device="cpu"):
    """Rebuild a Stage 11 head (strict load of every parameter and buffer, eval mode, frozen)."""
    import numpy as np
    from src.stage08.models import schema
    ds = ck["dataset"]
    from src.stage11.common import class_names
    C = len(class_names(ds))
    sch = schema(ds)
    prior = np.zeros((C, C, sch["n_groups"]), np.float32)
    m = build_adapted(C, int(ck["ctx_dim"]), ck["config"]["model"], sch["column_group"], sch["n_groups"], prior,
                      int(ck["seed"]), int(ck["config"]["stage11"]["native_dim"]))
    m.load_state_dict(ck["model"], strict=True)
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m
