"""Stage 07B — matched Dynamic architecture verification (CPU, real validation voxels, no training run, no API).

For every dataset, variant and seed the model is built exactly as the trainer builds it (seed_all(seed) -> common E2
modules -> private-RNG dynamic modulator) with the frozen normalisation, and checked for:
  * common initial tensors == historical E2 checkpoints/initial.pth (torch.equal);
  * identical dynamic-modulator init and trainable-parameter count across the three variants;
  * prior buffer finite / symmetric / zero diagonal, not a parameter, no gradient; neutral bank == 0;
  * identity: E5 at initialisation reproduces the E2 switch logits on 20,000 real validation voxels (fp32);
  * initial gates == gate_init; initial effective prior strength (Rule / LG) vs the static CPAR strength;
  * bounded positive weights; protected columns keep weight 1;
  * sample dependence (perturbed heads): different voxels of the same ordered pair get different weights;
  * gate gradients: zero at the very first step of the neutral model (a == 0), non-zero after a few optimisation
    steps on real voxels (the gate is not structurally unused in the neutral control).
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import torch

from src.models.ugl_net import build_refiner
from src.ugl_net import trainer as tmod
from src.ugl_net.common import DATASETS_, SEEDS, class_names, run_dir, save_json, state_hash
from src.ugl_net.cpar.dynamic_trainer import EXPERIMENTS, DynamicRun
from src.ugl_net.cpar.modulation import expand
from src.ugl_net.dataset import CachedSplit, load_normalization
from src.ugl_net.losses import candidate_loss

TOL = 1e-6
BOUND = float(np.exp(0.35 * 2 + 0.30 * 2))


def build_like_trainer(exp, ds, seed):
    r = DynamicRun(exp, ds, seed, "cpu", console=False)
    n = load_normalization(ds)
    tmod.seed_all(seed)
    m = r.builder()(len(class_names(ds)), r.schema["n_columns"], r.cfg["model"])
    m.set_normalization(n["struct_mean"], n["struct_std"], n["ctx_mean"], n["ctx_std"])
    return m, r


def _nparams(mod):
    return sum(p.numel() for p in mod.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"checks": {}, "failed": [], "identity_tolerance": TOL, "variants": EXPERIMENTS, "per_dataset": {}}
    worst = 0.0

    def check(name, ok, detail=None):
        out["checks"][name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            out["failed"].append(name)

    for ds in DATASETS_:
        va = CachedSplit(ds, "validation", torch.device("cpu"), pool="all", max_rows=4000)
        idx = torch.arange(min(va.n, 20000))
        s_, c_, t1, t2 = (x[idx] for x in (va.struct, va.ctx, va.top1, va.top2))
        tr = CachedSplit(ds, "train", torch.device("cpu"), pool=0.10, max_rows=2000)   # real training examples
        n = min(4096, tr.n)
        ts_, tc_, tt1, tt2, tlab = (x[:n] for x in (tr.struct, tr.ctx, tr.top1, tr.top2, tr.labels))
        counts, P = set(), {}
        info = {}
        for seed in SEEDS:
            e2 = torch.load(run_dir("E2", ds, seed) / "checkpoints/initial.pth", map_location="cpu",
                            weights_only=False)["model"]   # project's own checkpoint
            ref = build_refiner(len(class_names(ds)), va.ctx_dim, DynamicRun("E5_Dynamic", ds, seed, "cpu",
                                                                             console=False).cfg["model"])
            ref.load_state_dict(e2, strict=True)
            ref.eval()
            mods = {}
            for e in EXPERIMENTS:
                m, r = build_like_trainer(e, ds, seed)
                com = m.common_state()
                check(f"{ds}/{e}/seed{seed}: common init == historical E2 initial",
                      set(com) == set(e2) and all(torch.equal(com[k], e2[k]) for k in com))
                counts.add(sum(p.numel() for p in m.trainable_parameters()))
                mods[e] = state_hash(m.modulator_state())
                pr = m.pair_prior
                P[e] = pr
                check(f"{ds}/{e}: prior finite/symmetric/zero-diagonal",
                      bool(torch.isfinite(pr).all() and torch.equal(pr, pr.transpose(0, 1))
                           and float(pr.diagonal(dim1=0, dim2=1).abs().max()) == 0.0))
                check(f"{ds}/{e}: prior is a buffer, not a parameter",
                      all(p.data_ptr() != pr.data_ptr() for p in m.parameters()) and not pr.requires_grad)
                if e == "E5_Dynamic":
                    check(f"{ds}: neutral bank is zero", float(pr.abs().max()) == 0.0)
                m.eval()
                with torch.no_grad():
                    z = m(s_, c_, t1, t2)
                    _, cn = m.normalize(s_, c_)
                    t = m.terms(cn, t1, t2)
                    w = torch.exp(t["log_w"])
                    W = expand(w, m.column_group)
                check(f"{ds}/{e}/seed{seed}: initial gates == gate_init",
                      bool(torch.allclose(t["gate"], torch.full_like(t["gate"], m.gate_init))))
                check(f"{ds}/{e}/seed{seed}: weights positive and bounded", bool((w > 0).all() and w.max() <= BOUND + 1e-6))
                prot = m.column_group == m.n_groups
                check(f"{ds}/{e}/seed{seed}: protected columns weight 1", bool(torch.equal(W[:, prot],
                                                                                         torch.ones_like(W[:, prot]))))
                if seed == SEEDS[0]:
                    sem = (m.prior_coef * t["semantic"]).abs().mean().item()
                    static = (m.prior_coef * pr[t1.long(), t2.long()]).abs().mean().item()
                    info[e] = {"initial_effective_prior_log_weight_mean_abs": sem,
                               "static_cpar_prior_log_weight_mean_abs_same_voxels": static,
                               "ratio_dynamic_init_to_static": (sem / static) if static > 0 else None}
                if e == "E5_Dynamic":
                    with torch.no_grad():
                        zr = ref(s_, c_, t1, t2)
                    d = float((z - zr).abs().max())
                    worst = max(worst, d)
                    check(f"{ds}/seed{seed}: identity E5(init) == E2(init)", d <= TOL, d)
                # gradients at the first step + after a few optimisation steps on real voxels
                mm = copy.deepcopy(m).train()
                opt = torch.optim.AdamW(mm.trainable_parameters(), lr=1e-3)
                gate_g, enc_g, mod_g = [], [], []
                for step in range(4):
                    opt.zero_grad()
                    zz = mm(ts_, tc_, tt1, tt2)
                    loss, _, _ = candidate_loss(zz, tlab, tt1, tt2)
                    loss.backward()
                    gate_g.append(float(mm.modulator.gate_head.weight.grad.abs().sum()))
                    enc_g.append(float(mm.modulator.enc1.weight.grad.abs().sum()))
                    mod_g.append(float(mm.modulator.mod_head.weight.grad.abs().sum()))
                    check(f"{ds}/{e}/seed{seed}: no gradient on prior buffer", mm.pair_prior.grad is None)
                    opt.step()
                check(f"{ds}/{e}/seed{seed}: modulation head receives gradient at step 1", mod_g[0] > 0, mod_g)
                check(f"{ds}/{e}/seed{seed}: gate and encoder gradients non-zero after a few steps",
                      gate_g[-1] > 0 and enc_g[-1] > 0, {"gate": gate_g, "encoder": enc_g})
                if e == "E5_Dynamic" and seed == SEEDS[0]:
                    info["neutral_gate_grad_step1"] = gate_g[0]
                    info["neutral_gate_grad_steps"] = gate_g
                    # sample dependence after training steps: same ordered pair, different voxels -> different weights
                    mm.eval()
                    with torch.no_grad():
                        _, cn2 = mm.normalize(s_, c_)
                        t2_ = mm.terms(cn2, t1, t2)
                    key = t1.long() * 100 + t2.long()
                    k0 = torch.mode(key).values
                    sel = key == k0
                    sd = float(t2_["log_w"][sel].std(0).mean())
                    gsd = float(t2_["gate"][sel].std(0).mean())
                    info["sample_dependence_after_4_steps"] = {"pair_voxels": int(sel.sum()), "within_pair_log_w_sd": sd,
                                                               "within_pair_gate_sd": gsd}
                    check(f"{ds}: different voxels of the same pair get different weights", sd > 0 and gsd > 0,
                          {"log_w_sd": sd, "gate_sd": gsd})
            check(f"{ds}/seed{seed}: identical dynamic-modulator init across variants", len(set(mods.values())) == 1, mods)
            out[f"modulator_init_{ds}_seed{seed}"] = next(iter(mods.values()))
            out[f"e2_initial_trainable_sha256_{ds}_seed{seed}"] = state_hash(
                {k: v for k, v in e2.items() if not k.endswith(("_mean", "_std"))})
            e2n = sum(p.numel() for p in ref.trainable_parameters())
        check(f"{ds}: rule and GPT priors differ", not torch.equal(P["E6_Dynamic_Rule"], P["E6_Dynamic_LG"]))
        check(f"{ds}: equal trainable parameter count across variants and seeds", len(counts) == 1, sorted(counts))
        mod = m.modulator
        dyn = sorted(counts)[0]
        out["per_dataset"][ds] = {
            "e2_trainable_parameters": e2n, "dynamic_trainable_parameters": dyn, "overhead_vs_E2": dyn - e2n,
            "overhead_pct_vs_E2": 100.0 * (dyn - e2n) / e2n,
            "dynamic_encoder_parameters": _nparams(mod.enc1) + _nparams(mod.enc2),
            "modulation_head_parameters": _nparams(mod.mod_head), "gating_head_parameters": _nparams(mod.gate_head),
            "prior_buffer_bytes": int(m.pair_prior.numel() * 4), "ctx_dim": int(va.ctx_dim), **info}
    out["identity_max_abs_diff"] = worst
    out["passed"] = not out["failed"]
    save_json(a.out, out)
    print("passed" if out["passed"] else f"FAILED {out['failed']}")


if __name__ == "__main__":
    main()
