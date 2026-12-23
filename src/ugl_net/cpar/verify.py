"""S10 — matched-architecture verification (CPU, no training, no API).

For every dataset, variant and seed: build the CPAR refiner exactly as the trainer does (seed_all(seed) -> common E2
modules -> private-RNG modulator), set the frozen normalisation, and check
  * common initial tensors == historical E2 checkpoints/initial.pth of the same dataset/seed (torch.equal);
  * identical trainable-parameter count / identical modulator init across the three variants;
  * prior buffer shape, finiteness, symmetry, zero diagonal; neutral bank == 0;
  * identity: E3 at initialisation (neutral prior, zero last modulator layer) reproduces the E2 switch logits on real
    validation voxels (fp32, max |dz| <= tolerance);
  * gradients reach the modulator; the prior buffer is not a parameter; group weights positive and bounded.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from src.models.ugl_net import build_refiner
from src.ugl_net import trainer as tmod
from src.ugl_net.common import DATASETS_, SEEDS, class_names, run_dir, save_json, state_hash
from src.ugl_net.cpar.trainer import EXPERIMENTS, CPARRun
from src.ugl_net.dataset import CachedSplit, load_normalization
from src.ugl_net.losses import candidate_loss

TOL = 1e-6


def build_like_trainer(exp, ds, seed):
    r = CPARRun(exp, ds, seed, "cpu", console=False)
    n = load_normalization(ds)
    tmod.seed_all(seed)
    m = r.builder()(len(class_names(ds)), r.schema["n_columns"], r.cfg["model"])
    m.set_normalization(n["struct_mean"], n["struct_std"], n["ctx_mean"], n["ctx_std"])
    return m, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    exps = [e for e in EXPERIMENTS if not (a.no_llm and e == "E4_LG_CPAR")]
    out = {"checks": {}, "failed": [], "identity_tolerance": TOL, "variants": exps}
    counts, n_checked, worst = {ds: set() for ds in DATASETS_}, 0, 0.0

    def check(name, ok, detail=None):
        out["checks"][name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            out["failed"].append(name)

    for ds in DATASETS_:
        va = CachedSplit(ds, "validation", torch.device("cpu"), pool="all", max_rows=4000)
        idx = torch.arange(min(va.n, 20000))
        s_, c_, t1, t2 = (x[idx] for x in (va.struct, va.ctx, va.top1, va.top2))
        for seed in SEEDS:
            e2 = torch.load(run_dir("E2", ds, seed) / "checkpoints/initial.pth", map_location="cpu",
                            weights_only=False)["model"]   # project's own checkpoint
            ref = build_refiner(len(class_names(ds)), va.ctx_dim, CPARRun("E3_CPAR", ds, seed, "cpu", console=False).cfg["model"])
            ref.load_state_dict(e2, strict=True)
            ref.eval()
            mods, ws = {}, {}
            for e in exps:
                m, r = build_like_trainer(e, ds, seed)
                com = m.common_state()
                same = set(com) == set(e2) and all(torch.equal(com[k], e2[k]) for k in com)
                check(f"{ds}/{e}/seed{seed}: common init == historical E2 initial", same)
                n_checked += 1
                counts[ds].add(sum(p.numel() for p in m.trainable_parameters()))
                mods[e] = state_hash(m.modulator_state())
                P = m.pair_prior
                check(f"{ds}/{e}: prior buffer finite/symmetric/zero-diagonal",
                      bool(torch.isfinite(P).all() and torch.equal(P, P.transpose(0, 1)) and
                           float(P.diagonal(dim1=0, dim2=1).abs().max()) == 0.0))
                check(f"{ds}/{e}: prior not a parameter", all(p.data_ptr() != P.data_ptr() for p in m.parameters()))
                if e == "E3_CPAR":
                    check(f"{ds}: neutral bank is zero", float(P.abs().max()) == 0.0)
                m.eval()
                with torch.no_grad():
                    z = m(s_, c_, t1, t2)
                    w, _ = m.group_weights(t1, t2)
                ws[e] = w
                check(f"{ds}/{e}/seed{seed}: weights positive and bounded",
                      bool((w > 0).all() and w.max() <= np.exp(0.35 * 2 + 0.30 * 2) + 1e-6))
                if e == "E3_CPAR":
                    with torch.no_grad():
                        zr = ref(s_, c_, t1, t2)
                    d = float((z - zr).abs().max())
                    worst = max(worst, d)
                    check(f"{ds}/seed{seed}: identity E3(init) == E2(init)", d <= TOL, d)
                # gradients
                m.train()
                zz = m(s_[:4096], c_[:4096], t1[:4096], t2[:4096])
                lab = torch.where(torch.rand(4096) < 0.5, t1[:4096], t2[:4096])
                loss, _, _ = candidate_loss(zz, lab, t1[:4096], t2[:4096])
                loss.backward()
                g2 = m.modulator.fc2.weight.grad
                check(f"{ds}/{e}/seed{seed}: gradient reaches modulator", g2 is not None and float(g2.abs().sum()) > 0)
            check(f"{ds}/seed{seed}: identical modulator init across variants", len(set(mods.values())) == 1, mods)
            out[f"modulator_init_{ds}_seed{seed}"] = next(iter(mods.values()))
            out[f"e2_initial_trainable_sha256_{ds}_seed{seed}"] = state_hash(
                {k: v for k, v in e2.items() if not k.endswith(("_mean", "_std"))})
        out[f"e2_trainable_parameters_{ds}"] = sum(p.numel() for p in ref.trainable_parameters())
    for ds in DATASETS_:
        check(f"{ds}: equal trainable parameter count across variants and seeds", len(counts[ds]) == 1, sorted(counts[ds]))
    out["trainable_parameters"] = {ds: sorted(counts[ds])[0] for ds in DATASETS_}
    out["e2_trainable_parameters"] = {ds: out[f"e2_trainable_parameters_{ds}"] for ds in DATASETS_}
    out["overhead"] = {ds: out["trainable_parameters"][ds] - out["e2_trainable_parameters"][ds] for ds in DATASETS_}
    out["n_checked"] = n_checked
    out["identity_max_abs_diff"] = worst
    out["passed"] = not out["failed"]
    save_json(a.out, out)
    print("passed" if out["passed"] else f"FAILED {out['failed']}")


if __name__ == "__main__":
    main()
