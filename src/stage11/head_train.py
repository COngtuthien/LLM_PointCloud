"""Stage 11C - train ONE LG-CPAR head (or its matched neutral-prior control) on a frozen backbone.

The training code is the historical one, unchanged: src.ugl_net.cpar.trainer.CPARRun -> src.ugl_net.trainer.Run
(pool = 10 % most-uncertain training voxels, sampler, masked weighted BCE Top-2 loss, AdamW 1e-3, cosine horizon 200,
bf16, clip 1.0, 50 epochs, checkpoint selection on validation mIoU at the 5 % budget with threshold 0.5). Exactly four
substitutions, made in-process for this run only (this process trains nothing else):
  1. data: S11CachedSplit / normalisation / cache-manifest lookups point to this backbone's Stage 11 caches;
  2. refiner: AdaptedCPARRefiner (identity or one Linear(D,128) adapter in front of the historical refiner);
  3. backbone metadata: name / checkpoint / sha256 / protocol of the real backbone (config and checkpoints);
  4. run directory: outputs/stage11/cross_backbone/<arch>/<ds>/seed<s>/<LG|NEUTRAL>/.
The head seed equals the backbone seed (matched seeds). Usage:
  python -m src.stage11.head_train --arch DGCNN --dataset Toronto3D --seed 123 --variant LG [--smoke]
Exit codes as src/ugl_net/trainer.py (0 done, 3 interrupted, 4 numerical, 5 failed, 6 locked).
"""
from __future__ import annotations

import argparse
import os
import random
import signal
import sys
import traceback

import numpy as np
import torch

from src.stage11 import caches as C11
from src.stage11.common import (FEATURE_TAP, OUT11, VARIANTS, baseline_ckpt, head_dir, load_json, rel, save_json,
                                sha256_file)


def install(arch, ds, seed):
    """Point the historical trainer's data lookups at this backbone's Stage 11 caches (in-process only)."""
    from src.ugl_net import context_features as cfm
    from src.ugl_net import feature_cache as fcm
    from src.ugl_net import trainer as tmod
    bsha = sha256_file(baseline_ckpt(arch, ds, seed))

    def cached_split(ds_, split, dev, pool="all", with_counts=False, max_rows=None):
        return C11.S11CachedSplit(arch, ds_, seed, split, dev, pool=pool, with_counts=with_counts, max_rows=max_rows)

    tmod.CachedSplit = cached_split
    tmod.load_normalization = lambda ds_: C11.load_normalization(arch, ds_, seed)
    tmod.estimate_bytes = lambda ds_, split, frac=1.0, ctx_dim=70: C11.estimate_bytes(arch, ds_, seed, split, frac, ctx_dim)
    tmod.checkpoint_sha256 = lambda ds_: bsha
    fcm.cache_dir = lambda ds_, split, root=None: C11.feat_dir(arch, ds_, seed, split)
    cfm.cache_dir = lambda ds_, split, root=None: C11.sem_dir(arch, ds_, seed, split)
    return bsha


def make_run_class():
    from src.ugl_net import trainer as tmod
    from src.ugl_net.cpar.trainer import CPARRun
    from src.stage11.refiner import build_adapted
    from src.utils.common import config_hash, now

    class S11Run(CPARRun):
        def __init__(self, arch, ds, seed, variant, device, smoke=False, rd=None, console=True):
            self.arch, self.variant = arch, variant
            exp = VARIANTS[variant]
            super().__init__(exp, ds, seed, device, smoke=smoke, rd=rd, console=console)
            fman = load_json(C11.feat_dir(arch, ds, seed, "train") / "manifest.json")
            self.native_dim = int(fman["feature_dim"])
            b = self.cfg["backbone"]
            b.update(name=arch, checkpoint=rel(baseline_ckpt(arch, ds, seed)), backbone_seed=int(seed),
                     inference_protocol=fman["extraction"]["protocol"], feature=FEATURE_TAP[arch]["layer"],
                     frozen=True)
            self.cfg["stage11"] = {"arch": arch, "variant": variant, "native_dim": self.native_dim,
                                   "struct_dim": int(self.cfg["model"].get("struct_dim", 128)),
                                   "adapter": "identity" if self.native_dim == 128 else
                                   f"nn.Linear({self.native_dim}, 128) after training-split z-score",
                                   "head_seed_equals_backbone_seed": True,
                                   "cache_root": rel(C11.cache_root(arch, ds, seed))}
            self.chash = config_hash({k: v for k, v in self.cfg.items() if k != "smoke"})

        def builder(self):
            sch, seed, D = self.schema, self.seed, None
            from src.ugl_net.cpar.prior_bank import to_tensor
            prior = to_tensor(self.bank)
            D = self.native_dim

            def build(num_classes, ctx_dim, mcfg):
                if ctx_dim != sch["n_columns"]:
                    raise RuntimeError(f"context dim {ctx_dim} != schema {sch['n_columns']}")
                return build_adapted(num_classes, ctx_dim, mcfg, sch["column_group"], sch["n_groups"], prior, seed, D)
            return build

        def save_ckpt(self, name, full=True):
            ck = {"model": self.model.state_dict(), "experiment": self.exp, "dataset": self.ds, "seed": self.seed,
                  "config": self.cfg, "config_hash": self.chash, "ctx_dim": self.ctx_dim,
                  "backbone": {"name": self.arch, "checkpoint": self.cfg["backbone"]["checkpoint"],
                               "sha256": self.cfg["backbone"]["checkpoint_sha256"], "stored_in_checkpoint": False},
                  "normalization_sha256": self.norm["sha256"], "epoch": self.ctrl.s["epoch"], "saved_at": now()}
            if full:
                ck.update(optimizer=self.opt.state_dict(), controller=self.ctrl.state_dict(), updates=self.updates,
                          train_seconds=self.train_seconds, history=self.history,
                          rng={"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                               "python": random.getstate(),
                               "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None})
            p = self.rd / "checkpoints" / name
            tmp = p.with_suffix(".tmp")
            torch.save(ck, tmp)
            os.replace(tmp, p)

        def final_evaluation(self, e0_miou, e0_oa):
            super().final_evaluation(e0_miou, e0_oa)
            # the historical efficiency file counts PointNet++ parameters as the backbone: correct it
            p = self.rd / "evaluation/efficiency_metrics.json"
            eff = load_json(p)
            from src.stage11.backbones import torch_load
            ck = torch_load(baseline_ckpt(self.arch, self.ds, self.seed))
            nb = int(sum(v.numel() for k, v in ck["model"].items() if v.dtype.is_floating_point
                         and not k.endswith(("running_mean", "running_var"))))
            eff["parameters"]["backbone_frozen"] = nb
            eff["parameters"]["backbone_name"] = self.arch
            eff["parameters"]["total"] = nb + eff["parameters"]["refinement_trainable"]
            eff["parameters"]["adapter"] = self.model.adapter_parameters()
            eff["stage11_note"] = "backbone parameter count corrected to the real frozen backbone (floating tensors " \
                                  "of its state_dict excluding BatchNorm running statistics)"
            save_json(p, eff)

    return S11Run


def run(arch, ds, seed, variant, device="cuda", smoke=False):
    from src.ugl_net import trainer as tmod
    install(arch, ds, seed)
    S11Run = make_run_class()
    rd = (OUT11 / "_smoke" / "cross_backbone" / arch / ds / f"seed{seed}" / variant) if smoke else \
        head_dir(arch, ds, seed, variant)
    r = S11Run(arch, ds, seed, variant, device, smoke=smoke, rd=rd)
    res = r.execute()
    if hasattr(r, "model"):
        m = r.model
        save_json(r.rd / "stage11_manifest.json", {
            "arch": arch, "dataset": ds, "seed": seed, "variant": variant, "experiment_config": VARIANTS[variant],
            "native_dim": r.native_dim, "adapter_parameters": m.adapter_parameters(),
            "trainable_parameters": sum(p.numel() for p in m.trainable_parameters()),
            "modulator_parameters": sum(p.numel() for p in m.modulator.parameters()),
            "bank_kind": r.bank["kind"], "bank_content_sha256": r.bank["content_sha256"],
            "backbone_checkpoint_sha256": r.cfg["backbone"]["checkpoint_sha256"], "config_hash": r.chash,
            "result": res, "data_device_note": "see training.log", "smoke": smoke})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    from src.ugl_net import trainer as tmod
    signal.signal(signal.SIGTERM, tmod._on_signal)
    signal.signal(signal.SIGINT, tmod._on_signal)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        res = run(a.arch, a.dataset, a.seed, a.variant, dev, a.smoke)
    except tmod.RunLocked as e:
        print(f"LOCKED: {e}", flush=True)
        sys.exit(tmod.EXIT_LOCKED)
    except Exception:
        print(traceback.format_exc(), flush=True)
        sys.exit(tmod.EXIT_FAILED)
    print(f"RESULT {res}", flush=True)
    sys.exit({"COMPLETED": 0, "ALREADY_COMPLETE": 0, "INTERRUPTED_RESUMABLE": tmod.EXIT_INTERRUPTED,
              "NUMERICAL_FAILURE": tmod.EXIT_NUMERICAL}.get(res, tmod.EXIT_FAILED))


if __name__ == "__main__":
    main()
