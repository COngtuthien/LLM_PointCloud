"""Stage 12 head training = the Stage 11C trainer (historical LG-CPAR trainer on per-seed caches) with ONE ablated
component or coefficient. Data, pool (10 % most uncertain), sampler, loss, class weights, AdamW, cosine horizon 200,
bf16, clipping, selection (validation mIoU, 5 % budget, threshold 0.5) are inherited unchanged. Stopping rule: the
adaptive rule of configs/ugl_net/common.yaml (min 50, max 100, extension to 200, patience 20, min_delta 0.001). The
reused heads ran with a 50-epoch cap; all but one had already met this rule at epoch 50, so the rules coincide for them;
the exception (A1, Paris-Lille-3D, seed 123, counter 17) is continued here from a COPY of its epoch-50 last.pth.

  python -m src.stage12.train --config A2 --dataset Toronto3D --seed 42 [--smoke]
Exit codes as src/ugl_net/trainer.py (0 done, 3 interrupted/resumable, 4 numerical, 5 failed, 6 locked).
"""
from __future__ import annotations

import argparse
import math
import shutil
import signal
import sys
import traceback

import torch
import yaml

from src.stage12.common import (A1_EXTENSION, ARCH, CONFIGS, PROJECT_ROOT, SHUFFLE_SEED, head_dir12, load_json,
                                needs_training, now, save_json, sha256_file, stage11_head, state_hash)


def adaptive_training_cfg():
    t = yaml.safe_load((PROJECT_ROOT / "configs/ugl_net/common.yaml").read_text())["training"]
    return {k: t[k] for k in ("min_epochs", "initial_max_epochs", "absolute_max_epochs", "early_stopping", "extension")}


def make_run_class():
    from src.stage11.head_train import make_run_class as base_class
    from src.stage12.model import build_ablated
    from src.ugl_net import trainer as tmod
    from src.ugl_net.cpar.prior_bank import shuffled, to_tensor
    from src.utils.common import config_hash

    class S12Run(base_class()):
        def __init__(self, cid, ds, seed, device, smoke=False, console=True):
            d = CONFIGS[cid]
            self.cid, self.d = cid, d
            super().__init__(ARCH, ds, seed, "NEUTRAL" if d["bank"] == "neutral" else "LG", device, smoke=smoke,
                             rd=head_dir12(cid, ds, seed, smoke), console=console)
            if d["bank"] == "llm_shuffled":
                self.bank = shuffled(self.bank, SHUFFLE_SEED)
            for c in (self.cfg["cpar"], self.cfg["model"]["cpar"]):
                c.update(prior_coef=d["gamma"], learned_coef=d["alpha"], prior_bank=self.bank["kind"],
                         bank_content_sha256=self.bank["content_sha256"])
            if not smoke:
                self.cfg["training"].update(adaptive_training_cfg())
            self.cfg["stage12"] = {"config_id": cid, "label": d["label"], "alpha": d["alpha"], "gamma": d["gamma"],
                                   "context": d["context"], "bank": d["bank"], "bank_meta": self.bank["meta"]}
            self.chash = config_hash({k: v for k, v in self.cfg.items() if k != "smoke"})

        def builder(self):
            sch, d, prior, seed = self.schema, self.d, to_tensor(self.bank), self.seed

            def build(num_classes, ctx_dim, mcfg):
                if ctx_dim != sch["n_columns"]:
                    raise RuntimeError("context dimension differs from the frozen schema")
                return build_ablated(num_classes, sch["column_names"], mcfg, sch["column_group"], sch["n_groups"],
                                     prior, seed, d["context"], d["alpha"], d["gamma"])
            return build

        def status(self, status, **kw):
            super().status(status, config_id=self.cid, **kw)

        def write_cpar_manifest(self):
            m = self.model
            ini = torch.load(self.rd / "checkpoints/initial.pth", map_location="cpu", weights_only=False)["model"]  # own
            mod = getattr(m, "modulator", None)
            save_json(self.rd / "stage12_manifest.json", {
                "config_id": self.cid, **self.cfg["stage12"], "dataset": self.ds, "seed": self.seed,
                "bank_kind": self.bank["kind"], "bank_content_sha256": self.bank["content_sha256"],
                "trainable_parameters": sum(p.numel() for p in m.trainable_parameters()),
                "total_parameters_refiner": sum(p.numel() for p in m.parameters()),
                "modulator_parameters": 0 if mod is None else sum(p.numel() for p in mod.parameters()),
                "context_input_columns": 0 if self.d["context"] == "none" else int(len(m.ctx_keep)),
                "initial_trainable_sha256": state_hash({k: v for k, v in ini.items() if not k.endswith(("_mean", "_std"))}),
                "backbone_checkpoint_sha256": self.cfg["backbone"]["checkpoint_sha256"], "config_hash": self.chash,
                "smoke": self.smoke, "created": now()})

    return S12Run


def seed_extension(run):
    """Continue the 50-epoch-capped historical run under the adaptive rule: replay its scores through the Stage 12
    controller and write a new last.pth (copy) in the Stage 12 directory. The source directory is only read."""
    from src.ugl_net.early_stopping import EarlyStopController
    dst = run.rd / "checkpoints"
    if (dst / "last.pth").exists():
        return
    src = stage11_head(run.ds, run.seed, "NEUTRAL") / "checkpoints"
    ck = torch.load(src / "last.pth", map_location="cpu", weights_only=False)  # own checkpoint
    c = EarlyStopController.from_config(run.cfg["training"])
    for ep, s in enumerate(ck["controller"]["state"]["scores"], 1):
        c.update(ep, s, numerically_ok=math.isfinite(s))
    if c.finished:
        raise RuntimeError("the source run already satisfies the stopping rule; nothing to extend")
    ck["controller"] = c.state_dict()
    ck["config"], ck["config_hash"] = run.cfg, run.chash
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "best.pth", dst / "best.pth")
    best = torch.load(dst / "best.pth", map_location="cpu", weights_only=False)
    best["config"], best["config_hash"] = run.cfg, run.chash
    torch.save(best, dst / "best.pth")
    save_json(run.rd / "extension_source.json", {"source": str(src.relative_to(PROJECT_ROOT)), "epoch": ck["epoch"],
                                                 "last_sha256": sha256_file(src / "last.pth"),
                                                 "best_sha256": sha256_file(src / "best.pth"), "created": now()})
    torch.save(ck, dst / "last.tmp")
    (dst / "last.tmp").replace(dst / "last.pth")


def run(cid, ds, seed, device="cuda", smoke=False):
    from src.stage11.head_train import install
    from src.stage12.cache import use_stage12_caches
    use_stage12_caches()
    if not smoke and not needs_training(cid, ds, seed):
        raise ValueError(f"{cid}/{ds}/{seed} is reused or inference-only")
    install(ARCH, ds, seed)
    r = make_run_class()(cid, ds, seed, device, smoke=smoke)
    if cid == "A1" and not smoke and (ds, seed) == A1_EXTENSION:
        seed_extension(r)
    return r.execute()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    from src.ugl_net import trainer as tmod
    signal.signal(signal.SIGTERM, tmod._on_signal)
    signal.signal(signal.SIGINT, tmod._on_signal)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        res = run(a.config, a.dataset, a.seed, "cuda" if torch.cuda.is_available() else "cpu", a.smoke)
    except tmod.RunLocked as e:
        print(f"LOCKED: {e}", flush=True)
        sys.exit(tmod.EXIT_LOCKED)
    except torch.cuda.OutOfMemoryError:
        traceback.print_exc()
        sys.exit(75)
    except Exception:
        traceback.print_exc()
        sys.exit(tmod.EXIT_FAILED)
    print(f"RESULT {res}", flush=True)
    sys.exit({"COMPLETED": 0, "ALREADY_COMPLETE": 0, "INTERRUPTED_RESUMABLE": tmod.EXIT_INTERRUPTED,
              "NUMERICAL_FAILURE": tmod.EXIT_NUMERICAL}.get(res, tmod.EXIT_FAILED))


if __name__ == "__main__":
    main()
