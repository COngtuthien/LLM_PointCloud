"""Stage 07 Revised trainer: runs the UNCHANGED historical E2 trainer (src/ugl_net/trainer.Run: data, sampler, loss,
optimizer, scheduler, bf16, clipping, validation, checkpoint selection, final evaluation) with ONE substitution — the
refiner is the CPARRefiner (E2 + pair-aware group modulation with the variant's frozen prior bank).

Run directories: outputs/ugl_net/<E3_CPAR|E4_Rule|E4_LG_CPAR>/<ds>/seed<s>/ (historical layout).
Usage: python -m src.ugl_net.cpar.trainer --exp E3_CPAR --dataset Toronto3D --seed 42 [--smoke]
Exit codes as src/ugl_net/trainer.py (0 done, 3 interrupted/resumable, 4 numerical, 5 failed, 6 locked).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import signal
import sys
import traceback
from pathlib import Path

import torch

from src.ugl_net import trainer as tmod
from src.ugl_net.common import OUT, PROJECT_ROOT, class_names, load_json, run_dir, save_json, sha256_file, state_hash
from src.ugl_net.cpar import feature_groups as fgm
from src.ugl_net.cpar.model import build_cpar
from src.ugl_net.cpar.prior_bank import load_bank, to_tensor
from src.utils.common import config_hash, now

EXPERIMENTS = ["E3_CPAR", "E4_Rule", "E4_LG_CPAR"]
VARIANT_BANK = {"E3_CPAR": "neutral", "E4_Rule": "rule", "E4_LG_CPAR": "llm"}
KNOW = OUT / "cpar_knowledge"
CODE_FILES = ["src/ugl_net/cpar/feature_groups.py", "src/ugl_net/cpar/prior_bank.py", "src/ugl_net/cpar/modulation.py",
              "src/ugl_net/cpar/model.py", "src/ugl_net/cpar/trainer.py", "configs/ugl_net/E3_CPAR.yaml",
              "configs/ugl_net/E4_Rule.yaml", "configs/ugl_net/E4_LG_CPAR.yaml"]


def bank_path(kind, ds):
    return KNOW / kind / f"{ds}_bank.json"


def group_schema_path(ds):
    return KNOW / "manifests" / f"feature_groups_{ds}.json"


def cpar_code_hash():
    h = hashlib.sha256()
    for f in CODE_FILES:
        p = PROJECT_ROOT / f
        h.update(f.encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n") if p.exists() else b"<missing>")
    return h.hexdigest()[:16]


def load_variant_inputs(exp, ds):
    sch = load_json(group_schema_path(ds))
    if sch is None:
        raise RuntimeError(f"frozen feature-group schema missing for {ds}")
    b = load_bank(bank_path(VARIANT_BANK[exp], ds))
    if b["classes"] != class_names(ds) or b["group_ids"] != sch["group_ids"]:
        raise RuntimeError("bank / schema / taxonomy mismatch")
    return sch, b


class CPARRun(tmod.Run):
    def __init__(self, exp, ds, seed, device, smoke=False, rd=None, console=True, stop_after_epoch=None):
        if exp not in EXPERIMENTS:
            raise ValueError(exp)
        super().__init__(exp, ds, seed, device, smoke=smoke, rd=rd, console=console, stop_after_epoch=stop_after_epoch)
        sch, b = load_variant_inputs(exp, ds)
        if b["kind"] != self.cfg["cpar"]["prior_bank"]:
            raise RuntimeError("config prior_bank differs from the variant bank")
        self.schema, self.bank = sch, b
        self.cfg["cpar"].update(bank_file=str(bank_path(b["kind"], ds).relative_to(PROJECT_ROOT)),
                                bank_content_sha256=b["content_sha256"], feature_group_schema_sha256=sch["schema_sha256"],
                                code_hash=cpar_code_hash())
        self.cfg["model"]["cpar"] = dict(self.cfg["cpar"])
        self.chash = config_hash({k: v for k, v in self.cfg.items() if k != "smoke"})

    def builder(self):
        sch, prior, seed = self.schema, to_tensor(self.bank), self.seed

        def build(num_classes, ctx_dim, mcfg):
            if ctx_dim != sch["n_columns"]:
                raise RuntimeError(f"context dim {ctx_dim} != schema {sch['n_columns']}")
            return build_cpar(num_classes, ctx_dim, mcfg, sch["column_group"], sch["n_groups"], prior, seed)
        return build

    def execute(self):
        exp = self.exp
        orig = (tmod.build_refiner, tmod.setting_name)
        tmod.build_refiner = self.builder()
        tmod.setting_name = lambda e, s: (f"{exp}_nogate_all" if s == "all" else f"{exp}_budget_{s:.2f}")
        try:
            res = super().execute()
        finally:
            tmod.build_refiner, tmod.setting_name = orig
        if hasattr(self, "model"):
            self.write_cpar_manifest()
        return res

    def write_cpar_manifest(self):
        m = self.model
        ip = self.rd / "checkpoints/initial.pth"
        ick = torch.load(ip, map_location="cpu", weights_only=False)  # own checkpoint
        init = ick["model"]
        common = {k: v for k, v in init.items() if not k.startswith(("modulator.", "column_group", "pair_prior"))}
        modu = {k: v for k, v in init.items() if k.startswith("modulator.")}
        out = {"run": tmod.run_name(self.exp, self.ds, self.seed), "variant": self.exp, "prior_bank": self.bank["kind"],
               "bank_content_sha256": self.bank["content_sha256"], "bank_file_sha256": sha256_file(bank_path(self.bank["kind"], self.ds)),
               "feature_group_schema_sha256": self.schema["schema_sha256"],
               "initial_common_state_sha256": state_hash(common), "initial_modulator_state_sha256": state_hash(modu),
               "initial_common_trainable_sha256": state_hash({k: v for k, v in common.items()
                                                              if not k.endswith(("_mean", "_std"))}),
               "trainable_parameters": sum(p.numel() for p in m.trainable_parameters()),
               "total_parameters_refiner": sum(p.numel() for p in m.parameters()),
               "modulator_parameters": sum(p.numel() for p in m.modulator.parameters()),
               "prior_buffer_shape": list(m.pair_prior.shape), "prior_buffer_bytes": m.pair_prior.numel() * 4,
               "backbone_checkpoint_sha256": self.cfg["backbone"]["checkpoint_sha256"],
               "cpar_code_hash": self.cfg["cpar"]["code_hash"], "config_hash": self.chash, "created": now()}
        e2 = run_dir("E2", self.ds, self.seed) / "checkpoints/initial.pth"
        if e2.exists() and not self.smoke:
            e2s = torch.load(e2, map_location="cpu", weights_only=False)["model"]  # project's own checkpoint
            same = set(e2s) == set(common) and all(torch.equal(e2s[k].cpu(), common[k].cpu()) for k in common)
            out["common_init_equals_historical_E2_initial"] = bool(same)
        save_json(self.rd / "cpar_manifest.json", out)


def run(exp, ds, seed, device="cuda", smoke=False, stop_after_epoch=None):
    rd = (OUT / "_smoke" / exp / ds / f"seed{seed}") if smoke else None
    r = CPARRun(exp, ds, seed, device, smoke=smoke, rd=rd, stop_after_epoch=stop_after_epoch)
    return r.execute(), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=EXPERIMENTS)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stop-after-epoch", type=int, default=None)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, tmod._on_signal)
    signal.signal(signal.SIGINT, tmod._on_signal)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        res, _ = run(a.exp, a.dataset, a.seed, dev, a.smoke, a.stop_after_epoch)
    except tmod.RunLocked as e:
        print(f"LOCKED: {e}", flush=True)
        sys.exit(tmod.EXIT_LOCKED)
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        rdir = (OUT / "_smoke" / a.exp / a.dataset / f"seed{a.seed}") if a.smoke else run_dir(a.exp, a.dataset, a.seed)
        st = load_json(Path(rdir) / "status.json", {})
        st.update(status="FAILED", error=tb[-4000:], heartbeat=now())
        save_json(Path(rdir) / "status.json", st)
        sys.exit(tmod.EXIT_FAILED)
    print(f"RESULT {res}", flush=True)
    sys.exit({"COMPLETED": 0, "ALREADY_COMPLETE": 0, "INTERRUPTED_RESUMABLE": tmod.EXIT_INTERRUPTED,
              "NUMERICAL_FAILURE": tmod.EXIT_NUMERICAL}.get(res, tmod.EXIT_FAILED))


if __name__ == "__main__":
    main()
