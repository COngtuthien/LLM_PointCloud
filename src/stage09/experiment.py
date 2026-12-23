"""Stage 09 experiment engine: the previous-work `Experiment` (src/training/trainer.py, unchanged) with the
model-specific parts of PTv3 / LitePT.

Reused unchanged from the previous baselines: data (SplitCloud / TrainPatches / CoveragePatches),
augmentation, class-weighted cross-entropy (ignore 255), training loop `fit` (validation every epoch,
min 50 / max 100 epochs, validation-only extension to 200, early stopping patience 20 / min_delta 0.001,
best checkpoint = max validation mIoU), coverage inference `infer`, metrics `evaluate_sub` /
`full_resolution_eval` and the output layout.

Stage 09 specific (documented in results/stage09/IMPLEMENTATION_REPORT.md):
  * model registry src.stage09.models; collate `collate_sparse` (per-patch voxelization);
  * AdamW with the official parameter groups (parameters whose name contains "block" at 0.1 x lr) and a
    per-epoch version of the official OneCycle schedule (cosine warm-up 4 %, cosine decay, div 10 / 100);
  * fp16 autocast + GradScaler (official AMP mode of Pointcept / LitePT; spconv computes in fp16 under
    autocast); steps whose scaled gradients overflow are skipped by GradScaler, as in Pointcept;
  * checkpoints: best.pth, last.pth (resumable, atomic), final.pth, epoch_XXX.pth every 50 epochs;
    GradScaler state included;
  * final evaluation = development validation only (no held-out data is loaded anywhere in Stage 09).
"""
from __future__ import annotations

import functools
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.datasets.dataset_info import DATASETS, IGNORE
from src.datasets.patch_dataset import load_class_weights
from src.stage09.data import collate_sparse
from src.stage09.models import build_s09_model, count_parameters
from src.training.trainer import Experiment, lr_at, to_device
from src.utils.common import (PROJECT_ROOT, apply_overrides, atomic_write_json, atomic_write_text, config_hash,
                              deep_update, environment_info, load_yaml, now, set_seed)

S09_OUT = PROJECT_ROOT / "outputs/stage09"
RUNS = ("ptv3_toronto", "ptv3_paris", "litept_toronto", "litept_paris")
MAX_CONSECUTIVE_NONFINITE = 20


def load_s09_config(run: str, overrides=None) -> dict:
    cfg = load_yaml(PROJECT_ROOT / "configs/default.yaml")
    for k in ("models", "queue_order", "datasets"):
        cfg.pop(k, None)
    cfg = deep_update(cfg, load_yaml(PROJECT_ROOT / f"configs/stage09/{run}.yaml"))
    cfg["export"] = {"splits": ["validation"]}
    cfg["stage"] = "stage09"
    return apply_overrides(cfg, overrides)


def lr_s09(epoch: int, ocfg: dict, scfg: dict) -> float:
    """Per-epoch OneCycle (anneal_strategy='cos'): cosine warm-up from lr/div_factor to lr over pct_start*t_max
    epochs, cosine decay to lr/(div_factor*final_div_factor) at t_max, constant afterwards (continuity if the
    validation-only epoch extension to 200 is triggered)."""
    if scfg["name"] != "onecycle_epoch":
        return lr_at(epoch, ocfg, scfg)
    base, T = ocfg["lr"], scfg["t_max"]
    warm = scfg["pct_start"] * T
    init = base / scfg["div_factor"]
    mn = init / scfg["final_div_factor"]

    def cos_anneal(a, b, pct):
        return b + (a - b) / 2.0 * (math.cos(math.pi * pct) + 1)

    e = min(epoch, T)
    if e < warm:
        return cos_anneal(init, base, e / warm)
    return cos_anneal(base, mn, (e - warm) / max(T - warm, 1e-9))


class Stage09Experiment(Experiment):
    def __init__(self, cfg, exp_dir, device="cuda", smoke=False, log_to_console=True):  # noqa: super not called
        self.dataset, self.model_name, self.cfg = cfg["dataset"], cfg["model"], cfg
        self.run_name = cfg.get("run_name", f"{cfg['model']}_{cfg['dataset']}")
        self.mcfg, self.tcfg = cfg["model_cfg"], cfg["train"]
        self.exp_dir = Path(exp_dir)
        self.smoke = smoke
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.class_names = DATASETS[self.dataset]["class_names"]
        self.C = len(self.class_names)
        self.kind = "sparse"
        for d in ("checkpoints", "metrics", "predictions/validation"):
            (self.exp_dir / d).mkdir(parents=True, exist_ok=True)
        self.log = logging.getLogger(f"s09.{self.run_name}.{id(self)}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        fh = logging.FileHandler(self.exp_dir / "training.log")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.log.addHandler(fh)
        if log_to_console:
            sh = logging.StreamHandler(sys.stdout)
            sh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            self.log.addHandler(sh)
        set_seed(cfg["seed"])
        self.model = build_s09_model(self.model_name, self.C, self.mcfg).to(self.device)
        self.n_params = count_parameters(self.model)
        self.n_params_total = count_parameters(self.model, trainable_only=False)
        self.class_weights = torch.tensor(load_class_weights(self.dataset), dtype=torch.float32, device=self.device)
        amp = self.mcfg.get("amp", "fp16")
        self.amp = amp in ("fp16", "bf16") and self.device.type == "cuda"
        self.amp_dtype = torch.float16 if amp == "fp16" else torch.bfloat16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp and amp == "fp16")
        self.optimizer = self._make_optimizer()
        self.collate = functools.partial(collate_sparse, cfg=self.mcfg["pipeline"])
        self.state = {"epoch": 0, "best_score": -1.0, "best_epoch": -1, "since_improve": 0,
                      "patience_ref": -1.0, "max_epochs": self.tcfg["max_epochs"], "extended": False,
                      "training_finished": False, "stop_reason": None, "history": [],
                      "optimizer_updates": 0, "train_seconds": 0.0, "adjustments": [],
                      "amp_skipped_steps": 0, "nonfinite_loss_batches": 0, "resumes": []}
        self._clouds, self._coverage = {}, {}

    # ------------------------------------------------------------------ setup
    def _make_optimizer(self):
        o = self.mcfg["optimizer"]
        if o["name"] != "adamw":
            return super()._make_optimizer()
        kw = o.get("block_keyword", "block")
        scale = o.get("block_lr_scale", 0.1)
        blk = [p for n, p in self.model.named_parameters() if p.requires_grad and kw in n]
        rest = [p for n, p in self.model.named_parameters() if p.requires_grad and kw not in n]
        groups = [{"params": rest, "lr": o["lr"], "lr_scale": 1.0},
                  {"params": blk, "lr": o["lr"] * scale, "lr_scale": scale}]
        return torch.optim.AdamW(groups, lr=o["lr"], weight_decay=o.get("weight_decay", 0.0))

    def write_static_artifacts(self):
        atomic_write_text(self.exp_dir / "config.yaml", yaml.safe_dump(self.cfg, sort_keys=False))
        atomic_write_text(self.exp_dir / "model_architecture.txt", str(self.model))
        summ = {"stage": "stage09", "run_name": self.run_name, "experiment": self.cfg.get("experiment"),
                "model": self.model_name, "dataset": self.dataset, "seed": self.cfg["seed"],
                "trainable_parameters": self.n_params, "total_parameters": self.n_params_total,
                "implementation_class": self.cfg.get("implementation_class"),
                "input_pipeline": self.kind, "input_features": "XYZ relative to patch centre (in_channels=3)",
                "num_classes": self.C, "class_names": self.class_names, "ignore_label": IGNORE,
                "patch": self.mcfg["patch"], "grid_size_m": self.mcfg["pipeline"]["grid_size"],
                "amp": self.mcfg.get("amp", "fp16"),
                "per_module_parameters": {n: sum(p.numel() for p in m.parameters())
                                          for n, m in self.model.backbone.named_children()},
                "seg_head_parameters": sum(p.numel() for p in self.model.seg_head.parameters()),
                "config_hash": config_hash(self.cfg)}
        atomic_write_json(self.exp_dir / "model_summary.json", summ)
        env = environment_info()
        for mod in ("spconv", "torch_scatter", "addict", "cumm"):
            try:
                env[mod] = __import__(mod).__version__
            except Exception as e:  # pragma: no cover
                env[mod] = f"unavailable: {e}"
        env["sdpa_flash_enabled"] = bool(torch.backends.cuda.flash_sdp_enabled())
        atomic_write_json(self.exp_dir / "environment.json", env)

    def status(self, status, **kw):
        s = {"status": status, "stage": "stage09", "run_name": self.run_name, "dataset": self.dataset,
             "model": self.model_name, "seed": self.cfg["seed"], "epoch": self.state["epoch"],
             "max_epochs": self.state["max_epochs"], "best_val_mIoU": self.state["best_score"],
             "best_epoch": self.state["best_epoch"], "heartbeat": now(), "pid": os.getpid(),
             "metric_scope": "DEVELOPMENT VALIDATION (sub-resolution coverage inference); no held-out data", **kw}
        h = self.state["history"]
        if h:
            s.update(latest_train_loss=h[-1]["train_loss"], latest_val_mIoU=h[-1]["val_mIoU"],
                     latest_val_OA=h[-1]["val_OA"], latest_epoch_seconds=h[-1]["epoch_seconds"],
                     peak_gpu_mem_gb=max(r["gpu_peak_mem_gb"] for r in h))
        atomic_write_json(self.exp_dir / "status.json", s)

    # ------------------------------------------------------------------ checkpoints
    def save_checkpoint(self, name):
        ck = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
              "scheduler": {"type": self.mcfg["scheduler"], "next_epoch": self.state["epoch"]},
              "scaler": self.scaler.state_dict(), "state": self.state, "config": self.cfg,
              "config_hash": config_hash(self.cfg),
              "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
                      "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
              "saved_at": now(), "stage": "stage09"}
        cdir = self.exp_dir / "checkpoints"
        path = cdir / name
        tmp = path.with_suffix(".tmp")
        torch.save(ck, tmp)
        os.replace(tmp, path)
        if name == "last.pth":
            ep = self.state["epoch"]
            per = self.mcfg.get("checkpoint", {}).get("periodic_every_epochs", 0)
            extra = []
            if per and ep % per == 0:
                extra.append(cdir / f"epoch_{ep:03d}.pth")
            if self.state["training_finished"]:
                extra.append(cdir / "final.pth")
            for dst in extra:  # hard link to the just-written file (atomic, no extra space)
                t2 = dst.with_suffix(".lnk")
                if t2.exists():
                    t2.unlink()
                os.link(path, t2)
                os.replace(t2, dst)

    def load_checkpoint(self, name, restore_training=True):
        ck = super().load_checkpoint(name, restore_training=restore_training)
        if restore_training and ck.get("scaler") is not None:
            self.scaler.load_state_dict(ck["scaler"])
        for k, v in (("amp_skipped_steps", 0), ("nonfinite_loss_batches", 0), ("resumes", [])):
            self.state.setdefault(k, v)
        if restore_training:
            self.state["resumes"].append({"time": now(), "from": name, "epoch": self.state["epoch"]})
        return ck

    # ------------------------------------------------------------------ training
    def forward(self, batch):
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp):
            out = self.model(batch)
        return out.float().reshape(-1, self.C)

    def train_epoch(self, epoch):
        self.model.train()
        steps = self.mcfg["steps_per_epoch"]
        accum = self.mcfg.get("accum_steps", 1)
        lr = lr_s09(epoch, self.mcfg["optimizer"], self.mcfg["scheduler"])
        for g in self.optimizer.param_groups:
            g["lr"] = lr * g.get("lr_scale", 1.0)
        loader = self.train_loader(steps * accum)
        tot_loss, n_loss, correct, valid = 0.0, 0, 0, 0
        skipped0 = self.state["amp_skipped_steps"]
        consecutive_bad = 0
        t0 = time.time()
        self.optimizer.zero_grad(set_to_none=True)
        hb = self.tcfg.get("heartbeat_every_steps", 25)
        for i, batch in enumerate(loader):
            batch = to_device(batch, self.device)
            logits = self.forward(batch)
            labels = batch["labels"].reshape(-1)
            loss = self.loss_fn(logits, labels)
            if not torch.isfinite(loss):
                # fp16 forward overflow: skip this micro-batch (no backward), as an overflowing GradScaler step
                consecutive_bad += 1
                self.state["nonfinite_loss_batches"] += 1
                self.log.warning("non-finite loss at epoch %d step %d (skipped; %d consecutive)", epoch + 1, i,
                                 consecutive_bad)
                if consecutive_bad >= MAX_CONSECUTIVE_NONFINITE:
                    raise FloatingPointError(f"{consecutive_bad} consecutive non-finite losses at epoch {epoch + 1}")
                self.optimizer.zero_grad(set_to_none=True)
                continue
            consecutive_bad = 0
            self.scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0:
                self.scaler.unscale_(self.optimizer)
                if self.tcfg.get("grad_clip_norm"):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tcfg["grad_clip_norm"])
                scale_before = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.scaler.is_enabled() and self.scaler.get_scale() < scale_before:
                    self.state["amp_skipped_steps"] += 1
                else:
                    self.state["optimizer_updates"] += 1
                self.optimizer.zero_grad(set_to_none=True)
            tot_loss += float(loss)
            n_loss += 1
            m = labels != IGNORE
            correct += int((logits.argmax(1)[m] == labels[m]).sum())
            valid += int(m.sum())
            if (i + 1) % hb == 0:
                self.status("RUNNING", phase="train", step=i + 1, steps=steps * accum,
                            running_train_loss=tot_loss / max(n_loss, 1), lr=lr)
        skipped = self.state["amp_skipped_steps"] - skipped0
        if skipped:
            self.log.info("epoch %d: %d optimizer steps skipped by GradScaler (overflow); scale %.0f", epoch + 1,
                          skipped, self.scaler.get_scale())
        return {"train_loss": tot_loss / max(n_loss, 1), "train_acc": correct / max(valid, 1), "lr": lr,
                "train_seconds": time.time() - t0, "train_points": valid}

    # ------------------------------------------------------------------ final development-validation evaluation
    def final_evaluation(self, export_splits=("validation",)):
        assert set(export_splits) <= {"validation"}, "Stage 09 evaluates development validation only"
        self.check_hdd()
        self.status("EVALUATING", phase="final_validation")
        ck = self.load_checkpoint("best.pth", restore_training=False)
        best_epoch = ck["state"]["best_epoch"]
        self.log.info("final development-validation evaluation with best.pth (epoch %d, val mIoU %.4f)", best_epoch,
                      ck["state"]["best_score"])
        res = {"stage": "stage09", "metric_scope": "DEVELOPMENT VALIDATION", "checkpoint": "best.pth",
               "best_epoch": best_epoch,
               "selection": "max validation mIoU (sub-resolution, per-epoch coverage inference)"}
        lv, lat = self.infer("validation", measure_latency=True)
        vm_sub, cm_sub = self.evaluate_sub("validation", lv)
        vm_full, cm_full = self.full_resolution_eval("validation", lv)
        res.update(validation_subsampled=vm_sub, validation_full_resolution=vm_full, inference_latency=lat)
        self._write_metric_files("", vm_full, cm_full)
        self._write_metric_files("validation_subsampled_", vm_sub, cm_sub)
        if "validation" in export_splits:
            self.export_predictions("validation", lv, self.exp_dir / "predictions/validation")
        del lv
        atomic_write_json(self.exp_dir / "metrics/validation_metrics.json", res)
        self.write_summary(res)
        return res

    def write_summary(self, val, held=None):
        s, h = self.state, self.state["history"]
        vf = val["validation_full_resolution"]
        lines = [f"# Stage 09 — {self.cfg.get('experiment')} ({self.model_name}) on {self.dataset} (seed {self.cfg['seed']})",
                 "", "All metrics: DEVELOPMENT VALIDATION (validation part of the training pool). "
                     "No held-out or test data was used.", "",
                 f"- Parameters: {self.n_params:,} trainable / {self.n_params_total:,} total",
                 f"- Epochs trained: {s['epoch']} (max {s['max_epochs']}, extended={s['extended']}); "
                 f"stop reason: {s['stop_reason']}",
                 f"- Best epoch (val mIoU, subsampled): {s['best_epoch']} ({s['best_score']:.4f})",
                 f"- Optimizer updates: {s['optimizer_updates']} (+{s['amp_skipped_steps']} GradScaler-skipped); "
                 f"steps/epoch {self.mcfg['steps_per_epoch']}, batch {self.mcfg['batch_size']} x accum "
                 f"{self.mcfg.get('accum_steps', 1)}, points/sample {self.mcfg['patch']['N']}",
                 f"- Training wall time: {s['train_seconds'] / 3600:.2f} h; peak GPU memory "
                 f"{max((r['gpu_peak_mem_gb'] for r in h), default=0):.1f} GB",
                 f"- Adjustments: {s['adjustments'] or 'none'}; resumes: {len(s.get('resumes', []))}", "",
                 "| Development validation | OA | mIoU | mAcc | macro-F1 |", "|---|---|---|---|---|"]
        for name, m in (("full resolution", vf), ("0.06 m subsampled", val["validation_subsampled"])):
            lines.append(f"| {name} | {m['OA']:.4f} | {m['mIoU']:.4f} | {m['mAcc']:.4f} | {m['macro_F1']:.4f} |")
        lines += ["", "| Class | Val IoU (full res.) |", "|---|---|"]
        for c in self.class_names:
            a = vf["per_class"][c]["IoU"]
            lines.append(f"| {c} | {'n/a' if a is None else f'{a:.4f}'} |")
        L = val.get("inference_latency")
        if L:
            lines += ["", f"Inference latency: {L['ms_per_batch_mean']:.1f} ms/batch, "
                          f"{L['points_per_second']:.0f} points/s ({L['protocol']})"]
        lines += ["", "Approximate adaptation of the official architecture to the project protocol; single seed; "
                      "not an official benchmark score."]
        atomic_write_text(self.exp_dir / "summary.md", "\n".join(lines) + "\n")
