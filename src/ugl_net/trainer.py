"""Train + evaluate ONE Stage 05 run (E1 or E2, dataset, seed) on cached frozen-backbone features.

Run directory outputs/ugl_net/<exp>/<ds>/seed<seed>/:
  config.yaml, status.json, initialization_manifest.json, training_history.csv, training.log, metrics.json,
  summary.md, checkpoints/{initial,best,last}.pth (refinement modules + normalisation buffers only; the frozen
  backbone is referenced by its sha256), predictions/validation/*, evaluation/*.

Reproducibility: python/numpy/torch/CUDA seeded with the run seed before the refinement modules are built, so
corresponding E1/E2 runs share the identical initial state (hash recorded). Training indices per epoch come from a
CPU torch.Generator seeded with (seed, epoch). Remaining nondeterminism: CUDA atomic adds in embedding/index
backward and bf16 matmul reduction order (cuBLAS) - tiny floating-point differences between reruns are possible.

Usage: python -m src.ugl_net.trainer --exp E1 --dataset Toronto3D --seed 42 [--smoke]
Exit codes: 0 done/complete, 3 interrupted (resumable), 4 numerical failure, 5 failed, 6 locked (duplicate).
"""
from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import logging
import math
import os
import random
import shutil
import signal
import sys
import time
import traceback

import numpy as np
import torch
import yaml

from src.datasets.patch_dataset import load_class_weights
from src.models.ugl_net import build_refiner
from src.ugl_net import feature_cache as fc
from src.ugl_net.common import (BACKBONE, OUT, class_names, load_cfg, load_json, protocol_code_hash, run_dir,
                                run_name, save_json, state_hash)
from src.ugl_net.dataset import CachedSplit, epoch_indices, estimate_bytes, load_normalization
from src.ugl_net.early_stopping import EarlyStopController
from src.ugl_net.evaluation import (FastMIoU, head_auroc, metrics_from_pred, predict_switch_prob,
                                    refinement_metrics, structural_uncertainty, write_cm, write_per_class)
from src.ugl_net.losses import candidate_loss
from src.ugl_net.structural_branch import checkpoint_sha256
from src.ugl_net.uncertainty_gate import BUDGETS, select
from src.utils.common import config_hash, deep_update, environment_info, hdd_ok, now

EXIT_INTERRUPTED, EXIT_NUMERICAL, EXIT_FAILED, EXIT_LOCKED = 3, 4, 5, 6
STOP = {"flag": False}


def _on_signal(signum, _frame):
    STOP["flag"] = True


class RunLocked(RuntimeError):
    pass


class RunLock:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "w")
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RunLocked(f"{self.path} is held by another process")
        self.f.write(str(os.getpid()))
        self.f.flush()
        return self

    def __exit__(self, *a):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def lr_at(epoch: int, sc: dict, base: float) -> float:
    """lr used during (1-based) `epoch`: cosine from base to min_lr over horizon_epochs (= absolute maximum)."""
    t = min(max(epoch - 1, 0), sc["horizon_epochs"])
    return sc["min_lr"] + (base - sc["min_lr"]) * 0.5 * (1 + math.cos(math.pi * t / sc["horizon_epochs"]))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def settings_for(exp):
    """(primary setting, all evaluated settings). 'all' = refinement on every voxel, float = gate budget."""
    if exp == "E1":
        return "all", ["all"] + list(BUDGETS)
    return 0.05, list(BUDGETS) + ["all"]


def setting_name(exp, s):
    if exp == "E1":
        return "E1" if s == "all" else f"E1_gate_{s:.2f}"
    return "E2_nogate_all" if s == "all" else f"E2_budget_{s:.2f}"


def make_logger(path, console=True):
    lg = logging.getLogger(f"ugl.{path}")
    lg.handlers.clear()
    lg.setLevel(logging.INFO)
    lg.propagate = False
    fh = logging.FileHandler(path)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    lg.addHandler(fh)
    if console:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        lg.addHandler(sh)
    return lg


def pick_data_device(cfg, ds, exp, dev, log):
    # UGL_DATA_DEVICE (set by the queue only after a CUDA OOM) changes where cached tensors are stored, not the
    # computation; it is therefore not part of the config hash.
    want = os.environ.get("UGL_DATA_DEVICE") or cfg["training"].get("data_device", "auto")
    if dev.type != "cuda" or want == "cpu":
        return torch.device("cpu")
    if want == "cuda":
        return dev
    frac = 1.0 if exp == "E1" else float(cfg["train_pool"])
    need = estimate_bytes(ds, "train", frac) + estimate_bytes(ds, "validation", 1.0)
    free, _ = torch.cuda.mem_get_info()
    ok = free > need + 4 * 2 ** 30
    log.info("data device: need %.2f GB, GPU free %.2f GB -> %s", need / 2 ** 30, free / 2 ** 30,
             "cuda" if ok else "cpu")
    return dev if ok else torch.device("cpu")


class Run:
    def __init__(self, exp, ds, seed, device, smoke=False, rd=None, console=True, stop_after_epoch=None):
        cfg = load_cfg(exp, ds, seed)
        if smoke:
            cfg = deep_update(cfg, cfg["smoke"])
        cfg["smoke_run"] = bool(smoke)
        cfg["protocol_code_hash"] = protocol_code_hash()
        cfg["backbone"]["checkpoint_sha256"] = checkpoint_sha256(ds)
        self.cfg, self.exp, self.ds, self.seed, self.smoke = cfg, exp, ds, int(seed), smoke
        self.chash = config_hash({k: v for k, v in cfg.items() if k != "smoke"})
        self.rd = rd or run_dir(exp, ds, seed)
        self.dev = torch.device(device)
        self.console = console
        self.stop_after_epoch = stop_after_epoch
        self.names = class_names(ds)
        self.C = len(self.names)
        self.primary, self.settings = settings_for(exp)

    # ------------------------------------------------------------------ status / io
    def status(self, status, **kw):
        c = getattr(self, "ctrl", None)
        s = {"status": status, "run": run_name(self.exp, self.ds, self.seed), "experiment": self.exp,
             "dataset": self.ds, "seed": self.seed, "config_hash": self.chash, "heartbeat": now(), "pid": os.getpid()}
        if c is not None:
            st = c.s
            s.update(epoch=st["epoch"], max_epochs=st["max_epochs"], best_val_mIoU=None if st["best"] == -math.inf
                     else st["best"], best_epoch=st["best_epoch"], early_stopping_counter=st["since_improve"],
                     extended=st["extended"], extension_decided=st["extension_decided"],
                     extension_record=st["extension_record"], stop_reason=st["stop_reason"],
                     current_val_mIoU=st["scores"][-1] if st["scores"] else None)
        s["optimizer_updates"] = getattr(self, "updates", 0)
        s["train_seconds"] = getattr(self, "train_seconds", 0.0)
        if self.dev.type == "cuda":
            s["gpu_mem_allocated_GB"] = torch.cuda.memory_allocated() / 2 ** 30
            s["gpu_peak_mem_GB"] = torch.cuda.max_memory_allocated() / 2 ** 30
        s.update(kw)
        save_json(self.rd / "status.json", s)

    def save_ckpt(self, name, full=True):
        ck = {"model": self.model.state_dict(), "experiment": self.exp, "dataset": self.ds, "seed": self.seed,
              "config": self.cfg, "config_hash": self.chash, "ctx_dim": self.ctx_dim,
              "backbone": {"name": BACKBONE, "checkpoint": self.cfg["backbone"]["checkpoint"].format(dataset=self.ds),
                           "sha256": self.cfg["backbone"]["checkpoint_sha256"], "stored_in_checkpoint": False},
              "normalization_sha256": self.norm["sha256"], "epoch": self.ctrl.s["epoch"], "saved_at": now()}
        if full:
            ck.update(optimizer=self.opt.state_dict(), controller=self.ctrl.state_dict(), updates=self.updates,
                      train_seconds=self.train_seconds, history=self.history,
                      rng={"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
                           "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None})
        p = self.rd / "checkpoints" / name
        tmp = p.with_suffix(".tmp")
        torch.save(ck, tmp)
        os.replace(tmp, p)

    def append_history(self, row):
        p = self.rd / "training_history.csv"
        new = not p.exists()
        with open(p, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def rewrite_history(self):
        p = self.rd / "training_history.csv"
        if p.exists():
            p.unlink()
        for r in self.history:
            self.append_history(r)

    # ------------------------------------------------------------------ main entry
    def execute(self):
        self.rd.mkdir(parents=True, exist_ok=True)
        with RunLock(self.rd.parent / f".{self.rd.name}.lock"):
            return self._execute()

    def _execute(self):
        ok, msg = hdd_ok()
        if not ok:
            raise RuntimeError(f"storage check failed: {msg}")
        st = load_json(self.rd / "status.json", {})
        if (st.get("status") == "COMPLETED" and st.get("config_hash") == self.chash
                and (self.rd / "metrics.json").exists() and (self.rd / "checkpoints/best.pth").exists()):
            return "ALREADY_COMPLETE"
        if st and st.get("config_hash") not in (None, self.chash):
            bk = self.rd.parent / f"_superseded_{self.rd.name}_{time.strftime('%Y%m%d_%H%M%S')}"
            shutil.move(str(self.rd), str(bk))
            self.rd.mkdir(parents=True)
        for d in ("checkpoints", "predictions/validation", "evaluation"):
            (self.rd / d).mkdir(parents=True, exist_ok=True)
        self.log = make_logger(self.rd / "training.log", self.console)
        cfg, t = self.cfg, self.cfg["training"]
        self.log.info("=== %s (smoke=%s) config_hash=%s code_hash=%s", run_name(self.exp, self.ds, self.seed),
                      self.smoke, self.chash, cfg["protocol_code_hash"])
        open(self.rd / "config.yaml", "w").write(yaml.safe_dump(cfg, sort_keys=False))
        if self.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        # ---------------- data
        t0 = time.time()
        self.norm = load_normalization(self.ds)
        ddev = pick_data_device(cfg, self.ds, self.exp, self.dev, self.log)
        pool = "all" if cfg["train_pool"] == "all" else float(cfg["train_pool"])
        self.tr = CachedSplit(self.ds, "train", ddev, pool=pool, max_rows=cfg.get("smoke_max_rows") if self.smoke else None)
        self.va = CachedSplit(self.ds, "validation", ddev, pool="all", with_counts=True)
        self.ctx_dim = self.tr.ctx_dim
        lab = self.tr.labels_np.astype(np.int64)
        top3 = self.tr.top3_np
        in_top2 = (lab == top3[:, 0]) | (lab == top3[:, 1])
        pool_stats = {"pool_voxels": int(self.tr.n), "switch_target_fraction": float((lab == top3[:, 1]).mean()),
                      "keep_target_fraction": float((lab == top3[:, 0]).mean()),
                      "outside_top2_fraction_of_pool": float((~in_top2).mean()),
                      "outside_top2_fraction_of_pool_errors": float((~in_top2).sum() / max((lab != top3[:, 0]).sum(), 1)),
                      "pool_error_rate_voxel": float((lab != top3[:, 0]).mean())}
        self.log.info("train pool %s: %d voxels %s | val %d voxels | data on %s (%.1fs)", pool, self.tr.n, pool_stats,
                      self.va.n, ddev, time.time() - t0)
        self.va_eval = FastMIoU(self.va.W, self.dev)
        off = self.va.offsets_full
        self.va_sel = {b: torch.from_numpy(select(self.va.rank, off, b)).to(self.dev) for b in BUDGETS}
        vt1, vt2 = self.va.top1.to(self.dev), self.va.top2.to(self.dev)
        self.vt1, self.vt2 = vt1, vt2
        e0_miou, e0_oa = self.va_eval(vt1)
        self.log.info("E0 (frozen structural branch, R2) validation: mIoU %.4f OA %.4f", e0_miou, e0_oa)
        cw = torch.tensor(load_class_weights(self.ds), dtype=torch.float32, device=self.dev)
        # ---------------- model / init
        seed_all(self.seed)
        self.model = build_refiner(self.C, self.ctx_dim, cfg["model"]).to(self.dev)
        n = self.norm
        self.model.set_normalization(n["struct_mean"], n["struct_std"], n["ctx_mean"], n["ctx_std"])
        init_hash = state_hash(self.model.state_dict())
        trainable_init_hash = state_hash({k: v for k, v in self.model.state_dict().items()
                                          if not k.endswith(("_mean", "_std"))})
        params = self.model.trainable_parameters()
        o = t["optimizer"]
        self.opt = torch.optim.AdamW(params, lr=o["learning_rate"], weight_decay=o["weight_decay"])
        self.ctrl = EarlyStopController.from_config(t)
        self.updates, self.train_seconds, self.history = 0, 0.0, []
        ip = self.rd / "checkpoints/initial.pth"
        if ip.exists():
            ick = torch.load(ip, map_location="cpu", weights_only=False)  # own checkpoint
            if state_hash(ick["model"]) != init_hash:
                raise RuntimeError("initial state differs from the recorded initial.pth (non-reproducible init)")
        else:
            self.save_ckpt("initial.pth", full=False)
        n_train = sum(p.numel() for p in params)
        save_json(self.rd / "initialization_manifest.json", {
            "run": run_name(self.exp, self.ds, self.seed), "seed": self.seed, "initial_state_sha256": init_hash,
            "initial_trainable_state_sha256": trainable_init_hash,
            "initial_state_note": "identical for E1/E2 of the same dataset and seed (same architecture, seed and "
                                  "normalisation buffers)", "trainable_parameters": n_train,
            "backbone_checkpoint": cfg["backbone"]["checkpoint"].format(dataset=self.ds),
            "backbone_checkpoint_sha256": cfg["backbone"]["checkpoint_sha256"],
            "backbone_trainable_parameters": 0, "normalization_sha256": self.norm["sha256"],
            "feature_cache_hash": load_json(fc.cache_dir(self.ds, "train") / "manifest.json")["inference_config_hash"],
            "sample_stream": "torch.Generator(cpu).manual_seed(seed*1000003+epoch); randint(0, pool_size, "
                             "(steps_per_epoch, batch_size*points_per_sample))",
            "train_pool": cfg["train_pool"], "train_pool_stats": pool_stats,
            "class_weights": cw.tolist(), "optimizer": t["optimizer"], "scheduler": t["scheduler"],
            "selection": cfg["gate"], "context_feature_names": self.tr.feature_names,
            "config_hash": self.chash, "protocol_code_hash": cfg["protocol_code_hash"], "created": now()})
        # ---------------- resume
        lp = self.rd / "checkpoints/last.pth"
        if lp.exists():
            ck = torch.load(lp, map_location=self.dev, weights_only=False)  # own checkpoint
            self.model.load_state_dict(ck["model"])
            self.opt.load_state_dict(ck["optimizer"])
            self.ctrl.load_state_dict(ck["controller"])
            self.updates, self.train_seconds, self.history = ck["updates"], ck["train_seconds"], ck["history"]
            try:
                torch.set_rng_state(ck["rng"]["torch"].cpu())
                np.random.set_state(ck["rng"]["numpy"])
                random.setstate(ck["rng"]["python"])
                if ck["rng"]["cuda"] is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all([x.cpu() for x in ck["rng"]["cuda"]])
            except Exception as e:  # pragma: no cover
                self.log.warning("RNG state not restored: %s", e)
            self.rewrite_history()
            self.log.info("resumed from last.pth at epoch %d (updates %d)", self.ctrl.s["epoch"], self.updates)
        self.status("RUNNING", stage="training", trainable_parameters=n_train)
        # ---------------- training loop
        steps, bp = t["steps_per_epoch"], t["batch_size"] * t["points_per_sample"]
        amp = t.get("mixed_precision") == "bf16" and self.dev.type == "cuda"
        while not self.ctrl.finished:
            ep = self.ctrl.s["epoch"] + 1
            lr = lr_at(ep, t["scheduler"], o["learning_rate"])
            for g in self.opt.param_groups:
                g["lr"] = lr
            self.model.train()
            te = time.time()
            idx_all = epoch_indices(self.seed, ep, self.tr.n, steps, bp)
            lsum = torch.zeros((), device=self.dev)
            nvalid = torch.zeros((), device=self.dev)
            nsw = torch.zeros((), device=self.dev)
            ncorr = torch.zeros((), device=self.dev)
            gsum = torch.zeros((), device=self.dev)
            for step in range(steps):
                idx = idx_all[step].to(self.tr.device, non_blocking=True)
                s, c, t1, t2, lb = (x.to(self.dev, non_blocking=True) for x in self.tr.batch(idx))
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    z = self.model(s, c, t1, t2)
                loss, tgt, valid = candidate_loss(z, lb, t1, t2, cw)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(params, t["gradient_clipping"])
                self.opt.step()
                self.updates += 1
                with torch.no_grad():
                    lsum += loss.detach()
                    gsum += gn.detach()
                    vf = valid.float()
                    nvalid += vf.sum()
                    nsw += (tgt * vf).sum()
                    ncorr += (((z.detach().float() > 0) == (tgt > 0.5)).float() * vf).sum()
                if STOP["flag"]:
                    break
            if STOP["flag"]:
                self.log.warning("interrupt received during epoch %d; partial epoch discarded, resumable from %d",
                                 ep, ep - 1)
                self.updates -= step + 1
                self.status("INTERRUPTED_RESUMABLE", stage="training")
                return "INTERRUPTED_RESUMABLE"
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            ttrain = time.time() - te
            self.train_seconds += ttrain
            train_loss = float(lsum) / steps
            finite = math.isfinite(train_loss)
            # ---- validation
            tv = time.time()
            prob, _ = predict_switch_prob(self.model, self.va, amp=amp)
            sw = prob.to(self.dev) > cfg["decision_threshold"]
            res = {}
            for sname in self.settings:
                m = sw if sname == "all" else (sw & self.va_sel[sname])
                pred = torch.where(m, self.vt2, self.vt1)
                mi, oa = self.va_eval(pred)
                res[sname] = (mi, oa, float(m.float().mean()))
            score = res[self.primary][0]
            tval = time.time() - tv
            ev = self.ctrl.update(ep, score, numerically_ok=finite)
            nv = max(float(nvalid), 1.0)
            row = {"epoch": ep, "lr": lr, "train_loss": train_loss, "train_valid_fraction": nv / (steps * bp),
                   "train_switch_target_fraction": float(nsw) / nv, "train_decision_acc": float(ncorr) / nv,
                   "grad_norm_mean": float(gsum) / steps, "val_mIoU": score, "val_OA": res[self.primary][1]}
            for sname in self.settings:
                key = "all" if sname == "all" else f"b{int(round(sname * 100)):02d}"
                row[f"val_mIoU_{key}"], row[f"val_OA_{key}"], row[f"val_switch_rate_{key}"] = res[sname]
            row.update(is_best=ev["is_best"], meaningful_improvement=ev["meaningful"],
                       early_stopping_counter=self.ctrl.s["since_improve"], max_epochs=self.ctrl.s["max_epochs"],
                       optimizer_updates=self.updates, train_seconds=ttrain, val_seconds=tval,
                       peak_gpu_mem_GB=torch.cuda.max_memory_allocated() / 2 ** 30 if self.dev.type == "cuda" else 0)
            self.history.append(row)
            self.append_history(row)
            if ev["is_best"]:
                self.save_ckpt("best.pth", full=False)
            self.save_ckpt("last.pth", full=True)
            self.log.info("ep %3d lr %.2e loss %.4f acc %.4f | val mIoU %.4f (E0 %.4f) OA %.4f sw %.4f | best %.4f@%d "
                          "cnt %d | %.1fs+%.1fs%s", ep, lr, train_loss, row["train_decision_acc"], score, e0_miou,
                          res[self.primary][1], res[self.primary][2], self.ctrl.s["best"], self.ctrl.s["best_epoch"],
                          self.ctrl.s["since_improve"], ttrain, tval,
                          f" | EXTENSION: {ev['extension']}" if ev["extension"] else "")
            self.status("RUNNING", stage="training")
            if ev["stop"]:
                self.log.info("training finished: %s", ev["reason"])
            if self.stop_after_epoch is not None and ep >= self.stop_after_epoch and not self.ctrl.finished:
                self.status("INTERRUPTED_RESUMABLE", stage="training", note="stop_after_epoch (resume test)")
                return "INTERRUPTED_RESUMABLE"
        if self.ctrl.s["stop_reason"] == "NUMERICAL_FAILURE":
            self.status("NUMERICAL_FAILURE", stage="training")
            return "NUMERICAL_FAILURE"
        self.status("RUNNING", stage="final_evaluation")
        self.final_evaluation(e0_miou, e0_oa)
        self.status("COMPLETED", stage="done")
        return "COMPLETED"

    # ------------------------------------------------------------------ final evaluation (best checkpoint)
    def final_evaluation(self, e0_miou, e0_oa):
        ck = torch.load(self.rd / "checkpoints/best.pth", map_location=self.dev, weights_only=False)  # own ckpt
        self.model.load_state_dict(ck["model"])
        best_epoch = ck["epoch"]
        amp = self.cfg["training"].get("mixed_precision") == "bf16" and self.dev.type == "cuda"
        prob_t, t_head = predict_switch_prob(self.model, self.va, amp=amp)
        _, t_head2 = predict_switch_prob(self.model, self.va, amp=amp)  # warm timing
        prob = prob_t.cpu().numpy()
        va = self.va
        top1, top2 = va.top3_np[:, 0], va.top3_np[:, 1]
        sw = prob > self.cfg["decision_threshold"]
        off = va.offsets_full
        W, sub = va.W, va.labels_np
        e0_met, e0_cm = metrics_from_pred(W, top1, self.C, self.names, sub)
        settings, refine, cms = {}, {}, {}
        for s in self.settings:
            sel = None if s == "all" else select(va.rank, off, s)
            final = np.where(sw & (np.ones_like(sw) if sel is None else sel), top2, top1)
            name = setting_name(self.exp, s)
            met, cm = metrics_from_pred(W, final, self.C, self.names, sub)
            settings[name] = met
            cms[name] = cm
            r = refinement_metrics(W, top1, top2, final, sel, sub, self.names)
            r["head_AUROC_switch_vs_keep"] = head_auroc(W, top1, top2, prob, sel)
            refine[name] = r
            write_cm(self.rd / "evaluation" / f"confusion_matrix_{name}.csv", cm, self.names)
            write_per_class(self.rd / "evaluation" / f"per_class_metrics_{name}.csv", met, self.names)
        pname = setting_name(self.exp, self.primary)
        write_cm(self.rd / "evaluation/confusion_matrix.csv", cms[pname], self.names)
        write_per_class(self.rd / "evaluation/per_class_metrics.csv", settings[pname], self.names)
        save_json(self.rd / "evaluation/refinement_metrics.json", {"primary_setting": pname, "settings": refine,
                                                                    "definitions": "see src/ugl_net/evaluation.py"})
        # E0 structural uncertainty (validation) + head AUROC
        fd = fc.cache_dir(self.ds, "validation")
        man = load_json(fd / "manifest.json")
        p1 = np.concatenate([np.load(fd / f"{s}_top3_prob.npy")[:, 0] for s in man["scenes"]])
        mg = np.concatenate([np.load(fd / f"{s}_margin.npy") for s in man["scenes"]])
        en = np.concatenate([np.load(fd / f"{s}_entropy.npy") for s in man["scenes"]]) / np.log(self.C)
        unc = structural_uncertainty(W, va.top3_np, p1, mg, en, off, self.C)
        save_json(self.rd / "evaluation/uncertainty_metrics.json", {
            "structural_branch_E0": unc,
            "refined_output": {"top_k_accuracy": "not applicable (binary Top-2 decision, no full class distribution)",
                               "ECE": "not applicable (binary decision probabilities only)",
                               "head_AUROC_switch_vs_keep": {k: v["head_AUROC_switch_vs_keep"] for k, v in refine.items()}}})
        # predictions
        pd_ = self.rd / "predictions/validation"
        pfinal_sel = None if self.primary == "all" else select(va.rank, off, self.primary)
        pfinal = np.where(sw & (np.ones_like(sw) if pfinal_sel is None else pfinal_sel), top2, top1)
        for si, s in enumerate(va.scenes):
            a, b = off[si], off[si + 1]
            np.save(pd_ / f"{s}_sub_index.npy", np.load(fd / f"{s}_sub_index.npy"))
            np.save(pd_ / f"{s}_switch_prob.npy", prob[a:b].astype(np.float16))
            np.save(pd_ / f"{s}_pred_primary.npy", pfinal[a:b].astype(np.uint8))
            np.save(pd_ / f"{s}_uncertainty_rank.npy", va.rank[a:b].astype(np.int32))
        save_json(pd_ / "manifest.json", {"primary_setting": pname, "threshold": self.cfg["decision_threshold"],
                                          "files": "sub_index, switch_prob (fp16), pred_primary (uint8), "
                                                   "uncertainty_rank (scene-wise, 0 = most uncertain)",
                                          "other_settings": "final = top2 if switch_prob>thr and rank<ceil(b*n_scene)"})
        # efficiency
        from src.models import build_model
        bcfg = yaml.safe_load(open(OUT.parent / f"previous_work/{self.ds}/{BACKBONE}/config.yaml"))
        n_backbone = sum(p.numel() for p in build_model(BACKBONE, self.C, bcfg["model_cfg"]).parameters())
        n_train = sum(p.numel() for p in self.model.trainable_parameters())
        fman_v = man
        from src.ugl_net import context_features as cfm
        cman_v = load_json(cfm.cache_dir(self.ds, "validation") / "manifest.json")
        fman_t = load_json(fc.cache_dir(self.ds, "train") / "manifest.json")
        cman_t = load_json(cfm.cache_dir(self.ds, "train") / "manifest.json")
        hist = self.history
        eff = {"parameters": {"backbone_frozen": n_backbone, "refinement_trainable": n_train,
                              "total": n_backbone + n_train,
                              "per_module": {k: sum(p.numel() for p in m.parameters())
                                             for k, m in self.model.named_children()}},
               "feature_cache_seconds": {"train": fman_t["extraction_seconds_total"],
                                         "validation": fman_v["extraction_seconds_total"]},
               "context_cache_seconds": {"train": cman_t["construction_seconds"],
                                         "validation": cman_v["construction_seconds"]},
               "training": {"total_train_seconds": self.train_seconds,
                            "epochs": len(hist), "mean_epoch_train_seconds": float(np.mean([h["train_seconds"] for h in hist])),
                            "mean_epoch_val_seconds": float(np.mean([h["val_seconds"] for h in hist])),
                            "optimizer_updates": self.updates,
                            "peak_gpu_memory_GB": torch.cuda.max_memory_allocated() / 2 ** 30
                            if self.dev.type == "cuda" else None},
               "inference_validation_split": {
                   "voxels": int(va.n), "refinement_head_seconds": t_head2,
                   "refinement_head_voxels_per_second": va.n / t_head2,
                   "backbone_r2_seconds": fman_v["extraction_seconds_total"],
                   "context_features_seconds": cman_v["construction_seconds"],
                   "end_to_end_seconds": fman_v["extraction_seconds_total"] + cman_v["construction_seconds"] + t_head2,
                   "end_to_end_voxels_per_second": va.n / (fman_v["extraction_seconds_total"]
                                                            + cman_v["construction_seconds"] + t_head2),
                   "note": "end-to-end = frozen backbone R2 (incl. block construction, data loading, feature "
                           "aggregation and cache writing) + context descriptors (CPU, all voxels; E2 could restrict "
                           "them to selected voxels) + refinement head (GPU, bf16, all voxels). Shared RTX 3090."},
               "storage_bytes": {"feature_cache_train": fman_t["disk_bytes"], "feature_cache_validation": fman_v["disk_bytes"],
                                 "context_cache_train": cman_t["disk_bytes"], "context_cache_validation": cman_v["disk_bytes"],
                                 "run_directory": sum(f.stat().st_size for f in self.rd.rglob("*") if f.is_file())}}
        save_json(self.rd / "evaluation/efficiency_metrics.json", eff)
        c = self.ctrl.s
        pm = settings[pname]
        metrics = {"run": run_name(self.exp, self.ds, self.seed), "experiment": self.exp, "dataset": self.ds,
                   "seed": self.seed, "primary_setting": pname, "best_epoch": best_epoch, "epochs_trained": c["epoch"],
                   "stop_reason": c["stop_reason"], "extended": c["extended"], "extension_record": c["extension_record"],
                   "optimizer_updates": self.updates, "best_val_mIoU_monitor": c["best"],
                   "E0": {"mIoU": e0_met["mIoU"], "OA": e0_met["OA"], "mAcc": e0_met["mAcc"],
                          "macro_F1": e0_met["macro_F1"], "fast_check_mIoU": e0_miou, "fast_check_OA": e0_oa},
                   "primary": {k: pm[k] for k in ("mIoU", "OA", "mAcc", "macro_F1")},
                   "delta_vs_E0_pp": {"mIoU": 100 * (pm["mIoU"] - e0_met["mIoU"]), "OA": 100 * (pm["OA"] - e0_met["OA"])},
                   "settings": {k: {kk: v[kk] for kk in ("mIoU", "OA", "mAcc", "macro_F1")} |
                                {"IoU": {n: v["per_class"][n]["IoU"] for n in self.names},
                                 "voxel_level": v["voxel_level"]} for k, v in settings.items()},
                   "E0_per_class_IoU": {n: e0_met["per_class"][n]["IoU"] for n in self.names},
                   "E0_voxel_level": e0_met["voxel_level"],
                   "config_hash": self.chash, "protocol_code_hash": self.cfg["protocol_code_hash"],
                   "environment": environment_info(), "created": now()}
        save_json(self.rd / "metrics.json", metrics)
        lines = [f"# {metrics['run']}", "", f"- primary setting: `{pname}`; best epoch {best_epoch} of {c['epoch']} "
                 f"({c['stop_reason']}); optimizer updates {self.updates}",
                 f"- validation (full resolution) mIoU {pm['mIoU']:.4f} / OA {pm['OA']:.4f} "
                 f"(E0 {e0_met['mIoU']:.4f} / {e0_met['OA']:.4f}; delta {metrics['delta_vs_E0_pp']['mIoU']:+.2f} pp mIoU)",
                 "", "| setting | mIoU | OA | switched voxels | corrected | corrupted | net |", "|---|---|---|---|---|---|---|"]
        for k, v in settings.items():
            r = refine[k]
            lines.append(f"| {k} | {v['mIoU']:.4f} | {v['OA']:.4f} | {r['switched_voxels']} | {r['corrected']:.0f} | "
                         f"{r['corrupted']:.0f} | {r['net_corrected_points']:+.0f} |")
        lines += ["", f"Extension record: {c['extension_record']}", "",
                  "Validation split only; held-out scenes not evaluated in Stage 05."]
        open(self.rd / "summary.md", "w").write("\n".join(lines) + "\n")
        self.log.info("final evaluation (best epoch %d): %s mIoU %.4f OA %.4f", best_epoch, pname, pm["mIoU"], pm["OA"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["E1", "E2"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--stop-after-epoch", type=int, default=None)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)  # survive the loss of the controlling terminal
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from pathlib import Path
    rd = Path(a.out) if a.out else None
    try:
        r = Run(a.exp, a.dataset, a.seed, dev, smoke=a.smoke, rd=rd, stop_after_epoch=a.stop_after_epoch)
        res = r.execute()
    except RunLocked as e:
        print(f"LOCKED: {e}", flush=True)
        sys.exit(EXIT_LOCKED)
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        rdir = rd or run_dir(a.exp, a.dataset, a.seed)
        try:
            st = load_json(rdir / "status.json", {})
            st.update(status="FAILED", error=tb[-4000:], heartbeat=now())
            save_json(rdir / "status.json", st)
        except Exception:
            pass
        sys.exit(EXIT_FAILED)
    print(f"RESULT {res}", flush=True)
    sys.exit({"COMPLETED": 0, "ALREADY_COMPLETE": 0, "INTERRUPTED_RESUMABLE": EXIT_INTERRUPTED,
              "NUMERICAL_FAILURE": EXIT_NUMERICAL}.get(res, EXIT_FAILED))


if __name__ == "__main__":
    main()
