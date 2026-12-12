"""Training / evaluation engine shared by the notebook and the CLI runner (src/training/train.py).

One `Experiment` = one (dataset, model, seed). Output layout (exp_dir):
  config.yaml, model_architecture.txt, model_summary.json, environment.json,
  training_history.csv, training.log, resource_usage.csv, status.json,
  checkpoints/{best,last}.pth, metrics/*, predictions/{train,validation,heldout}/*, summary.md
"""
from __future__ import annotations

import csv
import functools
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F
import yaml

from src.datasets.dataset_info import DATASETS, IGNORE, SPLIT_HELDOUT, SPLIT_VAL
from src.datasets.patch_dataset import (COLLATE, CoveragePatches, SplitCloud, TrainPatches,
                                        load_class_weights, worker_init)
from src.evaluation.metrics import (confusion, metrics_from_cm, topk_hits,
                                    uncertainty_from_logits)
from src.models import MODEL_KIND, build_model, count_parameters
from src.utils.common import (PROJECT_ROOT, atomic_write_json, atomic_write_text, config_hash,
                              deep_update, environment_info, hdd_ok, load_yaml, now, set_seed)

EXIT_OOM = 75
EXIT_HDD = 76


class HDDError(RuntimeError):
    pass


def load_config(dataset: str, model: str, overrides=None) -> dict:
    from src.utils.common import apply_overrides
    cfg = load_yaml(PROJECT_ROOT / "configs/default.yaml")
    cfg["model_cfg"] = load_yaml(PROJECT_ROOT / f"configs/models/{model}.yaml")
    cfg["dataset"], cfg["model"] = dataset, model
    cfg = apply_overrides(cfg, overrides)
    return cfg


def lr_at(epoch: int, ocfg: dict, scfg: dict) -> float:
    base = ocfg["lr"]
    n = scfg["name"]
    if n == "exp":
        return base * scfg["gamma"] ** epoch
    if n == "step":
        return max(base * scfg["gamma"] ** (epoch // scfg["step_size"]), scfg.get("min_lr", 0.0))
    if n == "cosine":  # cosine to min_lr over t_max epochs, then constant (continuity on extension)
        t = min(epoch, scfg["t_max"])
        mn = scfg["min_lr"]
        return mn + (base - mn) * 0.5 * (1 + math.cos(math.pi * t / scfg["t_max"]))
    raise ValueError(n)


def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        elif isinstance(v, list) and v and torch.is_tensor(v[0]):
            out[k] = [t.to(device, non_blocking=True) for t in v]
        else:
            out[k] = v
    return out


class Experiment:
    def __init__(self, dataset, model, cfg, exp_dir, device="cuda", smoke=False, log_to_console=True):
        self.dataset, self.model_name, self.cfg = dataset, model, cfg
        self.mcfg = cfg["model_cfg"]
        self.tcfg = cfg["train"]
        self.exp_dir = Path(exp_dir)
        self.smoke = smoke
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.class_names = DATASETS[dataset]["class_names"]
        self.C = len(self.class_names)
        self.kind = MODEL_KIND[model]
        for d in ("checkpoints", "metrics", "predictions/train", "predictions/validation", "predictions/heldout"):
            (self.exp_dir / d).mkdir(parents=True, exist_ok=True)
        self.log = logging.getLogger(f"exp.{dataset}.{model}.{id(self)}")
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
        self.model = build_model(model, self.C, self.mcfg).to(self.device)
        self.n_params = count_parameters(self.model)
        w = torch.tensor(load_class_weights(dataset), dtype=torch.float32, device=self.device)
        self.class_weights = w
        self.amp = self.tcfg.get("mixed_precision", "bf16") in ("bf16", True) and self.device.type == "cuda"
        self.optimizer = self._make_optimizer()
        self.collate = functools.partial(COLLATE[self.kind], cfg=self.mcfg.get("pipeline", {}))
        self.state = {"epoch": 0, "best_score": -1.0, "best_epoch": -1, "since_improve": 0,
                      "patience_ref": -1.0, "max_epochs": self.tcfg["max_epochs"], "extended": False,
                      "training_finished": False, "stop_reason": None, "history": [],
                      "optimizer_updates": 0, "train_seconds": 0.0, "adjustments": []}
        self._clouds = {}
        self._coverage = {}

    # ------------------------------------------------------------------ setup helpers
    def _make_optimizer(self):
        o = self.mcfg["optimizer"]
        if o["name"] == "adam":
            return torch.optim.Adam(self.model.parameters(), lr=o["lr"], weight_decay=o.get("weight_decay", 0))
        if o["name"] == "sgd":
            return torch.optim.SGD(self.model.parameters(), lr=o["lr"], momentum=o.get("momentum", 0.9),
                                   weight_decay=o.get("weight_decay", 0))
        raise ValueError(o["name"])

    def cloud(self, split):
        if split not in self._clouds:
            cap = self.cfg.get("smoke_max_points") if self.smoke else None
            t0 = time.time()
            self._clouds[split] = SplitCloud(self.dataset, split, max_points_per_scene=cap)
            self.log.info("loaded %s split: scenes=%s points=%s (%.1fs)", split, self._clouds[split].scenes,
                          self._clouds[split].sizes.tolist(), time.time() - t0)
        return self._clouds[split]

    def coverage(self, split):
        if split not in self._coverage:
            t0 = time.time()
            p = self.mcfg["patch"]
            self._coverage[split] = CoveragePatches(self.cloud(split), p["M"], p["N"],
                                                    seed=self.cfg["eval"]["coverage_seed"])
            self.log.info("coverage patches for %s: %d (%.1fs)", split, len(self._coverage[split]),
                          time.time() - t0)
        return self._coverage[split]

    def write_static_artifacts(self):
        atomic_write_text(self.exp_dir / "config.yaml", yaml.safe_dump(self.cfg, sort_keys=False))
        atomic_write_text(self.exp_dir / "model_architecture.txt", str(self.model))
        summ = {"model": self.model_name, "dataset": self.dataset, "trainable_parameters": self.n_params,
                "input_pipeline": self.kind, "input_features": "XYZ relative to patch centre",
                "num_classes": self.C, "class_names": self.class_names, "ignore_label": IGNORE,
                "patch": self.mcfg["patch"], "per_module_parameters": {
                    n: sum(p.numel() for p in m.parameters()) for n, m in self.model.named_children()},
                "config_hash": config_hash(self.cfg)}
        atomic_write_json(self.exp_dir / "model_summary.json", summ)
        atomic_write_json(self.exp_dir / "environment.json", environment_info())

    def status(self, status, **kw):
        s = {"status": status, "dataset": self.dataset, "model": self.model_name, "seed": self.cfg["seed"],
             "epoch": self.state["epoch"], "max_epochs": self.state["max_epochs"],
             "best_val_mIoU": self.state["best_score"], "best_epoch": self.state["best_epoch"],
             "heartbeat": now(), "pid": os.getpid(), **kw}
        h = self.state["history"]
        if h:
            s.update(latest_train_loss=h[-1]["train_loss"], latest_val_mIoU=h[-1]["val_mIoU"])
        atomic_write_json(self.exp_dir / "status.json", s)

    def check_hdd(self):
        ok, msg = hdd_ok()
        if not ok:
            raise HDDError(msg)

    # ------------------------------------------------------------------ checkpoints
    def save_checkpoint(self, name):
        ck = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
              "scheduler": {"type": self.mcfg["scheduler"], "next_epoch": self.state["epoch"]},
              "scaler": None, "state": self.state, "config": self.cfg, "config_hash": config_hash(self.cfg),
              "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
                      "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
              "saved_at": now()}
        path = self.exp_dir / "checkpoints" / name
        tmp = path.with_suffix(".tmp")
        torch.save(ck, tmp)
        os.replace(tmp, path)

    def load_checkpoint(self, name, restore_training=True):
        ck = torch.load(self.exp_dir / "checkpoints" / name, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])
        if restore_training:
            self.optimizer.load_state_dict(ck["optimizer"])
            self.state = ck["state"]
            try:
                torch.set_rng_state(ck["rng"]["torch"].cpu())
                np.random.set_state(ck["rng"]["numpy"])
                random.setstate(ck["rng"]["python"])
                if ck["rng"]["cuda"] is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all([t.cpu() for t in ck["rng"]["cuda"]])
            except Exception as e:  # pragma: no cover
                self.log.warning("could not restore RNG state: %s", e)
            if ck.get("config_hash") != config_hash(self.cfg):
                self.log.warning("config hash differs from checkpoint (%s vs %s) — resuming anyway "
                                 "(expected only after documented batch-size adjustments)",
                                 ck.get("config_hash"), config_hash(self.cfg))
        return ck

    # ------------------------------------------------------------------ core steps
    def forward(self, batch):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            out = self.model(batch)
        return out.float().reshape(-1, self.C)

    def loss_fn(self, logits, labels):
        return F.cross_entropy(logits, labels.reshape(-1), weight=self.class_weights, ignore_index=IGNORE)

    def train_loader(self, n_micro):
        p = self.mcfg["patch"]
        ds = TrainPatches(self.cloud("train"), p["M"], p["N"], length=n_micro * self.mcfg["batch_size"],
                          aug_cfg=self.cfg["augmentation"])
        nw = 0 if self.smoke and self.cfg.get("smoke_workers0") else self.mcfg["num_workers"]
        return torch.utils.data.DataLoader(ds, batch_size=self.mcfg["batch_size"], shuffle=False,
                                           num_workers=nw, collate_fn=self.collate, drop_last=True,
                                           worker_init_fn=worker_init, pin_memory=True,
                                           prefetch_factor=4 if nw > 0 else None,
                                           persistent_workers=False)

    def train_epoch(self, epoch):
        self.model.train()
        steps = self.mcfg["steps_per_epoch"]
        accum = self.mcfg.get("accum_steps", 1)
        lr = lr_at(epoch, self.mcfg["optimizer"], self.mcfg["scheduler"])
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        loader = self.train_loader(steps * accum)
        tot_loss, n_loss, correct, valid = 0.0, 0, 0, 0
        t0 = time.time()
        self.optimizer.zero_grad(set_to_none=True)
        hb = self.tcfg.get("heartbeat_every_steps", 25)
        sim = os.environ.get("LIDAR_TEST_SIMULATE_OOM_FLAG")  # test hook only (unset in production)
        for i, batch in enumerate(loader):
            if sim and not os.path.exists(sim):
                open(sim, "w").close()
                raise torch.cuda.OutOfMemoryError("simulated OOM (test hook)")
            batch = to_device(batch, self.device)
            logits = self.forward(batch)
            labels = batch["labels"].reshape(-1)
            loss = self.loss_fn(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} step {i}")
            (loss / accum).backward()
            if (i + 1) % accum == 0:
                if self.tcfg.get("grad_clip_norm"):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tcfg["grad_clip_norm"])
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.state["optimizer_updates"] += 1
            tot_loss += float(loss)
            n_loss += 1
            m = labels != IGNORE
            correct += int((logits.argmax(1)[m] == labels[m]).sum())
            valid += int(m.sum())
            if (i + 1) % hb == 0:
                self.status("RUNNING", phase="train", step=i + 1, steps=steps * accum,
                            running_train_loss=tot_loss / n_loss, lr=lr)
        return {"train_loss": tot_loss / max(n_loss, 1), "train_acc": correct / max(valid, 1), "lr": lr,
                "train_seconds": time.time() - t0, "train_points": valid}

    @torch.no_grad()
    def infer(self, split, measure_latency=False):
        """Coverage inference: returns per-scene averaged logits (n_points, C) float32 on CPU."""
        self.model.eval()
        cloud, cov = self.cloud(split), self.coverage(split)
        acc = [torch.zeros(n, self.C, device=self.device) for n in cloud.sizes]
        cnt = [torch.zeros(n, device=self.device) for n in cloud.sizes]
        nw = 0 if self.smoke and self.cfg.get("smoke_workers0") else self.mcfg["num_workers"]
        loader = torch.utils.data.DataLoader(cov, batch_size=self.mcfg.get("eval_batch_size", self.mcfg["batch_size"]),
                                             shuffle=False, num_workers=nw, collate_fn=self.collate,
                                             worker_init_fn=worker_init, pin_memory=True,
                                             prefetch_factor=4 if nw > 0 else None)
        lat = []
        wu = self.cfg["eval"]["latency_warmup_batches"]
        for bi, batch in enumerate(loader):
            batch = to_device(batch, self.device)
            if measure_latency and self.device.type == "cuda":
                torch.cuda.synchronize()
                t = time.perf_counter()
            logits = self.forward(batch)
            if measure_latency and self.device.type == "cuda":
                torch.cuda.synchronize()
                if wu <= bi < wu + self.cfg["eval"]["latency_batches"]:
                    lat.append((time.perf_counter() - t, sum(batch["lengths"])))
            off = 0
            for j, L in enumerate(batch["lengths"]):
                lg = logits[off:off + L]
                off += L
                si = batch["scene"][j]
                nbr = torch.from_numpy(batch["nbr"][j]).to(self.device)
                prop = torch.from_numpy(batch["prop"][j]).to(self.device)
                acc[si].index_add_(0, nbr, lg[prop])
                cnt[si].index_add_(0, nbr, torch.ones_like(nbr, dtype=torch.float32))
        out = []
        for a, c in zip(acc, cnt):
            assert bool((c > 0).all()), "coverage inference left points without prediction"
            out.append((a / c.unsqueeze(1)).cpu())
        latency = None
        if lat:
            secs = np.array([l[0] for l in lat])
            pts = np.array([l[1] for l in lat])
            latency = {"protocol": "GPU forward only (bf16 autocast), torch.cuda.synchronize before/after, "
                                   f"batch_size={self.mcfg.get('eval_batch_size', self.mcfg['batch_size'])}, "
                                   f"{len(lat)} batches after {wu} warm-up batches, data loading excluded",
                       "ms_per_batch_mean": float(secs.mean() * 1000), "ms_per_batch_std": float(secs.std() * 1000),
                       "points_per_second": float(pts.sum() / secs.sum()),
                       "input_points_per_batch_mean": float(pts.mean())}
        return out, latency

    def evaluate_sub(self, split, logits_list):
        cloud = self.cloud(split)
        cm = np.zeros((self.C, self.C), np.int64)
        hits, n_eval, loss_sum, loss_n = {1: 0, 2: 0, 3: 0}, 0, 0.0, 0
        for lg, lab in zip(logits_list, cloud.labels):
            lab_t = torch.from_numpy(lab.astype(np.int64))
            m = lab_t != IGNORE
            if m.any():
                loss_sum += float(F.cross_entropy(lg[m], lab_t[m], weight=self.class_weights.cpu(),
                                                  reduction="sum"))
                loss_n += float(self.class_weights.cpu()[lab_t[m]].sum())
            tk = lg.topk(3, 1)[1].numpy()
            cm += confusion(lab, tk[:, 0], self.C)
            h, n = topk_hits(lab, tk)
            for k in hits:
                hits[k] += h[k]
            n_eval += n
        met = metrics_from_cm(cm, self.class_names, hits, n_eval)
        met["loss"] = loss_sum / max(loss_n, 1e-9)
        return met, cm

    # ------------------------------------------------------------------ training loop
    def fit(self, resume=True):
        self.check_hdd()
        last = self.exp_dir / "checkpoints/last.pth"
        if resume and last.exists():
            self.load_checkpoint("last.pth")
            self.log.info("resumed from last.pth at epoch %d (best %.4f @ %d)", self.state["epoch"],
                          self.state["best_score"], self.state["best_epoch"])
        for adj in getattr(self, "pending_adjustments", []):
            if adj not in [a.get("overrides") for a in self.state["adjustments"]]:
                self.state["adjustments"].append({"time": now(), "at_epoch": self.state["epoch"], "overrides": adj})
                self.log.info("recorded batch adjustment %s", adj)
        if self.state["training_finished"]:
            self.log.info("training already finished (%s)", self.state["stop_reason"])
            return self.state
        T = self.tcfg
        while self.state["epoch"] < self.state["max_epochs"]:
            ep = self.state["epoch"]
            self.check_hdd()
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            self.status("RUNNING", phase="train")
            te = time.time()
            tr = self.train_epoch(ep)
            self.status("RUNNING", phase="validation")
            tv = time.time()
            logits, _ = self.infer("validation")
            vm, _ = self.evaluate_sub("validation", logits)
            del logits
            val_s = time.time() - tv
            score = vm["mIoU"]
            row = {"epoch": ep + 1, "train_loss": tr["train_loss"], "train_acc": tr["train_acc"],
                   "val_loss": vm["loss"], "val_OA": vm["OA"], "val_mIoU": score, "val_mAcc": vm["mAcc"],
                   "lr": tr["lr"], "epoch_seconds": time.time() - te, "train_seconds": tr["train_seconds"],
                   "val_seconds": val_s,
                   "gpu_peak_mem_gb": (torch.cuda.max_memory_allocated() / 1e9) if self.device.type == "cuda" else 0,
                   "optimizer_updates": self.state["optimizer_updates"]}
            self.state["train_seconds"] += row["epoch_seconds"]
            improved_any = score > self.state["best_score"]
            if improved_any:
                self.state["best_score"], self.state["best_epoch"] = score, ep + 1
            if score > self.state["patience_ref"] + T["min_delta"]:
                self.state["patience_ref"] = score
                self.state["since_improve"] = 0
            else:
                self.state["since_improve"] += 1
            row["best_val_mIoU"] = self.state["best_score"]
            self.state["history"].append(row)
            self.state["epoch"] = ep + 1
            # epoch-extension decision (validation only), taken once when reaching max_epochs
            if (self.state["epoch"] == self.state["max_epochs"] and not self.state["extended"]
                    and self.state["max_epochs"] < T["extension_max_epochs"]):
                w = T["ext_window"]
                h = self.state["history"]
                prev_best = max((r["val_mIoU"] for r in h[:-w]), default=-1.0)
                if (self.state["best_epoch"] > self.state["epoch"] - w
                        and self.state["best_score"] - prev_best >= T["ext_min_gain"]):
                    self.state["max_epochs"] = T["extension_max_epochs"]
                    self.state["extended"] = True
                    self.log.info("EPOCH EXTENSION -> %d (best %.4f @ %d, gain %.4f over %d epochs)",
                                  T["extension_max_epochs"], self.state["best_score"], self.state["best_epoch"],
                                  self.state["best_score"] - prev_best, w)
            stop = None
            if (T["early_stopping"] and self.state["epoch"] >= T["min_epochs"]
                    and self.state["since_improve"] >= T["patience"]):
                stop = f"early_stopping (no improvement > {T['min_delta']} for {T['patience']} epochs)"
            elif self.state["epoch"] >= self.state["max_epochs"]:
                stop = f"max_epochs ({self.state['max_epochs']})"
            if stop:
                self.state["training_finished"], self.state["stop_reason"] = True, stop
            if improved_any:
                self.save_checkpoint("best.pth")
            self.save_checkpoint("last.pth")
            self._append_csv("training_history.csv", row)
            vmem = psutil.virtual_memory()
            self._append_csv("resource_usage.csv", {
                "time": now(), "epoch": ep + 1, "gpu_peak_mem_gb": row["gpu_peak_mem_gb"],
                "gpu_reserved_gb": torch.cuda.max_memory_reserved() / 1e9 if self.device.type == "cuda" else 0,
                "proc_rss_gb": psutil.Process().memory_info().rss / 1e9, "sys_mem_available_gb": vmem.available / 1e9,
                "cpu_percent": psutil.cpu_percent(), "load_avg_1m": os.getloadavg()[0],
                "epoch_seconds": row["epoch_seconds"]})
            self.log.info("epoch %d/%d loss %.4f acc %.4f | val loss %.4f OA %.4f mIoU %.4f (best %.4f @ %d, "
                          "since_improve %d) | lr %.2e | %.0fs (val %.0fs) | peak %.1f GB",
                          ep + 1, self.state["max_epochs"], tr["train_loss"], tr["train_acc"], vm["loss"],
                          vm["OA"], score, self.state["best_score"], self.state["best_epoch"],
                          self.state["since_improve"], tr["lr"], row["epoch_seconds"], val_s, row["gpu_peak_mem_gb"])
            self.status("RUNNING", phase="epoch_done")
            if stop:
                self.log.info("training finished: %s", stop)
                break
        return self.state

    def _append_csv(self, name, row):
        p = self.exp_dir / name
        new = not p.exists()
        with open(p, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    # ------------------------------------------------------------------ final evaluation & export
    def export_predictions(self, split, logits_list, out_dir):
        cloud = self.cloud(split)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        files = {}
        for si, (scene, lg) in enumerate(zip(cloud.scenes, logits_list)):
            u = uncertainty_from_logits(lg, 3)
            lab = cloud.labels[si]
            arrays = {
                "sub_index": cloud.index[si].astype(np.int32),
                "logits": lg.numpy().astype(np.float16),
                "labels": lab.astype(np.uint8),
                "pred": u["pred"].numpy().astype(np.uint8),
                "top3_idx": u["topk_idx"].numpy().astype(np.uint8),
                "top3_prob": u["topk_prob"].numpy().astype(np.float16),
                "max_prob": u["max_prob"].numpy().astype(np.float16),
                "margin_top2": u["margin"].numpy().astype(np.float16),
                "entropy": u["entropy"].numpy().astype(np.float16),
                "correct": np.where(lab == IGNORE, 255, (u["pred"].numpy() == lab).astype(np.uint8)).astype(np.uint8),
            }
            for k, a in arrays.items():
                np.save(out_dir / f"{scene}_{k}.npy", a)
            files[scene] = {k: {"shape": list(a.shape), "dtype": str(a.dtype)} for k, a in arrays.items()}
        manifest = {
            "dataset": self.dataset, "model": self.model_name, "split": split, "checkpoint": "best.pth",
            "class_order": self.class_names, "ignore_label": IGNORE, "files": files,
            "resolution": "0.06 m voxel-grid subsampled points of this split (see datasets/processed/"
                          f"{self.dataset}/<scene>/); sub_index indexes sub_xyz.npy / sub_labels.npy",
            "full_resolution_reconstruction": "for original point i of a scene: s = raw_to_sub[i]; if split[s] "
                "is this split, its logits are logits[pos[s]] with pos = inverse of sub_index "
                "(pos = np.full(n_sub,-1); pos[sub_index] = arange(len(sub_index)))",
            "probabilities": "softmax(logits.astype(float32)); top3/max_prob/margin/entropy are derived from them",
            "correct": "1 correct, 0 wrong, 255 unlabeled", "created": now()}
        atomic_write_json(out_dir / "manifest.json", manifest)

    def full_resolution_eval(self, split, logits_list):
        """Reproject sub-resolution predictions to every original point of the split."""
        cloud = self.cloud(split)
        code = SPLIT_VAL if split == "validation" else SPLIT_HELDOUT
        root = PROJECT_ROOT / "datasets/processed" / self.dataset
        cm = np.zeros((self.C, self.C), np.int64)
        hits, n_eval = {1: 0, 2: 0, 3: 0}, 0
        for si, scene in enumerate(cloud.scenes):
            r2s = np.load(root / scene / "raw_to_sub.npy", mmap_mode="r")
            raw_lab = np.load(root / scene / "raw_labels.npy", mmap_mode="r")
            split_sub = np.load(root / scene / "split.npy")
            n_sub = len(split_sub)
            pos = np.full(n_sub, -1, np.int64)
            pos[cloud.index[si]] = np.arange(len(cloud.index[si]))
            tk = logits_list[si].topk(3, 1)[1].numpy().astype(np.uint8)
            if self.smoke:
                # smoke clouds are spatial subsets: evaluate only raw points whose voxel is in the subset
                pass
            chunk = 5_000_000
            for s in range(0, len(r2s), chunk):
                rs = np.asarray(r2s[s:s + chunk])
                sel = split_sub[rs] == code
                p = pos[rs[sel]]
                ok = p >= 0
                lab = np.asarray(raw_lab[s:s + chunk])[sel][ok]
                tkr = tk[p[ok]]
                cm += confusion(lab, tkr[:, 0], self.C)
                h, n = topk_hits(lab, tkr)
                for k in hits:
                    hits[k] += h[k]
                n_eval += n
        return metrics_from_cm(cm, self.class_names, hits, n_eval), cm

    def _write_metric_files(self, prefix, met, cm):
        md = self.exp_dir / "metrics"
        np.save(md / f"{prefix}confusion_matrix.npy", cm)
        with open(md / f"{prefix}confusion_matrix.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["true\\pred"] + self.class_names)
            for c, row in zip(self.class_names, cm):
                w.writerow([c] + row.tolist())
        with open(md / f"{prefix}per_class_metrics.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["class", "IoU", "precision", "recall", "F1", "support", "predicted"])
            for c, d in met["per_class"].items():
                w.writerow([c, d["IoU"], d["precision"], d["recall"], d["F1"], d["support"], d["predicted"]])

    def final_evaluation(self, export_splits=("train", "validation", "heldout")):
        self.check_hdd()
        self.status("EVALUATING", phase="final_evaluation")
        ck = self.load_checkpoint("best.pth", restore_training=False)
        best_epoch = ck["state"]["best_epoch"]
        self.log.info("final evaluation with best.pth (epoch %d, val mIoU %.4f)", best_epoch,
                      ck["state"]["best_score"])
        results = {"checkpoint": "best.pth", "best_epoch": best_epoch,
                   "selection": "max validation mIoU (sub-resolution, per-epoch coverage inference)"}
        # validation
        lv, lat_v = self.infer("validation", measure_latency=True)
        vm_sub, cm_sub = self.evaluate_sub("validation", lv)
        vm_full, cm_full = self.full_resolution_eval("validation", lv)
        results["validation_subsampled"] = vm_sub
        results["validation_full_resolution"] = vm_full
        results["inference_latency"] = lat_v
        self._write_metric_files("", vm_full, cm_full)
        self._write_metric_files("validation_subsampled_", vm_sub, cm_sub)
        if "validation" in export_splits:
            self.export_predictions("validation", lv, self.exp_dir / "predictions/validation")
        del lv
        atomic_write_json(self.exp_dir / "metrics/validation_metrics.json", results)
        # held-out (frozen checkpoint, fixed protocol; never used for any decision)
        self.status("EVALUATING", phase="heldout")
        lh, _ = self.infer("heldout")
        hm_sub, _ = self.evaluate_sub("heldout", lh)
        hm_full, hcm = self.full_resolution_eval("heldout", lh)
        held = {"note": "local held-out evaluation (labelled scene excluded from training/validation); "
                        "NOT an official benchmark result", "scenes": self.cloud("heldout").scenes,
                "checkpoint": "best.pth", "best_epoch": best_epoch,
                "heldout_full_resolution": hm_full, "heldout_subsampled": hm_sub}
        self._write_metric_files("heldout_", hm_full, hcm)
        atomic_write_json(self.exp_dir / "metrics/heldout_metrics.json", held)
        if "heldout" in export_splits:
            self.export_predictions("heldout", lh, self.exp_dir / "predictions/heldout")
        del lh
        # training-set predictions (full coverage of the training region) for uncertainty mining / KD
        if "train" in export_splits:
            self.status("EVALUATING", phase="train_export")
            lt, _ = self.infer("train")
            tm_sub, _ = self.evaluate_sub("train", lt)
            atomic_write_json(self.exp_dir / "metrics/train_metrics_subsampled.json", tm_sub)
            self.export_predictions("train", lt, self.exp_dir / "predictions/train")
            del lt
        self.write_summary(results, held)
        return results, held

    def write_summary(self, val, held):
        s = self.state
        h = s["history"]
        vf, hf = val["validation_full_resolution"], held["heldout_full_resolution"]
        lines = [f"# {self.model_name} on {self.dataset} (seed {self.cfg['seed']})", "",
                 f"- Trainable parameters: {self.n_params:,}",
                 f"- Epochs trained: {s['epoch']} (max {s['max_epochs']}, extended={s['extended']}); "
                 f"stop reason: {s['stop_reason']}",
                 f"- Best epoch (val mIoU, subsampled): {s['best_epoch']} ({s['best_score']:.4f})",
                 f"- Optimizer updates: {s['optimizer_updates']}; steps/epoch {self.mcfg['steps_per_epoch']}, "
                 f"batch {self.mcfg['batch_size']} x accum {self.mcfg.get('accum_steps', 1)}, "
                 f"points/sample {self.mcfg['patch']['N']}",
                 f"- Training wall time: {s['train_seconds'] / 3600:.2f} h; peak GPU memory "
                 f"{max((r['gpu_peak_mem_gb'] for r in h), default=0):.1f} GB",
                 f"- Batch/accumulation adjustments: {s['adjustments'] or 'none'}", "",
                 "| Split (full resolution) | OA | mIoU | mAcc | macro-F1 | Top-2 | Top-3 |",
                 "|---|---|---|---|---|---|---|"]
        for name, m in (("Validation (local)", vf), ("Held-out (local, not official)", hf)):
            lines.append(f"| {name} | {m['OA']:.4f} | {m['mIoU']:.4f} | {m['mAcc']:.4f} | {m['macro_F1']:.4f} | "
                         f"{m.get('top2_acc', float('nan')):.4f} | {m.get('top3_acc', float('nan')):.4f} |")
        lines += ["", "| Class | Val IoU | Held-out IoU |", "|---|---|---|"]
        for c in self.class_names:
            a, b = vf["per_class"][c]["IoU"], hf["per_class"][c]["IoU"]
            lines.append(f"| {c} | {'n/a' if a is None else f'{a:.4f}'} | {'n/a' if b is None else f'{b:.4f}'} |")
        if val.get("inference_latency"):
            L = val["inference_latency"]
            lines += ["", f"Inference latency: {L['ms_per_batch_mean']:.1f} ms/batch, "
                          f"{L['points_per_second']:.0f} points/s ({L['protocol']})"]
        lines += ["", "Approximate re-implementation / adapted baseline; single seed — not a statistically "
                      "significant comparison and not an official benchmark score."]
        atomic_write_text(self.exp_dir / "summary.md", "\n".join(lines) + "\n")
