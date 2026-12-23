"""Train ONE E3 or E2-Smooth run with the exact Stage 05 E2 training loop (src/ugl_net/trainer.Run).

The historical trainer/loss files are part of the Stage 05 protocol hash and are NOT modified. Instead, inside this
process only, two module-level names of src.ugl_net.trainer are wrapped before the run and restored afterwards:
  * CachedSplit -> a subclass whose batch(idx) records the pool indices of the current minibatch;
  * candidate_loss -> the unchanged E2 weighted BCE + weight * L_KD on teacher-cache hits of that minibatch.
Everything else (seeded initial state, sample stream, optimizer, scheduler, clipping, bf16, validation protocol,
checkpointing, final evaluation) is the E2 code path. No extra teacher minibatches, no oversampling: teacher targets
are attached only to points that the E2 stream draws anyway.

Matched budget: configs/ugl_net/E3.yaml / E2_Smooth.yaml fix min = max = 50 epochs (= 25,000 updates, the budget of
every historical E2 run); best checkpoint by validation mIoU within that budget; final-budget weights kept as
checkpoints/final_budget.pth.

Usage: python -m src.ugl_net.distillation_trainer --exp E3 --dataset Toronto3D --seed 42 [--smoke]
         [--teacher-cache PATH] [--kd-weight W (smoke tests only)]
"""
from __future__ import annotations

import argparse
import shutil
import signal
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

from src.ugl_net import trainer as T
from src.ugl_net.common import OUT, load_json, run_dir, save_json, sha256_file
from src.ugl_net.distillation import kd_loss, pool_target_vector

EXPS = ("E3", "E2_Smooth")


def default_cache(ds):
    return OUT / "llm_teacher_openai" / "cache" / ds / "training_targets.npz"


class _RecordingSplitFactory:
    def __init__(self, base):
        self.base = base

    def make(self):
        base = self.base

        class RecordingSplit(base):
            last_idx = None

            def batch(self, idx):
                self.last_idx = idx
                return super().batch(idx)
        return RecordingSplit


class DistillationRun(T.Run):
    def __init__(self, exp, ds, seed, device, smoke=False, rd=None, console=True, stop_after_epoch=None,
                 teacher_cache=None, kd_weight=None):
        if exp not in EXPS:
            raise ValueError(exp)
        super().__init__(exp, ds, seed, device, smoke=smoke, rd=rd, console=console,
                         stop_after_epoch=stop_after_epoch)
        d = self.cfg["distillation"]
        if kd_weight is not None:
            if not smoke:
                raise ValueError("--kd-weight is for smoke tests only (primary weight is pre-declared 0.30)")
            d["weight"] = float(kd_weight)
        self.cache_path = Path(teacher_cache) if teacher_cache else default_cache(ds)
        if not self.cache_path.exists():
            raise FileNotFoundError(f"teacher cache missing: {self.cache_path}")
        d["teacher_cache_sha256"] = sha256_file(self.cache_path)
        d["teacher_cache_file"] = self.cache_path.name
        z = np.load(self.cache_path, allow_pickle=False)
        d["teacher_cache_synthetic"] = bool(z["synthetic"]) if "synthetic" in z.files else False
        if d["teacher_cache_synthetic"] and not smoke:
            raise RuntimeError("a SYNTHETIC teacher cache can only be used for smoke tests")
        from src.utils.common import config_hash
        self.chash = config_hash({k: v for k, v in self.cfg.items() if k != "smoke"})
        self.kd_cfg = d
        self._kd_vec = None
        self._acc = None
        self.join_report = None

    # ---------------------------------------------------------------- hooks
    def _kd_targets(self):
        if self._kd_vec is None:
            tr = self.tr
            z = np.load(self.cache_path, allow_pickle=False)
            vals = z["q_teacher"] if self.kd_cfg["target"] == "teacher" else z["q_smooth"]
            vec, rep = pool_target_vector(tr.pool_index, tr.offsets_full, z["scene_id"], z["voxel_local"], vals)
            rep["pool_rows"] = int(tr.n)
            rep["pool_rows_with_target"] = int((~np.isnan(vec)).sum())
            rep["expected_hits_per_step"] = rep["pool_rows_with_target"] / max(tr.n, 1) * \
                self.cfg["training"]["batch_size"] * self.cfg["training"]["points_per_sample"]
            if rep["not_in_training_pool"] and not self.smoke:
                raise RuntimeError(f"teacher targets outside the E2 training pool: {rep}")
            self.join_report = rep
            self._kd_vec = torch.from_numpy(vec).to(tr.device)
            self._reset_acc()
        return self._kd_vec

    def _reset_acc(self):
        dev = self.dev
        self._acc = {k: torch.zeros((), device=dev) for k in ("sup", "kd", "hits", "hits_switch", "steps")}
        self._seen = torch.zeros(len(self._kd_vec), dtype=torch.bool, device=self._kd_vec.device)

    def _loss(self, orig):
        run = self
        w = float(self.kd_cfg["weight"])

        def loss_fn(z, lb, t1, t2, cw):
            sup, tgt, valid = orig(z, lb, t1, t2, cw)
            vec = run._kd_targets()
            idx = run.tr.last_idx
            q = vec[idx].to(z.device)
            mask = valid & ~torch.isnan(q)
            lkd, n = kd_loss(z, q, mask)
            a = run._acc
            a["sup"] += sup.detach()
            a["kd"] += lkd.detach()
            a["hits"] += n
            a["hits_switch"] += ((q >= 0.5) & mask).float().sum()
            a["steps"] += 1
            run._seen[idx.to(run._seen.device)[mask.to(run._seen.device)]] = True
            return sup + w * lkd, tgt, valid
        return loss_fn

    def append_history(self, row):
        if "kd_hits" not in row and self._acc is not None:
            a = {k: float(v) for k, v in self._acc.items()}
            st = max(a["steps"], 1.0)
            row.update(train_loss_supervised=a["sup"] / st, train_loss_kd=a["kd"] / st,
                       kd_weighted_share=(self.kd_cfg["weight"] * a["kd"]) / max(a["sup"] + self.kd_cfg["weight"] * a["kd"], 1e-12),
                       kd_hits=a["hits"], kd_hits_switch=a["hits_switch"], kd_hits_per_step=a["hits"] / st,
                       kd_unique_targets_seen_cumulative=int(self._seen.sum()))
            seen = self._seen
            self._reset_acc()
            self._seen = seen  # cumulative coverage
        super().append_history(row)

    def execute(self):
        orig_split, orig_loss, orig_name = T.CachedSplit, T.candidate_loss, T.setting_name
        T.CachedSplit = _RecordingSplitFactory(orig_split).make()
        T.candidate_loss = self._loss(orig_loss)
        exp = self.exp
        T.setting_name = lambda e, s: (f"{exp}_nogate_all" if s == "all" else f"{exp}_budget_{s:.2f}")
        try:
            res = super().execute()
        finally:
            T.CachedSplit, T.candidate_loss, T.setting_name = orig_split, orig_loss, orig_name
        if res == "COMPLETED":
            self._finalize()
        return res

    def _finalize(self):
        lp, fp = self.rd / "checkpoints/last.pth", self.rd / "checkpoints/final_budget.pth"
        if lp.exists() and not fp.exists():
            ck = torch.load(lp, map_location="cpu", weights_only=False)  # own checkpoint
            torch.save({k: ck[k] for k in ("model", "experiment", "dataset", "seed", "config", "config_hash", "ctx_dim",
                                           "backbone", "normalization_sha256", "epoch", "saved_at")}, fp)
        e2 = load_json(run_dir("E2", self.ds, self.seed) / "initialization_manifest.json", {})
        me = load_json(self.rd / "initialization_manifest.json", {})
        save_json(self.rd / "distillation_manifest.json", {
            "experiment": self.exp, "distillation": self.kd_cfg, "join_report": self.join_report,
            "initial_state_sha256": me.get("initial_state_sha256"),
            "E2_initial_state_sha256": e2.get("initial_state_sha256"),
            "identical_initial_state_to_E2": bool(e2) and me.get("initial_state_sha256") == e2.get("initial_state_sha256"),
            "trainable_parameters": me.get("trainable_parameters"),
            "E2_trainable_parameters": e2.get("trainable_parameters"),
            "teacher_targets_seen_total": int(self._seen.sum()) if self._acc is not None else None})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=EXPS)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--teacher-cache", default=None)
    ap.add_argument("--kd-weight", type=float, default=None)
    ap.add_argument("--stop-after-epoch", type=int, default=None)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, T._on_signal)
    signal.signal(signal.SIGINT, T._on_signal)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rd = Path(a.out) if a.out else None
    try:
        r = DistillationRun(a.exp, a.dataset, a.seed, dev, smoke=a.smoke, rd=rd, stop_after_epoch=a.stop_after_epoch,
                            teacher_cache=a.teacher_cache, kd_weight=a.kd_weight)
        res = r.execute()
    except T.RunLocked as e:
        print(f"LOCKED: {e}", flush=True)
        sys.exit(T.EXIT_LOCKED)
    except Exception:
        print(traceback.format_exc(), flush=True)
        sys.exit(T.EXIT_FAILED)
    print(f"RESULT {res}", flush=True)
    sys.exit({"COMPLETED": 0, "ALREADY_COMPLETE": 0, "INTERRUPTED_RESUMABLE": T.EXIT_INTERRUPTED,
              "NUMERICAL_FAILURE": T.EXIT_NUMERICAL}.get(res, T.EXIT_FAILED))


if __name__ == "__main__":
    main()
