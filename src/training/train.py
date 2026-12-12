"""Command-line runner (same code path as notebooks/01_Previous_Work_Training.ipynb).

Examples
  python -m src.training.train --dataset Toronto3D --model RandLANet
  python -m src.training.train --dataset Toronto3D --model KPConv --override model_cfg.batch_size=4
  python -m src.training.train --dataset Toronto3D --model DGCNN --eval-only
  python -m src.training.train --dataset Toronto3D --model DGCNN --smoke      # preflight checks

Exit codes: 0 ok, 1 error, 75 CUDA OOM (runner may reduce batch size), 76 HDD not mounted.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from src.datasets.dataset_info import IGNORE
from src.training.trainer import EXIT_HDD, EXIT_OOM, Experiment, HDDError, load_config, to_device
from src.utils.common import PROJECT_ROOT, atomic_write_json, now, read_json


def default_exp_dir(dataset, model):
    return PROJECT_ROOT / "outputs/previous_work" / dataset / model


SMOKE_OVERRIDES = ["train.min_epochs=1", "train.max_epochs=1", "train.extension_max_epochs=1",
                   "model_cfg.steps_per_epoch=4", "smoke_max_points=200000", "eval.latency_batches=3",
                   "eval.latency_warmup_batches=1"]


def run_smoke(dataset, model, device, out_dir, overrides=None):
    """Lightweight preflight: real patch/batch sizes, tiny spatial subsets, few steps."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        import shutil
        shutil.rmtree(out_dir)
    res = {"dataset": dataset, "model": model, "device": device, "started": now(), "checks": {}}
    chk = res["checks"]
    t_start = time.time()
    try:
        cfg = load_config(dataset, model, SMOKE_OVERRIDES + list(overrides or []))
        exp = Experiment(dataset, model, cfg, out_dir, device=device, smoke=True, log_to_console=False)
        exp.write_static_artifacts()
        res["trainable_parameters"] = exp.n_params
        tr = exp.cloud("train")
        allowed = set(range(exp.C)) | {IGNORE}
        chk["dataset_loading"] = bool(tr.sizes.sum() > 0)
        chk["label_mapping"] = all(set(np.unique(l).tolist()) <= allowed for l in tr.labels)
        # ---- one real batch: shapes, forward, backward, finite loss/grads, parameter update
        loader = exp.train_loader(2)
        batch = to_device(next(iter(loader)), exp.device)
        exp.model.train()
        if exp.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        before = [p.detach().clone() for p in exp.model.parameters()]
        logits = exp.forward(batch)
        labels = batch["labels"].reshape(-1)
        n_in = sum(batch["lengths"])
        chk["input_shape"] = (int(labels.numel()) == n_in)
        chk["output_shape"] = list(logits.shape) == [n_in, exp.C]
        loss = exp.loss_fn(logits, labels)
        chk["forward_finite_loss"] = bool(torch.isfinite(loss))
        loss.backward()
        grads = [p.grad for p in exp.model.parameters() if p.requires_grad]
        chk["backward_grads_finite"] = all(g is None or bool(torch.isfinite(g).all()) for g in grads)
        chk["backward_grads_nonzero_fraction"] = float(np.mean([g is not None and float(g.abs().sum()) > 0
                                                                for g in grads]))
        exp.optimizer.step()
        exp.optimizer.zero_grad(set_to_none=True)
        chk["parameters_updated"] = any(not torch.equal(a, p.detach()) for a, p in zip(before, exp.model.parameters()))
        # ---- ignore-label handling: ignored points must not influence the loss
        lab2 = labels.clone()
        half = labels.numel() // 2
        lab2[:half] = IGNORE
        with torch.no_grad():
            lg = logits.detach()
            l_mask = exp.loss_fn(lg, lab2)
            l_ref = exp.loss_fn(lg[half:], labels[half:])
        chk["ignore_label_handling"] = bool(torch.allclose(l_mask, l_ref, atol=1e-5) or
                                            (torch.isnan(l_mask) and torch.isnan(l_ref)))
        chk["mixed_precision_bf16"] = bool(exp.amp)
        # ---- timing / memory of real-size training steps (through the normal fit loop)
        t0 = time.time()
        exp.fit(resume=False)
        h = exp.state["history"][-1]
        res["train_seconds_per_step"] = h["train_seconds"] / cfg["model_cfg"]["steps_per_epoch"]
        res["gpu_peak_mem_gb_train_and_val"] = h["gpu_peak_mem_gb"]
        chk["checkpoint_saving"] = (out_dir / "checkpoints/last.pth").exists() and (out_dir / "checkpoints/best.pth").exists()
        sd_saved = {k: v.clone() for k, v in exp.model.state_dict().items()}
        # ---- checkpoint loading + resumption (new process-like object continues at epoch 2)
        cfg2 = copy.deepcopy(cfg)
        cfg2["train"]["max_epochs"] = cfg2["train"]["extension_max_epochs"] = 2
        exp2 = Experiment(dataset, model, cfg2, out_dir, device=device, smoke=True, log_to_console=False)
        exp2.load_checkpoint("last.pth")
        chk["checkpoint_loading"] = all(torch.equal(sd_saved[k], v) for k, v in exp2.model.state_dict().items())
        exp2._clouds = exp._clouds
        exp2._coverage = exp._coverage
        exp2.state["max_epochs"], exp2.state["training_finished"] = 2, False
        exp2.fit(resume=False)  # state already restored above
        chk["training_resumption"] = exp2.state["epoch"] == 2 and len(exp2.state["history"]) == 2
        # ---- final evaluation, metrics, export, index preservation, full-res reconstruction
        val, held = exp2.final_evaluation(export_splits=("train", "validation", "heldout"))
        vf = val["validation_full_resolution"]
        chk["metric_computation"] = np.isfinite(vf["OA"]) and np.isfinite(vf["mIoU"]) and vf["n_points"] > 0
        chk["prediction_reconstruction_full_resolution"] = held["heldout_full_resolution"]["n_points"] > 0
        ok_idx = True
        for split in ("validation", "heldout", "train"):
            man = read_json(out_dir / f"predictions/{split}/manifest.json")
            for scene in man["files"]:
                si = np.load(out_dir / f"predictions/{split}/{scene}_sub_index.npy")
                lab = np.load(out_dir / f"predictions/{split}/{scene}_labels.npy")
                ref = np.load(PROJECT_ROOT / "datasets/processed" / dataset / scene / "sub_labels.npy", mmap_mode="r")
                ok_idx &= bool(np.array_equal(np.asarray(ref[si]), lab))
        chk["point_index_preservation"] = ok_idx
        chk["artifact_export"] = all((out_dir / f).exists() for f in [
            "summary.md", "metrics/validation_metrics.json", "metrics/per_class_metrics.csv",
            "metrics/confusion_matrix.csv", "metrics/confusion_matrix.npy", "training_history.csv",
            "model_summary.json", "config.yaml", "environment.json"])
        res["inference_latency"] = val.get("inference_latency")
        # ---- oracle check of the coverage/propagation/reprojection path: feeding one-hot ground
        # truth as "logits" must reproduce the labels (exactly when N == M; via nearest-neighbour
        # propagation when N < M)
        orig_forward = exp2.forward

        def oracle(b):
            lab = b["labels"].reshape(-1).clone()
            lab[lab == IGNORE] = 0
            return torch.nn.functional.one_hot(lab, exp2.C).float() * 10

        exp2.forward = oracle
        lo, _ = exp2.infer("validation")
        om, _ = exp2.evaluate_sub("validation", lo)
        of, _ = exp2.full_resolution_eval("validation", lo)
        exp2.forward = orig_forward
        full_patch = cfg["model_cfg"]["patch"]["N"] == cfg["model_cfg"]["patch"]["M"]
        res["oracle_val_OA_subsampled"], res["oracle_val_OA_full_resolution"] = om["OA"], of["OA"]
        chk["prediction_mapping_oracle"] = om["OA"] > (0.999 if full_patch else 0.8)
        # ---- small overfitting test on one fixed batch
        m = exp2.model
        m.train()
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        losses = []
        for _ in range(60):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=exp2.amp):
                out = m(batch)
            l = exp2.loss_fn(out.float().reshape(-1, exp2.C), labels)
            opt.zero_grad()
            l.backward()
            opt.step()
            losses.append(float(l))
        res["overfit_losses_first_last"] = [losses[0], losses[-1]]
        chk["overfit_small_batch"] = losses[-1] < 0.7 * losses[0]
        if exp.device.type == "cuda":
            res["gpu_peak_mem_gb_overall"] = torch.cuda.max_memory_allocated() / 1e9
        res["passed"] = all(bool(v) for k, v in chk.items() if k != "backward_grads_nonzero_fraction") \
            and chk["backward_grads_nonzero_fraction"] > 0.9
    except torch.cuda.OutOfMemoryError as e:
        res["passed"], res["error"] = False, f"CUDA OOM: {e}"
        res["oom"] = True
    except Exception as e:
        res["passed"], res["error"] = False, f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()
    res["seconds"] = round(time.time() - t_start, 1)
    res["finished"] = now()
    res["checks"] = {k: (bool(v) if not isinstance(v, float) else v) for k, v in chk.items()}
    atomic_write_json(out_dir / "smoke_result.json", res)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["Toronto3D", "ParisLille3D"])
    ap.add_argument("--model", required=True, choices=["PointNet2_MSG", "DGCNN", "KPConv", "RandLANet"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--override", action="append", default=[], help="dotted.key=value (YAML scalar)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--smoke", action="store_true", help="preflight checks into <output>/preflight")
    ap.add_argument("--force", action="store_true", help="re-run evaluation even if COMPLETED")
    args = ap.parse_args(argv)
    overrides = list(args.override)
    if args.seed is not None:
        overrides.append(f"seed={args.seed}")
    exp_dir = Path(args.output_dir) if args.output_dir else default_exp_dir(args.dataset, args.model)
    if args.smoke:
        res = run_smoke(args.dataset, args.model, args.device, exp_dir / "preflight", overrides)
        print(json.dumps({k: v for k, v in res.items() if k != "traceback"}, indent=1, default=str))
        if res.get("oom"):
            return EXIT_OOM
        return 0 if res["passed"] else 1
    exp = None
    try:
        st = read_json(exp_dir / "status.json", {})
        if st.get("status") == "COMPLETED" and not args.force and not args.eval_only:
            print(f"{exp_dir} already COMPLETED; nothing to do")
            return 0
        cfg = load_config(args.dataset, args.model, overrides)
        exp = Experiment(args.dataset, args.model, cfg, exp_dir, device=args.device)
        exp.write_static_artifacts()
        exp.log.info("=== start %s / %s, params %d, overrides %s", args.dataset, args.model, exp.n_params, overrides)
        if not args.eval_only:
            adj = [o for o in overrides if "batch_size" in o or "accum_steps" in o]
            exp.pending_adjustments = [adj] if adj else []
            exp.fit(resume=not args.no_resume)
        else:
            exp.load_checkpoint("last.pth")
        exp.final_evaluation()
        exp.status("COMPLETED", finished=now())
        exp.log.info("=== COMPLETED")
        return 0
    except torch.cuda.OutOfMemoryError as e:
        if exp is not None:
            exp.log.error("CUDA OOM: %s", e)
            exp.status("OOM", error=str(e)[:500])
        return EXIT_OOM
    except HDDError as e:
        if exp is not None:
            exp.log.error("HDD check failed: %s", e)
        print("HDD check failed:", e, file=sys.stderr)
        return EXIT_HDD
    except Exception as e:
        tb = traceback.format_exc()
        if exp is not None:
            exp.log.error("FAILED: %s\n%s", e, tb)
            exp.status("FAILED", error=f"{type(e).__name__}: {e}"[:1000])
        print(tb, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
