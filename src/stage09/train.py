"""Stage 09 command-line runner (PTv3 / LitePT baselines). Development train/validation data only.

  python -m src.stage09.train --run ptv3_toronto              # official run (resumes from last.pth)
  python -m src.stage09.train --run ptv3_toronto --smoke      # preflight checks -> outputs/stage09/preflight/<run>
  python -m src.stage09.train --run ptv3_toronto --profile    # full-data timing / memory estimate (preflight)

Exit codes: 0 ok, 1 error, 75 CUDA OOM, 76 HDD not mounted.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from src.datasets.dataset_info import IGNORE
from src.stage09.experiment import RUNS, S09_OUT, Stage09Experiment, load_s09_config
from src.training.trainer import EXIT_HDD, EXIT_OOM, HDDError, to_device
from src.utils.common import PROJECT_ROOT, atomic_write_json, now, read_json

SMOKE_OVERRIDES = ["train.min_epochs=1", "train.max_epochs=1", "train.extension_max_epochs=1",
                   "model_cfg.steps_per_epoch=6", "smoke_max_points=200000", "eval.latency_batches=3",
                   "eval.latency_warmup_batches=1"]


def run_dir(run, seed=42):
    return S09_OUT / f"{run}_seed{seed}"


def run_smoke(run, device, out_dir, overrides=None):
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    res = {"run": run, "device": device, "started": now(), "checks": {}, "scope": "SMOKE TEST (not a result)",
           "data": "development train/validation only (spatial subsets of <= 200k points per scene)"}
    chk = res["checks"]
    t_start = time.time()
    try:
        cfg = load_s09_config(run, SMOKE_OVERRIDES + list(overrides or []))
        exp = Stage09Experiment(cfg, out_dir, device=device, smoke=True, log_to_console=False)
        chk["01_model_initialization"] = exp.n_params > 0
        exp.write_static_artifacts()
        res["trainable_parameters"], res["total_parameters"] = exp.n_params, exp.n_params_total
        tr = exp.cloud("train")
        chk["02_dataset_loading"] = bool(tr.sizes.sum() > 0) and exp.cloud("validation").sizes.sum() > 0
        allowed = set(range(exp.C)) | {IGNORE}
        chk["06_class_mapping"] = all(set(np.unique(l).tolist()) <= allowed for l in tr.labels) \
            and len(exp.class_names) == exp.C and exp.model.seg_head.out_features == exp.C
        loader = exp.train_loader(2)
        batch = to_device(next(iter(loader)), exp.device)
        n_in = sum(batch["lengths"])
        V = int(batch["v_coord"].shape[0])
        chk["03_input_feature_dims"] = list(batch["v_coord"].shape) == [V, 3] \
            and cfg["model_cfg"]["arch"]["in_channels"] == 3
        off = batch["v_offset"]
        chk["04_batch_offset_construction"] = (int(off[-1]) == V and len(off) == cfg["model_cfg"]["batch_size"]
                                               and bool((off.diff() > 0).all()) and n_in == batch["labels"].numel()
                                               and int(batch["v_inverse"].min()) == 0
                                               and int(batch["v_inverse"].max()) == V - 1
                                               and sum(batch["v_lengths"]) == V)
        res["voxel_dedup_fraction_of_points"] = 1.0 - V / n_in
        exp.model.train()
        if exp.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        before = [p.detach().clone() for p in exp.model.parameters()]
        labels = batch["labels"].reshape(-1)
        # GradScaler starts at scale 65536: the first steps may overflow in fp16 and are skipped by design
        # (scale halves each time). Repeat on the same batch until an unskipped step (<= 10 attempts).
        res["gradscaler_skipped_attempts"] = 0
        for attempt in range(10):
            logits = exp.forward(batch)
            loss = exp.loss_fn(logits, labels)
            exp.scaler.scale(loss).backward()
            exp.scaler.unscale_(exp.optimizer)
            grads = [p.grad for p in exp.model.parameters() if p.requires_grad]
            finite = all(g is None or bool(torch.isfinite(g).all()) for g in grads)
            if finite:
                break
            res["gradscaler_skipped_attempts"] += 1
            exp.scaler.step(exp.optimizer)  # skipped internally (inf found)
            exp.scaler.update()
            exp.optimizer.zero_grad(set_to_none=True)
        chk["05_output_shape"] = list(logits.shape) == [n_in, exp.C]
        chk["07_forward_finite"] = bool(torch.isfinite(logits).all())
        chk["08_loss_finite"] = bool(torch.isfinite(loss))
        chk["11_gradients_finite"] = finite
        res["gradscaler_scale_at_first_update"] = exp.scaler.get_scale()
        nz = float(np.mean([g is not None and float(g.abs().sum()) > 0 for g in grads]))
        res["grads_nonzero_fraction"] = nz
        chk["09_backward"] = nz > 0.9
        exp.scaler.step(exp.optimizer)
        exp.scaler.update()
        exp.optimizer.zero_grad(set_to_none=True)
        chk["10_optimizer_update"] = any(not torch.equal(a, p.detach()) for a, p in zip(before, exp.model.parameters()))
        chk["12_mixed_precision"] = bool(exp.amp and exp.scaler.is_enabled() and exp.amp_dtype == torch.float16)
        # ignore-label handling
        lab2 = labels.clone()
        half = labels.numel() // 2
        lab2[:half] = IGNORE
        with torch.no_grad():
            lg = logits.detach()
            chk["ignore_label_handling"] = bool(torch.allclose(exp.loss_fn(lg, lab2), exp.loss_fn(lg[half:], labels[half:]),
                                                               atol=1e-5))
        # prediction ordering / correspondence: (a) points of one voxel share logits; (b) permuting the points
        # of a patch permutes the outputs (same RNG seed for the order shuffle, eval mode)
        exp.model.eval()
        with torch.no_grad():
            from src.stage09.data import collate_sparse, voxelize
            torch.manual_seed(0)
            o1 = exp.forward(batch)
            inv = batch["v_inverse"]
            vmax = torch.full((V, exp.C), -1e9, device=o1.device).index_reduce_(0, inv, o1, "amax")
            vmin = torch.full((V, exp.C), 1e9, device=o1.device).index_reduce_(0, inv, o1, "amin")
            chk["18a_voxel_to_point_mapping"] = bool(torch.equal(vmax, vmin)) and bool(torch.equal(vmax[inv], o1))
            # permuting the voxels of every patch (representative points first, in a random order) must permute
            # the outputs identically (eval mode, same RNG seed for the serialization-order shuffle)
            items = [loader.dataset[j] for j in range(cfg["model_cfg"]["batch_size"])]
            rng = np.random.default_rng(1)
            b0 = to_device(collate_sparse(items, exp.mcfg["pipeline"]), exp.device)
            torch.manual_seed(0)
            out0 = exp.forward(b0)
            perm_items, orders = [], []
            for it in items:
                first, _, _ = voxelize(it["xyz"], exp.mcfg["pipeline"]["grid_size"])
                order = np.concatenate([first[rng.permutation(len(first))],
                                        np.setdiff1d(np.arange(len(it["xyz"])), first)])
                perm_items.append(dict(it, xyz=it["xyz"][order], labels=it["labels"][order], pidx=it["pidx"][order]))
                orders.append(order)
            b1 = to_device(collate_sparse(perm_items, exp.mcfg["pipeline"]), exp.device)
            torch.manual_seed(0)
            out1 = exp.forward(b1)
            errs, o_off = [], 0
            for order, L in zip(orders, b0["lengths"]):
                ref = out0[o_off:o_off + L][torch.from_numpy(order).to(out0.device)]
                errs.append(float((out1[o_off:o_off + L] - ref).abs().max()))
                o_off += L
            res["permutation_max_abs_logit_diff"] = max(errs)
            res["logit_abs_max"] = float(out0.abs().max())
            res["permutation_argmax_agreement"] = float(
                (out1.argmax(1) == torch.cat([out0[sum(b0["lengths"][:j]):sum(b0["lengths"][:j + 1])][
                    torch.from_numpy(o).to(out0.device)] for j, o in enumerate(orders)]).argmax(1)).float().mean())
            chk["18b_permutation_equivariance"] = res["permutation_argmax_agreement"] > 0.999
        exp.model.train()
        # timing / memory of real-size steps through the normal fit loop + validation
        exp.fit(resume=False)
        h = exp.state["history"][-1]
        res["train_seconds_per_step_incl_warmup"] = h["train_seconds"] / cfg["model_cfg"]["steps_per_epoch"]
        res["gpu_peak_mem_gb_train_and_val"] = h["gpu_peak_mem_gb"]
        chk["13_gpu_memory_within_budget"] = h["gpu_peak_mem_gb"] < 22.0
        chk["14_validation_metric_computation"] = bool(np.isfinite(h["val_mIoU"]) and np.isfinite(h["val_OA"]))
        cdir = out_dir / "checkpoints"
        chk["15_checkpoint_saving"] = all((cdir / f).exists() for f in ("last.pth", "best.pth", "final.pth"))
        sd_saved = {k: v.clone() for k, v in exp.model.state_dict().items()}
        cfg2 = copy.deepcopy(cfg)
        cfg2["train"]["max_epochs"] = cfg2["train"]["extension_max_epochs"] = 2
        exp2 = Stage09Experiment(cfg2, out_dir, device=device, smoke=True, log_to_console=False)
        ck = exp2.load_checkpoint("last.pth")
        chk["16_checkpoint_loading"] = all(torch.equal(sd_saved[k], v) for k, v in exp2.model.state_dict().items()) \
            and ck.get("scaler") is not None and ck["state"]["epoch"] == 1
        exp2._clouds, exp2._coverage = exp._clouds, exp._coverage
        exp2.state["max_epochs"], exp2.state["training_finished"] = 2, False
        exp2.fit(resume=False)
        chk["17_checkpoint_resume"] = exp2.state["epoch"] == 2 and len(exp2.state["history"]) == 2 \
            and exp2.state["optimizer_updates"] + exp2.state["amp_skipped_steps"] == 2 * cfg["model_cfg"]["steps_per_epoch"]
        val = exp2.final_evaluation()
        vf = val["validation_full_resolution"]
        chk["14b_final_validation_metrics"] = bool(np.isfinite(vf["OA"]) and np.isfinite(vf["mIoU"]) and vf["n_points"] > 0)
        man = read_json(out_dir / "predictions/validation/manifest.json")
        ok_idx = True
        for scene in man["files"]:
            si = np.load(out_dir / f"predictions/validation/{scene}_sub_index.npy")
            lab = np.load(out_dir / f"predictions/validation/{scene}_labels.npy")
            ref = np.load(PROJECT_ROOT / "datasets/processed" / cfg["dataset"] / scene / "sub_labels.npy", mmap_mode="r")
            ok_idx &= bool(np.array_equal(np.asarray(ref[si]), lab))
        chk["18c_prediction_index_preservation"] = ok_idx
        chk["no_heldout_artifacts"] = not (out_dir / "predictions/heldout").exists() and \
            not (out_dir / "metrics/heldout_metrics.json").exists()
        # oracle through coverage inference + full-resolution reprojection: one-hot labels as logits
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
        res["oracle_val_OA_subsampled"], res["oracle_val_OA_full_resolution"] = om["OA"], of["OA"]
        chk["18d_prediction_mapping_oracle"] = om["OA"] > 0.999
        # small overfit test on one fixed batch
        m = exp2.model
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        sc = torch.amp.GradScaler("cuda")
        losses = []
        for _ in range(60):
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(batch)
            l = exp2.loss_fn(out.float().reshape(-1, exp2.C), labels)
            opt.zero_grad()
            sc.scale(l).backward()
            sc.step(opt)
            sc.update()
            losses.append(float(l))
        res["overfit_losses_first_last"] = [losses[0], losses[-1]]
        chk["overfit_small_batch"] = losses[-1] < 0.7 * losses[0]
        if exp.device.type == "cuda":
            res["gpu_peak_mem_gb_overall"] = torch.cuda.max_memory_allocated() / 1e9
        res["passed"] = all(bool(v) for v in chk.values())
    except torch.cuda.OutOfMemoryError as e:
        res["passed"], res["error"], res["oom"] = False, f"CUDA OOM: {e}", True
    except Exception as e:
        res["passed"], res["error"] = False, f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()
    res["seconds"] = round(time.time() - t_start, 1)
    res["finished"] = now()
    res["checks"] = {k: bool(v) for k, v in chk.items()}
    atomic_write_json(out_dir / "smoke_result.json", res)
    return res


def run_profile(run, device, out_dir, overrides=None, n_steps=40, warmup=8):
    """Preflight resource estimate on the full development train / validation clouds (random-init model;
    the validation numbers are discarded)."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cfg = load_s09_config(run, list(overrides or []) + [f"model_cfg.steps_per_epoch={n_steps}"])
    exp = Stage09Experiment(cfg, out_dir, device=device, log_to_console=False)
    res = {"run": run, "scope": "PREFLIGHT PROFILE (timing only, not a result)", "started": now(),
           "trainable_parameters": exp.n_params, "batch_size": cfg["model_cfg"]["batch_size"],
           "accum_steps": cfg["model_cfg"].get("accum_steps", 1), "points_per_sample": cfg["model_cfg"]["patch"]["N"]}
    try:
        t0 = time.time()
        exp.cloud("train"), exp.cloud("validation")
        res["load_seconds"] = time.time() - t0
        loader = exp.train_loader(n_steps * cfg["model_cfg"].get("accum_steps", 1))
        torch.cuda.reset_peak_memory_stats()
        exp.model.train()
        times, vox = [], []
        t = time.time()
        for i, b in enumerate(loader):
            b = to_device(b, exp.device)
            logits = exp.forward(b)
            loss = exp.loss_fn(logits, b["labels"].reshape(-1))
            exp.scaler.scale(loss).backward()
            exp.scaler.step(exp.optimizer)
            exp.scaler.update()
            exp.optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            now_t = time.time()
            if i >= warmup:
                times.append(now_t - t)
            vox.append(int(b["v_coord"].shape[0]))
            t = now_t
        res["train_seconds_per_step_median"] = float(np.median(times))
        res["train_seconds_per_step_mean"] = float(np.mean(times))
        res["voxels_per_batch_mean"] = float(np.mean(vox))
        res["train_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        res["train_peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 1e9
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        cov = exp.coverage("validation")
        res["coverage_build_seconds"] = time.time() - t
        res["validation_patches"] = len(cov)
        t = time.time()
        lv, _ = exp.infer("validation")
        res["validation_infer_seconds"] = time.time() - t
        res["val_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        spe = load_s09_config(run)["model_cfg"]["steps_per_epoch"]
        acc = cfg["model_cfg"].get("accum_steps", 1)
        res["estimated_epoch_seconds"] = res["train_seconds_per_step_mean"] * spe * acc + res["validation_infer_seconds"]
        res["estimated_hours_100_epochs"] = res["estimated_epoch_seconds"] * 100 / 3600
        res["passed"] = True
    except torch.cuda.OutOfMemoryError as e:
        res["passed"], res["oom"], res["error"] = False, True, str(e)[:300]
    except Exception as e:
        res["passed"], res["error"], res["traceback"] = False, f"{type(e).__name__}: {e}", traceback.format_exc()
    res["finished"] = now()
    atomic_write_json(out_dir / "profile_result.json", res)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, choices=RUNS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--override", action="append", default=[], help="dotted.key=value (YAML scalar)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args(argv)
    if args.smoke:
        res = run_smoke(args.run, args.device, S09_OUT / "preflight" / args.run, args.override)
        print(json.dumps({k: v for k, v in res.items() if k != "traceback"}, indent=1, default=str))
        if res.get("traceback"):
            print(res["traceback"], file=sys.stderr)
        return EXIT_OOM if res.get("oom") else (0 if res["passed"] else 1)
    if args.profile:
        res = run_profile(args.run, args.device, S09_OUT / "preflight" / f"{args.run}_profile", args.override)
        print(json.dumps({k: v for k, v in res.items() if k != "traceback"}, indent=1, default=str))
        if res.get("traceback"):
            print(res["traceback"], file=sys.stderr)
        return EXIT_OOM if res.get("oom") else (0 if res["passed"] else 1)
    cfg = load_s09_config(args.run, args.override)
    exp_dir = Path(args.output_dir) if args.output_dir else run_dir(args.run, cfg["seed"])
    exp = None
    import fcntl
    exp_dir.mkdir(parents=True, exist_ok=True)
    lockf = open(exp_dir / ".train.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"another Stage 09 trainer holds {exp_dir}/.train.lock - refusing a duplicate run", file=sys.stderr)
        return 1
    try:
        st = read_json(exp_dir / "status.json", {})
        if st.get("status") == "COMPLETED":
            print(f"{exp_dir} already COMPLETED; nothing to do")
            return 0
        exp = Stage09Experiment(cfg, exp_dir, device=args.device)
        exp.write_static_artifacts()
        exp.log.info("=== start %s (%s / %s), params %d trainable / %d total, overrides %s", exp.run_name,
                     cfg["model"], cfg["dataset"], exp.n_params, exp.n_params_total, args.override)
        adj = [o for o in args.override if "batch_size" in o or "accum_steps" in o]
        exp.pending_adjustments = [adj] if adj else []
        exp.fit(resume=not args.no_resume)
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
