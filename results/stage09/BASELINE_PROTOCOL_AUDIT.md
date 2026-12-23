# Stage 09 — Audit of the previous-work baseline protocol

Date: 2026-12-13. Purpose: record the effective settings of the four original "Previous Work" baselines
(PointNet++ MSG, DGCNN, RandLA-Net, KPConv), which are the reference for the two new Stage 09 baselines.
The later refinement-head stages (E0–E6) are **not** used as the reference.

## Sources read and verified

- `configs/default.yaml`: shared protocol, frozen before the baseline training.
- `configs/models/{PointNet2_MSG,DGCNN,RandLANet,KPConv}.yaml`: per-model settings.
- `src/datasets/dataset_info.py`: frozen split and preprocessing protocol.
- `src/datasets/patch_dataset.py`: patches, augmentation, coverage inference.
- `src/datasets/preprocess.py`: 0.06 m grid subsampling and class weights.
- `src/training/trainer.py`, `src/training/train.py`, `src/training/run_queue.py`: training engine, CLI and queue.
- `src/evaluation/metrics.py`: metric definitions.
- The effective artifacts of the eight finished runs, on the server under
  `outputs/previous_work/<dataset>/<model>/`: `config.yaml`, `model_summary.json`, `status.json`,
  `training_history.csv`, `training.log` and `checkpoints/`.

## Shared protocol (identical for the four baselines)

| Item | Effective value |
|---|---|
| Random seed | 42 (`seed`), split seed 42 |
| Dataset locations | `datasets/processed/<dataset>/<scene>/{sub_xyz,sub_labels,split,raw_to_sub,raw_labels}.npy` (server) |
| Training pool / held-out | Toronto-3D L001, L003, L004 / L002. Paris-Lille-3D Lille1_1, Lille1_2, Paris / Lille2 (held-out never used in training) |
| Train / validation split | 15 % of each training-pool scene (by subsampled points) is validation, along the scene's principal axis, with a 5 m spatial buffer (`val_fraction 0.15`, `buffer_m 5.0`) |
| Label mapping | Toronto-3D: raw 0 → ignore (255), raw 1–8 → 0–7 (Road, Road_marking, Natural, Building, Utility_line, Pole, Car, Fence). Paris-Lille-3D: coarse 10-class benchmark, raw 0 → ignore, raw 1–9 → 0–8 (Ground, Building, Pole, Bollard, Trash_can, Barrier, Pedestrian, Car, Natural) |
| Voxel preprocessing | 0.06 m grid subsampling (barycentres); `raw_to_sub` maps every original point to its voxel |
| Input features | XYZ relative to the patch centre only (no RGB, no intensity) |
| Point sampling | KNN patch of M points around a random training centre; N of the M points fed to the model |
| Augmentation (train only) | z-rotation U(0, 2π), scale U(0.9, 1.1), x-flip p = 0.5, jitter σ = 0.01 clipped at 5σ |
| Loss | Class-weighted cross-entropy, weights = 1/√(train class frequency), normalised; ignore 255 |
| Steps per epoch | 500 optimizer steps |
| Epochs | min 50, max 100; one validation-only decision at epoch 100 to extend to 200 (best reached in the last 10 epochs and ≥ 0.005 gain over the previous 10) |
| Validation | every epoch, deterministic coverage inference of every validation point; mIoU at 0.06 m resolution |
| Early stopping | patience 20 validation epochs, min_delta 0.001 (0–1 mIoU scale), only after the minimum epochs |
| Mixed precision | bf16 autocast, no GradScaler |
| Gradient clipping | norm 100 (safety guard) |
| Checkpoints | `best.pth` (max validation mIoU) and `last.pth` (resumable), written atomically (tmp file + `os.replace`). No periodic snapshots. Resumable state: model, optimizer, scheduler epoch, training state, RNG states, config hash |
| Checkpoint selection | maximum validation mIoU (sub-resolution) |
| Final evaluation | `best.pth`: validation at sub- and full resolution. The baselines also evaluated held-out in the same call; Stage 09 does **not** |
| Metrics | Computed from a confusion matrix over labelled points. OA; IoU_c = TP/(TP+FP+FN); mIoU = mean over classes with TP+FP+FN > 0; mAcc and macro-F1 over classes with support; top-k. Fractions in [0, 1]; class order as in `dataset_info.py` |
| Output layout | `config.yaml`, `model_architecture.txt`, `model_summary.json`, `environment.json`, `training_history.csv`, `resource_usage.csv`, `training.log`, `status.json`, `checkpoints/`, `metrics/`, `predictions/<split>/`, `summary.md` |
| Logging | `training_history.csv` columns: epoch, train_loss, train_acc, val_loss, val_OA, val_mIoU, val_mAcc, lr, epoch_seconds, train_seconds, val_seconds, gpu_peak_mem_gb, optimizer_updates, best_val_mIoU. Heartbeat every 25 steps in `status.json` |

## Per-model settings (official recipes of each architecture, effective values)

| Model | Trainable params (Toronto / Paris) | Patch M / N | Batch × accum | Workers | Optimizer | LR schedule (per epoch) | Epochs run (T / P) | Best epoch (T / P) | Best val mIoU (T / P) |
|---|---|---|---|---|---|---|---|---|---|
| PointNet++ MSG | 1,882,336 / 1,882,465 | 16,384 / 4,096 | 16 × 1 | 6 | Adam lr 1e-3, wd 1e-4 | ×0.7 every 10 epochs, min 1e-5 | 80 / 100 | 60 / 82 | 0.7410 / 0.8837 |
| DGCNN | 981,504 / 981,760 | 16,384 / 4,096 | 16 × 1 | 6 | SGD lr 0.1, momentum 0.9, wd 1e-4 | cosine to 1e-3 over 100 epochs | 117 (extended) / 100 | 115 / 100 | 0.7432 / 0.7824 |
| RandLA-Net | 4,984,040 / 4,984,073 | 65,536 / 65,536 | 4 × 1 | 8 | Adam lr 1e-2 | ×0.95 per epoch | 60 / 93 | 40 / 73 | 0.7370 / 0.8380 |
| KPConv | 18,341,000 / 18,341,129 | 16,384 / 16,384 | 6 × 1 | 8 | SGD lr 1e-2, momentum 0.98, wd 1e-3 | ×0.1 every 150 epochs (γ = 0.98477) | 66 / 65 | 46 / 45 | 0.7159 / 0.8001 |

Validation mIoU values are sub-resolution best-epoch values copied from `status.json`. They are shown only to
document the audit, not as a comparison. No batch adjustments were recorded for any of the eight runs
(`adjustments: none`), and all eight runs are COMPLETED.

**Main finding.** Each baseline kept its architecture's official optimizer, learning rate, schedule, sample size
and batch size. Everything else was shared: data, splits, input, augmentation, loss, steps per epoch, epoch
budget, early stopping, validation, checkpoint selection and metrics. Stage 09 follows the same rule: the shared
protocol is inherited unchanged from `configs/default.yaml`, and the model-specific settings come from the
official PTv3 / LitePT outdoor recipes. See `CONFIG_COMPARISON.csv` and `IMPLEMENTATION_REPORT.md`.
