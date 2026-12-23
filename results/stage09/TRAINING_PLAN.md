# Stage 09 — Training plan (frozen before the first official training step)

Protocol freeze: `research_logs/stage09/PROTOCOL_FREEZE.json`, 2026-12-13 20:18 (+07).
Aggregate SHA-256 `6da33cbb5daf5e24a44ed0d3446777dce4dc1dfc27072eb3fa9bbd8d0f620ed5` over 24 files: the Stage 09
code and configs, `configs/default.yaml`, and the reused trainer, data pipeline and metrics.

## Official runs: exactly four, executed sequentially

| Run | Experiment | Model | Dataset | Seed | Config | Output directory (server) |
|---|---|---|---|---|---|---|
| 01 | ptv3_approx | PTv3 | Toronto-3D | 42 | `configs/stage09/ptv3_toronto.yaml` | `outputs/stage09/ptv3_toronto_seed42/` |
| 02 | ptv3_approx | PTv3 | Paris-Lille-3D | 42 | `configs/stage09/ptv3_paris.yaml` | `outputs/stage09/ptv3_paris_seed42/` |
| 03 | litept_approx | LitePT-S | Toronto-3D | 42 | `configs/stage09/litept_toronto.yaml` | `outputs/stage09/litept_toronto_seed42/` |
| 04 | litept_approx | LitePT-S | Paris-Lille-3D | 42 | `configs/stage09/litept_paris.yaml` | `outputs/stage09/litept_paris_seed42/` |

There is one seed per model and dataset, as for the original baselines. Smoke tests and profiling are kept
separately in `outputs/stage09/preflight/` and are not results.

## Effective settings

- **Shared with the four previous baselines** (unchanged `configs/default.yaml`):
  - frozen splits and buffers; 0.06 m caches (read-only); XYZ relative to the patch centre;
  - augmentation; class-weighted CE (ignore 255);
  - 500 steps per epoch; validation every epoch;
  - min 50 / max 100 epochs, plus the validation-only extension to 200;
  - early stopping (patience 20, min_delta 0.001);
  - best checkpoint = max development-validation mIoU;
  - gradient clipping at 100.
- **Model-specific** (official recipes, minimally adapted):
  - AdamW, lr 0.002 (0.0002 for "block" parameters), weight decay 0.005;
  - OneCycle per epoch: 4 % cosine warm-up from lr/10, then cosine decay to lr/1000 at epoch 100;
  - fp16 autocast + GradScaler;
  - grid 0.05 m;
  - KNN patch 32,768 points, batch 4 × accumulation 1;
  - drop path 0.3.
- Expected duration (preflight profile): PTv3 ≈ 105–125 s/epoch, LitePT ≈ 60–75 s/epoch. That is about 10 h
  for 100 epochs of all four runs, and at most about 20 h if every run is extended to 200 epochs.

## Rules during training

- No change to the learning rate, architecture, budget or any other scientific setting in response to
  validation results.
- The only permitted runtime change is the documented OOM fallback:
  - the failed attempt is preserved as `<run>_seed42.failed_attempt<k>_oom`;
  - the run restarts fresh with batch/2 × accum×2, so the effective batch is unchanged;
  - at most 2 reductions; the change is recorded in `research_logs/stage09/RUN_MANIFEST.json`.
- Crashes resume the same logical run from `last.pth`, at most 2 retries. After that the run is FAILED and the
  controller moves to the next run.
- No held-out or test data is loaded at any point, and no evaluation stage is started automatically.
- When all four runs are terminal, the controller writes `STAGE09_FINAL_REPORT.md`, `TRAINING_SUMMARY.csv`,
  `CHECKPOINT_MANIFEST.csv`, `figures/`, and the final status in `TRAINING_STATUS.json`:
  `STAGE09_TRAINING_COMPLETED`, or `STAGE09_TRAINING_PARTIAL_COMPLETE` if some runs failed.
