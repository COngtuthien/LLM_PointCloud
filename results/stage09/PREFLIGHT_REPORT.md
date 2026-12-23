# Stage 09 — Preflight report (smoke tests and resource profiling)

The preflight was run on 2026-12-13 between about 19:45 (synthetic-batch memory tests) and 20:13 (+07) on the
RTX 3090, before the first official training step (20:18). It used **development train and validation data only**: no held-out or test data was loaded.
Its outputs are kept apart from the official runs, in `outputs/stage09/preflight/` (server) and
`results/stage09/preflight/*.json`. **None of the smoke or profile numbers is a result**: they come from
randomly initialised or 1–2-epoch models on spatial subsets.

## 1. Smoke tests (`python -m src.stage09.train --run <run> --smoke`): 4 / 4 PASSED

Setup: real patch and batch sizes (4 × 32,768 points); spatial subsets of at most 200,000 points per scene;
2 epochs of 6 steps; then the final development-validation evaluation. Each check is one boolean in
`smoke_<run>.json`.

| Check (prompt § 14) | ptv3_toronto | ptv3_paris | litept_toronto | litept_paris |
|---|---|---|---|---|
| 1 model initialization | ✓ | ✓ | ✓ | ✓ |
| 2 dataset loading (train + validation) | ✓ | ✓ | ✓ | ✓ |
| 3 input feature dims (V × 3, in_channels 3) | ✓ | ✓ | ✓ | ✓ |
| 4 batch / offset construction (offsets, inverse range, lengths) | ✓ | ✓ | ✓ | ✓ |
| 5 output shape (Σ points × C) | ✓ | ✓ | ✓ | ✓ |
| 6 class mapping (labels ⊂ {0..C−1, 255}, head width C) | ✓ | ✓ | ✓ | ✓ |
| 7 forward finite | ✓ | ✓ | ✓ | ✓ |
| 8 loss finite + ignore-label handling | ✓ | ✓ | ✓ | ✓ |
| 9 backward (non-zero gradient fraction) | 1.00 | 1.00 | 1.00 | 1.00 |
| 10 optimizer update | ✓ | ✓ | ✓ | ✓ |
| 11 finite gradients (first unskipped GradScaler step) | ✓ (0 skipped) | ✓ (1 skipped, scale 65536 → 32768) | ✓ (0) | ✓ (0) |
| 12 mixed precision (fp16 autocast + GradScaler) | ✓ | ✓ | ✓ | ✓ |
| 13 GPU memory < 22 GB (train + val, subsets) | 5.9 GB | 5.7 GB | 5.3 GB | 3.8 GB |
| 14 validation metrics (per epoch and final, full resolution) | ✓ | ✓ | ✓ | ✓ |
| 15 checkpoint saving (best / last / final) | ✓ | ✓ | ✓ | ✓ |
| 16 checkpoint loading (bit-identical weights, scaler state) | ✓ | ✓ | ✓ | ✓ |
| 17 checkpoint resume (epoch 1 → 2, optimizer-step count continuous) | ✓ | ✓ | ✓ | ✓ |
| 18a voxel → point mapping (points of a voxel share logits) | ✓ | ✓ | ✓ | ✓ |
| 18b voxel permutation → identical permuted logits (max abs. diff.) | 0.0 | 0.0 | 0.0 | 0.0 |
| 18c exported validation `sub_index` / labels = processed cache | ✓ | ✓ | ✓ | ✓ |
| 18d one-hot oracle through coverage inference: OA sub / full res. | 1.000 / 0.995 | 1.000 / 0.9995 | 1.000 / 0.995 | 1.000 / 0.9995 |
| no held-out artifacts produced | ✓ | ✓ | ✓ | ✓ |
| overfit one batch, 60 steps: loss first → last | 1.03 → 0.079 | 1.05 → 0.003 | 1.32 → 0.048 | 1.69 → 0.039 |
| voxel sharing (fraction of input points that share a 0.05 m voxel) | 13.3 % | 16.6 % | 11.4 % | 15.4 % |

The full-resolution oracle OA is below 1 because several original points with different labels fall in the same
0.06 m preprocessing voxel. This is a property of the frozen preprocessing and is the same for every baseline.

The first smoke attempt flagged checks 10 and 11 for `ptv3_paris`. Cause: GradScaler's first step overflowed at
the initial scale 65,536 and was skipped by design, so no update happened in that single step. The smoke test was
then changed to repeat the step until the first unskipped one (at most 10 attempts). This fixed the test, not the
model.

## 2. Issues found and fixed during the preflight

| Issue | Resolution |
|---|---|
| `flash_attn` not available | Same patch attention through PyTorch SDPA (`varlen_attention`), unit-tested against explicit attention |
| spconv 2.3.6: "can't find suitable algorithm" for fp16 convolutions with `training=False` (sm_86) | spconv convolutions stay on their training-mode kernel path; outputs bit-identical in fp32 (max abs. diff. 0.0 for both models) |
| 4 × 65,536 points (RandLA-Net patch): CUDA OOM at 22.9 GB for PTv3 on a dense volumetric stress batch | Patch reduced to 32,768 points (stress batch: 15.5 GB PTv3, 8.4 GB LitePT) |
| GradScaler first-step overflow made a smoke check fail | Smoke test waits for the first unskipped step (see above) |
| `pytest` missing in the Stage 09 environment | Installed into the Stage 09 venv only |

## 3. Resource profile on the full development clouds (`--profile`, random-init model, 40 steps + one full validation pass)

| Run | s / step (mean) | voxels / step | train peak GPU (allocated / reserved) | validation patches | validation pass | Estimated s / epoch | Estimated h / 100 epochs |
|---|---|---|---|---|---|---|---|
| ptv3_toronto | 0.219 | 115,845 | 6.2 / 7.0 GB | 154 | 3.4 s | 113 | 3.1 |
| ptv3_paris | 0.194 | 112,240 | 4.8 / 5.2 GB | 366 | 6.9 s | 104 | 2.9 |
| litept_toronto | 0.140 | 117,206 | 8.1 / 15.2 GB | 154 | 2.6 s | 73 | 2.0 |
| litept_paris | 0.114 | 112,284 | 6.0 / 10.3 GB | 366 | 4.9 s | 62 | 1.7 |

The first official epoch of `ptv3_toronto` took 126 s (validation 5 s) with an 8.2 GB peak, consistent with the
profile. Expected total: about 10 h for 100 epochs of each of the four runs, and up to about 20 h if every run
were extended to 200 epochs.

## 4. Unit tests (`bash scripts/run_stage09.sh tests`): 9 passed

The tests cover:
- the configs inherit the shared protocol unchanged;
- the OneCycle-per-epoch values;
- voxelization and collate mapping;
- `varlen_attention` against explicit attention, for equal and unequal patch lengths;
- the PointROPE cache against the official file;
- forward shapes and the eval path for both models, including that the spconv training path equals the inference path;
- the controller recovery logic, with simulated crash, OOM, bounded retries, restart-skip and partial completion.

## 5. Resource check before launch (2026-12-13 20:18)

- GPU: 106 MiB used, 0 % utilisation, no compute processes.
- RAM: 28 GB available of 31 GB.
- Project HDD (UUID <STORAGE_UUID>, verified): 2.4 TB free, inode use 1 %.
- System NVMe: 98 % full, 20 GB free. Nothing Stage 09 writes goes there.
