# Stage 07 final report — E3 distillation and the E2-Smooth control

Status: **STAGE06_07_COMPLETED_TEACHER_REJECTED** · 0/12 E3 / E2-Smooth runs COMPLETED

## Protocol (matched)
- Identical to E2:
  - frozen PointNet++ backbone, student architecture and initial state per seed;
  - training population (10 % uncertainty gate), optimizer, scheduler and sample stream;
  - 50 epochs = 25,000 updates;
  - model selection by validation mIoU.
- E3 objective: L_E2 + 0.30 · BCE(z, q_teacher) on the teacher targets that the E2 stream draws.
- E2-Smooth: the same hits, weight and normalisation, with q = the mean teacher score of the same (GT target, candidate pair). It controls for soft-label smoothing without per-sample teacher knowledge.
- Evaluation (validation only):
  - primary point: 5 % gate, threshold 0.50;
  - Stage 05B calibrated points: Toronto 2 %/0.30, Paris 2 %/0.75.
- Equivalence checks:
  - E3 with KD weight 0 is bit-identical to E2 (Toronto-3D: True, Paris-Lille-3D: True);
  - the analysis reproduces historical E2 exactly (max |ΔmIoU| 0.0).

## Validation results (full split; % except raw-point corrections)

| dataset | method | point | n_seeds | mIoU_mean | mIoU_sd | OA_mean | OA_sd | mAcc_mean | macro_F1_mean | corrected_mean | corrupted_mean | net_corrected_mean | HCR_mean | mean_IoU_excl_Road_marking_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | E1 | calibrated | 3 | 91.30 | 0.04 | 98.86 | 0.00 | 93.99 | 95.25 | 15538.00 | 11399.00 | 4139.00 | 0.08 | – |
| Paris-Lille-3D | E2 | calibrated | 3 | 91.24 | 0.06 | 98.87 | 0.00 | 93.83 | 95.21 | 19046.00 | 13258.67 | 5787.33 | 0.10 | – |
| Paris-Lille-3D | E0 | none | 0 | 90.54 | – | 98.83 | – | 94.25 | 94.81 | 0.00 | 0.00 | 0.00 | 0.00 | – |
| Paris-Lille-3D | E1 | primary | 3 | 91.33 | 0.03 | 98.86 | 0.01 | 93.57 | 95.26 | 33540.00 | 30293.33 | 3246.67 | 0.22 | – |
| Paris-Lille-3D | E2 | primary | 3 | 91.29 | 0.12 | 98.86 | 0.00 | 93.42 | 95.24 | 34400.00 | 30093.67 | 4306.33 | 0.22 | – |
| Toronto-3D | E1 | calibrated | 3 | 77.12 | 0.05 | 93.63 | 0.05 | 83.52 | 82.78 | 23374.00 | 29150.67 | -5776.67 | 0.78 | 87.20 |
| Toronto-3D | E2 | calibrated | 3 | 77.19 | 0.01 | 93.75 | 0.01 | 83.45 | 82.79 | 23032.00 | 23898.33 | -866.33 | 0.64 | 87.30 |
| Toronto-3D | E0 | none | 0 | 76.66 | – | 93.77 | – | 83.21 | 82.18 | 0.00 | 0.00 | 0.00 | 0.00 | 86.97 |
| Toronto-3D | E1 | primary | 3 | 77.28 | 0.14 | 90.47 | 0.70 | 85.75 | 83.94 | 86704.33 | 218,384 | -131,679 | 5.84 | 86.20 |
| Toronto-3D | E2 | primary | 3 | 77.88 | 0.03 | 93.31 | 0.07 | 84.35 | 83.89 | 43512.33 | 61832.33 | -18320.00 | 1.65 | 87.39 |

## Efficiency

| dataset | method | seed | train_seconds | optimizer_updates | best_epoch | gpu_peak_mem_GB | trainable_parameters | inference_s |
|---|---|---|---|---|---|---|---|---|
| Toronto3D | E2 | 42 | 230.24 | 25000 | 23 | 5.93 | 108865 | – |
| Toronto3D | E2 | 123 | 231.80 | 25000 | 17 | 5.93 | 108865 | – |
| Toronto3D | E2 | 2027 | 230.47 | 25000 | 44 | 5.93 | 108865 | – |
| ParisLille3D | E2 | 42 | 228.67 | 25000 | 22 | 7.79 | 109153 | – |
| ParisLille3D | E2 | 123 | 228.47 | 25000 | 12 | 7.79 | 109153 | – |
| ParisLille3D | E2 | 2027 | 228.48 | 25000 | 27 | 7.79 | 109153 | – |

Inference uses only the student. The teacher is offline: 0 API calls and 0 USD per inference.

![validation mIoU](figures/F7_01_validation_mIoU_primary.png)

**12 of the 12 planned runs were not completed.** Datasets without a validated teacher cache were not trained.

## Stage 08
Not started. No held-out scene was read.
