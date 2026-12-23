# Evaluation protocol audit (Stage 10, step 2)

Recovered from the Stage 08 code (`src/stage08/{evaluate,metrics,caches}.py`, `src/training/trainer.py`) and the frozen Stage 08 protocol (sha256 `ce83d46895ab0728…`). The Stage 10 protocol was frozen at 2026-12-14 09:06:47 — before the first held-out metric of any Stage 09 model — with sha256 `91596d3f1199994bce2cc70da35ce5384dbbef3573985de66ad37bcf76cca05f`; it also stores the sha256 of 20 evaluation-relevant source files.

## Four evaluation regimes in this project

| Regime | Models | Inference | Checkpoint / operating point | Precision | Metric |
|---|---|---|---|---|---|
| Previous Work (Stage 08 BASE) | PointNet++ MSG, DGCNN, RandLA-Net, KPConv | `Experiment.infer` coverage inference: KNN patches covering every 0.06 m voxel, coverage_seed 0, logits averaged per voxel; 1 coverage pass, no TTA | best.pth (max development-validation mIoU) | bf16 autocast | raw-point confusion via raw_to_sub; ignore 255 |
| E0 enhanced inference (R2) | PointNet++ MSG best.pth | 8 coverage passes (multipass R2, frozen in Stage 03), logits averaged | best.pth | bf16 | same |
| Refinement (E1, E2, LG-CPAR) | Top-2 KEEP/SWITCH heads on E0 | E0 R2 logits + refinement head on selected voxels | validation-best epoch per seed; op E1 = all voxels, E2 / LG-CPAR = P (5 % most uncertain) | bf16 | same; mean ± SD over 3 seeds |
| Stage 10 (PTv3, LitePT) | Stage 09 models | identical Stage 08 BASE code path (`Stage09Experiment` inherits `infer`, `cloud`, `coverage`, `full_resolution_eval`); torch seed 42 before each split (serialization order), no R2, no TTA | best.pth (Track A); every other unique state = Track B (exploratory) | fp16 autocast (training precision) | same; cross-checked with `full_resolution_eval` |

## Frozen Stage 10 evaluation settings

| Setting | Value |
|---|---|
| procedure | Stage 08 BASE (Experiment.infer coverage inference + raw-point metrics via raw_to_sub; cross-check with full_resolution_eval) |
| splits | ["validation (development, reproduction gate)", "heldout (Toronto-3D L002, Paris-Lille-3D Lille2)"] |
| precision | fp16 autocast (Stage 09 training precision) |
| tta | none |
| torch_seed_before_each_split | 42 |
| coverage_seed | 0 |
| primary_metric | raw-point mIoU (nanmean IoU, ignore 255) |
| reproduction_tolerance_abs_mIoU | 0.005 |
| reproduction_hard_stop_abs_mIoU | 0.02 |

## Split verification

- Splits come from the frozen `src/datasets/dataset_info.py` (unchanged; hash recorded in the protocol).
- Held-out scenes: Toronto-3D **L002**, Paris-Lille-3D **Lille2**; never used for any decision (selection, thresholds, figures policy).
- Training logs contain no held-out scene (see STAGE09_TRAINING_AUDIT.md). The official Paris-Lille-3D test set is unlabelled and unused.
- Every raw labelled point is covered: raw prediction coverage = 1.000.

## Validation reproduction gate (before trusting held-out numbers)

| Dataset | Model | Val mIoU raw (Stage 10) | Val mIoU raw (Stage 09 export) | max abs Δ | Result |
|---|---|---|---|---|---|
| Toronto-3D | PTv3 | 0.7892 | 0.7931 | 0.0039 | REPRODUCED |
| Toronto-3D | LitePT | 0.7985 | 0.8028 | 0.0043 | REPRODUCED |
| Paris-Lille-3D | PTv3 | 0.9251 | 0.9283 | 0.0032 | REPRODUCED |
| Paris-Lille-3D | LitePT | 0.9341 | 0.9341 | 0.0012 | REPRODUCED |

Tolerance 0.005 (hard stop 0.02). The small residual differences come from the seeded serialization shuffle (Stage 09 exported validation metrics without re-seeding) and fp16 accumulation order.

## Reconstruction and smoke test

| Run | Strict load | Missing / unexpected keys | Saved epoch | Parameters | Finite logits | Seeded repeat max abs Δ | Accuracy (2 val batches) | Weights unchanged | OK |
|---|---|---|---|---|---|---|---|---|---|
| ptv3_toronto_seed42 | True | 0 / 0 | 92 | 46,154,792 | True | 0.0 | 0.980 / 0.905 | True | True |
| ptv3_paris_seed42 | True | 0 / 0 | 85 | 46,154,857 | True | 0.0 | 0.992 / 0.994 | True | True |
| litept_toronto_seed42 | True | 0 / 0 | 66 | 12,700,016 | True | 0.0 | 0.973 / 0.955 | True | True |
| litept_paris_seed42 | True | 0 / 0 | 82 | 12,700,089 | True | 0.0 | 0.992 / 0.994 | True | True |

## Fairness notes

- The six single-model baselines share the same 1-pass BASE inference; E0 and the refinement methods additionally benefit from 8-pass R2 inference (documented since Stage 03). PTv3 / LitePT were **not** given R2 so that they follow the baseline protocol exactly.
- fp16 (Stage 09 models) vs bf16 (historical models) is each family's training precision; spconv requires fp16 on this GPU.
- `SparseSegmentor.train()` keeps spconv convolutions on the training-mode kernel path (bit-identical in fp32; Stage 09 preflight); BatchNorm, DropPath and dropout are in eval mode.

