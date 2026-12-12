# Public research log

This is a condensed, public version of the project's research diary. Operational details are omitted: infrastructure, data transfer and scheduling. Times are in UTC+7.

## 2026-12-11 — Implementation, data preparation and training launch

**Datasets**
- Integrity of the official archives was verified with SHA-256 and zip CRC.
- Toronto-3D and the Paris-Lille-3D coarse-class benchmark files were extracted with path-traversal and symlink checks.
- Class mappings were verified against the files shipped with each dataset.

**Code**
- Implemented `src/`: preprocessing, patch pipelines, four models, the trainer, the CLI and the unattended 8-run queue.
- Smoke tests on synthetic data passed after these fixes:
  - KPConv gather backward: 18 s/step → 0.47 s/step, with identical maths.
  - Padding for small RandLA-Net regions.
  - Restoring the checkpoint RNG state.
- Added an oracle-mapping check: one-hot ground truth sent through coverage, propagation and re-projection.

**Preprocessing (0.06 m grid; frozen spatial validation windows)**

| Dataset | Train voxels | Validation voxels | Held-out scene |
|---|---|---|---|
| Toronto-3D | 10.25 M | 1.88 M | L002 |
| Paris-Lille-3D | 25.2 M | 4.58 M | Lille2 |

All classes are present in validation on both datasets.

**Preflight and launch**
- Real-data GPU preflight passed for all four models. The oracle-mapping full-resolution OA was 0.995–1.000, limited only by voxel purity.
- The official 8-experiment queue was launched (seed 42, frozen `configs/`).

## 2026-12-12 — Training completed; verification and analysis

**Training**
- All 8 runs COMPLETED. Every run stopped by early stopping or at the epoch limit; Toronto-3D DGCNN received the validation-gated extension.

**Verification**
- All 8 runs passed every check:
  - artifacts and configuration hashes;
  - stopping-rule replay;
  - strict checkpoint loading;
  - best-checkpoint reproduction;
  - full-resolution confusion matrices recomputed independently.
- Architecture review: RandLA-Net, PointNet++ MSG and DGCNN are acceptable approximate re-implementations. Rigid KPConv is acceptable with limitations (its neighbour cap truncates some deep neighbourhoods).

**Analyses (validation only)**
- Top-k ambiguity, error detection, calibration and selection budgets.
- Theoretical oracle upper bounds (not actual reasoning-model performance).
- Hypothetical imperfect-reasoner simulations.
- Structural and region-level error analysis.
- Outputs: tables T01–T19, 40 figures and the executed results notebook.

**Stage 03: PointNet++ MSG multi-pass coverage inference (frozen checkpoints, no retraining)**
- The single-pass reference reproduces the official confusion matrices bit-exactly.
- Validation mIoU, Toronto-3D / Paris-Lille-3D:

  | Protocol | Toronto-3D | Paris-Lille-3D |
  |---|---|---|
  | single-pass | 0.7621 | 0.8990 |
  | R1 (4×) | 0.7597 | 0.8988 |
  | R2 (8×) | 0.7666 | 0.9054 |

- R2 was frozen by a pre-registered validation rule.
- Held-out results, evaluated once and used for reporting only: 0.6698 / 0.7845 → 0.6805 / 0.8004.
- A post-hoc compute-matched diagnostic (8 propagated subsets) scored 0.7733 / 0.9121 on validation. The gain therefore comes mainly from ensembling.

## 2026-12-12 — Public baseline release

- Code, configurations, notebooks and lightweight verified results were published. This version is tagged `v0.1.0-baselines`.
