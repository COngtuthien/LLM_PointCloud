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

## 2026-12-23 — Stage 11F: single-pass inference, Selective Context equivalence, controlled efficiency benchmark (local branch, not published)

- **Execution.**
  - Controller in tmux `lidar_Stage11F`, started 16:00 (+07). Queue of 152 jobs: 34 accuracy/verification, 2 reports, 116 controlled-timing units.
  - The accuracy phase (SPX 6, ACC 12, EQUIV 12, EQUIVPIPE 4) and REPORT_INTERIM were COMPLETED by 17:23, with 0 failures.
  - Timing units run only when `nvidia-smi pmon` shows no foreign SM activity. At 17:23 two foreign processes were active, so timing is deferred; it is never measured under contention. The wait is at most 168 h, after which units become BLOCKED.
- **Constraints.** No training, no API calls, no checkpoint changes, no held-out tuning. The heads were trained on multipass_r2 features, so applying them to single-pass features is an inference-only transfer.
- **Single-pass correctness.** The recomputed single-pass caches reproduce the stored BASE top-1 exactly: agreement 1.0 and 0 mismatches for 3 seeds × 2 datasets × 2 splits.
- **Multipass correctness.** The multipass recomputation reproduces all 64 historical Stage 08 / Stage 11 HEVAL mIoUs exactly (|diff| = 0).
- **Single-pass vs multipass** (held-out, independent backbones 42/123/2027, mean ± SD).

  | Method | Toronto Δ mIoU (single-pass − multipass) | Paris Δ mIoU (single-pass − multipass) |
  |---|---|---|
  | E0 | −0.89 ± 0.28 pp | −2.18 ± 0.80 pp |
  | LG-CPAR | −1.31 ± 0.26 pp | −1.98 ± 0.50 pp |

- **LG-CPAR vs the matched single-pass E0** (held-out). The gain is kept in 3/3 seeds on both datasets, but it is smaller than under multipass on Toronto.

  | Dataset | Single-pass Δ mIoU | Multipass Δ mIoU |
  |---|---|---|
  | Toronto | +0.58 ± 0.25 pp | +1.00 ± 0.21 pp |
  | Paris | +2.44 ± 1.17 pp | +2.25 ± 0.85 pp |

- **Selective vs Full Context: EQUIVALENT**, exact at every level, under both single-pass and multipass, in 40 LG checks.
  - Neighbour lists, geometry/semantic descriptors, normalisation, group weights, logits, P(SWITCH), KEEP/SWITCH decisions, voxel labels and raw labels are all identical; |ΔmIoU| = 0.
  - Confirmed again in the production in-memory pipeline, where the context rows drop from 4.26 M to 0.21 M on Toronto held-out.
- **Q5, accuracy only** (seed 42, held-out). LG-CPAR Selective single-pass reaches 67.83 % on Toronto (DGCNN, RandLA-Net, PTv3 and LitePT score higher) and 79.82 % on Paris (PTv3 and LitePT score higher).
- **Runtime:** pending the controlled timing.
- **Artifacts.**
  - `results/stage11f/`: tables F00–F15, figures FigF01–F07, STAGE11F_FINAL_REPORT{,_EN}.md / .html, Stage11F_Evaluation.xlsx, PointCloud_Complete_Research_Report_Stage00_11F.html.
  - `research_logs/stage11f/`.
  - Notebooks 03/04 gained Stage 11F sections; the previous versions are in `notebooks/archive/*_pre_stage11f.ipynb`.
  - The final report is regenerated automatically when timing finishes.

## 2026-12-24 — Stage 11F completed: controlled timing and final consolidation

- **Status: `STAGE11F_COMPLETED`.** 152/152 jobs and 116/116 timing units are complete, with 0 failed or blocked. The controller finished at 10:12 (+07).
  - 442 accepted timing sub-measurements, none with foreign GPU activity.
  - 8 contended sub-measurements were discarded (table F05c) and all were repeated validly.
  - `src/stage11f/verify_final.py` recomputes the checks from the raw outputs: 16/16 PASS (`results/stage11f/audits/`).
- **Runtime** (warm full held-out scene, seed-42 checkpoint, mean ± SD of 5 runs).

  | Method | Toronto | Paris |
  |---|---|---|
  | E0 = PointNet++ single-pass | 5.91 ± 0.02 s | 8.00 ± 0.02 s |
  | E1 single-pass | 46.59 ± 0.38 s | 64.63 ± 0.33 s |
  | LG-CPAR Full Context single-pass | 43.88 ± 0.04 s | 58.36 ± 0.38 s |
  | LG-CPAR Selective Context single-pass | 9.34 ± 0.05 s | 12.23 ± 0.06 s |
  | LG-CPAR Selective Context multipass | 29.92 ± 0.25 s | 40.48 ± 0.06 s |
  | LitePT | 8.15 ± 0.02 s | 9.21 ± 0.03 s |

- **Selective Context** is 4.70x / 4.77x faster than Full Context under single-pass, with identical predictions (40/40 LG-CPAR checks). The speed-up comes from computing context for gated voxels only, not from the LLM prior.
- **Trade-off.** In warm runs LitePT is faster and more accurate than LG-CPAR Selective single-pass on both datasets. LG-CPAR Selective single-pass is Pareto-efficient only within the PointNet++ family.
- **Corrections to the 2026-12-23 entry.**
  - The single-pass caches differ from the stored BASE top-1 in 2 voxels in total, in one of the 12 caches (not 0).
  - The multipass reproduction check has 76 rows, all exact (not 64).
- **Reporting changes after the measurements.** Added tables F16–F19, the key answers and the audit. Earlier Stage 11F reports called the Stage 11A timings "shared-GPU"; Stage 11A had recorded zero foreign compute processes, so the wording was corrected. No measurement was changed.
- **Artifacts.** `results/stage11f/`, notebooks 03/04 (Stage 11F sections re-executed). Published on the public branch `research/stage11-results`.

## 2026-12-24 — Stage 12 completed: ablation, sensitivity and refinement error analysis

- **Status: `STAGE12_COMPLETED`.** 109/109 jobs (11:44 to 23:07, +07); 19/19 verification checks PASS (`results/stage12/audits/VERIFICATION.md`). No LLM call; historical files unchanged (228 hashes).
- **Design.** Frozen PointNet++ backbones (seeds 42 / 123 / 2027) and multipass caches. Component variants and the alpha / gamma grids are trained again; "w/o Selective Refinement" and the beta grid are inference-only. Decision rules were fixed before training (`EXPERIMENT_PLAN.md`).
- **Held-out mIoU / OA** (mean ± sample SD, 3 seeds).

  | Variant | Toronto mIoU | Toronto OA | Paris mIoU | Paris OA |
  |---|---|---|---|---|
  | E0 backbone | 68.35 ± 0.62 | 94.83 ± 0.46 | 80.25 ± 0.59 | 98.44 ± 0.08 |
  | LG-CPAR Full | 69.36 ± 0.66 | 94.54 ± 0.68 | 82.50 ± 0.86 | 98.53 ± 0.11 |
  | w/o LLM Prior | 69.39 ± 0.72 | 94.54 ± 0.66 | 82.53 ± 1.12 | 98.54 ± 0.11 |
  | w/o Context Branch | 68.93 ± 0.69 | 94.39 ± 0.72 | 80.46 ± 1.03 | 98.41 ± 0.10 |
  | Shuffled Prior | 69.26 ± 0.54 | 94.48 ± 0.80 | 82.46 ± 0.57 | 98.55 ± 0.08 |

- **Supported on both datasets:** context refinement over the backbone (H1); mIoU stable over the tested alpha / gamma grids (H6). The context branch is the only component whose removal gives a 95 % t interval below zero on both datasets.
- **Not demonstrated:** an independent contribution of the LLM prior. Full minus w/o LLM Prior is −0.039 pp (Toronto) and −0.026 pp (Paris); correct minus shuffled prior is inconclusive. Retraining Full with the same seed alone changed held-out mIoU by up to 0.25 pp.
- **Gating** reduces newly introduced errors on Toronto only (H5).
- **Toronto net corrections are negative:** 53,634 corrected and 81,763 introduced points per seed (OA −0.28 pp); Paris +18,593. Main failure pair: Road→Road_marking.
- **Incident.** TRAIN A1 / Paris / seed 123 failed at 12:32: the Stage 11 checkpoint it extends has no `ctx_keep` buffer. The buffer was added to the Stage 12 copy only (weights identical, `audits/A1_EXTENSION_REPAIR.json`); the job and its dependants were run again after the campaign and completed.
- **Report correction after the first verification.** The Stage 12 section of the combined HTML reused the id of the old section 12, so that link went to the wrong place. Renamed, and a unique-id check added. No measurement changed.
