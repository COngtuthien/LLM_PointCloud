# Experiment Verification Report — Previous-Work Baselines

*Date: 2026-12-12. Scope: 8 runs (Toronto-3D, Paris-Lille-3D × RandLA-Net, PointNet++ MSG, DGCNN, KPConv rigid), seed 42.
Server: `<SSH_HOST>`, root `<REMOTE_PROJECT_ROOT>`. All checks are CPU-only and read-only on the
training artifacts. Code: `src/analysis/verify_runs.py`; per-run evidence: `results/analysis/verification/run_<ds>_<model>.json`,
`protocol_checks.json`.*

## 1. Training status (verified)

The queue `tmux <TMUX_SESSION>` finished at 2026-12-12 05:27 (+07) with rc = 0; `research_logs/TRAINING_STATUS.json`
marks all 8 runs `COMPLETED`. There were no failures, OOM reductions, crash retries or resumes; each run's
`history.csv` has a single header and contiguous epochs.

| Run | Epochs | Best epoch | Best val mIoU (voxel) | Val mIoU (full res.) | Train h | Stop reason (replayed) |
|---|---|---|---|---|---|---|
| Toronto3D / RandLANet | 60 | 40 | 0.7370 | 0.7501 | 2.17 | early stop |
| Toronto3D / PointNet2_MSG | 80 | 60 | 0.7410 | 0.7621 | 1.20 | early stop |
| Toronto3D / DGCNN | 117 | 115 | 0.7432 | 0.7554 | 2.68 | extended at 100 (gain 0.0056 ≥ 0.005), early stop |
| Toronto3D / KPConv | 66 | 46 | 0.7159 | 0.7292 | 1.66 | early stop |
| ParisLille3D / RandLANet | 93 | 73 | 0.8380 | 0.8567 | 3.72 | early stop |
| ParisLille3D / PointNet2_MSG | 100 | 82 | 0.8837 | 0.8990 | 1.75 | max epochs (best outside last-10 window) |
| ParisLille3D / DGCNN | 100 | 100 | 0.7824 | 0.7915 | 2.56 | max epochs (gain 0.0014 < 0.005 → no extension) |
| ParisLille3D / KPConv | 65 | 45 | 0.8001 | 0.8229 | 1.49 | early stop |

## 2. Checks performed (all 8 runs: `passed = True`)

| Check | Result |
|---|---|
| Artifact completeness (config, history, best/last checkpoints, metrics, confusion matrices, predictions, logits, environment, model summary) | complete for all runs |
| Frozen-config hash = protocol hash | identical |
| History sanity (finite losses, metrics in [0,1], contiguous epochs, LR schedule as configured) | pass |
| Independent replay of early-stopping / extension rule | reproduces every stop epoch, best epoch and extension decision |
| `best.pth` / `last.pth` strict load, finite tensors, parameter counts (RandLA 4.98 M, PN2 1.88 M, DGCNN 0.98 M, KPConv 18.34 M), stored epoch | pass |
| Best-checkpoint consistency: logged best val mIoU vs final evaluation | equal to 1e-9 |
| Prediction alignment (`sub_index` = validation/held-out voxels, raw→voxel map length/range) | pass |
| Independent full-resolution confusion matrices (own code **and** scikit-learn with point weights) | **identical** to saved matrices (diff 0), validation and held-out |
| FP16 logits vs saved fp32 argmax | ≥ 99.99 % agreement; |ΔmIoU| < 1e-4 |
| Collapse check (predicted-class histogram) | no collapse; one class never predicted: Toronto-3D RandLA-Net/KPConv practically never predict *Road_marking* (val IoU 0.000) (train IoU 0.003 / 0.000) — a genuine learning failure under XYZ-only input, not a pipeline defect |
| Training-region export (in-sample voxel metrics) | train–val voxel mIoU gap 0.01–0.05; KPConv Paris −0.024 (train < val) |

## 3. Protocol verification (`protocol_checks.json`)

* **Label mapping**: Toronto-3D 8 classes (raw 0 → ignore), Paris-Lille-3D coarse 9 classes (raw 0 → ignore), identical to dataset files.
* **Spatial separation**: min train–validation voxel distance 5.0009–5.0034 m in every training scene; 0 training voxels within 5 m of validation.
  Patch KD-trees are built per split, so no validation/held-out point can enter a training input.
* **Class weights** recomputed from training counts only: identical to those used.
* **Held-out scenes** (L002, Lille2) were evaluated once after training and used for no decision; the official Paris-Lille-3D test scenes are unlabelled and were never evaluated.
* **Note (not a flaw)**: the validation window position was chosen before training to match each scene's class distribution, using training-pool labels. This is a split-design choice and introduces no leakage into the models.
* **Voxelisation ceiling** (majority label per 0.06 m voxel): validation OA/mIoU 0.9963/0.9839 (Toronto-3D), 0.9993/0.9937 (Paris-Lille-3D).

## 4. The oracle-mapping values 1.000 / 0.991 and 1.000 / 0.998

They come from the pre-training pipeline check: one-hot ground truth is fed through coverage inference → propagation → reprojection.
* RandLA-Net and KPConv predict every patch point (N = M), so the voxel-level oracle is exactly **1.000**.
* PointNet++ and DGCNN predict N = 4,096 of M = 16,384 block points and copy the nearest predicted point to the rest, so the oracle is **0.991** (Toronto-3D smoke subset) / **0.998** (Paris-Lille-3D CPU check).

This is a property of the dense block protocol, not a bug. Recomputed on the **full validation split**, the dense pipelines are capped at:

| Dataset | voxel OA | voxel mIoU | full-res OA | full-res mIoU |
|---|---|---|---|---|
| Toronto-3D (285 patches) | 0.9930 | 0.9598 | 0.9896 | 0.9552 |
| Paris-Lille-3D (709 patches) | 0.9972 | 0.9819 | 0.9977 | 0.9815 |

So PointNet++/DGCNN carry a measurable, protocol-induced handicap (mostly on small classes) that RandLA-Net/KPConv do not.

## 5. Issues found (none invalidates a run)

| Issue | Affected | Severity | Action |
|---|---|---|---|
| Best at last epoch under the 100-epoch cap; cosine LR at its floor | Paris DGCNN | possible under-training | report as limitation; no retraining (protocol frozen) |
| Noisy validation curves (std of last 20 epochs 0.034–0.039, single-epoch drop 0.41) | KPConv (both) | optimisation noise (SGD m = 0.98, batch 6) | limitation; no defect (finite, no collapse) |
| Road_marking unlearnable from XYZ (val IoU 0.00–0.05) | Toronto-3D (all) | dataset/protocol property | flagged in every ambiguity/oracle result |
| Dense-pipeline propagation cap (Section 4) | PN2, DGCNN | evaluation handicap | documented |
| Unequal sampled-point exposure (RandLA 7.9–12.2×10⁹ vs 2.6–3.8×10⁹) | all | fairness caveat | documented |

**Verdict: all eight experiments are complete, technically valid and independently verified. No protocol flaw requiring correction was found.**
