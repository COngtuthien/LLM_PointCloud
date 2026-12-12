# Stage 03: PointNet++ MSG Multi-Pass Coverage Inference

Date: 2026-12-12.

## Scope

- **Model and data.** Frozen PointNet++ MSG best checkpoints, seed 42, on Toronto-3D and Paris-Lille-3D. No retraining was done.
- **Checkpoints unchanged.** SHA-256 of `best.pth` and `last.pth` for both datasets is identical before and after the stage; see `stage03_run.json`.
- **Selection and reporting.** Every decision used the validation split. The held-out scenes (L002, Lille2) were evaluated once, after freezing, for reporting only. These are local evaluations, not official benchmark scores.
- **Statistics.** All results come from one seed, so no statistical-significance claims are made.

## Protocols

All protocols use the same greedy coverage blocks of 16,384 voxels, XYZ-only input, bf16, and forward batches of 16 inputs of 4,096 points.

| Protocol | What it does | Forward passes per block |
|---|---|---|
| `single_pass` (reference) | The official evaluation. One random subset of 4,096 points out of the block's 16,384 is predicted. Its logits are copied by nearest neighbour to the other 12,288 points. Logits are averaged over overlapping blocks. | 1 |
| `multipass_r1` | The block is permuted label-independently (seed `[20261212, block, r]`) and split into ⌈k/4096⌉ disjoint subsets. Every block point is predicted directly exactly once. Only direct logits are averaged. Padding duplicates in incomplete blocks are run through the model but not aggregated. | 4 |
| `multipass_r2` | Two independent partitions of this kind. | 8 |
| `propagated_x8` | Post-hoc control with matched compute, run on validation only and after freezing. Eight independent random subsets, each nearest-neighbour-propagated like the reference, logits averaged. | 8 |

**Ranking convention.** Classes are ranked with `torch.topk` on fp32 logits, which is the official convention.

- With this convention, the single-pass re-run reproduces the official full-resolution confusion matrices **bit-exactly** on both datasets and both splits.
- bf16 outputs produce exact logit ties: 670 validation voxels on Toronto-3D (0.036 %).
- The previous stage's uncertainty analysis ranked classes by fp16 softmax. That explains its 0.04 pp top-1 vs OA offset on Toronto-3D (0.9352 vs 0.9348). Its conclusions are unaffected.

**Freezing rule.** This rule was written before any R2 result existed: freeze `multipass_r2` only if its validation mIoU beats `multipass_r1` by at least 0.20 pp on both datasets.

- The R2 − R1 gain was +0.69 pp on Toronto-3D and +0.66 pp on Paris-Lille-3D.
- **Frozen protocol: `multipass_r2`.**
- Disclosure: one preliminary Toronto-3D R1 number had been seen before the rule was written.

**Tests.** `tests.json` reports all tests passed. They cover:

- partition coverage, disjointness and determinism;
- incomplete blocks and duplicates;
- weighted-metric equivalence;
- a real-model check: shapes, bitwise determinism, finite outputs, probabilities summing to 1, eval mode, no gradients, weights unchanged.

## Validation results (full raw-point resolution)

| Dataset | Protocol | mIoU | OA | mAcc | Top-2 recovery among errors | AUROC (margin) | ECE15 | Voxel direct coverage | Forward inputs | End-to-end (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | single_pass | 0.7621 | 0.9348 | 0.8311 | 0.9133 | 0.8436 | 0.0644 | 0.493 | 285 | 2.1 |
| Toronto-3D | multipass_r1 | 0.7597 | 0.9354 | 0.8296 | 0.9174 | 0.8448 | 0.0685 | 1.000 | 1,140 | 5.5 |
| Toronto-3D | **multipass_r2** | **0.7666** | 0.9377 | 0.8321 | 0.9203 | 0.8454 | 0.0692 | 1.000 | 2,280 | 10.6 |
| Toronto-3D | propagated_x8 (control) | 0.7733 | 0.9389 | 0.8333 | 0.9186 | 0.8469 | 0.0685 | 0.982 | 2,280 | 11.4 |
| Paris-Lille-3D | single_pass | 0.8990 | 0.9864 | 0.9419 | 0.8741 | 0.9745 | 0.0050 | 0.501 | 709 | 4.3 |
| Paris-Lille-3D | multipass_r1 | 0.8988 | 0.9878 | 0.9412 | 0.8689 | 0.9707 | 0.0037 | 1.000 | 2,836 | 13.1 |
| Paris-Lille-3D | **multipass_r2** | **0.9054** | 0.9883 | 0.9425 | 0.8891 | 0.9732 | 0.0033 | 1.000 | 5,672 | 25.8 |
| Paris-Lille-3D | propagated_x8 (control) | 0.9121 | 0.9884 | 0.9457 | 0.9049 | 0.9732 | 0.0036 | 0.984 | 5,672 | 27.2 |

Full tables are in `tables/R01`–`R09` (CSV, MD and TeX) and figures `RF1`–`RF5` are in `figures/` (PNG at 300 DPI, plus PDF). The tables are:

- R02: absolute differences;
- R04: per-class IoU;
- R05: coverage;
- R06: efficiency;
- R07: top-k, uncertainty and calibration;
- R08: selection and oracle analysis;
- R09: simulated imperfect reasoner;
- R03: held-out results.

## Held-out results (reporting only; evaluated once after freezing)

| Dataset | single_pass mIoU / OA | multipass_r2 mIoU / OA | Δ mIoU |
|---|---|---|---|
| Toronto-3D (L002) | 0.6698 / 0.9400 | 0.6805 / 0.9430 | +1.06 pp |
| Paris-Lille-3D (Lille2) | 0.7845 / 0.9829 | 0.8004 / 0.9835 | +1.59 pp |

## Answers to questions 1–9

**1. Does multi-pass improve direct point coverage?** Yes, completely.

- With single-pass, exactly 25 % of each block is predicted directly. At voxel level, only 49.3 % (Toronto-3D) and 50.1 % (Paris-Lille-3D) of validation voxels ever receive a direct prediction.
- With R1 and R2, direct voxel coverage is 100 %, with at least 1 and at least 2 direct predictions per voxel respectively (mean 2.5 and 5.0).
- Raw points are never predicted directly by any protocol. Each raw point inherits its 0.06 m voxel's prediction. With R1 and R2, the share of raw points whose voxel was directly predicted rises from 48–49 % to 100 %.

**2. Does it improve validation mIoU?**

- R1 (4× compute): **no**, −0.24 pp on Toronto-3D and −0.03 pp on Paris-Lille-3D.
- R2 (8× compute): **yes, modestly**, +0.45 pp and +0.64 pp mIoU, with OA +0.29 pp and +0.19 pp.
- **Important control:** the compute-matched propagated ensemble gains more (+1.12 pp and +1.30 pp). The gain therefore comes mainly from ensembling more forward passes, not from complete direct coverage as such.
- All of this is single-seed evidence, and the differences are below one pp.

**3. Which classes benefit most?** With R2 on validation:

- Paris-Lille-3D: Barrier +3.9 pp and Trash can +2.0 pp gain; Pole −1.1 pp loses.
- Toronto-3D: Utility line, Car and Natural gain about +1.0 pp; Road marking and Fence lose about −0.5 pp.
- With R1, the thin and small classes lose more: Fence −2.3 pp, Pole −1.2 / −2.2 pp, Pedestrian −2.0 pp.

**4. Does top-2 or top-3 recovery improve?** Slightly, with R2.

- Top-2 recovery among errors: Toronto-3D 91.3 → 92.0 %, Paris-Lille-3D 87.4 → 88.9 %.
- Top-3 recovery among errors: Toronto-3D 97.0 → 97.5 %, Paris-Lille-3D unchanged (96.8 %).
- With R1, recovery decreases on Paris-Lille-3D.

**5. Does uncertainty become more reliable?** Only marginally, and not consistently.

- Error-detection AUROC (margin): +0.002 on Toronto-3D, −0.001 on Paris-Lille-3D.
- ECE15: worse on Toronto-3D (0.064 → 0.069), better on Paris-Lille-3D (0.0050 → 0.0033).
- NLL and Brier improve on both datasets.
- Top-2 margin selection at a 10 % budget, theoretical oracle (THEORETICAL UPPER BOUND, not actual LLM performance):
  - Errors captured: Toronto-3D 49.8 → 50.5 %, Paris-Lille-3D 93.0 → 92.1 %.
  - Oracle ΔmIoU: Toronto-3D 8.3 → 8.7 pp; Paris-Lille-3D 6.5 → 5.6 pp, because the base is already higher.

**6. How much extra inference computation is required?**

- R2 needs 8× the forward passes: 2,280 vs 285 on Toronto-3D validation and 5,672 vs 709 on Paris-Lille-3D.
- End-to-end time grows about 5–6×: 2.1 → 10.6 s and 4.3 → 25.8 s on validation; 4.1 → 24.0 s and 5.1 → 31.2 s on held-out.
- GPU throughput per forward pass is unchanged (about 0.96 M points/s).
- Peak GPU memory is unchanged (about 0.60 / 0.72 GB).

**7. Does the refined PointNet++ MSG remain a suitable structural branch?** Yes, provisionally.

- With R2 it has the best validation mIoU among the baselines on both datasets (0.7666 and 0.9054).
- Every point now gets its own native class distribution, which a per-point reasoning stage needs.
- Its error-detection AUROC on Toronto-3D (0.845) remains well above RandLA-Net's (0.774).
- The cost is about 25 s per Paris-Lille-3D validation split. That is acceptable offline, but it is a real budget increase.

**8. Is RandLA-Net still a competitive alternative?** Yes.

- On Toronto-3D validation, RandLA-Net has higher OA (0.950 vs 0.938) and mIoU within 1.7 pp (0.750 vs 0.767).
- It predicts natively at full resolution in a single pass, with a validation end-to-end time of about 4.2 / 8.8 s, lower than PointNet++ R2's 10.6 / 25.8 s.
- On Paris-Lille-3D it is clearly weaker: mIoU 0.857 vs 0.905, and lower top-3 recall.
- It remains the scalable alternative structural branch.

**9. Which inference protocol should be frozen for the future method?** **`multipass_r2`**, as chosen by the pre-registered validation rule.

- It guarantees 100 % direct per-point predictions, is deterministic, and does not use labels.
- Its accuracy gain is mostly an ensembling effect, so any future UGL-Net comparison must use the same protocol and a comparable inference budget (8 forward passes per block). Otherwise the comparison mixes in extra compute.
- The higher-scoring `propagated_x8` control was found post hoc. It was not used to change the frozen protocol and was not evaluated on held-out. A future protocol change would need a fresh, pre-declared validation decision.

## Limitations

- **Single seed:** the gains (< 1.3 pp) are not statistically resolved.
- **Post-hoc control:** the control was added after freezing and after the held-out evaluation, as a diagnostic.
- **Raw-level predictions:** they are always voxel-propagated (0.06 m); "raw direct coverage" means the voxel was directly predicted.
- **Timings:** measured on a shared RTX 3090 that was idle during the runs; one run each, after warm-up.
- **Scope:** this inference refinement is an evaluation-protocol choice, not a novel contribution of UGL-Net.

## Artifacts

- **Kept remotely:** prediction arrays (about 2.3 GB) under `outputs/inference_refinement/PointNet2_MSG/<ds>/<protocol>/<split>/predictions`. They include per-voxel scene ids and indices, GT, preds, fp16 logits, top-3 indices and probabilities, confidence, margin, entropy, and direct and aggregated counts.
- **Synchronised locally:** metrics, confusion matrices, configs and logs.
- **Code:** `src/inference/{multipass,test_multipass,run_stage,analysis}.py` and `configs/inference/PointNet2_MSG_multipass.yaml`.
- **Notebook:** supplementary section S1 in `notebooks/02_Previous_Work_Results.ipynb`; sections 1–20 are unchanged.
