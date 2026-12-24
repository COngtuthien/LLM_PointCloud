# LLM_PointCloud

**Urban LiDAR Point Cloud Semantic Segmentation: Baseline Reimplementation and Uncertainty Analysis**

> **Research branch `research/stage11-results` — current status: Stage 11 `STAGE11_PARTIAL_COMPLETE` (2026-12-23), Stage 11F `STAGE11F_COMPLETED` (2026-12-24), Stage 12 `STAGE12_COMPLETED` (2026-12-24).**
> This branch adds the research implementation and results of Stages 05–12 on top of the published baselines (`main`, tag `v0.1.0-baselines`). It is not merged into `main`.

## 0. Current research status (Stages 11, 11F and 12)

### Stage 12: component ablation, hyperparameter sensitivity and refinement error analysis

**Status: `STAGE12_COMPLETED`.** 109/109 jobs; [19/19 verification checks pass](results/stage12/FINAL_VERIFICATION.md). No LLM was called. Decision rules were [fixed before training](results/stage12/EXPERIMENT_PLAN.md).

Held-out, PointNet++ backbone (multipass), mean ± sample SD over 3 seeds. ΔmIoU is relative to LG-CPAR Full.

| Variant | Toronto-3D mIoU | OA | ΔmIoU | Paris-Lille-3D mIoU | OA | ΔmIoU |
|---|---|---|---|---|---|---|
| E0, backbone | 68.35 ± 0.62 | 94.83 ± 0.46 | −1.00 | 80.25 ± 0.59 | 98.44 ± 0.08 | −2.25 |
| **LG-CPAR Full** | 69.36 ± 0.66 | 94.54 ± 0.68 | - | 82.50 ± 0.86 | 98.53 ± 0.11 | - |
| w/o LLM Prior | 69.39 ± 0.72 | 94.54 ± 0.66 | +0.04 | 82.53 ± 1.12 | 98.54 ± 0.11 | +0.03 |
| w/o Adaptive Modulation | 69.32 ± 0.74 | 94.51 ± 0.84 | −0.04 | 82.80 ± 1.10 | 98.57 ± 0.10 | +0.30 |
| w/o Re-weighting | 69.39 ± 0.64 | 94.56 ± 0.75 | +0.03 | 82.34 ± 1.04 | 98.54 ± 0.10 | −0.16 |
| w/o Context Branch | 68.93 ± 0.69 | 94.39 ± 0.72 | −0.43 | 80.46 ± 1.03 | 98.41 ± 0.10 | −2.04 |
| w/o Selective Refinement | 67.26 ± 1.85 | 90.77 ± 0.76 | −2.09 | 82.38 ± 0.99 | 98.52 ± 0.12 | −0.12 |
| w/o Geometric Context | 69.17 ± 0.60 | 94.35 ± 0.85 | −0.18 | 82.10 ± 0.59 | 98.49 ± 0.07 | −0.40 |
| w/o Neighborhood Semantic Context | 69.33 ± 0.72 | 94.46 ± 0.83 | −0.03 | 82.15 ± 0.99 | 98.52 ± 0.10 | −0.35 |
| Shuffled Prior | 69.26 ± 0.54 | 94.48 ± 0.80 | −0.09 | 82.46 ± 0.57 | 98.55 ± 0.08 | −0.04 |

"w/o Selective Refinement" is inference-only; every other variant is trained again.

- **Supported on both datasets:** context refinement improves the backbone, and mIoU is stable over the tested alpha and gamma grids. The context branch is the only component whose removal clearly lowers mIoU on both datasets.
- **Independent contribution of the LLM prior: not demonstrated.** Full minus "w/o LLM Prior" is −0.039 pp (Toronto-3D) and −0.026 pp (Paris-Lille-3D). The comparison with a shuffled prior is inconclusive.
- **Trade-off on Toronto-3D:** OA falls by 0.28 pp. Per seed, 53,634 points are corrected and 81,763 new errors are introduced, mainly Road→Road_marking. On Paris-Lille-3D the net is +18,593 points.
- **Limits:** three seeds, one backbone family, and one held-out scene per dataset that earlier stages had already examined.

| Stage 12 report | Link |
|---|---|
| Final report, English / Vietnamese | [`STAGE12_FINAL_REPORT_EN.md`](results/stage12/STAGE12_FINAL_REPORT_EN.md) / [`STAGE12_FINAL_REPORT.md`](results/stage12/STAGE12_FINAL_REPORT.md) |
| Response to supervisor feedback (Vietnamese) | [`SUPERVISOR_FEEDBACK_RESPONSE.md`](results/stage12/SUPERVISOR_FEEDBACK_RESPONSE.md) |
| Paper revision recommendations (Vietnamese) | [`PAPER_REVISION_RECOMMENDATIONS.md`](results/stage12/PAPER_REVISION_RECOMMENDATIONS.md) |
| LLM contribution / limitations and failure cases | [`LLM_CONTRIBUTION_ANALYSIS.md`](results/stage12/LLM_CONTRIBUTION_ANALYSIS.md) / [`LIMITATIONS_AND_FAILURE_CASES.md`](results/stage12/LIMITATIONS_AND_FAILURE_CASES.md) |
| All tables / figures / LaTeX tables | [`tables/`](results/stage12/tables/) / [`figures/`](results/stage12/figures/) / [`PAPER_READY_TABLES.tex`](results/stage12/PAPER_READY_TABLES.tex) |
| Excel workbook | [`Stage12_Complete_Evaluation.xlsx`](results/stage12/Stage12_Complete_Evaluation.xlsx) |
| HTML reports (download and open locally) | [`Stage 12`](results/stage12/STAGE12_FINAL_REPORT.html) / [`Stages 00–12`](results/stage12/PointCloud_Complete_Research_Report_Stage00_12.html) |

### Stage 11F: single-pass inference, Selective Context equivalence, controlled benchmark

**Status: `STAGE11F_COMPLETED`.** 152/152 jobs and 116/116 controlled timing units; [16/16 final checks pass](results/stage11f/audits/FINAL_VERIFICATION.md). Nothing was trained and no LLM was called.

Runtime is the warm full held-out scene (RTX 3090, uncontended, seed-42 checkpoint, mean of 5 runs). mIoU is held-out, mean ± SD over 3 backbone seeds (E1: one seed).

| Method | Toronto-3D runtime | Toronto-3D mIoU | Paris-Lille-3D runtime | Paris-Lille-3D mIoU |
|---|---|---|---|---|
| PointNet++ MSG (E0, single-pass) | 5.91 s | 67.47 ± 0.90 | 8.00 s | 78.08 ± 1.21 |
| DGCNN | 6.69 s | 69.28 ± 0.23 | 9.09 s | 72.01 ± 0.56 |
| RandLA-Net | 10.28 s | 67.94 ± 0.44 | 13.36 s | 74.31 ± 1.79 |
| KPConv | 16.41 s | 67.95 ± 1.10 | 17.02 s | 70.26 ± 3.94 |
| Point Transformer V3 | 10.07 s | 72.55 ± 1.23 | 11.75 s | 80.88 ± 2.34 |
| LitePT | 8.15 s | 73.60 ± 1.23 | 9.21 s | 86.49 ± 0.06 |
| E1, single-pass | 46.59 s | 67.18 (n=1) | 64.63 s | 79.84 (n=1) |
| LG-CPAR Full Context, single-pass | 43.88 s | 68.05 ± 0.91 | 58.36 s | 80.52 ± 0.77 |
| **LG-CPAR Selective Context, single-pass** | **9.34 s** | 68.05 ± 0.91 | **12.23 s** | 80.52 ± 0.77 |
| LG-CPAR Selective Context, multipass | 29.92 s | 69.36 ± 0.66 | 40.48 s | 82.50 ± 0.86 |

- **Selective and Full Context give identical predictions** (40/40 checks). Selective is 4.70x / 4.77x faster under single-pass. The gain comes from computing context only for gated voxels, not from the LLM prior.
- **LitePT is faster (warm) and more accurate** than LG-CPAR Selective single-pass on both datasets. LG-CPAR Selective is the balanced choice only within the PointNet++ family.
- The refinement heads were trained on multipass features, so single-pass refinement is an inference-only transfer.

| Stage 11F report | Link |
|---|---|
| Final report, English / Vietnamese | [`STAGE11F_FINAL_REPORT_EN.md`](results/stage11f/STAGE11F_FINAL_REPORT_EN.md) / [`STAGE11F_FINAL_REPORT.md`](results/stage11f/STAGE11F_FINAL_REPORT.md) |
| Final comparison table (latency, runtime, throughput, VRAM, accuracy) | [`F16_final_comparison.md`](results/stage11f/tables/F16_final_comparison.md) |
| All tables / figures | [`tables/`](results/stage11f/tables/) / [`figures/`](results/stage11f/figures/) |
| HTML report (download and open locally) | [`STAGE11F_FINAL_REPORT.html`](results/stage11f/STAGE11F_FINAL_REPORT.html) |
| Complete Stage 00–11F HTML report (download and open locally) | [`PointCloud_Complete_Research_Report_Stage00_11F.html`](results/stage11f/PointCloud_Complete_Research_Report_Stage00_11F.html) |
| Excel workbook | [`Stage11F_Evaluation.xlsx`](results/stage11f/Stage11F_Evaluation.xlsx) |

### Stage 11: extended evaluation

Stage 11 is an extended evaluation of LG-CPAR, a post-hoc refinement head for frozen backbones. It covers:

- **11A:** standardized latency;
- **11B:** three-seed training of six backbones;
- **11C:** LG-CPAR and the Neutral-Prior control on every backbone;
- **11D:** synthetic corruption robustness.

**Status: `STAGE11_PARTIAL_COMPLETE`. Not all verification checks passed.**

- All 264 jobs reached a valid terminal state (248 completed, 16 reused valid existing results, 0 failed).
- Independent verification: **764 PASS / 16 FAIL**. All 16 FAILs are in one check, "top-1 of cached logits == stored BASE prediction":
  - 8 × PointNet++ seeds 123/2027, an intended protocol difference: the matched reference is multipass_r2, while BASE is single-pass (agreement 0.977–0.989).
  - 8 × KPConv / RandLA-Net, non-deterministic numerical differences (agreement ≥ 0.99994).
- The recorded status has not been overridden. See [`VERIFICATION_FAIL_ANALYSIS.md`](results/stage11/audits/VERIFICATION_FAIL_ANALYSIS.md).

**Main findings.** These are descriptive: 3 seeds per cell, and one held-out scene per dataset. That scene has been used for reporting since Stage 08, so it is not an untouched test set.

- **LG-CPAR vs the matched baseline (held-out raw-point mIoU).** LG-CPAR improves all 12 backbone × dataset cells in all 3 seeds.
  - Toronto-3D: +0.27 to +1.53 pp.
  - Paris-Lille-3D: +0.94 to +3.59 pp.
  - Overall accuracy (OA) decreases in some cells.
- **Independent contribution of the LLM-generated prior: not demonstrated.** Compared with the Neutral Prior, the gain is:
  - held-out: +0.019 pp, 95 % CI [−0.085, +0.123];
  - validation: +0.004 pp, CI [−0.038, +0.047].
- **Robustness is not improved.**
  - The gain is partly retained under dropout, density change and occlusion.
  - It is negative under strong Gaussian noise on Paris-Lille-3D.
  - Robustness was measured on the PointNet++ seed-42 family only.
- **Runtime, warm full held-out scene, exclusive GPU.**
  - E0: 26.3 s (Toronto-3D) / 34.4 s (Paris-Lille-3D).
  - LG-CPAR Full Context: 61.5 s / 80.4 s.
  - LG-CPAR Selective Context: 29.3 s / 37.9 s.
  - **The accuracy and output equivalence of Selective Context were not measured in Stage 11 (UNVERIFIED); Stage 11F later verified them.**
- No state-of-the-art claim is made: PTv3 and LitePT alone are stronger than PointNet++ + LG-CPAR.

**Latest reports.**

| Report | Link |
|---|---|
| Complete Stage 00–11 HTML research report (download and open locally) | [`results/stage11/PointCloud_Complete_Research_Report_Stage00_11.html`](results/stage11/PointCloud_Complete_Research_Report_Stage00_11.html) |
| Stage 11 HTML report | [`results/stage11/STAGE11_COMPLETE_REPORT.html`](results/stage11/STAGE11_COMPLETE_REPORT.html) |
| Stage 11 report, English | [`results/stage11/STAGE11_COMPLETE_REPORT_EN.md`](results/stage11/STAGE11_COMPLETE_REPORT_EN.md) |
| Stage 11 report, Vietnamese | [`results/stage11/STAGE11_COMPLETE_REPORT.md`](results/stage11/STAGE11_COMPLETE_REPORT.md) |
| Executive summary (Vietnamese) | [`results/stage11/STAGE11_EXECUTIVE_SUMMARY.md`](results/stage11/STAGE11_EXECUTIVE_SUMMARY.md) |
| Paper recommendations | [`results/stage11/STAGE11_PAPER_RECOMMENDATIONS.md`](results/stage11/STAGE11_PAPER_RECOMMENDATIONS.md) |
| Excel workbook (42 sheets) | [`results/stage11/Stage11_Complete_Evaluation.xlsx`](results/stage11/Stage11_Complete_Evaluation.xlsx) |
| Result tables (CSV / Markdown / LaTeX) | [`results/stage11/tables/`](results/stage11/tables/) |
| Figures (PNG / PDF / SVG, with plotted data) | [`results/stage11/figures/`](results/stage11/figures/) |
| Audits: verification, GPU-scheduling amendment, code changes after freeze | [`results/stage11/audits/`](results/stage11/audits/) |
| Research log | [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) |
| What this public branch omits and why | [`docs/PUBLICATION_NOTES_STAGE11.md`](docs/PUBLICATION_NOTES_STAGE11.md) |

Earlier stages: `results/ugl_net_stage05*`, `results/ugl_net_stage06*`, `results/ugl_net_stage07*`, `results/stage08` (held-out evaluation), `results/stage09` and `results/stage10` (PTv3 / LitePT baselines). Notebooks `03`–`06` read these artifacts.

## 1. Project overview

This repository is the experimental foundation for research on uncertainty-aware semantic reasoning for urban LiDAR point clouds. It contains:

- approximate PyTorch re-implementations of four established point-cloud semantic segmentation networks;
- a frozen training and evaluation protocol, applied to two urban mobile-mapping datasets;
- verified results for eight baseline experiments (4 models × 2 datasets);
- an analysis of prediction ambiguity, uncertainty, calibration and *theoretical* selective-correction upper bounds;
- an investigation of deterministic multi-pass coverage inference for PointNet++ MSG.

On `main`, the proposed method is not included and no large-language-model call is made. On this research branch, the UGL-Net / LG-CPAR implementation of Stages 05–12 is included (`src/ugl_net`, `src/stage08`–`src/stage12`).

Paid LLM requests were made only in Stages 06–07, offline. Their cost is documented in each stage's `API_COST_REPORT.md`. The code refuses paid requests unless they are explicitly authorised. LG-CPAR uses a frozen, pre-generated prior bank, so inference makes no LLM call. The Stage 00–04 statements below describe the baseline release.

## 2. Implemented baseline models

| Model | File | Reference implementation followed |
|---|---|---|
| PointNet++ MSG | `src/models/pointnet2_msg.py` | yanx27/Pointnet_Pointnet2_pytorch (MIT) |
| DGCNN | `src/models/dgcnn.py` | WangYueFt/dgcnn (MIT) |
| KPConv, rigid (KPFCNN) | `src/models/kpconv.py` | HuguesTHOMAS/KPConv-PyTorch (MIT) |
| RandLA-Net | `src/models/randlanet.py` | QingyongHu/RandLA-Net (CC BY-NC-SA 4.0) |

These are approximate re-implementations in pure PyTorch, without custom CUDA kernels, using XYZ-only input. Every deviation from the original is documented in `results/architecture_reproduction.md` and `results/BASELINE_ARCHITECTURE_REVIEW.md`. Licences and attribution are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## 3. Datasets

**No dataset files are distributed with this repository.** Obtain the data from the official sources and respect their licences.

| Dataset | Official source | Licence | Used here |
|---|---|---|---|
| Toronto-3D | <https://github.com/WeikaiTan/Toronto-3D> | CC BY-NC 4.0 | L001, L003, L004 (training pool); L002 (local held-out) |
| Paris-Lille-3D, coarse 10-class benchmark | <https://npm3d.fr/paris-lille-3d> | CC BY-NC-ND 3.0 FR | `training_10_classes`: Lille1_1, Lille1_2, Paris (training pool); Lille2 (local held-out) |

The official Paris-Lille-3D test scenes are unlabelled and were never evaluated.

The licence of Paris-Lille-3D does not allow redistributing derivatives. For that reason, figures that render Paris-Lille-3D point geometry are omitted from this repository; only metric charts are published (see `THIRD_PARTY_NOTICES.md`).

**Expected layout.** All paths are relative to the repository root, or to `$PROJECT_ROOT` if set.

```
datasets/raw/Toronto_3D/Toronto_3D/{L001,L002,L003,L004}.ply
datasets/raw/Paris-Lille-3D/Benchmark/training_10_classes/{Lille1_1,Lille1_2,Paris,Lille2}.ply
datasets/raw/Paris-Lille-3D/Benchmark/test_10_classes/{ajaccio_2,ajaccio_57,dijon_9}.ply
datasets/processed/<Toronto3D|ParisLille3D>/<scene>/...    # written by src/datasets/preprocess.py
```

`scripts/extract_archives.py` verifies the CRC of the official archives and extracts them safely into this layout:

```
python scripts/extract_archives.py toronto <Toronto_3D.zip>
python scripts/extract_archives.py paris <Benchmark.zip>
```

## 4. Repository structure

```
LLM_PointCloud/
├── README.md, THIRD_PARTY_NOTICES.md, requirements.txt, environment.yml, .gitignore
├── licenses/                    upstream licence texts (MIT ×3, CC BY-NC-SA 4.0)
├── configs/
│   ├── default.yaml             frozen global protocol (seed, epochs, early stopping, augmentation, evaluation)
│   ├── models/                  PointNet2_MSG.yaml, DGCNN.yaml, KPConv.yaml, RandLANet.yaml
│   └── inference/               PointNet2_MSG_multipass.yaml (Stage 03 protocol)
├── src/
│   ├── datasets/                dataset_info.py (classes, splits), ply_io.py, preprocess.py, patch_dataset.py
│   ├── models/                  pointnet2_msg.py, dgcnn.py, kpconv.py, randlanet.py
│   ├── training/                trainer.py (Experiment), train.py (CLI), run_queue.py (8-run queue)
│   ├── evaluation/              metrics.py
│   ├── inference/               multipass.py, run_stage.py, test_multipass.py, analysis.py (Stage 03)
│   ├── analysis/                verify_runs.py, uncertainty_analysis.py, structural_analysis.py, arch_probes.py,
│   │                            report_assets.py, common.py (all CPU-only, read-only on run artifacts)
│   └── utils/                   common.py (paths, atomic I/O, seeding, optional storage guard)
├── scripts/                     setup_env.sh, env_vars.example.sh, extract_archives.py, run_all_baselines.sh,
│                                status_report.sh, cpu_data_check.py, make_synthetic_testroot.py, profile_model.py,
│                                build_notebooks.py, build_results_notebook.py
├── notebooks/
│   ├── 01_Previous_Work_Training.ipynb   training notebook (same code path as the CLI; safe mode by default)
│   └── 02_Previous_Work_Results.ipynb    executed results notebook (sections 1–20 + supplementary S1)
├── results/                     verified lightweight results
│   ├── *.md                     verification, architecture review, uncertainty and final reports
│   ├── tables/                  T01–T19 (CSV / Markdown / LaTeX)
│   ├── figures/                 publication figures (PNG 300 dpi + PDF) + FIGURE_MANIFEST.{csv,json}
│   ├── analysis/                histories/, verification/, uncertainty/, structure/ (JSON / CSV summaries)
│   ├── Previous_Work_Results.xlsx
│   └── inference_refinement/    Stage 03: report, tables R01–R09, figures RF1–RF5, metrics JSON
├── docs/RESEARCH_LOG.md         public research log
└── research_logs/               (empty; local run logs are written here and are not tracked)
```

## 5. Experimental protocol

The protocol was frozen before the official training runs (`configs/default.yaml`, `src/datasets/dataset_info.py`).

**Data and splits**

- **Input:** XYZ only, relative to the patch centre. No RGB or intensity is used by any model.
- **Voxel size:** 0.06 m grid subsampling. Metrics are reported at full raw-point resolution by re-projecting each raw point to its voxel.
- **Validation split:** spatially separated windows inside each training-pool scene: 15 % of the subsampled points, with a 5 m buffer zone between training and validation.
- **Model selection:** the best checkpoint is chosen by validation mIoU.
- **Local held-out scenes:** Toronto-3D L002 and Paris-Lille-3D Lille2. They were evaluated once, for reporting only, and never used for any decision. They are local evaluations, **not official benchmark or leaderboard scores**.

**Training**

- **Seed:** a single seed (42).
- **Experiments:** 4 architectures × 2 datasets = 8 primary experiments, all trained from scratch with no pre-training.
- **Epochs:** at least 50 and at most 100.
- **Early stopping:** patience 20 validation epochs, min Δ = 0.001 mIoU.
- **Validation-gated extension:** at epoch 100, a run may be extended to 200 epochs, but only if the best epoch falls within the last 10 epochs and the gain is at least 0.005. This happened for Toronto-3D DGCNN (117 epochs).
- **Loss:** weighted cross-entropy with weights 1/√frequency.
- **Mixed precision:** bf16.
- **Augmentation:** identical for all models: z-rotation, scale 0.9–1.1, x-flip, 0.01 jitter.
- **Optimiser and batch:** per-model settings follow each reference implementation (`configs/models/*.yaml`).

**Hardware**

- One NVIDIA RTX 3090, Python 3.10, PyTorch 2.4.1 + CUDA 12.1.

## 6. Baseline results (our re-implementations, our protocol)

Full-resolution mIoU (%) from `results/tables/T05_validation_performance.csv` and `results/tables/T06_heldout_performance.csv`. These are **approximate baseline re-implementations under the protocol above (XYZ-only, single seed)**. They are **not** the published results of the original papers, and the held-out columns are **not official benchmark scores**.

| Model | Toronto-3D Val | Paris-Lille-3D Val | Toronto-3D Held-out (L002) | Paris-Lille-3D Held-out (Lille2) |
|---|---:|---:|---:|---:|
| RandLA-Net | 75.01 | 85.67 | 68.43 | 73.51 |
| PointNet++ MSG | 76.21 | 89.90 | 66.98 | 78.45 |
| DGCNN | 75.54 | 79.15 | 69.26 | 71.50 |
| Rigid KPConv | 72.92 | 82.29 | 67.35 | 70.54 |

Further results are documented in the following places:

- **Per-class IoU, OA, mAcc, macro-F1, top-k accuracy and confusion matrices:** `results/tables/T05`–`T11` and figures B1–D2.
- **Training histories:** `results/analysis/histories/`.
- **Independent verification of all eight runs:** `results/EXPERIMENT_VERIFICATION_REPORT.md`. It covers checkpoints, configuration hashes, stopping-rule replay, best-checkpoint reproduction and recomputed confusion matrices.
- **Uncertainty, calibration, selection budgets and oracle analysis:** `results/UNCERTAINTY_ANALYSIS_REPORT.md` and tables T12–T19.
  - The oracle numbers are **theoretical upper bounds, not the performance of any actual reasoning model**.
  - The simulations of an imperfect reasoner are hypothetical.

## 7. Multi-pass inference refinement (PointNet++ MSG, Stage 03)

**Why it was needed.** The original evaluation predicts only one random subset of 4,096 points out of each 16,384-point block directly. The remaining 75 % of points receive nearest-neighbour-propagated logits, so only about 50 % of validation voxels ever receive a direct prediction.

**What multi-pass does.** Each block is split, independently of the labels, into disjoint 4,096-point subsets, so that every voxel is predicted directly. Only those direct logits are averaged.

- R1 uses one partition, i.e. 4 forward passes per block.
- R2 uses two partitions, i.e. 8 forward passes per block.

The same frozen checkpoints are used; nothing was retrained.

Validation full-resolution mIoU (%) from `results/inference_refinement/tables/R01_overall_validation.csv`:

| Dataset | Single-pass (reference) | Multi-pass R1 (4×) | Multi-pass R2 (8×) | `propagated_x8` diagnostic (8×) |
|---|---:|---:|---:|---:|
| Toronto-3D | 76.21 | 75.97 | 76.66 | 77.33 |
| Paris-Lille-3D | 89.90 | 89.88 | 90.54 | 91.21 |

**Reference check.** The single-pass reference re-run reproduces the official confusion matrices bit-exactly on both datasets and both splits.

**Coverage.** Direct voxel-level coverage rises from 49.3 % (Toronto-3D) and 50.1 % (Paris-Lille-3D) to **100 %**.

- No protocol predicts raw points directly. Each raw point inherits the prediction of its 0.06 m voxel; this is raw-point reconstruction, not direct raw inference.

**Cost.** R2 needs **8 forward passes per block**. End-to-end inference time rises about **5–6×**: 2.1 → 10.6 s and 4.3 → 25.8 s on the validation splits. Peak GPU memory is unchanged.

**Frozen protocol.** R2 was frozen by a validation rule written before any R2 result existed.

- Held-out mIoU, evaluated once afterwards: Toronto-3D 66.98 → 68.05, Paris-Lille-3D 78.45 → 80.04.
- These held-out runs are for reporting only and are not official scores.

**Diagnostic control.** `propagated_x8` averages 8 propagated random subsets, with the same compute as R2.

- It was run post hoc, on validation only, and was not used for any decision.
- It reaches a *higher* validation mIoU than R2.
- The evidence therefore suggests the improvement comes mainly from **ensemble averaging over more forward passes**, rather than from complete direct coverage itself.

**Scope.** This refinement is an evaluation-protocol choice, **not a novel research contribution**. Any future comparison must use the same protocol and a comparable inference budget.

Full report: `results/inference_refinement/INFERENCE_REFINEMENT_REPORT.md`. The results notebook also has a supplementary section, S1.

## 8. Reproduction

All commands run from the repository root on a Linux machine with a CUDA GPU.

**1. Environment.** Use Python 3.10 and PyTorch 2.4.1 built for CUDA 12.1.

```bash
cp scripts/env_vars.example.sh scripts/env_vars.sh   # edit PROJECT_ROOT / CONDA_EXE (optional storage guard)
bash scripts/setup_env.sh                            # conda prefix env at environments/lidar-pt24 + requirements.txt
source scripts/env_vars.sh; PY=$ENV_PREFIX/bin/python
```

Alternatively, use any Python 3.10 environment:

```bash
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

`environment.yml` describes the same environment. The exact package versions of the original runs are in `results/pip_freeze.txt`.

**2. Data preparation.** Extract the archives (section 3), then preprocess. Preprocessing does voxelisation, label mapping and the frozen spatial splits.

```bash
$PY -m src.datasets.preprocess --dataset Toronto3D
$PY -m src.datasets.preprocess --dataset ParisLille3D
```

**3. Training one experiment.** Use `--smoke` for a preflight check.

```bash
$PY -m src.training.train --dataset Toronto3D --model PointNet2_MSG --smoke
$PY -m src.training.train --dataset Toronto3D --model PointNet2_MSG
```

- Models: `RandLANet`, `PointNet2_MSG`, `DGCNN`, `KPConv`.
- Outputs go to `outputs/previous_work/<dataset>/<model>/`.
- Training resumes automatically from `last.pth`.

**4. All eight baselines.** The queue runs unattended and its outputs are not tracked.

```bash
tmux new-session -d -s lidar_baselines "bash scripts/run_all_baselines.sh"
bash scripts/status_report.sh
```

**5. Evaluating an existing checkpoint.** This needs a run directory containing `checkpoints/best.pth`.

```bash
$PY -m src.training.train --dataset Toronto3D --model PointNet2_MSG --eval-only [--force]
```

**6. Multi-pass inference (Stage 03).** This needs the PointNet++ MSG checkpoints.

```bash
$PY -m src.inference.test_multipass
$PY -m src.inference.multipass --dataset Toronto3D --split validation --protocols single_pass multipass_r1 multipass_r2
$PY -m src.inference.run_stage        # full stage: tests, validation, freezing rule, held-out, checkpoint hashes
$PY -m src.inference.analysis         # comparison tables and figures -> results/inference_refinement/
```

**7. Analyses of the baselines.** These need the run artifacts produced by training. They run on CPU only.

```bash
$PY -m src.analysis.verify_runs
$PY -m src.analysis.uncertainty_analysis
$PY -m src.analysis.structural_analysis
$PY -m src.analysis.arch_probes
$PY -m src.analysis.report_assets      # tables T01–T19, figures, Previous_Work_Results.xlsx
```

**8. Notebooks.** `notebooks/02_Previous_Work_Results.ipynb` is stored executed and can be read directly; viewing it needs no dataset, checkpoint or GPU. To re-execute it from the lightweight files in `results/`:

```bash
python scripts/build_results_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/02_Previous_Work_Results.ipynb
```

- Cells marked REMOTE-ONLY need the datasets and prediction arrays; without them they are skipped automatically.
- `notebooks/01_Previous_Work_Training.ipynb` follows the same code path as the training CLI. It only trains when `RUN_TRAINING = True` is set.

## 9. Limitations

- **Single seed (42).** Differences of a few points between models are not statistically resolved, and no significance claims are made.
- **Approximate reproduction.** These are pure-PyTorch re-implementations with documented deviations (radius-scaled PointNet++, rigid-only KPConv with a fixed neighbour cap, XYZ-only DGCNN and RandLA-Net). They are not exact reproductions of the papers.
- **XYZ-only input.** Published results that use RGB or intensity are not comparable. Some classes, such as Toronto-3D road markings, are hard to separate from geometry alone.
- **Local held-out evaluation.** L002 and Lille2 are local held-out scenes, not the official test servers.
- **Unequal sampled-point exposure.** The architectures see different numbers of sampled points during training, because each follows its own reference batch, patch and step settings.
- **Inference computation differs between models and protocols.** PointNet++ and DGCNN predict 4,096 of 16,384 points per block in the original protocol. The Stage 03 multi-pass protocol uses 4–8× more forward passes.
- **KPConv limitations.** Only the rigid variant is implemented. The neighbour cap truncates 10–23 % of deep neighbourhoods, and optimisation was noisy.
- **Theoretical oracle results.** Oracle and selective-correction numbers are **theoretical upper bounds, not actual LLM or reasoning-model performance**. Simulations are hypothetical.

## 10. References

**Baselines**

- C. R. Qi, L. Yi, H. Su, L. J. Guibas. *PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space.* NeurIPS 2017.
- Y. Wang, Y. Sun, Z. Liu, S. E. Sarma, M. M. Bronstein, J. M. Solomon. *Dynamic Graph CNN for Learning on Point Clouds.* ACM Transactions on Graphics 38(5), 2019.
- H. Thomas, C. R. Qi, J.-E. Deschaud, B. Marcotegui, F. Goulette, L. J. Guibas. *KPConv: Flexible and Deformable Convolution for Point Clouds.* ICCV 2019.
- Q. Hu, B. Yang, L. Xie, S. Rosa, Y. Guo, Z. Wang, N. Trigoni, A. Markham. *RandLA-Net: Efficient Semantic Segmentation of Large-Scale Point Clouds.* CVPR 2020.

**Datasets**

- W. Tan, N. Qin, L. Ma, Y. Li, J. Du, G. Cai, K. Yang, J. Li. *Toronto-3D: A Large-scale Mobile LiDAR Dataset for Semantic Segmentation of Urban Roadways.* CVPR Workshops 2020.
- X. Roynard, J.-E. Deschaud, F. Goulette. *Paris-Lille-3D: A large and high-quality ground-truth urban point cloud dataset for automatic segmentation and classification.* The International Journal of Robotics Research 37(6), 2018. arXiv:1712.00032.

**Reference implementations:** see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## 11. Project status

| Component | Status |
|---|---|
| Baseline implementation | Completed |
| Baseline training (8 experiments) | Completed |
| Baseline evaluation and verification | Completed |
| Uncertainty and ambiguity analysis | Completed |
| Multi-pass inference investigation | Completed with limitations |
| Proposed method (UGL-Net E1/E2, LG-CPAR), Stages 05–08 | Completed on this branch; LLM-teacher direction rejected (Stage 06D) |
| Modern baselines PTv3 / LitePT, Stages 09–10 | Completed |
| Extended evaluation, Stage 11 | `STAGE11_PARTIAL_COMPLETE`: 264/264 jobs; 16 documented verification discrepancies |
| Single-pass, equivalence and controlled benchmark, Stage 11F | `STAGE11F_COMPLETED`: 152/152 jobs, 116/116 timing units |

The tagged version `v0.1.0-baselines` freezes this state. No licence has yet been chosen for the project's own code; see `THIRD_PARTY_NOTICES.md`.
