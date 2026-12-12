# LLM_PointCloud

**Urban LiDAR Point Cloud Semantic Segmentation: Baseline Reimplementation and Uncertainty Analysis**

## 1. Project overview

This repository is the experimental foundation for research on uncertainty-aware semantic reasoning for urban LiDAR point clouds. It contains:

- approximate PyTorch re-implementations of four established point-cloud semantic segmentation networks;
- a frozen training and evaluation protocol, applied to two urban mobile-mapping datasets;
- verified results for eight baseline experiments (4 models × 2 datasets);
- an analysis of prediction ambiguity, uncertainty, calibration and *theoretical* selective-correction upper bounds;
- an investigation of deterministic multi-pass coverage inference for PointNet++ MSG.

The proposed method (working name *UGL-Net*) is **under development and not part of this repository**. No result here is a result of the proposed method. No large-language-model calls are made anywhere in this code.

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
| Proposed method | Under development (not included) |

The tagged version `v0.1.0-baselines` freezes this state. No licence has yet been chosen for the project's own code; see `THIRD_PARTY_NOTICES.md`.
