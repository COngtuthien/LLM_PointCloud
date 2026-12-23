# Stage 10 Final Report — Modern baseline evaluation, result integration and report update

Status: **STAGE10_COMPLETED** · evaluation controller: STAGE10_EVALUATION_COMPLETED (12/12 jobs, 0 failed) · protocol sha256 `91596d3f1199994b…` (frozen before any held-out metric) · training runs 0 · API calls 0 (USD 0.00).

## 1. Scope

Stage 10 evaluates the two modern baselines trained in Stage 09 — Point Transformer V3 (PTv3, CVPR 2024) and LitePT-S (CVPR 2026) — on the held-out scenes (Toronto-3D L002, Paris-Lille-3D Lille2) with the exact Stage 08 baseline procedure, and integrates them with the four previous-work baselines and LG-CPAR (Proposed). No training, fine-tuning, HPO, weight or split change, LG-CPAR modification, LLM call or held-out-based selection took place.

Both modern models are **approximate reimplementations** under the shared XYZ-only protocol (single seed 42). Their numbers are ours, not the authors' official benchmark results.

## 2. Stage 09 training audit

| Run | Epochs | Best epoch | Best dev-val mIoU (sub) | Stop | Audit |
|---|---|---|---|---|---|
| ptv3_toronto_seed42 | 100/100 | 92 | 0.7767 | max_epochs (100) | VALID_COMPLETED |
| ptv3_paris_seed42 | 100/100 | 85 | 0.9178 | max_epochs (100) | VALID_COMPLETED |
| litept_toronto_seed42 | 86/100 | 66 | 0.7897 | early_stopping (no improvement > 0.001 for 20 epochs) | VALID_COMPLETED |
| litept_paris_seed42 | 100/100 | 82 | 0.9241 | max_epochs (100) | VALID_COMPLETED |

No held-out scene appears in any training log. Details: `STAGE09_TRAINING_AUDIT.md`.

## 3. Inventory and jobs

31 checkpoint files discovered: 19 official, 12 preflight (excluded). The official files collapse to 12 unique model states (final.pth / last.pth / epoch_100.pth are hard links) → 4 canonical (Track A) + 8 exploratory (Track B) jobs. Aliases: `CHECKPOINT_ALIAS_MANIFEST.csv`; jobs: `EVALUATION_JOB_MANIFEST.csv` (frozen pre-run snapshot; execution status in `EVALUATION_SUMMARY.csv`).

## 4. Canonical results (Track A, validation-selected best.pth)

| Dataset | Model | Epoch | Val mIoU raw | Reproduction | Held-out mIoU % | OA % | mAcc % | macro F1 % |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | PTv3 | 92 | 0.7892 | REPRODUCED (abs Δ 0.0039) | 73.17 | 93.93 | 80.79 | 80.06 |
| Toronto-3D | LitePT | 66 | 0.7985 | REPRODUCED (abs Δ 0.0043) | 72.31 | 93.18 | 79.92 | 79.01 |
| Paris-Lille-3D | PTv3 | 85 | 0.9251 | REPRODUCED (abs Δ 0.0032) | 81.66 | 98.63 | 95.67 | 88.89 |
| Paris-Lille-3D | LitePT | 82 | 0.9341 | REPRODUCED (abs Δ 0.0012) | 86.49 | 98.79 | 94.59 | 92.21 |

## 5. Exploratory results (Track B — every unique checkpoint)

| Dataset | Model | Checkpoint (aliases) | Epoch | Track | Val mIoU raw | Held-out mIoU % | Label |
|---|---|---|---|---|---|---|---|
| Toronto-3D | PTv3 | epoch_050.pth | 50 | B | 0.7692 | 71.85 | EXPLORATORY |
| Toronto-3D | PTv3 | best.pth | 92 | A | 0.7892 | 73.17 | CANONICAL (validation-selected) |
| Toronto-3D | PTv3 | epoch_100.pth;final.pth;last.pth | 100 | B | 0.7865 | 73.13 | EXPLORATORY |
| Paris-Lille-3D | PTv3 | epoch_050.pth | 50 | B | 0.8812 | 76.44 | EXPLORATORY |
| Paris-Lille-3D | PTv3 | best.pth | 85 | A | 0.9251 | 81.66 | CANONICAL (validation-selected) |
| Paris-Lille-3D | PTv3 | epoch_100.pth;final.pth;last.pth | 100 | B | 0.9208 | 82.29 | EXPLORATORY |
| Toronto-3D | LitePT | epoch_050.pth | 50 | B | 0.7854 | 74.67 | EXPLORATORY |
| Toronto-3D | LitePT | best.pth | 66 | A | 0.7985 | 72.31 | CANONICAL (validation-selected) |
| Toronto-3D | LitePT | final.pth;last.pth | 86 | B | 0.7895 | 73.64 | EXPLORATORY |
| Paris-Lille-3D | LitePT | epoch_050.pth | 50 | B | 0.8992 | 81.00 | EXPLORATORY |
| Paris-Lille-3D | LitePT | best.pth | 82 | A | 0.9341 | 86.49 | CANONICAL (validation-selected) |
| Paris-Lille-3D | LitePT | epoch_100.pth;final.pth;last.pth | 100 | B | 0.9233 | 87.54 | EXPLORATORY |

4 of 8 exploratory checkpoints score higher on held-out than the canonical one. These maxima are selected on test data and are **not** valid results; Track A is never replaced.

## 6. Comparison with previous work (Table I)

Held-out raw-point metrics (%). Bold = best value per column. Single seed for the six baselines; LG-CPAR mean ± SD over 3 refinement seeds. Historical values were re-read from the Stage 08 long results and checked against the Stage 08 source table (all match).

| Method | Year | LLM usage | Toronto-3D mIoU (%) | Toronto-3D OA (%) | Paris-Lille-3D mIoU (%) | Paris-Lille-3D OA (%) | Seeds |
|---|---|---|---|---|---|---|---|
| PointNet++ MSG | 2017 | No | 66.98 | 94.00 | 78.45 | 98.29 | 1 (seed 42) |
| DGCNN | 2019 | No | 69.26 | 94.65 | 71.50 | 98.03 | 1 (seed 42) |
| RandLA-Net | 2020 | No | 68.43 | **95.11** | 73.51 | 98.03 | 1 (seed 42) |
| KPConv | 2019 | No | 67.35 | 94.61 | 70.54 | 95.81 | 1 (seed 42) |
| Point Transformer V3 | 2024 | No | **73.17** | 93.93 | 81.66 | 98.63 | 1 (seed 42) |
| LitePT | 2026 | No | 72.31 | 93.18 | **86.49** | **98.79** | 1 (seed 42) |
| LG-CPAR (Proposed) | 2026 (ours) | Yes (offline; frozen LLM-generated class-pair prior, no LLM call at inference) | 69.25 ± 0.09 | 93.66 ± 0.16 | 81.60 ± 0.15 | 98.42 ± 0.02 | 3 (refinement seeds 42/123/2027; mean ± SD) |

Paired spatial-tile bootstrap (25 m tiles of the held-out scene, B = 2000; spatial uncertainty inside one scene only):

| Dataset | Comparison | Δ mIoU (pp) and 95 % CI | Tiles |
|---|---|---|---|
| Toronto-3D | PTv3 − LG-CPAR | +3.92 pp, 95 % CI [+1.748, +6.814] | 121 |
| Toronto-3D | LitePT − LG-CPAR | +3.06 pp, 95 % CI [+0.721, +6.133] | 121 |
| Toronto-3D | LitePT − PTv3 | -0.86 pp, 95 % CI [-3.259, +1.202] | 121 |
| Toronto-3D | LG-CPAR − E0 | +1.20 pp, 95 % CI [+0.672, +1.830] | 121 |
| Paris-Lille-3D | PTv3 − LG-CPAR | +0.06 pp, 95 % CI [-4.560, +3.827] | 39 |
| Paris-Lille-3D | LitePT − LG-CPAR | +4.89 pp, 95 % CI [-0.888, +7.857] | 39 |
| Paris-Lille-3D | LitePT − PTv3 | +4.84 pp, 95 % CI [+0.863, +7.202] | 39 |
| Paris-Lille-3D | LG-CPAR − E0 | +1.56 pp, 95 % CI [+0.742, +2.600] | 39 |

## 7. Selected ablation (paper narrative: E0 → E1 → E2 → LG-CPAR)

| Dataset | Stage | Seeds | Held-out mIoU % | Δ vs previous (pp) | Δ vs E0 (pp) |
|---|---|---|---|---|---|
| Toronto-3D | E0 | 1 | 68.05 | N/A | +0.00 |
| Toronto-3D | E1 | 3 | 69.11 ± 0.30 | +1.06 | +1.06 |
| Toronto-3D | E2 | 3 | 69.17 ± 0.08 | +0.06 | +1.12 |
| Toronto-3D | LG-CPAR | 3 | 69.25 ± 0.09 | +0.08 | +1.20 |
| Paris-Lille-3D | E0 | 1 | 80.04 | N/A | +0.00 |
| Paris-Lille-3D | E1 | 3 | 81.23 ± 0.22 | +1.19 | +1.19 |
| Paris-Lille-3D | E2 | 3 | 81.39 ± 0.42 | +0.17 | +1.35 |
| Paris-Lille-3D | LG-CPAR | 3 | 81.60 ± 0.15 | +0.21 | +1.56 |

PTv3 and LitePT are previous-work baselines and are not part of the ablation; E4-Rule and the other historical variants remain documented in the complete report.

Class-wise ΔIoU (LG-CPAR − E0): the mean of the class deltas equals Δ mIoU (Toronto |diff| 1.1e-14, Paris 1.0e-14).

| Dataset | Class | E0 IoU % | LG-CPAR IoU % | Δ (pp) |
|---|---|---|---|---|
| Toronto-3D | Road | 93.71 | 92.49 | -1.22 |
| Toronto-3D | Road_marking | 7.44 | 12.46 | +5.01 |
| Toronto-3D | Natural | 93.75 | 94.12 | +0.37 |
| Toronto-3D | Building | 88.53 | 89.69 | +1.16 |
| Toronto-3D | Utility_line | 80.58 | 82.51 | +1.93 |
| Toronto-3D | Pole | 73.52 | 74.16 | +0.65 |
| Toronto-3D | Car | 86.36 | 86.12 | -0.25 |
| Toronto-3D | Fence | 20.49 | 22.46 | +1.97 |
| Paris-Lille-3D | Ground | 98.55 | 98.59 | +0.05 |
| Paris-Lille-3D | Building | 98.27 | 98.40 | +0.13 |
| Paris-Lille-3D | Pole | 69.60 | 64.00 | -5.59 |
| Paris-Lille-3D | Bollard | 81.89 | 89.87 | +7.98 |
| Paris-Lille-3D | Trash_can | 77.10 | 83.92 | +6.82 |
| Paris-Lille-3D | Barrier | 32.14 | 33.23 | +1.10 |
| Paris-Lille-3D | Pedestrian | 87.06 | 90.66 | +3.60 |
| Paris-Lille-3D | Car | 97.39 | 97.52 | +0.13 |
| Paris-Lille-3D | Natural | 78.34 | 78.22 | -0.12 |

## 8. Per-class IoU (held-out, %)

**Toronto-3D**

| method | seeds | Road | Road_marking | Natural | Building | Utility_line | Pole | Car | Fence | mIoU |
|---|---|---|---|---|---|---|---|---|---|---|
| PointNet++ MSG | 1 | 93.47 | 8.08 | 93.26 | 87.59 | 79.60 | 72.05 | 84.78 | 17.03 | 66.98 |
| DGCNN | 1 | 94.28 | 0.23 | 92.80 | 90.64 | 84.31 | 66.75 | 87.52 | 37.56 | 69.26 |
| RandLA-Net | 1 | 94.59 | 0.06 | 94.58 | 91.08 | 85.27 | 72.41 | 90.39 | 19.04 | 68.43 |
| KPConv | 1 | 94.47 | 0.00 | 92.93 | 85.67 | 80.75 | 66.61 | 89.46 | 28.88 | 67.35 |
| Point Transformer V3 | 1 | 92.07 | 9.44 | 95.94 | 93.23 | 86.61 | 77.69 | 89.13 | 41.26 | 73.17 |
| LitePT | 1 | 90.95 | 11.13 | 95.63 | 93.49 | 86.92 | 78.43 | 92.71 | 29.26 | 72.31 |
| LG-CPAR (Proposed) | 3 | 92.49 | 12.46 | 94.12 | 89.69 | 82.51 | 74.16 | 86.12 | 22.46 | 69.25 |
| E0 Structural Baseline [reference] | 1 | 93.71 | 7.44 | 93.75 | 88.53 | 80.58 | 73.52 | 86.36 | 20.49 | 68.05 |
| support (labelled raw points) | N/A | 6,305,463 | 296,140 | 1,921,653 | 883,714 | 85,041 | 154,246 | 323,003 | 18,258 | N/A |

**Paris-Lille-3D**

| method | seeds | Ground | Building | Pole | Bollard | Trash_can | Barrier | Pedestrian | Car | Natural | mIoU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PointNet++ MSG | 1 | 98.46 | 98.31 | 67.78 | 79.51 | 72.74 | 33.48 | 81.75 | 96.77 | 77.27 | 78.45 |
| DGCNN | 1 | 98.76 | 97.87 | 68.55 | 58.72 | 40.30 | 42.16 | 66.41 | 95.18 | 75.54 | 71.50 |
| RandLA-Net | 1 | 98.70 | 97.83 | 68.48 | 71.41 | 53.90 | 26.04 | 74.32 | 95.88 | 75.03 | 73.51 |
| KPConv | 1 | 98.37 | 91.33 | 65.41 | 54.23 | 71.11 | 10.68 | 87.47 | 92.35 | 63.90 | 70.54 |
| Point Transformer V3 | 1 | 98.81 | 98.58 | 82.62 | 70.92 | 70.77 | 45.30 | 89.75 | 97.74 | 80.43 | 81.66 |
| LitePT | 1 | 98.60 | 99.10 | 87.49 | 78.20 | 80.71 | 58.78 | 97.00 | 99.24 | 79.32 | 86.49 |
| LG-CPAR (Proposed) | 3 | 98.59 | 98.40 | 64.00 | 89.87 | 83.92 | 33.23 | 90.66 | 97.52 | 78.22 | 81.60 |
| E0 Structural Baseline [reference] | 1 | 98.55 | 98.27 | 69.60 | 81.89 | 77.10 | 32.14 | 87.06 | 97.39 | 78.34 | 80.04 |
| support (labelled raw points) | N/A | 12,042,099 | 7,193,259 | 109,906 | 7,298 | 115,885 | 54,818 | 11,233 | 770,451 | 917,631 | N/A |

## 9. Validation vs held-out

Spearman ρ between validation and held-out ranks over 10 methods: Toronto-3D 0.697, Paris-Lille-3D 0.976.

| Dataset | Method | Seeds | Val mIoU | Held-out mIoU | Gap (pp) |
|---|---|---|---|---|---|
| Toronto-3D | PointNet++ MSG | 1 | 0.7621 | 0.6698 | 9.23 |
| Toronto-3D | DGCNN | 1 | 0.7554 | 0.6926 | 6.28 |
| Toronto-3D | RandLA-Net | 1 | 0.7501 | 0.6843 | 6.58 |
| Toronto-3D | KPConv | 1 | 0.7292 | 0.6735 | 5.57 |
| Toronto-3D | PTv3 | 1 | 0.7892 | 0.7317 | 5.75 |
| Toronto-3D | LitePT | 1 | 0.7985 | 0.7231 | 7.54 |
| Toronto-3D | LG-CPAR | 3 | 0.7788 | 0.6925 | 8.63 |
| Toronto-3D | E0 | 1 | 0.7666 | 0.6805 | 8.61 |
| Toronto-3D | E1 | 3 | 0.7728 | 0.6911 | 8.18 |
| Toronto-3D | E2 | 3 | 0.7788 | 0.6917 | 8.71 |
| Paris-Lille-3D | PointNet++ MSG | 1 | 0.8990 | 0.7845 | 11.45 |
| Paris-Lille-3D | DGCNN | 1 | 0.7915 | 0.7150 | 7.65 |
| Paris-Lille-3D | RandLA-Net | 1 | 0.8567 | 0.7351 | 12.16 |
| Paris-Lille-3D | KPConv | 1 | 0.8229 | 0.7054 | 11.75 |
| Paris-Lille-3D | PTv3 | 1 | 0.9251 | 0.8166 | 10.85 |
| Paris-Lille-3D | LitePT | 1 | 0.9341 | 0.8649 | 6.91 |
| Paris-Lille-3D | LG-CPAR | 3 | 0.9137 | 0.8160 | 9.77 |
| Paris-Lille-3D | E0 | 1 | 0.9054 | 0.8004 | 10.50 |
| Paris-Lille-3D | E1 | 3 | 0.9133 | 0.8123 | 10.10 |
| Paris-Lille-3D | E2 | 3 | 0.9129 | 0.8139 | 9.90 |

## 10. Parameters and efficiency (indicative; shared RTX 3090)

| Dataset | Method | Parameters | Trainable | Held-out end-to-end s | Peak GPU GB (inference) | Precision | Training h |
|---|---|---|---|---|---|---|---|
| Toronto-3D | PointNet++ MSG | 1,882,336 | 1,882,336 | 8.6 | 0.67 | bf16 autocast | 1.20 |
| Toronto-3D | DGCNN | 981,504 | 981,504 | 6.7 | 3.19 | bf16 autocast | 2.68 |
| Toronto-3D | RandLA-Net | 4,984,040 | 4,984,040 | 10.5 | 1.33 | bf16 autocast | 2.17 |
| Toronto-3D | KPConv | 18,341,000 | 18,341,000 | 17.6 | 2.06 | bf16 autocast | 1.66 |
| Toronto-3D | PTv3 | 46,154,792 | 46,154,792 | 9.7 | 0.93 | fp16 autocast | 3.43 |
| Toronto-3D | LitePT | 12,700,016 | 12,700,016 | 7.9 | 2.36 | fp16 autocast | 2.03 |
| Toronto-3D | LG-CPAR | 1,992,587 | 110,251 | 87.5 | 6.38 | bf16 autocast | N/A |
| Toronto-3D | E0 | 1,882,336 | 0 | 31.4 | 4.27 | bf16 autocast | N/A |
| Paris-Lille-3D | PointNet++ MSG | 1,882,465 | 1,882,465 | 8.5 | 0.73 | bf16 autocast | 1.75 |
| Paris-Lille-3D | DGCNN | 981,760 | 981,760 | 8.5 | 3.25 | bf16 autocast | 2.56 |
| Paris-Lille-3D | RandLA-Net | 4,984,073 | 4,984,073 | 12.8 | 1.40 | bf16 autocast | 3.72 |
| Paris-Lille-3D | KPConv | 18,341,129 | 18,341,129 | 16.2 | 1.80 | bf16 autocast | 1.49 |
| Paris-Lille-3D | PTv3 | 46,154,857 | 46,154,857 | 11.5 | 0.77 | fp16 autocast | 3.38 |
| Paris-Lille-3D | LitePT | 12,700,089 | 12,700,089 | 8.8 | 1.35 | fp16 autocast | 2.08 |
| Paris-Lille-3D | LG-CPAR | 1,993,004 | 110,539 | 100.3 | 6.91 | bf16 autocast | N/A |
| Paris-Lille-3D | E0 | 1,882,465 | 0 | 39.8 | 5.58 | bf16 autocast | N/A |

Training h: N/A for E0 (frozen PointNet++ backbone, no Stage 05+ training) and LG-CPAR (head trained per seed; its cost is reported in the Stage 07 Revised tables, not in this comparable form). LG-CPAR / E0 times include the 8-pass backbone (and, for LG-CPAR, context descriptors and the head). FLOPs were not measured.

## 11. Qualitative visualisation

Fixed policy (decided before viewing): 2 success + 2 failure tiles of E2 from the Stage 08 selection, plus the most densely labelled tile (geometry rule). Panels: GT, PointNet++ MSG, PTv3, LitePT, LG-CPAR (seed 42, op P), identical bounds / colours / point size. Renders contain dataset geometry and are kept server-only (`outputs/stage10/qualitative_private/`) for licensing reasons; the selection is in `tables/T10_11_qualitative_selection.csv`. 10 panels were rendered (Paris tile 33 is both a Stage 08 success tile and the densest tile).

## 12. Discussion

- **Strong backbones dominate.** Under the same XYZ-only protocol and a single seed, PTv3 and LitePT clearly exceed the four older baselines and exceed LG-CPAR on Toronto-3D (PTv3 − LG-CPAR +3.92 pp, 95 % CI [+1.748, +6.814]; LitePT − LG-CPAR +3.06 pp, 95 % CI [+0.721, +6.133]). On Paris-Lille-3D LitePT leads (+4.89 pp, 95 % CI [-0.888, +7.857]; the CI includes 0) and PTv3 ≈ LG-CPAR (+0.06 pp, 95 % CI [-4.560, +3.827]).
- **LG-CPAR is a lightweight, consistent refinement of its own backbone**: +1.20 / +1.56 pp over E0 (tile bootstrap +1.20 pp, 95 % CI [+0.672, +1.830] / +1.56 pp, 95 % CI [+0.742, +2.600]). Most of the gain comes from E1 (context); E2 and the LG prior add ≤ 0.21 pp each, inside seed variability.
- **Rare classes** benefit most (Road_marking, Fence, Bollard, Trash_can, Pedestrian), with losses on Paris Pole and Toronto Road.
- **LLM prior**: matched comparisons against a deterministic rule prior (Stage 07 Revised / 07B, Stage 08) show no statistically established benefit; this report makes no such claim and no SOTA claim.
- **Validation as a proxy**: validation ranks predict held-out ranks well on Paris (ρ 0.98) but only moderately on Toronto (ρ 0.70); several unselected checkpoints are better on held-out.

## 13. Limitations

- PTv3 / LitePT: one seed; approximate reimplementations (SDPA instead of FlashAttention, CE without Lovász, XYZ-only input, KNN patches of 32,768 points, 0.05 m grid, per-epoch OneCycle); no HPO for any baseline.
- One held-out scene per dataset, now exposed to every method; the tile bootstrap does not replace seed or dataset replication.
- Inference differs between regimes (1-pass BASE vs 8-pass R2) and precision differs (fp16 vs bf16); timings were measured on a shared GPU.
- The six baselines are single-seed, so their SD is unknown; LG-CPAR's SD covers refinement seeds only (frozen backbone).

## 14. Integrity and recovery

- 462 protected historical files (Stage 08 results and metrics, Stage 09 results, run files and checkpoint hashes, previous-work configs) were hashed before and after: changed 0, missing 0.
- Recovery action: the first attempt of the first job failed with FileNotFoundError because the metrics directory did not exist yet when the tile file was written. The directories `outputs/stage10/{Toronto3D,ParisLille3D}/metrics` were created by hand (frozen evaluation code not edited); the automatic retry produced identical metrics.

## 15. Artifacts

- Results: `CANONICAL_BASELINE_RESULTS.csv`, `ALL_CHECKPOINT_RESULTS_LONG.csv`, `EVALUATION_SUMMARY.csv`, `TRAINING_SUMMARY.csv`, `CHECKPOINT_ALIAS_MANIFEST.csv`, `EVALUATION_JOB_MANIFEST.csv`, `EVALUATION_STATUS.json`
- Tables T10_01–T10_11 (`tables/`, CSV / MD / TeX / XLSX); figures S01–S07 (`figures/`, PNG 300 dpi / PDF / SVG); `paper_ready/` (Table I, ablation, class-wise Δ, figures)
- `Stage10_Complete_Evaluation.xlsx` (Stage 08 sheets kept + S10 sheets; the Stage 08 workbook is untouched)
- `PointCloud_Complete_Research_Report_Stage10.html` and `results/PointCloud_Complete_Research_Report.html` (previous version archived in `results/report_archive/`)
- `notebooks/06_Stage10_Modern_Baselines.ipynb` (executed, 0 errors)
- Audit documents: STAGE09_TRAINING_AUDIT.md, EVALUATION_PROTOCOL_AUDIT.md, ENVIRONMENT_REPORT.md, STAGE10_AUDIT_REPORT.md; Vietnamese summary STAGE10_FINAL_REPORT.md

