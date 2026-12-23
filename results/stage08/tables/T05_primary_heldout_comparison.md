**T05_primary_heldout_comparison** — Held-out results, validation-selected checkpoint per seed, canonical operating point (mean ± sample SD over refinement seeds; %)

| method | Toronto3D mIoU | Toronto3D OA | Toronto3D n | ParisLille3D mIoU | ParisLille3D OA | ParisLille3D n |
|---|---|---|---|---|---|---|
| PointNet++ MSG | 66.98 | 94.00 | 1 | 78.45 | 98.29 | 1 |
| DGCNN | 69.26 | 94.65 | 1 | 71.50 | 98.03 | 1 |
| RandLA-Net | 68.43 | 95.11 | 1 | 73.51 | 98.03 | 1 |
| KPConv | 67.35 | 94.61 | 1 | 70.54 | 95.81 | 1 |
| E0 (PointNet++ R2) | 68.05 | 94.30 | 1 | 80.04 | 98.35 | 1 |
| E1 | 69.11 ± 0.30 | 91.14 ± 0.06 | 3 | 81.23 ± 0.22 | 98.42 ± 0.03 | 3 |
| E2 | 69.17 ± 0.08 | 93.68 ± 0.07 | 3 | 81.39 ± 0.42 | 98.41 ± 0.02 | 3 |
| E3-CPAR | 69.23 ± 0.06 | 93.65 ± 0.14 | 3 | 81.50 ± 0.20 | 98.44 ± 0.02 | 3 |
| E4-Rule | 69.26 ± 0.06 | 93.53 ± 0.16 | 3 | 81.50 ± 0.20 | 98.43 ± 0.01 | 3 |
| E4-LG-CPAR | 69.25 ± 0.09 | 93.66 ± 0.16 | 3 | 81.60 ± 0.15 | 98.42 ± 0.02 | 3 |
| E5-Dynamic | 69.26 ± 0.06 | 93.64 ± 0.24 | 3 | 81.35 ± 0.17 | 98.41 ± 0.00 | 3 |
| E6-Dynamic-Rule | 69.19 ± 0.10 | 93.74 ± 0.09 | 3 | 81.56 ± 0.13 | 98.43 ± 0.01 | 3 |
| E6-Dynamic-LG | 69.24 ± 0.07 | 93.70 ± 0.07 | 3 | 81.42 ± 0.27 | 98.43 ± 0.01 | 3 |
| E1 (gated 5 %) | 69.21 ± 0.18 | 93.44 ± 0.14 | 3 | 81.46 ± 0.23 | 98.43 ± 0.03 | 3 |
| E2-CrossFit (suppl.) | 69.34 | 93.34 | 1 | 82.02 | 98.47 | 1 |
