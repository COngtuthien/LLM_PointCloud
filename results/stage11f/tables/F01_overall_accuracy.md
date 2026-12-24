**Table F01 - Overall accuracy (mean ± sample SD over independently trained backbone seeds; %)**

| Method | Group | Inference | Toronto-3D validation mIoU | Toronto-3D validation OA | Toronto-3D n seeds | Toronto-3D heldout mIoU | Toronto-3D heldout OA | Paris-Lille-3D validation mIoU | Paris-Lille-3D validation OA | Paris-Lille-3D n seeds | Paris-Lille-3D heldout mIoU | Paris-Lille-3D heldout OA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PointNet++ MSG | previous work | native single-pass coverage | 76.17 ± 0.87 | 94.41 ± 0.82 | 3 | 67.47 ± 0.90 | 94.63 ± 0.55 | 89.74 ± 0.17 | 98.69 ± 0.08 | 3 | 78.08 ± 1.21 | 98.33 ± 0.05 |
| DGCNN | previous work | native single-pass coverage | 75.76 ± 0.20 | 94.80 ± 0.02 | 3 | 69.28 ± 0.23 | 94.69 ± 0.07 | 79.58 ± 0.51 | 97.89 ± 0.05 | 3 | 72.01 ± 0.56 | 98.00 ± 0.06 |
| RandLA-Net | previous work | native single-pass coverage | 73.22 ± 1.79 | 94.54 ± 0.45 | 3 | 67.94 ± 0.44 | 95.08 ± 0.08 | 85.40 ± 1.08 | 98.47 ± 0.08 | 3 | 74.31 ± 1.79 | 98.20 ± 0.15 |
| KPConv | previous work | native single-pass coverage | 74.50 ± 1.58 | 94.73 ± 0.21 | 3 | 67.95 ± 1.10 | 94.82 ± 0.34 | 82.78 ± 3.78 | 97.13 ± 0.69 | 3 | 70.26 ± 3.94 | 96.85 ± 0.95 |
| Point Transformer V3 | previous work | native single-pass coverage | 78.42 ± 1.51 | 93.79 ± 1.03 | 3 | 72.55 ± 1.23 | 94.37 ± 0.78 | 91.36 ± 1.39 | 98.94 ± 0.20 | 3 | 80.88 ± 2.34 | 98.37 ± 0.37 |
| LitePT | previous work | native single-pass coverage | 79.71 ± 0.30 | 92.81 ± 0.52 | 3 | 73.60 ± 1.23 | 92.95 ± 0.52 | 93.54 ± 0.28 | 99.11 ± 0.09 | 3 | 86.49 ± 0.06 | 98.86 ± 0.06 |
| E0 | PointNet++ refinement family | single-pass | 76.17 ± 0.87 | 94.41 ± 0.82 | 3 | 67.47 ± 0.90 | 94.63 ± 0.55 | 89.74 ± 0.17 | 98.69 ± 0.08 | 3 | 78.08 ± 1.21 | 98.33 ± 0.05 |
| E1 Context Refinement | PointNet++ refinement family | single-pass | 76.30 (n=1) | 90.93 (n=1) | 1 | 67.18 (n=1) | 90.75 (n=1) | 90.82 (n=1) | 98.73 (n=1) | 1 | 79.84 (n=1) | 98.36 (n=1) |
| E2 Uncertainty-Guided | PointNet++ refinement family | single-pass | 77.23 (n=1) | 92.99 (n=1) | 1 | 67.69 (n=1) | 93.30 (n=1) | 90.35 (n=1) | 98.73 (n=1) | 1 | 79.85 (n=1) | 98.37 (n=1) |
| E3-CPAR Neutral Prior | PointNet++ refinement family | single-pass | 76.45 ± 1.01 | 93.97 ± 0.88 | 3 | 67.99 ± 0.87 | 94.25 ± 0.73 | 90.80 ± 0.20 | 98.80 ± 0.09 | 3 | 80.41 ± 1.00 | 98.45 ± 0.08 |
| LG-CPAR Full Context | PointNet++ refinement family | single-pass | 76.50 ± 1.04 | 94.03 ± 0.90 | 3 | 68.05 ± 0.91 | 94.29 ± 0.73 | 90.84 ± 0.13 | 98.79 ± 0.10 | 3 | 80.52 ± 0.77 | 98.45 ± 0.08 |
| LG-CPAR Selective Context | PointNet++ refinement family | single-pass | 76.50 ± 1.04 | 94.03 ± 0.90 | 3 | 68.05 ± 0.91 | 94.29 ± 0.73 | 90.84 ± 0.13 | 98.79 ± 0.10 | 3 | 80.52 ± 0.77 | 98.45 ± 0.08 |
| E0 | PointNet++ refinement family | multipass_r2 | 76.09 ± 1.03 | 94.47 ± 0.63 | 3 | 68.35 ± 0.62 | 94.83 ± 0.46 | 90.52 ± 0.07 | 98.86 ± 0.03 | 3 | 80.25 ± 0.59 | 98.44 ± 0.08 |
| E1 Context Refinement | PointNet++ refinement family | multipass_r2 | 77.43 (n=1) | 91.23 (n=1) | 1 | 69.08 (n=1) | 91.19 (n=1) | 91.32 (n=1) | 98.86 (n=1) | 1 | 81.18 (n=1) | 98.38 (n=1) |
| E2 Uncertainty-Guided | PointNet++ refinement family | multipass_r2 | 77.85 (n=1) | 93.28 (n=1) | 1 | 69.16 (n=1) | 93.70 (n=1) | 91.16 (n=1) | 98.86 (n=1) | 1 | 81.22 (n=1) | 98.42 (n=1) |
| E3-CPAR Neutral Prior | PointNet++ refinement family | multipass_r2 | 76.69 ± 1.36 | 94.14 ± 0.71 | 3 | 69.39 ± 0.72 | 94.54 ± 0.66 | 91.65 ± 0.42 | 98.91 ± 0.07 | 3 | 82.53 ± 1.12 | 98.54 ± 0.11 |
| LG-CPAR Full Context | PointNet++ refinement family | multipass_r2 | 76.71 ± 1.40 | 94.15 ± 0.77 | 3 | 69.36 ± 0.66 | 94.54 ± 0.68 | 91.62 ± 0.39 | 98.90 ± 0.07 | 3 | 82.50 ± 0.86 | 98.53 ± 0.11 |
| LG-CPAR Selective Context | PointNet++ refinement family | multipass_r2 | 76.71 ± 1.40 | 94.15 ± 0.77 | 3 | 69.36 ± 0.66 | 94.54 ± 0.68 | 91.62 ± 0.39 | 98.90 ± 0.07 | 3 | 82.50 ± 0.86 | 98.53 ± 0.11 |
