**Table F19 - Accuracy-runtime trade-off (3-seed mean mIoU, seed-42 runtime)**

| dataset | Method | runtime warm (s) | validation mIoU (%) | held-out mIoU (%) | Pareto-efficient, all methods (validation) | Pareto-efficient, all methods (held-out) | Pareto-efficient, PointNet++ family (validation) | Pareto-efficient, PointNet++ family (held-out) |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | PointNet++ MSG = E0 (single-pass) | 5.91 | 76.17 ± 0.87 | 67.47 ± 0.90 | yes | yes | yes | yes |
| Toronto-3D | DGCNN | 6.69 | 75.76 ± 0.20 | 69.28 ± 0.23 | no | yes |  |  |
| Toronto-3D | RandLA-Net | 10.28 | 73.22 ± 1.79 | 67.94 ± 0.44 | no | no |  |  |
| Toronto-3D | KPConv | 16.41 | 74.50 ± 1.58 | 67.95 ± 1.10 | no | no |  |  |
| Toronto-3D | Point Transformer V3 | 10.07 | 78.42 ± 1.51 | 72.55 ± 1.23 | no | no |  |  |
| Toronto-3D | LitePT | 8.15 | 79.71 ± 0.30 | 73.60 ± 1.23 | yes | yes |  |  |
| Toronto-3D | E1 Context Refinement (single-pass) | 46.59 | 76.30 (n=1) | 67.18 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | 44.05 | 77.23 (n=1) | 67.69 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | 44.13 | 76.45 ± 1.01 | 67.99 ± 0.87 | no | no | no | no |
| Toronto-3D | LG-CPAR Full Context (single-pass) | 43.88 | 76.50 ± 1.04 | 68.05 ± 0.91 | no | no | no | no |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | 9.34 | 76.50 ± 1.04 | 68.05 ± 0.91 | no | no | yes | yes |
| Toronto-3D | E0 (multipass_r2) | 27.38 | 76.09 ± 1.03 | 68.35 ± 0.62 | no | no | no | yes |
| Toronto-3D | E1 Context Refinement (multipass_r2) | 68.17 | 77.43 (n=1) | 69.08 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | 64.09 | 77.85 (n=1) | 69.16 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | 67.02 | 76.69 ± 1.36 | 69.39 ± 0.72 | no | no | no | yes |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | 64.59 | 76.71 ± 1.40 | 69.36 ± 0.66 | no | no | no | no |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | 29.92 | 76.71 ± 1.40 | 69.36 ± 0.66 | no | no | yes | yes |
| Paris-Lille-3D | PointNet++ MSG = E0 (single-pass) | 8.00 | 89.74 ± 0.17 | 78.08 ± 1.21 | yes | yes | yes | yes |
| Paris-Lille-3D | DGCNN | 9.09 | 79.58 ± 0.51 | 72.01 ± 0.56 | no | no |  |  |
| Paris-Lille-3D | RandLA-Net | 13.36 | 85.40 ± 1.08 | 74.31 ± 1.79 | no | no |  |  |
| Paris-Lille-3D | KPConv | 17.02 | 82.78 ± 3.78 | 70.26 ± 3.94 | no | no |  |  |
| Paris-Lille-3D | Point Transformer V3 | 11.75 | 91.36 ± 1.39 | 80.88 ± 2.34 | no | no |  |  |
| Paris-Lille-3D | LitePT | 9.21 | 93.54 ± 0.28 | 86.49 ± 0.06 | yes | yes |  |  |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | 64.63 | 90.82 (n=1) | 79.84 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | 61.04 | 90.35 (n=1) | 79.85 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | 61.30 | 90.80 ± 0.20 | 80.41 ± 1.00 | no | no | no | no |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | 58.36 | 90.84 ± 0.13 | 80.52 ± 0.77 | no | no | no | no |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | 12.23 | 90.84 ± 0.13 | 80.52 ± 0.77 | no | no | yes | yes |
| Paris-Lille-3D | E0 (multipass_r2) | 35.66 | 90.52 ± 0.07 | 80.25 ± 0.59 | no | no | no | no |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | 98.56 | 91.32 (n=1) | 81.18 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | 86.99 | 91.16 (n=1) | 81.22 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | 85.70 | 91.65 ± 0.42 | 82.53 ± 1.12 | no | no | yes | yes |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | 86.61 | 91.62 ± 0.39 | 82.50 ± 0.86 | no | no | no | no |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | 40.48 | 91.62 ± 0.39 | 82.50 ± 0.86 | no | no | yes | yes |
