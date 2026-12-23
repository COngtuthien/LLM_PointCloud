**Table_I_Comparison_with_Previous_Work** — Comparison with previous work on the held-out scenes (Toronto-3D L002, Paris-Lille-3D Lille2); raw-point metrics in %, validation-selected checkpoints. Previous-work baselines: single seed; LG-CPAR: mean ± SD over 3 refinement seeds; PTv3 / LitePT are our approximate reimplementations under the shared XYZ-only protocol, not the authors' official results. Bold = best value per column.

| Method | Year | Venue | LLM usage | Toronto-3D mIoU (%) | Toronto-3D OA (%) | Paris-Lille-3D mIoU (%) | Paris-Lille-3D OA (%) | Seeds | Source |
|---|---|---|---|---|---|---|---|---|---|
| PointNet++ MSG | 2017 | NeurIPS 2017 | No | 66.98 | 94.00 | 78.45 | 98.29 | 1 (seed 42) | Stage 08 (verified source table, validation-selected) |
| DGCNN | 2019 | ACM TOG 2019 | No | 69.26 | 94.65 | 71.50 | 98.03 | 1 (seed 42) | Stage 08 (verified source table, validation-selected) |
| RandLA-Net | 2020 | CVPR 2020 | No | 68.43 | **95.11** | 73.51 | 98.03 | 1 (seed 42) | Stage 08 (verified source table, validation-selected) |
| KPConv | 2019 | ICCV 2019 | No | 67.35 | 94.61 | 70.54 | 95.81 | 1 (seed 42) | Stage 08 (verified source table, validation-selected) |
| Point Transformer V3 | 2024 | CVPR 2024 | No | **73.17** | 93.93 | 81.66 | 98.63 | 1 (seed 42) | Stage 10 (this stage; approximate reimplementation, validation-selected best.pth) |
| LitePT | 2026 | CVPR 2026 | No | 72.31 | 93.18 | **86.49** | **98.79** | 1 (seed 42) | Stage 10 (this stage; approximate reimplementation, validation-selected best.pth) |
| LG-CPAR (Proposed) | 2026 (ours) | this work | Yes (offline; frozen LLM-generated class-pair prior, no LLM call at inference) | 69.25 ± 0.09 | 93.66 ± 0.16 | 81.60 ± 0.15 | 98.42 ± 0.02 | 3 (refinement seeds 42/123/2027; mean ± SD) | Stage 08 (verified source table, validation-selected) |
