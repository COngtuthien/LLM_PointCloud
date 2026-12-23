**T10_01_per_class_IoU_Toronto3D** — Toronto-3D held-out per-class IoU (%), validation-selected checkpoints (LG-CPAR / E0-sequence: seed mean); bold = best of the seven methods

| method | seeds | Road | Road_marking | Natural | Building | Utility_line | Pole | Car | Fence | mIoU |
|---|---|---|---|---|---|---|---|---|---|---|
| PointNet++ MSG | 1 | 93.47 | 8.08 | 93.26 | 87.59 | 79.60 | 72.05 | 84.78 | 17.03 | 66.98 |
| DGCNN | 1 | 94.28 | 0.23 | 92.80 | 90.64 | 84.31 | 66.75 | 87.52 | 37.56 | 69.26 |
| RandLA-Net | 1 | **94.59** | 0.06 | 94.58 | 91.08 | 85.27 | 72.41 | 90.39 | 19.04 | 68.43 |
| KPConv | 1 | 94.47 | 0.00 | 92.93 | 85.67 | 80.75 | 66.61 | 89.46 | 28.88 | 67.35 |
| Point Transformer V3 | 1 | 92.07 | 9.44 | **95.94** | 93.23 | 86.61 | 77.69 | 89.13 | **41.26** | **73.17** |
| LitePT | 1 | 90.95 | 11.13 | 95.63 | **93.49** | **86.92** | **78.43** | **92.71** | 29.26 | 72.31 |
| LG-CPAR (Proposed) | 3 | 92.49 | **12.46** | 94.12 | 89.69 | 82.51 | 74.16 | 86.12 | 22.46 | 69.25 |
| E0 Structural Baseline [reference] | 1 | 93.71 | 7.44 | 93.75 | 88.53 | 80.58 | 73.52 | 86.36 | 20.49 | 68.05 |
| support (labelled raw points) | N/A | 6305463.00 | 296140.00 | 1921653.00 | 883714.00 | 85041.00 | 154246.00 | 323003.00 | 18258.00 | N/A |
