**T10_01_per_class_IoU_ParisLille3D** — Paris-Lille-3D held-out per-class IoU (%), validation-selected checkpoints (LG-CPAR / E0-sequence: seed mean); bold = best of the seven methods

| method | seeds | Ground | Building | Pole | Bollard | Trash_can | Barrier | Pedestrian | Car | Natural | mIoU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PointNet++ MSG | 1 | 98.46 | 98.31 | 67.78 | 79.51 | 72.74 | 33.48 | 81.75 | 96.77 | 77.27 | 78.45 |
| DGCNN | 1 | 98.76 | 97.87 | 68.55 | 58.72 | 40.30 | 42.16 | 66.41 | 95.18 | 75.54 | 71.50 |
| RandLA-Net | 1 | 98.70 | 97.83 | 68.48 | 71.41 | 53.90 | 26.04 | 74.32 | 95.88 | 75.03 | 73.51 |
| KPConv | 1 | 98.37 | 91.33 | 65.41 | 54.23 | 71.11 | 10.68 | 87.47 | 92.35 | 63.90 | 70.54 |
| Point Transformer V3 | 1 | **98.81** | 98.58 | 82.62 | 70.92 | 70.77 | 45.30 | 89.75 | 97.74 | **80.43** | 81.66 |
| LitePT | 1 | 98.60 | **99.10** | **87.49** | 78.20 | 80.71 | **58.78** | **97.00** | **99.24** | 79.32 | **86.49** |
| LG-CPAR (Proposed) | 3 | 98.59 | 98.40 | 64.00 | **89.87** | **83.92** | 33.23 | 90.66 | 97.52 | 78.22 | 81.60 |
| E0 Structural Baseline [reference] | 1 | 98.55 | 98.27 | 69.60 | 81.89 | 77.10 | 32.14 | 87.06 | 97.39 | 78.34 | 80.04 |
| support (labelled raw points) | N/A | 12042099.00 | 7193259.00 | 109906.00 | 7298.00 | 115885.00 | 54818.00 | 11233.00 | 770451.00 | 917631.00 | N/A |
