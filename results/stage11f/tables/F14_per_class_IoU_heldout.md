**Per-class IoU on held-out (%; mean over backbone seeds)**

| dataset | protocol | Method | n | Road | Road_marking | Natural | Building | Utility_line | Pole | Car | Fence | Ground | Bollard | Trash_can | Barrier | Pedestrian |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | single-pass | E0 | 3 | 94.16 | 3.05 | 93.82 | 88.57 | 80.38 | 73.11 | 87.25 | 19.39 |  |  |  |  |  |
| Toronto-3D | single-pass | E1 Context Refinement | 1 | 88.08 | 14.14 | 93.51 | 89.37 | 81.51 | 72.30 | 83.33 | 15.22 |  |  |  |  |  |
| Toronto-3D | single-pass | E2 Uncertainty-Guided | 1 | 92.17 | 11.51 | 93.53 | 88.64 | 81.36 | 72.57 | 84.09 | 17.63 |  |  |  |  |  |
| Toronto-3D | single-pass | E3-CPAR Neutral Prior | 3 | 93.45 | 5.72 | 94.09 | 89.05 | 81.98 | 74.31 | 85.61 | 19.67 |  |  |  |  |  |
| Toronto-3D | single-pass | LG-CPAR Full Context | 3 | 93.51 | 5.83 | 94.08 | 89.05 | 82.26 | 74.26 | 85.70 | 19.68 |  |  |  |  |  |
| Toronto-3D | single-pass | LG-CPAR Selective Context | 3 | 93.51 | 5.83 | 94.08 | 89.05 | 82.26 | 74.26 | 85.70 | 19.68 |  |  |  |  |  |
| Toronto-3D | multipass_r2 | E0 | 3 | 94.28 | 2.78 | 94.22 | 89.66 | 81.09 | 73.53 | 88.41 | 22.86 |  |  |  |  |  |
| Toronto-3D | multipass_r2 | E1 Context Refinement | 1 | 88.46 | 14.21 | 94.26 | 90.91 | 82.71 | 73.86 | 85.17 | 23.05 |  |  |  |  |  |
| Toronto-3D | multipass_r2 | E2 Uncertainty-Guided | 1 | 92.56 | 12.24 | 94.08 | 89.65 | 82.24 | 74.14 | 86.00 | 22.41 |  |  |  |  |  |
| Toronto-3D | multipass_r2 | E3-CPAR Neutral Prior | 3 | 93.63 | 6.20 | 94.59 | 90.47 | 83.11 | 75.06 | 87.17 | 24.92 |  |  |  |  |  |
| Toronto-3D | multipass_r2 | LG-CPAR Full Context | 3 | 93.66 | 6.40 | 94.59 | 90.41 | 83.20 | 74.98 | 87.31 | 24.29 |  |  |  |  |  |
| Toronto-3D | multipass_r2 | LG-CPAR Selective Context | 3 | 93.66 | 6.40 | 94.59 | 90.41 | 83.20 | 74.98 | 87.31 | 24.29 |  |  |  |  |  |
| Paris-Lille-3D | single-pass | E0 | 3 |  |  | 78.32 | 98.31 |  | 72.14 | 96.50 |  | 98.50 | 73.95 | 75.25 | 32.10 | 77.60 |
| Paris-Lille-3D | single-pass | E1 Context Refinement | 1 |  |  | 76.54 | 98.46 |  | 61.94 | 97.32 |  | 98.59 | 85.94 | 78.15 | 33.99 | 87.65 |
| Paris-Lille-3D | single-pass | E2 Uncertainty-Guided | 1 |  |  | 76.47 | 98.50 |  | 61.73 | 97.23 |  | 98.56 | 83.28 | 78.68 | 35.99 | 88.17 |
| Paris-Lille-3D | single-pass | E3-CPAR Neutral Prior | 3 |  |  | 78.30 | 98.53 |  | 69.58 | 96.71 |  | 98.66 | 82.34 | 79.25 | 33.37 | 86.93 |
| Paris-Lille-3D | single-pass | LG-CPAR Full Context | 3 |  |  | 78.41 | 98.50 |  | 69.65 | 96.78 |  | 98.66 | 81.70 | 78.69 | 33.41 | 88.85 |
| Paris-Lille-3D | single-pass | LG-CPAR Selective Context | 3 |  |  | 78.41 | 98.50 |  | 69.65 | 96.78 |  | 98.66 | 81.70 | 78.69 | 33.41 | 88.85 |
| Paris-Lille-3D | multipass_r2 | E0 | 3 |  |  | 79.11 | 98.42 |  | 72.13 | 97.37 |  | 98.61 | 77.86 | 78.33 | 33.16 | 87.29 |
| Paris-Lille-3D | multipass_r2 | E1 Context Refinement | 1 |  |  | 77.30 | 98.39 |  | 61.87 | 97.45 |  | 98.60 | 90.21 | 82.53 | 33.36 | 90.87 |
| Paris-Lille-3D | multipass_r2 | E2 Uncertainty-Guided | 1 |  |  | 77.56 | 98.50 |  | 61.51 | 97.51 |  | 98.58 | 88.96 | 83.66 | 35.15 | 89.57 |
| Paris-Lille-3D | multipass_r2 | E3-CPAR Neutral Prior | 3 |  |  | 79.43 | 98.59 |  | 69.83 | 97.42 |  | 98.71 | 89.21 | 83.12 | 34.53 | 91.89 |
| Paris-Lille-3D | multipass_r2 | LG-CPAR Full Context | 3 |  |  | 79.46 | 98.54 |  | 69.89 | 97.46 |  | 98.71 | 88.67 | 82.98 | 34.12 | 92.68 |
| Paris-Lille-3D | multipass_r2 | LG-CPAR Selective Context | 3 |  |  | 79.46 | 98.54 |  | 69.89 | 97.46 |  | 98.71 | 88.67 | 82.98 | 34.12 | 92.68 |
