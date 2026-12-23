# Matched validation comparison

Validation split only (the held-out scenes were never evaluated). No API request was made in Stage 07B (USD 0.00). Practical screening thresholds, not significance tests; the spatial-block bootstrap captures spatial evaluation uncertainty only, not seed variability.

## Table A — primary (best checkpoint within 50 epochs)

| dataset | method | mIoU (%) | OA (%) | mAcc (%) | macro F1 (%) | ΔmIoU vs E2 (pp) | net corrected points | epochs |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E0 | 76.66 | 93.77 | 83.21 | 82.18 | N/A | N/A | — |
| Toronto-3D | E1 | 77.28 | 90.47 | N/A | N/A | N/A | N/A | historical |
| Toronto-3D | E2 | 77.88 ± 0.03 | 93.31 ± 0.07 | 84.35 ± 0.07 | 83.89 ± 0.04 | N/A | -18,320 | 50 |
| Toronto-3D | E3-CPAR | 77.85 ± 0.01 | 93.24 ± 0.20 | 84.41 ± 0.17 | 83.89 ± 0.04 | -0.03 | -21,184 | 50 |
| Toronto-3D | E4-Rule | 77.85 ± 0.01 | 93.15 ± 0.17 | 84.52 ± 0.24 | 83.92 ± 0.09 | -0.04 | -24,557 | 50 |
| Toronto-3D | E4-LG | 77.88 ± 0.04 | 93.26 ± 0.18 | 84.41 ± 0.22 | 83.89 ± 0.09 | -0.00 | -20,372 | 50 |
| Toronto-3D | E5-Dynamic | 77.85 ± 0.02 | 93.23 ± 0.24 | 84.38 ± 0.29 | 83.87 ± 0.10 | -0.04 | -21,586 | best ep 23/3/33 |
| Toronto-3D | E6-Dyn-Rule | 77.91 ± 0.04 | 93.41 ± 0.09 | 84.31 ± 0.13 | 83.89 ± 0.08 | +0.02 | -14,366 | best ep 15/45/19 |
| Toronto-3D | E6-Dyn-LG | 77.85 ± 0.02 | 93.26 ± 0.18 | 84.37 ± 0.22 | 83.86 ± 0.07 | -0.03 | -20,510 | best ep 25/21/3 |
| Paris-Lille-3D | E0 | 90.54 | 98.83 | 94.25 | 94.81 | N/A | N/A | — |
| Paris-Lille-3D | E1 | 91.33 | 98.86 | N/A | N/A | N/A | N/A | historical |
| Paris-Lille-3D | E2 | 91.29 ± 0.12 | 98.86 ± 0.00 | 93.42 ± 0.10 | 95.24 ± 0.07 | N/A | +4,306 | 50 |
| Paris-Lille-3D | E3-CPAR | 91.34 ± 0.03 | 98.87 ± 0.01 | 93.57 ± 0.09 | 95.27 ± 0.02 | +0.05 | +5,853 | 50 |
| Paris-Lille-3D | E4-Rule | 91.32 ± 0.00 | 98.86 ± 0.01 | 93.46 ± 0.08 | 95.27 ± 0.01 | +0.03 | +4,005 | 50 |
| Paris-Lille-3D | E4-LG | 91.37 ± 0.13 | 98.86 ± 0.01 | 93.40 ± 0.12 | 95.29 ± 0.09 | +0.08 | +4,026 | 50 |
| Paris-Lille-3D | E5-Dynamic | 91.28 ± 0.06 | 98.86 ± 0.00 | 93.46 ± 0.13 | 95.23 ± 0.04 | -0.01 | +3,438 | best ep 22/7/10 |
| Paris-Lille-3D | E6-Dyn-Rule | 91.30 ± 0.06 | 98.86 ± 0.02 | 93.33 ± 0.01 | 95.25 ± 0.04 | +0.01 | +4,328 | best ep 23/34/50 |
| Paris-Lille-3D | E6-Dyn-LG | 91.30 ± 0.04 | 98.86 ± 0.01 | 93.54 ± 0.15 | 95.25 ± 0.02 | +0.01 | +4,004 | best ep 4/32/1 |

## Table B — adaptive (best checkpoint over the complete run)

| dataset | method | mIoU (%) | OA (%) | mAcc (%) | macro F1 (%) | ΔmIoU vs E2 (pp) | net corrected points | epochs |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E0 | 76.66 | 93.77 | 83.21 | 82.18 | N/A | N/A | — |
| Toronto-3D | E1 | 77.28 | 90.47 | N/A | N/A | N/A | N/A | historical |
| Toronto-3D | E2 | 77.88 ± 0.03 | 93.31 ± 0.07 | 84.35 ± 0.07 | 83.89 ± 0.04 | N/A | -18,320 | 50 |
| Toronto-3D | E3-CPAR | 77.85 ± 0.01 | 93.24 ± 0.20 | 84.41 ± 0.17 | 83.89 ± 0.04 | -0.03 | -21,184 | 50 |
| Toronto-3D | E4-Rule | 77.85 ± 0.01 | 93.15 ± 0.17 | 84.52 ± 0.24 | 83.92 ± 0.09 | -0.04 | -24,557 | 50 |
| Toronto-3D | E4-LG | 77.88 ± 0.04 | 93.26 ± 0.18 | 84.41 ± 0.22 | 83.89 ± 0.09 | -0.00 | -20,372 | 50 |
| Toronto-3D | E5-Dynamic | 77.85 ± 0.02 | 93.23 ± 0.24 | 84.38 ± 0.29 | 83.87 ± 0.10 | -0.04 | -21,586 | best ep 23/3/33 |
| Toronto-3D | E6-Dyn-Rule | 77.91 ± 0.04 | 93.41 ± 0.09 | 84.31 ± 0.13 | 83.89 ± 0.08 | +0.02 | -14,366 | best ep 15/45/19 |
| Toronto-3D | E6-Dyn-LG | 77.85 ± 0.02 | 93.26 ± 0.18 | 84.37 ± 0.22 | 83.86 ± 0.07 | -0.03 | -20,510 | best ep 25/21/3 |
| Paris-Lille-3D | E0 | 90.54 | 98.83 | 94.25 | 94.81 | N/A | N/A | — |
| Paris-Lille-3D | E1 | 91.33 | 98.86 | N/A | N/A | N/A | N/A | historical |
| Paris-Lille-3D | E2 | 91.29 ± 0.12 | 98.86 ± 0.00 | 93.42 ± 0.10 | 95.24 ± 0.07 | N/A | +4,306 | 50 |
| Paris-Lille-3D | E3-CPAR | 91.34 ± 0.03 | 98.87 ± 0.01 | 93.57 ± 0.09 | 95.27 ± 0.02 | +0.05 | +5,853 | 50 |
| Paris-Lille-3D | E4-Rule | 91.32 ± 0.00 | 98.86 ± 0.01 | 93.46 ± 0.08 | 95.27 ± 0.01 | +0.03 | +4,005 | 50 |
| Paris-Lille-3D | E4-LG | 91.37 ± 0.13 | 98.86 ± 0.01 | 93.40 ± 0.12 | 95.29 ± 0.09 | +0.08 | +4,026 | 50 |
| Paris-Lille-3D | E5-Dynamic | 91.28 ± 0.06 | 98.86 ± 0.00 | 93.46 ± 0.13 | 95.23 ± 0.04 | -0.01 | +3,438 | best ep 22/7/10 |
| Paris-Lille-3D | E6-Dyn-Rule | 91.30 ± 0.06 | 98.86 ± 0.02 | 93.33 ± 0.01 | 95.25 ± 0.04 | +0.01 | +4,328 | best ep 23/34/50 |
| Paris-Lille-3D | E6-Dyn-LG | 91.30 ± 0.04 | 98.86 ± 0.01 | 93.54 ± 0.15 | 95.25 ± 0.02 | +0.01 | +4,004 | best ep 4/32/1 |

Table B is reported alongside and never changes the frozen decision.

| dataset | operating point | method | mIoU (%) | OA (%) |
|---|---|---|---|---|
| Toronto-3D | 2% / 0.3 | E2 | 77.19 ± 0.01 | 93.75 ± 0.01 |
| Toronto-3D | 2% / 0.3 | E3-CPAR | 77.18 ± 0.01 | 93.70 ± 0.06 |
| Toronto-3D | 2% / 0.3 | E4-Rule | 77.18 ± 0.01 | 93.66 ± 0.05 |
| Toronto-3D | 2% / 0.3 | E4-LG | 77.19 ± 0.02 | 93.71 ± 0.05 |
| Toronto-3D | 2% / 0.3 | E5-Dynamic | 77.18 ± 0.02 | 93.72 ± 0.07 |
| Toronto-3D | 2% / 0.3 | E6-Dyn-Rule | 77.19 ± 0.00 | 93.75 ± 0.02 |
| Toronto-3D | 2% / 0.3 | E6-Dyn-LG | 77.18 ± 0.04 | 93.72 ± 0.05 |
| Paris-Lille-3D | 2% / 0.75 | E2 | 91.24 ± 0.06 | 98.87 ± 0.00 |
| Paris-Lille-3D | 2% / 0.75 | E3-CPAR | 91.26 ± 0.05 | 98.87 ± 0.01 |
| Paris-Lille-3D | 2% / 0.75 | E4-Rule | 91.29 ± 0.06 | 98.87 ± 0.01 |
| Paris-Lille-3D | 2% / 0.75 | E4-LG | 91.33 ± 0.13 | 98.88 ± 0.00 |
| Paris-Lille-3D | 2% / 0.75 | E5-Dynamic | 91.27 ± 0.08 | 98.87 ± 0.00 |
| Paris-Lille-3D | 2% / 0.75 | E6-Dyn-Rule | 91.27 ± 0.09 | 98.88 ± 0.01 |
| Paris-Lille-3D | 2% / 0.75 | E6-Dyn-LG | 91.22 ± 0.11 | 98.87 ± 0.01 |
