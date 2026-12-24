**Matched comparison: single-pass vs multipass accuracy (%)**

| family | dataset | split | Method | n | Single-pass mIoU | Multipass mIoU | Accuracy difference (pp, SP-MP) | Single-pass OA | Multipass OA | OA difference (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| stage11 | Toronto-3D | validation | E0 | 3 | 76.17 ± 0.87 | 76.09 ± 1.03 | +0.08 ± 0.46 | 94.41 ± 0.82 | 94.47 ± 0.63 | -0.06 ± 0.19 |
| stage11 | Toronto-3D | validation | E1 Context Refinement | 1 | 76.30 (n=1) | 77.43 (n=1) | -1.12 (n=1) | 90.93 (n=1) | 91.23 (n=1) | -0.31 (n=1) |
| stage11 | Toronto-3D | validation | E2 Uncertainty-Guided | 1 | 77.23 (n=1) | 77.85 (n=1) | -0.62 (n=1) | 92.99 (n=1) | 93.28 (n=1) | -0.30 (n=1) |
| stage11 | Toronto-3D | validation | E3-CPAR Neutral Prior | 3 | 76.45 ± 1.01 | 76.69 ± 1.36 | -0.24 ± 0.38 | 93.97 ± 0.88 | 94.14 ± 0.71 | -0.17 ± 0.18 |
| stage11 | Toronto-3D | validation | LG-CPAR Full Context | 3 | 76.50 ± 1.04 | 76.71 ± 1.40 | -0.21 ± 0.45 | 94.03 ± 0.90 | 94.15 ± 0.77 | -0.12 ± 0.16 |
| stage11 | Toronto-3D | validation | LG-CPAR Selective Context | 3 | 76.50 ± 1.04 | 76.71 ± 1.40 | -0.21 ± 0.45 | 94.03 ± 0.90 | 94.15 ± 0.77 | -0.12 ± 0.16 |
| stage11 | Toronto-3D | heldout | E0 | 3 | 67.47 ± 0.90 | 68.35 ± 0.62 | -0.89 ± 0.28 | 94.63 ± 0.55 | 94.83 ± 0.46 | -0.20 ± 0.10 |
| stage11 | Toronto-3D | heldout | E1 Context Refinement | 1 | 67.18 (n=1) | 69.08 (n=1) | -1.89 (n=1) | 90.75 (n=1) | 91.19 (n=1) | -0.44 (n=1) |
| stage11 | Toronto-3D | heldout | E2 Uncertainty-Guided | 1 | 67.69 (n=1) | 69.16 (n=1) | -1.48 (n=1) | 93.30 (n=1) | 93.70 (n=1) | -0.40 (n=1) |
| stage11 | Toronto-3D | heldout | E3-CPAR Neutral Prior | 3 | 67.99 ± 0.87 | 69.39 ± 0.72 | -1.41 ± 0.15 | 94.25 ± 0.73 | 94.54 ± 0.66 | -0.28 ± 0.07 |
| stage11 | Toronto-3D | heldout | LG-CPAR Full Context | 3 | 68.05 ± 0.91 | 69.36 ± 0.66 | -1.31 ± 0.26 | 94.29 ± 0.73 | 94.54 ± 0.68 | -0.25 ± 0.06 |
| stage11 | Toronto-3D | heldout | LG-CPAR Selective Context | 3 | 68.05 ± 0.91 | 69.36 ± 0.66 | -1.31 ± 0.26 | 94.29 ± 0.73 | 94.54 ± 0.68 | -0.25 ± 0.06 |
| stage11 | Paris-Lille-3D | validation | E0 | 3 | 89.74 ± 0.17 | 90.52 ± 0.07 | -0.79 ± 0.13 | 98.69 ± 0.08 | 98.86 ± 0.03 | -0.17 ± 0.05 |
| stage11 | Paris-Lille-3D | validation | E1 Context Refinement | 1 | 90.82 (n=1) | 91.32 (n=1) | -0.50 (n=1) | 98.73 (n=1) | 98.86 (n=1) | -0.13 (n=1) |
| stage11 | Paris-Lille-3D | validation | E2 Uncertainty-Guided | 1 | 90.35 (n=1) | 91.16 (n=1) | -0.81 (n=1) | 98.73 (n=1) | 98.86 (n=1) | -0.13 (n=1) |
| stage11 | Paris-Lille-3D | validation | E3-CPAR Neutral Prior | 3 | 90.80 ± 0.20 | 91.65 ± 0.42 | -0.85 ± 0.27 | 98.80 ± 0.09 | 98.91 ± 0.07 | -0.11 ± 0.02 |
| stage11 | Paris-Lille-3D | validation | LG-CPAR Full Context | 3 | 90.84 ± 0.13 | 91.62 ± 0.39 | -0.78 ± 0.25 | 98.79 ± 0.10 | 98.90 ± 0.07 | -0.11 ± 0.03 |
| stage11 | Paris-Lille-3D | validation | LG-CPAR Selective Context | 3 | 90.84 ± 0.13 | 91.62 ± 0.39 | -0.78 ± 0.25 | 98.79 ± 0.10 | 98.90 ± 0.07 | -0.11 ± 0.03 |
| stage11 | Paris-Lille-3D | heldout | E0 | 3 | 78.08 ± 1.21 | 80.25 ± 0.59 | -2.18 ± 0.80 | 98.33 ± 0.05 | 98.44 ± 0.08 | -0.11 ± 0.04 |
| stage11 | Paris-Lille-3D | heldout | E1 Context Refinement | 1 | 79.84 (n=1) | 81.18 (n=1) | -1.33 (n=1) | 98.36 (n=1) | 98.38 (n=1) | -0.02 (n=1) |
| stage11 | Paris-Lille-3D | heldout | E2 Uncertainty-Guided | 1 | 79.85 (n=1) | 81.22 (n=1) | -1.38 (n=1) | 98.37 (n=1) | 98.42 (n=1) | -0.05 (n=1) |
| stage11 | Paris-Lille-3D | heldout | E3-CPAR Neutral Prior | 3 | 80.41 ± 1.00 | 82.53 ± 1.12 | -2.12 ± 0.26 | 98.45 ± 0.08 | 98.54 ± 0.11 | -0.09 ± 0.03 |
| stage11 | Paris-Lille-3D | heldout | LG-CPAR Full Context | 3 | 80.52 ± 0.77 | 82.50 ± 0.86 | -1.98 ± 0.50 | 98.45 ± 0.08 | 98.53 ± 0.11 | -0.08 ± 0.04 |
| stage11 | Paris-Lille-3D | heldout | LG-CPAR Selective Context | 3 | 80.52 ± 0.77 | 82.50 ± 0.86 | -1.98 ± 0.50 | 98.45 ± 0.08 | 98.53 ± 0.11 | -0.08 ± 0.04 |
| historical | Toronto-3D | validation | E0 | 1 | 76.21 (n=1) | 76.66 (n=1) | -0.45 (n=1) | 93.48 (n=1) | 93.77 (n=1) | -0.29 (n=1) |
| historical | Toronto-3D | validation | E1 Context Refinement | 3 | 76.11 ± 0.30 | 77.28 ± 0.14 | -1.17 ± 0.19 | 90.33 ± 0.54 | 90.47 ± 0.70 | -0.14 ± 0.15 |
| historical | Toronto-3D | validation | E2 Uncertainty-Guided | 3 | 77.23 ± 0.10 | 77.88 ± 0.03 | -0.65 ± 0.11 | 93.01 ± 0.09 | 93.31 ± 0.07 | -0.30 ± 0.02 |
| historical | Toronto-3D | validation | E3-CPAR Neutral Prior | 3 | 77.21 ± 0.02 | 77.85 ± 0.01 | -0.64 ± 0.02 | 92.94 ± 0.13 | 93.24 ± 0.20 | -0.30 ± 0.08 |
| historical | Toronto-3D | validation | LG-CPAR Full Context | 3 | 77.17 ± 0.03 | 77.88 ± 0.04 | -0.71 ± 0.06 | 92.97 ± 0.13 | 93.26 ± 0.18 | -0.29 ± 0.05 |
| historical | Toronto-3D | validation | LG-CPAR Selective Context | 3 | 77.17 ± 0.03 | 77.88 ± 0.04 | -0.71 ± 0.06 | 92.97 ± 0.13 | 93.26 ± 0.18 | -0.29 ± 0.05 |
| historical | Toronto-3D | heldout | E0 | 1 | 66.98 (n=1) | 68.05 (n=1) | -1.06 (n=1) | 94.00 (n=1) | 94.30 (n=1) | -0.30 (n=1) |
| historical | Toronto-3D | heldout | E1 Context Refinement | 3 | 67.11 ± 0.20 | 69.11 ± 0.30 | -2.00 ± 0.15 | 90.73 ± 0.09 | 91.14 ± 0.06 | -0.41 ± 0.13 |
| historical | Toronto-3D | heldout | E2 Uncertainty-Guided | 3 | 67.78 ± 0.09 | 69.17 ± 0.08 | -1.38 ± 0.09 | 93.35 ± 0.11 | 93.68 ± 0.07 | -0.33 ± 0.06 |
| historical | Toronto-3D | heldout | E3-CPAR Neutral Prior | 3 | 67.79 ± 0.00 | 69.23 ± 0.06 | -1.44 ± 0.06 | 93.29 ± 0.15 | 93.65 ± 0.14 | -0.35 ± 0.02 |
| historical | Toronto-3D | heldout | LG-CPAR Full Context | 3 | 67.80 ± 0.06 | 69.25 ± 0.09 | -1.45 ± 0.03 | 93.32 ± 0.17 | 93.66 ± 0.16 | -0.34 ± 0.04 |
| historical | Toronto-3D | heldout | LG-CPAR Selective Context | 3 | 67.80 ± 0.06 | 69.25 ± 0.09 | -1.45 ± 0.03 | 93.32 ± 0.17 | 93.66 ± 0.16 | -0.34 ± 0.04 |
| historical | Paris-Lille-3D | validation | E0 | 1 | 89.90 (n=1) | 90.54 (n=1) | -0.64 (n=1) | 98.64 (n=1) | 98.83 (n=1) | -0.19 (n=1) |
| historical | Paris-Lille-3D | validation | E1 Context Refinement | 3 | 90.90 ± 0.07 | 91.33 ± 0.03 | -0.43 ± 0.07 | 98.73 ± 0.01 | 98.86 ± 0.01 | -0.12 ± 0.01 |
| historical | Paris-Lille-3D | validation | E2 Uncertainty-Guided | 3 | 90.57 ± 0.28 | 91.29 ± 0.12 | -0.71 ± 0.25 | 98.74 ± 0.01 | 98.86 ± 0.00 | -0.13 ± 0.01 |
| historical | Paris-Lille-3D | validation | E3-CPAR Neutral Prior | 3 | 90.66 ± 0.11 | 91.34 ± 0.03 | -0.68 ± 0.09 | 98.75 ± 0.01 | 98.87 ± 0.01 | -0.13 ± 0.01 |
| historical | Paris-Lille-3D | validation | LG-CPAR Full Context | 3 | 90.53 ± 0.39 | 91.37 ± 0.13 | -0.83 ± 0.32 | 98.73 ± 0.00 | 98.86 ± 0.01 | -0.13 ± 0.01 |
| historical | Paris-Lille-3D | validation | LG-CPAR Selective Context | 3 | 90.53 ± 0.39 | 91.37 ± 0.13 | -0.83 ± 0.32 | 98.73 ± 0.00 | 98.86 ± 0.01 | -0.13 ± 0.01 |
| historical | Paris-Lille-3D | heldout | E0 | 1 | 78.45 (n=1) | 80.04 (n=1) | -1.59 (n=1) | 98.29 (n=1) | 98.35 (n=1) | -0.07 (n=1) |
| historical | Paris-Lille-3D | heldout | E1 Context Refinement | 3 | 79.88 ± 0.17 | 81.23 ± 0.22 | -1.34 ± 0.05 | 98.39 ± 0.02 | 98.42 ± 0.03 | -0.03 ± 0.01 |
| historical | Paris-Lille-3D | heldout | E2 Uncertainty-Guided | 3 | 79.79 ± 0.28 | 81.39 ± 0.42 | -1.61 ± 0.23 | 98.37 ± 0.01 | 98.41 ± 0.02 | -0.05 ± 0.01 |
| historical | Paris-Lille-3D | heldout | E3-CPAR Neutral Prior | 3 | 79.88 ± 0.43 | 81.50 ± 0.20 | -1.62 ± 0.24 | 98.38 ± 0.02 | 98.44 ± 0.02 | -0.05 ± 0.01 |
| historical | Paris-Lille-3D | heldout | LG-CPAR Full Context | 3 | 79.89 ± 0.08 | 81.60 ± 0.15 | -1.71 ± 0.18 | 98.38 ± 0.02 | 98.42 ± 0.02 | -0.05 ± 0.02 |
| historical | Paris-Lille-3D | heldout | LG-CPAR Selective Context | 3 | 79.89 ± 0.08 | 81.60 ± 0.15 | -1.71 ± 0.18 | 98.38 ± 0.02 | 98.42 ± 0.02 | -0.05 ± 0.02 |
