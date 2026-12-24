**Table F03 - Single-pass versus multipass**

| dataset | Method | mIoU difference validation (pp, SP-MP) | OA difference validation (pp) | n seeds validation | mIoU difference heldout (pp, SP-MP) | OA difference heldout (pp) | n seeds heldout | Runtime reduction (%) warm e2e | Speedup (x) warm e2e | Speedup (x) fixed 16,384 block |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E0 | +0.08 ± 0.46 | -0.06 ± 0.19 | 3 | -0.89 ± 0.28 | -0.20 ± 0.10 | 3 | 78.4 | 4.63 | 2.52 |
| Toronto-3D | E1 Context Refinement | -1.12 (n=1) | -0.31 (n=1) | 1 | -1.89 (n=1) | -0.44 (n=1) | 1 | 31.7 | 1.46 | 1.31 |
| Toronto-3D | E2 Uncertainty-Guided | -0.62 (n=1) | -0.30 (n=1) | 1 | -1.48 (n=1) | -0.40 (n=1) | 1 | 31.3 | 1.45 | 1.32 |
| Toronto-3D | E3-CPAR Neutral Prior | -0.24 ± 0.38 | -0.17 ± 0.18 | 3 | -1.41 ± 0.15 | -0.28 ± 0.07 | 3 | 34.2 | 1.52 | 1.32 |
| Toronto-3D | LG-CPAR Full Context | -0.21 ± 0.45 | -0.12 ± 0.16 | 3 | -1.31 ± 0.26 | -0.25 ± 0.06 | 3 | 32.1 | 1.47 | 1.34 |
| Toronto-3D | LG-CPAR Selective Context | -0.21 ± 0.45 | -0.12 ± 0.16 | 3 | -1.31 ± 0.26 | -0.25 ± 0.06 | 3 | 68.8 | 3.20 | 2.11 |
| Paris-Lille-3D | E0 | -0.79 ± 0.13 | -0.17 ± 0.05 | 3 | -2.18 ± 0.80 | -0.11 ± 0.04 | 3 | 77.6 | 4.46 | 2.73 |
| Paris-Lille-3D | E1 Context Refinement | -0.50 (n=1) | -0.13 (n=1) | 1 | -1.33 (n=1) | -0.02 (n=1) | 1 | 34.4 | 1.52 | 1.41 |
| Paris-Lille-3D | E2 Uncertainty-Guided | -0.81 (n=1) | -0.13 (n=1) | 1 | -1.38 (n=1) | -0.05 (n=1) | 1 | 29.8 | 1.43 | 1.39 |
| Paris-Lille-3D | E3-CPAR Neutral Prior | -0.85 ± 0.27 | -0.11 ± 0.02 | 3 | -2.12 ± 0.26 | -0.09 ± 0.03 | 3 | 28.5 | 1.40 | 1.36 |
| Paris-Lille-3D | LG-CPAR Full Context | -0.78 ± 0.25 | -0.11 ± 0.03 | 3 | -1.98 ± 0.50 | -0.08 ± 0.04 | 3 | 32.6 | 1.48 | 1.32 |
| Paris-Lille-3D | LG-CPAR Selective Context | -0.78 ± 0.25 | -0.11 ± 0.03 | 3 | -1.98 ± 0.50 | -0.08 ± 0.04 | 3 | 69.8 | 3.31 | 2.30 |
