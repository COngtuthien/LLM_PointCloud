**Refinement improvement relative to the matching E0 of the same protocol and backbone**

| family | dataset | split | protocol | Method | n | delta mIoU vs matched E0 (pp) | positive | negative | min (pp) | max (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| stage11 | Toronto-3D | validation | single-pass | E1 Context Refinement | 1 | +0.09 (n=1) | 1 | 0 | +0.09 | +0.09 |
| stage11 | Toronto-3D | validation | multipass_r2 | E1 Context Refinement | 1 | +0.77 (n=1) | 1 | 0 | +0.77 | +0.77 |
| stage11 | Toronto-3D | validation | single-pass | E2 Uncertainty-Guided | 1 | +1.01 (n=1) | 1 | 0 | +1.01 | +1.01 |
| stage11 | Toronto-3D | validation | multipass_r2 | E2 Uncertainty-Guided | 1 | +1.19 (n=1) | 1 | 0 | +1.19 | +1.19 |
| stage11 | Toronto-3D | validation | single-pass | E3-CPAR Neutral Prior | 3 | +0.29 ± 0.63 | 2 | 1 | -0.17 | +1.00 |
| stage11 | Toronto-3D | validation | multipass_r2 | E3-CPAR Neutral Prior | 3 | +0.60 ± 0.52 | 3 | 0 | +0.30 | +1.20 |
| stage11 | Toronto-3D | validation | single-pass | LG-CPAR Full Context | 3 | +0.33 ± 0.55 | 3 | 0 | +0.01 | +0.97 |
| stage11 | Toronto-3D | validation | multipass_r2 | LG-CPAR Full Context | 3 | +0.63 ± 0.54 | 3 | 0 | +0.27 | +1.25 |
| stage11 | Toronto-3D | validation | single-pass | LG-CPAR Selective Context | 3 | +0.33 ± 0.55 | 3 | 0 | +0.01 | +0.97 |
| stage11 | Toronto-3D | validation | multipass_r2 | LG-CPAR Selective Context | 3 | +0.63 ± 0.54 | 3 | 0 | +0.27 | +1.25 |
| stage11 | Toronto-3D | heldout | single-pass | E1 Context Refinement | 1 | +0.20 (n=1) | 1 | 0 | +0.20 | +0.20 |
| stage11 | Toronto-3D | heldout | multipass_r2 | E1 Context Refinement | 1 | +1.03 (n=1) | 1 | 0 | +1.03 | +1.03 |
| stage11 | Toronto-3D | heldout | single-pass | E2 Uncertainty-Guided | 1 | +0.71 (n=1) | 1 | 0 | +0.71 | +0.71 |
| stage11 | Toronto-3D | heldout | multipass_r2 | E2 Uncertainty-Guided | 1 | +1.12 (n=1) | 1 | 0 | +1.12 | +1.12 |
| stage11 | Toronto-3D | heldout | single-pass | E3-CPAR Neutral Prior | 3 | +0.52 ± 0.26 | 3 | 0 | +0.32 | +0.81 |
| stage11 | Toronto-3D | heldout | multipass_r2 | E3-CPAR Neutral Prior | 3 | +1.04 ± 0.20 | 3 | 0 | +0.81 | +1.20 |
| stage11 | Toronto-3D | heldout | single-pass | LG-CPAR Full Context | 3 | +0.58 ± 0.25 | 3 | 0 | +0.35 | +0.85 |
| stage11 | Toronto-3D | heldout | multipass_r2 | LG-CPAR Full Context | 3 | +1.00 ± 0.21 | 3 | 0 | +0.79 | +1.22 |
| stage11 | Toronto-3D | heldout | single-pass | LG-CPAR Selective Context | 3 | +0.58 ± 0.25 | 3 | 0 | +0.35 | +0.85 |
| stage11 | Toronto-3D | heldout | multipass_r2 | LG-CPAR Selective Context | 3 | +1.00 ± 0.21 | 3 | 0 | +0.79 | +1.22 |
| stage11 | Paris-Lille-3D | validation | single-pass | E1 Context Refinement | 1 | +0.92 (n=1) | 1 | 0 | +0.92 | +0.92 |
| stage11 | Paris-Lille-3D | validation | multipass_r2 | E1 Context Refinement | 1 | +0.78 (n=1) | 1 | 0 | +0.78 | +0.78 |
| stage11 | Paris-Lille-3D | validation | single-pass | E2 Uncertainty-Guided | 1 | +0.45 (n=1) | 1 | 0 | +0.45 | +0.45 |
| stage11 | Paris-Lille-3D | validation | multipass_r2 | E2 Uncertainty-Guided | 1 | +0.62 (n=1) | 1 | 0 | +0.62 | +0.62 |
| stage11 | Paris-Lille-3D | validation | single-pass | E3-CPAR Neutral Prior | 3 | +1.06 ± 0.33 | 3 | 0 | +0.67 | +1.28 |
| stage11 | Paris-Lille-3D | validation | multipass_r2 | E3-CPAR Neutral Prior | 3 | +1.12 ± 0.38 | 3 | 0 | +0.80 | +1.54 |
| stage11 | Paris-Lille-3D | validation | single-pass | LG-CPAR Full Context | 3 | +1.10 ± 0.23 | 3 | 0 | +0.83 | +1.24 |
| stage11 | Paris-Lille-3D | validation | multipass_r2 | LG-CPAR Full Context | 3 | +1.09 ± 0.35 | 3 | 0 | +0.76 | +1.46 |
| stage11 | Paris-Lille-3D | validation | single-pass | LG-CPAR Selective Context | 3 | +1.10 ± 0.23 | 3 | 0 | +0.83 | +1.24 |
| stage11 | Paris-Lille-3D | validation | multipass_r2 | LG-CPAR Selective Context | 3 | +1.09 ± 0.35 | 3 | 0 | +0.76 | +1.46 |
| stage11 | Paris-Lille-3D | heldout | single-pass | E1 Context Refinement | 1 | +1.39 (n=1) | 1 | 0 | +1.39 | +1.39 |
| stage11 | Paris-Lille-3D | heldout | multipass_r2 | E1 Context Refinement | 1 | +1.14 (n=1) | 1 | 0 | +1.14 | +1.14 |
| stage11 | Paris-Lille-3D | heldout | single-pass | E2 Uncertainty-Guided | 1 | +1.39 (n=1) | 1 | 0 | +1.39 | +1.39 |
| stage11 | Paris-Lille-3D | heldout | multipass_r2 | E2 Uncertainty-Guided | 1 | +1.18 (n=1) | 1 | 0 | +1.18 | +1.18 |
| stage11 | Paris-Lille-3D | heldout | single-pass | E3-CPAR Neutral Prior | 3 | +2.33 ± 1.39 | 3 | 0 | +0.94 | +3.72 |
| stage11 | Paris-Lille-3D | heldout | multipass_r2 | E3-CPAR Neutral Prior | 3 | +2.27 ± 0.92 | 3 | 0 | +1.24 | +3.03 |
| stage11 | Paris-Lille-3D | heldout | single-pass | LG-CPAR Full Context | 3 | +2.44 ± 1.17 | 3 | 0 | +1.37 | +3.68 |
| stage11 | Paris-Lille-3D | heldout | multipass_r2 | LG-CPAR Full Context | 3 | +2.25 ± 0.85 | 3 | 0 | +1.47 | +3.15 |
| stage11 | Paris-Lille-3D | heldout | single-pass | LG-CPAR Selective Context | 3 | +2.44 ± 1.17 | 3 | 0 | +1.37 | +3.68 |
| stage11 | Paris-Lille-3D | heldout | multipass_r2 | LG-CPAR Selective Context | 3 | +2.25 ± 0.85 | 3 | 0 | +1.47 | +3.15 |
| historical | Toronto-3D | validation | single-pass | E1 Context Refinement | 3 | -0.10 ± 0.30 | 2 | 1 | -0.45 | +0.09 |
| historical | Toronto-3D | validation | multipass_r2 | E1 Context Refinement | 3 | +0.62 ± 0.14 | 3 | 0 | +0.49 | +0.77 |
| historical | Toronto-3D | validation | single-pass | E2 Uncertainty-Guided | 3 | +1.02 ± 0.10 | 3 | 0 | +0.92 | +1.12 |
| historical | Toronto-3D | validation | multipass_r2 | E2 Uncertainty-Guided | 3 | +1.22 ± 0.03 | 3 | 0 | +1.19 | +1.24 |
| historical | Toronto-3D | validation | single-pass | E3-CPAR Neutral Prior | 3 | +0.99 ± 0.02 | 3 | 0 | +0.97 | +1.02 |
| historical | Toronto-3D | validation | multipass_r2 | E3-CPAR Neutral Prior | 3 | +1.19 ± 0.01 | 3 | 0 | +1.19 | +1.20 |
| historical | Toronto-3D | validation | single-pass | LG-CPAR Full Context | 3 | +0.95 ± 0.03 | 3 | 0 | +0.92 | +0.97 |
| historical | Toronto-3D | validation | multipass_r2 | LG-CPAR Full Context | 3 | +1.22 ± 0.04 | 3 | 0 | +1.17 | +1.25 |
| historical | Toronto-3D | validation | single-pass | LG-CPAR Selective Context | 3 | +0.95 ± 0.03 | 3 | 0 | +0.92 | +0.97 |
| historical | Toronto-3D | validation | multipass_r2 | LG-CPAR Selective Context | 3 | +1.22 ± 0.04 | 3 | 0 | +1.17 | +1.25 |
| historical | Toronto-3D | heldout | single-pass | E1 Context Refinement | 3 | +0.12 ± 0.20 | 2 | 1 | -0.10 | +0.27 |
| historical | Toronto-3D | heldout | multipass_r2 | E1 Context Refinement | 3 | +1.06 ± 0.30 | 3 | 0 | +0.77 | +1.38 |
| historical | Toronto-3D | heldout | single-pass | E2 Uncertainty-Guided | 3 | +0.80 ± 0.09 | 3 | 0 | +0.71 | +0.88 |
| historical | Toronto-3D | heldout | multipass_r2 | E2 Uncertainty-Guided | 3 | +1.12 ± 0.08 | 3 | 0 | +1.04 | +1.20 |
| historical | Toronto-3D | heldout | single-pass | E3-CPAR Neutral Prior | 3 | +0.80 ± 0.00 | 3 | 0 | +0.80 | +0.81 |
| historical | Toronto-3D | heldout | multipass_r2 | E3-CPAR Neutral Prior | 3 | +1.18 ± 0.06 | 3 | 0 | +1.12 | +1.24 |
| historical | Toronto-3D | heldout | single-pass | LG-CPAR Full Context | 3 | +0.82 ± 0.06 | 3 | 0 | +0.76 | +0.86 |
| historical | Toronto-3D | heldout | multipass_r2 | LG-CPAR Full Context | 3 | +1.20 ± 0.09 | 3 | 0 | +1.11 | +1.28 |
| historical | Toronto-3D | heldout | single-pass | LG-CPAR Selective Context | 3 | +0.82 ± 0.06 | 3 | 0 | +0.76 | +0.86 |
| historical | Toronto-3D | heldout | multipass_r2 | LG-CPAR Selective Context | 3 | +1.20 ± 0.09 | 3 | 0 | +1.11 | +1.28 |
| historical | Paris-Lille-3D | validation | single-pass | E1 Context Refinement | 3 | +0.99 ± 0.07 | 3 | 0 | +0.92 | +1.03 |
| historical | Paris-Lille-3D | validation | multipass_r2 | E1 Context Refinement | 3 | +0.79 ± 0.03 | 3 | 0 | +0.76 | +0.82 |
| historical | Paris-Lille-3D | validation | single-pass | E2 Uncertainty-Guided | 3 | +0.67 ± 0.28 | 3 | 0 | +0.45 | +0.98 |
| historical | Paris-Lille-3D | validation | multipass_r2 | E2 Uncertainty-Guided | 3 | +0.75 ± 0.12 | 3 | 0 | +0.62 | +0.85 |
| historical | Paris-Lille-3D | validation | single-pass | E3-CPAR Neutral Prior | 3 | +0.76 ± 0.11 | 3 | 0 | +0.67 | +0.89 |
| historical | Paris-Lille-3D | validation | multipass_r2 | E3-CPAR Neutral Prior | 3 | +0.80 ± 0.03 | 3 | 0 | +0.77 | +0.83 |
| historical | Paris-Lille-3D | validation | single-pass | LG-CPAR Full Context | 3 | +0.63 ± 0.39 | 3 | 0 | +0.18 | +0.87 |
| historical | Paris-Lille-3D | validation | multipass_r2 | LG-CPAR Full Context | 3 | +0.83 ± 0.13 | 3 | 0 | +0.74 | +0.98 |
| historical | Paris-Lille-3D | validation | single-pass | LG-CPAR Selective Context | 3 | +0.63 ± 0.39 | 3 | 0 | +0.18 | +0.87 |
| historical | Paris-Lille-3D | validation | multipass_r2 | LG-CPAR Selective Context | 3 | +0.83 ± 0.13 | 3 | 0 | +0.74 | +0.98 |
| historical | Paris-Lille-3D | heldout | single-pass | E1 Context Refinement | 3 | +1.43 ± 0.17 | 3 | 0 | +1.28 | +1.62 |
| historical | Paris-Lille-3D | heldout | multipass_r2 | E1 Context Refinement | 3 | +1.19 ± 0.22 | 3 | 0 | +1.00 | +1.43 |
| historical | Paris-Lille-3D | heldout | single-pass | E2 Uncertainty-Guided | 3 | +1.33 ± 0.28 | 3 | 0 | +1.03 | +1.58 |
| historical | Paris-Lille-3D | heldout | multipass_r2 | E2 Uncertainty-Guided | 3 | +1.35 ± 0.42 | 3 | 0 | +1.04 | +1.84 |
| historical | Paris-Lille-3D | heldout | single-pass | E3-CPAR Neutral Prior | 3 | +1.43 ± 0.43 | 3 | 0 | +0.94 | +1.70 |
| historical | Paris-Lille-3D | heldout | multipass_r2 | E3-CPAR Neutral Prior | 3 | +1.47 ± 0.20 | 3 | 0 | +1.24 | +1.60 |
| historical | Paris-Lille-3D | heldout | single-pass | LG-CPAR Full Context | 3 | +1.44 ± 0.08 | 3 | 0 | +1.37 | +1.53 |
| historical | Paris-Lille-3D | heldout | multipass_r2 | LG-CPAR Full Context | 3 | +1.56 ± 0.15 | 3 | 0 | +1.47 | +1.74 |
| historical | Paris-Lille-3D | heldout | single-pass | LG-CPAR Selective Context | 3 | +1.44 ± 0.08 | 3 | 0 | +1.37 | +1.53 |
| historical | Paris-Lille-3D | heldout | multipass_r2 | LG-CPAR Selective Context | 3 | +1.56 ± 0.15 | 3 | 0 | +1.47 | +1.74 |
