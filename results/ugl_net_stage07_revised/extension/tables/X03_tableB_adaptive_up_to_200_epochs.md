**X03_tableB_adaptive_up_to_200_epochs** — Table B — adaptive training (min 50, max 100/200, patience 20, min_delta 0.001; supplementary). No run met the continuation criterion, so every model is the same epoch-50 run as in Table A

| dataset | method | mIoU | OA | mAcc | macro_F1 | epochs | updates | max_allowed_epochs | runs_extended |
|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E2 | 77.88 ± 0.03 | 93.31 ± 0.07 | 84.35 ± 0.07 | 83.89 ± 0.04 | 50/50/50 | 25000/25000/25000 | 100 (200 if extended at 100) | 0 |
| Toronto-3D | E3-CPAR | 77.85 ± 0.01 | 93.24 ± 0.20 | 84.41 ± 0.17 | 83.89 ± 0.04 | 50/50/50 | 25000/25000/25000 | 100 (200 if extended at 100) | 0 |
| Toronto-3D | E4-Rule | 77.85 ± 0.01 | 93.15 ± 0.17 | 84.52 ± 0.24 | 83.92 ± 0.09 | 50/50/50 | 25000/25000/25000 | 100 (200 if extended at 100) | 0 |
| Toronto-3D | E4-LG-CPAR | 77.88 ± 0.04 | 93.26 ± 0.18 | 84.41 ± 0.22 | 83.89 ± 0.09 | 50/50/50 | 25000/25000/25000 | 100 (200 if extended at 100) | 0 |
| Paris-Lille-3D | E2 | 91.29 ± 0.12 | 98.86 ± 0.00 | 93.42 ± 0.10 | 95.24 ± 0.07 | 50/50/50 | 25000/25000/25000 | 100 (200 if extended at 100) | 0 |
| Paris-Lille-3D | E3-CPAR | 91.34 ± 0.03 | 98.87 ± 0.01 | 93.57 ± 0.09 | 95.27 ± 0.02 | 50/50/50 | 25000/25000/25000 | 100 (200 if extended at 100) | 0 |
| Paris-Lille-3D | E4-Rule | 91.32 ± 0.00 | 98.86 ± 0.01 | 93.46 ± 0.08 | 95.27 ± 0.01 | 50/50/50 | 25000/25000/25000 | 100 (200 if extended at 100) | 0 |
| Paris-Lille-3D | E4-LG-CPAR | 91.37 ± 0.13 | 98.86 ± 0.01 | 93.40 ± 0.12 | 95.29 ± 0.09 | 50/50/50 | 25000/25000/25000 | 100 (200 if extended at 100) | 0 |
