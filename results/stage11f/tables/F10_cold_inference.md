**Cold inference (fresh process: imports, CUDA, model, one run)**

| dataset | Method | n | process wall s | imports+startup s | CUDA init s | model load s | pipeline total s | peak CPU RAM GiB |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | DGCNN | 3 | 9.12 ± 0.08 | 0.72 | 0.40 | 0.42 | 6.95 | 5.70 |
| Toronto-3D | RandLA-Net | 3 | 13.03 ± 0.42 | 0.69 | 0.37 | 0.55 | 10.74 | 8.32 |
| Toronto-3D | KPConv | 3 | 19.76 ± 0.07 | 0.69 | 0.38 | 0.86 | 16.95 | 10.61 |
| Toronto-3D | Point Transformer V3 | 3 | 16.60 ± 0.10 | 0.69 | 0.39 | 3.98 | 10.87 | 6.95 |
| Toronto-3D | LitePT | 3 | 13.67 ± 0.05 | 0.69 | 0.37 | 3.24 | 8.70 | 6.63 |
| Toronto-3D | E0 (single-pass) | 3 | 8.35 ± 0.20 | 0.69 | 0.39 | 0.47 | 6.15 | 5.86 |
| Toronto-3D | E1 Context Refinement (single-pass) | 3 | 49.82 ± 0.03 | 0.69 | 0.41 | 0.47 | 47.61 | 6.35 |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | 3 | 46.36 ± 0.07 | 0.69 | 0.38 | 0.47 | 44.20 | 6.30 |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | 3 | 47.24 ± 1.27 | 0.69 | 0.39 | 0.48 | 45.03 | 6.37 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | 3 | 46.92 ± 1.50 | 0.70 | 0.39 | 0.48 | 44.70 | 6.18 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | 3 | 11.97 ± 0.40 | 0.69 | 0.39 | 0.47 | 9.75 | 5.88 |
| Toronto-3D | E0 (multipass_r2) | 3 | 29.38 ± 0.06 | 0.69 | 0.39 | 0.46 | 27.22 | 5.71 |
| Toronto-3D | E1 Context Refinement (multipass_r2) | 3 | 72.12 ± 1.57 | 0.69 | 0.38 | 0.47 | 69.95 | 6.11 |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | 3 | 68.61 ± 1.93 | 0.69 | 0.39 | 0.48 | 66.41 | 6.30 |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | 3 | 66.91 ± 0.05 | 0.68 | 0.39 | 0.47 | 64.75 | 6.29 |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | 3 | 67.23 ± 0.17 | 0.68 | 0.39 | 0.47 | 65.07 | 6.37 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | 3 | 32.10 ± 0.26 | 0.68 | 0.38 | 0.47 | 29.94 | 5.71 |
| Paris-Lille-3D | DGCNN | 3 | 11.53 ± 0.03 | 0.69 | 0.39 | 0.42 | 9.29 | 6.20 |
| Paris-Lille-3D | RandLA-Net | 3 | 15.90 ± 0.21 | 0.69 | 0.38 | 0.54 | 13.49 | 9.06 |
| Paris-Lille-3D | KPConv | 3 | 20.35 ± 0.58 | 0.69 | 0.39 | 0.87 | 17.46 | 10.51 |
| Paris-Lille-3D | Point Transformer V3 | 3 | 17.87 ± 0.12 | 0.69 | 0.41 | 4.04 | 11.95 | 7.63 |
| Paris-Lille-3D | LitePT | 3 | 14.64 ± 0.01 | 0.69 | 0.38 | 3.24 | 9.54 | 7.10 |
| Paris-Lille-3D | E0 (single-pass) | 3 | 10.57 ± 0.22 | 0.69 | 0.38 | 0.47 | 8.26 | 6.35 |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | 3 | 68.18 ± 2.80 | 1.17 | 0.40 | 0.69 | 65.16 | 7.87 |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | 3 | 60.47 ± 1.48 | 0.69 | 0.39 | 0.48 | 58.12 | 7.66 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | 3 | 59.13 ± 0.17 | 0.69 | 0.39 | 0.46 | 56.83 | 7.23 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | 3 | 58.91 ± 0.21 | 0.69 | 0.41 | 0.47 | 56.58 | 7.30 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | 3 | 15.44 ± 0.40 | 0.79 | 0.41 | 0.51 | 12.91 | 6.36 |
| Paris-Lille-3D | E0 (multipass_r2) | 3 | 37.95 ± 0.41 | 0.68 | 0.39 | 0.46 | 35.63 | 6.41 |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | 3 | 92.42 ± 1.03 | 0.70 | 0.39 | 0.47 | 90.10 | 7.85 |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | 3 | 85.19 ± 0.06 | 0.68 | 0.39 | 0.52 | 82.84 | 7.92 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | 3 | 85.48 ± 0.26 | 0.69 | 0.38 | 0.47 | 83.18 | 7.96 |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | 3 | 85.42 ± 0.28 | 0.68 | 0.38 | 0.47 | 83.14 | 7.92 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | 3 | 41.65 ± 0.05 | 0.68 | 0.39 | 0.47 | 39.35 | 6.33 |
