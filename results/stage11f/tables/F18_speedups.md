**Table F18 - Measured speed-ups (>1: the method is faster than the reference)**

| dataset | method | compared with | method runtime (s) | reference runtime (s) | speedup warm (x) | runtime change (%) | speedup fixed 16,384 block (x) | speedup cold process (x) |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | LG-CPAR Selective Context (single-pass) | LG-CPAR Full Context (single-pass) | 9.34 | 43.88 | 4.70 | -78.7 | 3.40 | 3.92 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | LG-CPAR Full Context (multipass_r2) | 29.92 | 64.59 | 2.16 | -53.7 | 2.15 | 2.09 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | E1 Context Refinement (single-pass) | 9.34 | 46.59 | 4.99 | -80.0 | 3.66 | 4.16 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | E1 Context Refinement (single-pass) | 43.88 | 46.59 | 1.06 | -5.8 | 1.08 | 1.06 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | E1 Context Refinement (multipass_r2) | 29.92 | 68.17 | 2.28 | -56.1 | 2.28 | 2.25 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | LG-CPAR Selective Context (multipass_r2) | 9.34 | 29.92 | 3.20 | -68.8 | 2.11 | 2.68 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | LG-CPAR Full Context (multipass_r2) | 9.34 | 64.59 | 6.92 | -85.5 | 4.54 | 5.62 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | E0 (multipass_r2) | 9.34 | 27.38 | 2.93 | -65.9 | 1.89 | 2.46 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | PointNet++ MSG = E0 (single-pass) | 9.34 | 5.91 | 0.63 | +57.9 | 0.75 | 0.70 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | DGCNN | 9.34 | 6.69 | 0.72 | +39.7 | 0.76 | 0.76 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | RandLA-Net | 9.34 | 10.28 | 1.10 | -9.2 | 2.60 | 1.09 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | KPConv | 9.34 | 16.41 | 1.76 | -43.1 | 3.71 | 1.65 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | Point Transformer V3 | 9.34 | 10.07 | 1.08 | -7.3 | 0.82 | 1.39 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | LitePT | 9.34 | 8.15 | 0.87 | +14.6 | 0.67 | 1.14 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | LG-CPAR Full Context (single-pass) | 12.23 | 58.36 | 4.77 | -79.0 | 3.61 | 3.81 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | LG-CPAR Full Context (multipass_r2) | 40.48 | 86.61 | 2.14 | -53.3 | 2.07 | 2.05 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | E1 Context Refinement (single-pass) | 12.23 | 64.63 | 5.29 | -81.1 | 3.76 | 4.41 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | E1 Context Refinement (single-pass) | 58.36 | 64.63 | 1.11 | -9.7 | 1.04 | 1.16 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | E1 Context Refinement (multipass_r2) | 40.48 | 98.56 | 2.43 | -58.9 | 2.30 | 2.22 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | LG-CPAR Selective Context (multipass_r2) | 12.23 | 40.48 | 3.31 | -69.8 | 2.30 | 2.70 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | LG-CPAR Full Context (multipass_r2) | 12.23 | 86.61 | 7.08 | -85.9 | 4.76 | 5.53 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | E0 (multipass_r2) | 12.23 | 35.66 | 2.92 | -65.7 | 2.09 | 2.46 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | PointNet++ MSG = E0 (single-pass) | 12.23 | 8.00 | 0.65 | +52.8 | 0.77 | 0.68 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | DGCNN | 12.23 | 9.09 | 0.74 | +34.5 | 0.82 | 0.75 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | RandLA-Net | 12.23 | 13.36 | 1.09 | -8.5 | 3.10 | 1.03 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | KPConv | 12.23 | 17.02 | 1.39 | -28.1 | 4.20 | 1.32 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | Point Transformer V3 | 12.23 | 11.75 | 0.96 | +4.1 | 0.73 | 1.16 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | LitePT | 12.23 | 9.21 | 0.75 | +32.8 | 0.60 | 0.95 |
