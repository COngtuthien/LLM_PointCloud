# Computational efficiency

Validation split only (the held-out scenes were never evaluated). No API request was made in Stage 07B (USD 0.00). Practical screening thresholds, not significance tests; the spatial-block bootstrap captures spatial evaluation uncertainty only, not seed variability.

| dataset | method | trainable parameters | MACs/voxel (est.) | head latency (s) | head M voxel/s | end-to-end (s, est.) | train s/epoch (seed 42) | peak VRAM GB (seed 42) |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E2 | 108865 | 106880 | 0.081 | 23.2 | 40.4 | 4.6 | 5.93 |
| Toronto-3D | E3-CPAR | 110251 | 108290 | 0.089 | 21.1 | 40.4 | 5.1 | 5.99 |
| Toronto-3D | E5-Dynamic | 117941 | 115906 | 0.095 | 19.8 | 40.4 | 5.5 | 6.10 |
| Toronto-3D | E6-Dyn-Rule | 117941 | 115906 | 0.095 | 19.8 | 40.4 | 5.5 | 6.10 |
| Toronto-3D | E6-Dyn-LG | 117941 | 115906 | 0.095 | 19.8 | 40.4 | 5.5 | 6.10 |
| Paris-Lille-3D | E2 | 109153 | 107136 | 0.199 | 22.9 | 76.3 | 4.6 | 7.79 |
| Paris-Lille-3D | E3-CPAR | 110539 | 108548 | 0.221 | 20.7 | 76.3 | 5.1 | 7.84 |
| Paris-Lille-3D | E5-Dynamic | 118357 | 116292 | 0.234 | 19.6 | 76.3 | 5.4 | 7.96 |
| Paris-Lille-3D | E6-Dyn-Rule | 118357 | 116292 | 0.235 | 19.5 | 76.3 | 5.4 | 7.96 |
| Paris-Lille-3D | E6-Dyn-LG | 118357 | 116292 | 0.235 | 19.5 | 76.3 | 5.4 | 7.96 |

Offline inference check: True (no OpenAI import, no key, outbound network refused).
