# Adaptive training report

Validation split only (the held-out scenes were never evaluated). No API request was made in Stage 07B (USD 0.00). Practical screening thresholds, not significance tests; the spatial-block bootstrap captures spatial evaluation uncertainty only, not seed variability.

Historical E2 adaptive protocol: minimum 50 epochs, initial maximum 100, absolute maximum 200, patience 20, min_delta 0.001, extension at epoch 100 only if the best epoch lies in 91–100 with a gain ≥ 0.001 over the best through epoch 90, no early stop, finite training and (historical criterion d) no sustained deterioration over the last 10 epochs; cosine horizon 200 epochs, no learning-rate restart; resume from last.pth. Milestone checkpoints: best_upto_e050.pth (Table A), best_upto_e100.pth, epoch050/100/200.pth, best.pth (Table B).

Note on the controller (historical, unchanged): the best checkpoint follows any strict improvement, whereas the early-stopping counter is reset only by gains of at least min_delta = 0.001 over the patience reference. A run can therefore record a late best epoch (e.g. 45) and still stop at epoch 50; the final counter (ES counter) counts epochs since the last improvement of at least 0.001.

| dataset | method | seed | epochs | updates | best epoch (≤50) | best epoch (overall) | stop reason | extended >100 | final LR | ES counter | train min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E5-Dynamic | 42 | 50 | 25000 | 23 | 23 | EARLY_STOPPED | False | 8.60e-04 | 48 | 4.6 |
| Toronto-3D | E5-Dynamic | 123 | 50 | 25000 | 3 | 3 | EARLY_STOPPED | False | 8.60e-04 | 47 | 4.6 |
| Toronto-3D | E5-Dynamic | 2027 | 50 | 25000 | 33 | 33 | EARLY_STOPPED | False | 8.60e-04 | 47 | 4.6 |
| Toronto-3D | E6-Dyn-Rule | 42 | 50 | 25000 | 15 | 15 | EARLY_STOPPED | False | 8.60e-04 | 42 | 4.6 |
| Toronto-3D | E6-Dyn-Rule | 123 | 50 | 25000 | 45 | 45 | EARLY_STOPPED | False | 8.60e-04 | 49 | 4.6 |
| Toronto-3D | E6-Dyn-Rule | 2027 | 50 | 25000 | 19 | 19 | EARLY_STOPPED | False | 8.60e-04 | 49 | 4.6 |
| Toronto-3D | E6-Dyn-LG | 42 | 50 | 25000 | 25 | 25 | EARLY_STOPPED | False | 8.60e-04 | 48 | 4.6 |
| Toronto-3D | E6-Dyn-LG | 123 | 50 | 25000 | 21 | 21 | EARLY_STOPPED | False | 8.60e-04 | 29 | 4.6 |
| Toronto-3D | E6-Dyn-LG | 2027 | 50 | 25000 | 3 | 3 | EARLY_STOPPED | False | 8.60e-04 | 48 | 4.6 |
| Paris-Lille-3D | E5-Dynamic | 42 | 50 | 25000 | 22 | 22 | EARLY_STOPPED | False | 8.60e-04 | 33 | 4.5 |
| Paris-Lille-3D | E5-Dynamic | 123 | 50 | 25000 | 7 | 7 | EARLY_STOPPED | False | 8.60e-04 | 43 | 4.6 |
| Paris-Lille-3D | E5-Dynamic | 2027 | 50 | 25000 | 10 | 10 | EARLY_STOPPED | False | 8.60e-04 | 40 | 4.6 |
| Paris-Lille-3D | E6-Dyn-Rule | 42 | 50 | 25000 | 23 | 23 | EARLY_STOPPED | False | 8.60e-04 | 44 | 4.5 |
| Paris-Lille-3D | E6-Dyn-Rule | 123 | 50 | 25000 | 34 | 34 | EARLY_STOPPED | False | 8.60e-04 | 37 | 4.5 |
| Paris-Lille-3D | E6-Dyn-Rule | 2027 | 61 | 30500 | 50 | 50 | EARLY_STOPPED | False | 7.96e-04 | 20 | 5.5 |
| Paris-Lille-3D | E6-Dyn-LG | 42 | 50 | 25000 | 4 | 4 | EARLY_STOPPED | False | 8.60e-04 | 46 | 4.5 |
| Paris-Lille-3D | E6-Dyn-LG | 123 | 50 | 25000 | 32 | 32 | EARLY_STOPPED | False | 8.60e-04 | 41 | 4.6 |
| Paris-Lille-3D | E6-Dyn-LG | 2027 | 50 | 25000 | 1 | 1 | EARLY_STOPPED | False | 8.60e-04 | 49 | 4.5 |

| dataset | seed | common epochs | common updates | E5-Dynamic best val mIoU (%) | E6-Dyn-Rule best val mIoU (%) | E6-Dyn-LG best val mIoU (%) |
|---|---|---|---|---|---|---|
| Toronto-3D | 42 | 50 | 25000 | 77.83 | 77.95 | 77.88 |
| Toronto-3D | 123 | 50 | 25000 | 77.85 | 77.89 | 77.85 |
| Toronto-3D | 2027 | 50 | 25000 | 77.86 | 77.88 | 77.83 |
| Paris-Lille-3D | 42 | 50 | 25000 | 91.25 | 91.24 | 91.32 |
| Paris-Lille-3D | 123 | 50 | 25000 | 91.23 | 91.28 | 91.32 |
| Paris-Lille-3D | 2027 | 50 | 25000 | 91.35 | 91.36 | 91.25 |
