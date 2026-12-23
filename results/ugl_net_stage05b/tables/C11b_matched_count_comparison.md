**C11b_matched_count_comparison** — E2 vs probability-only rules switching the same number of voxels inside the same gate (k from E2, label-free); mean of 3 seeds

| dataset | config | subset | rule | k_switched_full | dmIoU_pp | dOA_pp | corrected | corrupted | net_corrected | switch_precision | dmIoU_sd |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E2 original | assessment | E2 | 42813.000 | 2.612 | -0.303 | 18814.333 | 22798.000 | -3983.667 | 0.442 | 0.067 |
| Toronto-3D | E2 original | full | E2 | 42813.000 | 1.222 | -0.460 | 43512.333 | 61832.333 | -18320.000 | 0.404 | 0.029 |
| Toronto-3D | E2 original | assessment | probability-only (p_top2) | 42813.000 | 0.750 | -0.462 | 22595.000 | 28669.000 | -6074.000 | 0.440 | 0.011 |
| Toronto-3D | E2 original | full | probability-only (p_top2) | 42813.000 | 0.337 | -0.702 | 57156.000 | 85142.000 | -27986.000 | 0.401 | 0.004 |
| Toronto-3D | E2 original | assessment | probability-only (negative_margin) | 42813.000 | -0.081 | -0.146 | 15343.000 | 17258.333 | -1915.333 | 0.454 | 0.011 |
| Toronto-3D | E2 original | full | probability-only (negative_margin) | 42813.000 | -0.068 | -0.210 | 39210.667 | 47601.667 | -8391.000 | 0.436 | 0.002 |
| Toronto-3D | E2 calibrated | assessment | E2 | 21390.000 | 1.016 | -0.002 | 8534.667 | 8564.667 | -30.000 | 0.483 | 0.045 |
| Toronto-3D | E2 calibrated | full | E2 | 21390.000 | 0.528 | -0.022 | 23032.000 | 23898.333 | -866.333 | 0.477 | 0.012 |
| Toronto-3D | E2 calibrated | assessment | probability-only (p_top2) | 21390.000 | 0.179 | -0.107 | 10750.000 | 12159.000 | -1409.000 | 0.468 | 0.004 |
| Toronto-3D | E2 calibrated | full | probability-only (p_top2) | 21390.000 | 0.082 | -0.139 | 29797.333 | 35341.333 | -5544.000 | 0.456 | 0.001 |
| Toronto-3D | E2 calibrated | assessment | probability-only (negative_margin) | 21390.000 | -0.141 | -0.048 | 7603.333 | 8239.333 | -636.000 | 0.461 | 0.001 |
| Toronto-3D | E2 calibrated | full | probability-only (negative_margin) | 21390.000 | -0.063 | -0.050 | 20137.333 | 22123.000 | -1985.667 | 0.458 | 0.001 |
| Paris-Lille-3D | E2 original | assessment | E2 | 44076.667 | 0.647 | 0.115 | 15658.333 | 8735.667 | 6922.667 | 0.609 | 0.171 |
| Paris-Lille-3D | E2 original | full | E2 | 44076.667 | 0.747 | 0.031 | 34400.000 | 30093.667 | 4306.333 | 0.509 | 0.119 |
| Paris-Lille-3D | E2 original | assessment | probability-only (p_top2) | 44076.667 | -0.485 | -0.053 | 12222.000 | 15393.333 | -3171.333 | 0.433 | 0.039 |
| Paris-Lille-3D | E2 original | full | probability-only (p_top2) | 44076.667 | -0.689 | -0.074 | 31883.333 | 42142.667 | -10259.333 | 0.421 | 0.075 |
| Paris-Lille-3D | E2 original | assessment | probability-only (negative_margin) | 44076.667 | -0.383 | -0.044 | 11276.000 | 13944.333 | -2668.333 | 0.420 | 0.080 |
| Paris-Lille-3D | E2 original | full | probability-only (negative_margin) | 44076.667 | -0.545 | -0.056 | 29084.667 | 36864.000 | -7779.333 | 0.418 | 0.059 |
| Paris-Lille-3D | E2 calibrated | assessment | E2 | 21952.667 | 0.680 | 0.072 | 8093.000 | 3783.000 | 4310.000 | 0.640 | 0.093 |
| Paris-Lille-3D | E2 calibrated | full | E2 | 21952.667 | 0.703 | 0.042 | 19046.000 | 13258.667 | 5787.333 | 0.560 | 0.056 |
| Paris-Lille-3D | E2 calibrated | assessment | probability-only (p_top2) | 21952.667 | -0.181 | -0.014 | 6527.667 | 7386.667 | -859.000 | 0.462 | 0.012 |
| Paris-Lille-3D | E2 calibrated | full | probability-only (p_top2) | 21952.667 | -0.233 | -0.021 | 17658.667 | 20523.333 | -2864.667 | 0.456 | 0.036 |
| Paris-Lille-3D | E2 calibrated | assessment | probability-only (negative_margin) | 21952.667 | -0.105 | -0.013 | 5813.667 | 6572.000 | -758.333 | 0.438 | 0.041 |
| Paris-Lille-3D | E2 calibrated | full | probability-only (negative_margin) | 21952.667 | -0.126 | -0.015 | 15210.000 | 17218.333 | -2008.333 | 0.443 | 0.053 |
