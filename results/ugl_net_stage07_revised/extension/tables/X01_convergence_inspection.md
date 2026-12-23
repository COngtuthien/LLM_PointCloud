**X01_convergence_inspection** — Convergence at epoch 50 (best = checkpoint-selection score; counter = epochs without a >= 0.001 mIoU improvement; gain = best of epochs 31-50 minus best of epochs 1-30)

| dataset | method | seed | epochs | updates | best_epoch | best_val_mIoU | early_stopping_counter | best_gain_last20_vs_epochs1_30 | train_loss_change_last20 | lr_epoch50 | numerically_stable | plateau_under_frozen_criterion | decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E2 (historical) | 42 | 50 | 25000 | 23 | 0.77848 | 38 | -0.00016 | -0.02434 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Toronto-3D | E2 (historical) | 123 | 50 | 25000 | 17 | 0.77901 | 33 | -0.00076 | -0.02185 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Toronto-3D | E2 (historical) | 2027 | 50 | 25000 | 44 | 0.77894 | 35 | 0.00032 | -0.02356 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Paris-Lille-3D | E2 (historical) | 42 | 50 | 25000 | 22 | 0.91156 | 39 | -0.00016 | -0.00505 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Paris-Lille-3D | E2 (historical) | 123 | 50 | 25000 | 12 | 0.91390 | 38 | -0.00153 | -0.00517 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Paris-Lille-3D | E2 (historical) | 2027 | 50 | 25000 | 27 | 0.91315 | 23 | -0.00031 | -0.00508 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Toronto-3D | E3-CPAR | 42 | 50 | 25000 | 21 | 0.77859 | 29 | -0.00001 | -0.02471 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Toronto-3D | E3-CPAR | 123 | 50 | 25000 | 5 | 0.77846 | 45 | -0.00009 | -0.02319 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Toronto-3D | E3-CPAR | 2027 | 50 | 25000 | 26 | 0.77850 | 41 | -0.00003 | -0.02507 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Paris-Lille-3D | E3-CPAR | 42 | 50 | 25000 | 3 | 0.91338 | 47 | -0.00093 | -0.00490 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Paris-Lille-3D | E3-CPAR | 123 | 50 | 25000 | 12 | 0.91312 | 44 | -0.00020 | -0.00486 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Paris-Lille-3D | E3-CPAR | 2027 | 50 | 25000 | 3 | 0.91367 | 47 | -0.00086 | -0.00477 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Toronto-3D | E4-Rule | 42 | 50 | 25000 | 2 | 0.77855 | 48 | -0.00030 | -0.02318 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Toronto-3D | E4-Rule | 123 | 50 | 25000 | 5 | 0.77847 | 46 | -0.00055 | -0.02282 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Toronto-3D | E4-Rule | 2027 | 50 | 25000 | 27 | 0.77836 | 48 | -0.00020 | -0.02292 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Paris-Lille-3D | E4-Rule | 42 | 50 | 25000 | 3 | 0.91321 | 47 | -0.00070 | -0.00489 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Paris-Lille-3D | E4-Rule | 123 | 50 | 25000 | 49 | 0.91318 | 27 | 0.00024 | -0.00510 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Paris-Lille-3D | E4-Rule | 2027 | 50 | 25000 | 26 | 0.91322 | 24 | -0.00037 | -0.00488 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Toronto-3D | E4-LG-CPAR | 42 | 50 | 25000 | 9 | 0.77911 | 41 | -0.00001 | -0.02358 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Toronto-3D | E4-LG-CPAR | 123 | 50 | 25000 | 5 | 0.77890 | 45 | -0.00126 | -0.02309 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Toronto-3D | E4-LG-CPAR | 2027 | 50 | 25000 | 22 | 0.77833 | 49 | -0.00057 | -0.02408 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Paris-Lille-3D | E4-LG-CPAR | 42 | 50 | 25000 | 22 | 0.91303 | 44 | -0.00006 | -0.00498 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Paris-Lille-3D | E4-LG-CPAR | 123 | 50 | 25000 | 45 | 0.91280 | 28 | 0.00015 | -0.00487 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
| Paris-Lille-3D | E4-LG-CPAR | 2027 | 50 | 25000 | 22 | 0.91523 | 41 | -0.00003 | -0.00482 | 0.00086 | True | True | NO_EXTENSION_EARLY_STOPPED_AT_50 |
