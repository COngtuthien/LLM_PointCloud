**T7_02_validation_full** — Full validation split; mIoU/OA/mAcc/F1/HCR in %, corrections in raw points; mean and sample SD over 3 seeds (E0 fixed)

| dataset | method | point | n_seeds | mIoU_mean | mIoU_sd | OA_mean | OA_sd | mAcc_mean | macro_F1_mean | corrected_mean | corrupted_mean | net_corrected_mean | HCR_mean | mean_IoU_excl_Road_marking_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | E1 | calibrated | 3 | 91.30 | 0.04 | 98.86 | 0.00 | 93.99 | 95.25 | 15538.00 | 11399.00 | 4139.00 | 0.08 | – |
| Paris-Lille-3D | E2 | calibrated | 3 | 91.24 | 0.06 | 98.87 | 0.00 | 93.83 | 95.21 | 19046.00 | 13258.67 | 5787.33 | 0.10 | – |
| Paris-Lille-3D | E0 | none | 0 | 90.54 | – | 98.83 | – | 94.25 | 94.81 | 0.00 | 0.00 | 0.00 | 0.00 | – |
| Paris-Lille-3D | E1 | primary | 3 | 91.33 | 0.03 | 98.86 | 0.01 | 93.57 | 95.26 | 33540.00 | 30293.33 | 3246.67 | 0.22 | – |
| Paris-Lille-3D | E2 | primary | 3 | 91.29 | 0.12 | 98.86 | 0.00 | 93.42 | 95.24 | 34400.00 | 30093.67 | 4306.33 | 0.22 | – |
| Toronto-3D | E1 | calibrated | 3 | 77.12 | 0.05 | 93.63 | 0.05 | 83.52 | 82.78 | 23374.00 | 29150.67 | -5776.67 | 0.78 | 87.20 |
| Toronto-3D | E2 | calibrated | 3 | 77.19 | 0.01 | 93.75 | 0.01 | 83.45 | 82.79 | 23032.00 | 23898.33 | -866.33 | 0.64 | 87.30 |
| Toronto-3D | E0 | none | 0 | 76.66 | – | 93.77 | – | 83.21 | 82.18 | 0.00 | 0.00 | 0.00 | 0.00 | 86.97 |
| Toronto-3D | E1 | primary | 3 | 77.28 | 0.14 | 90.47 | 0.70 | 85.75 | 83.94 | 86704.33 | 218,384 | -131,679 | 5.84 | 86.20 |
| Toronto-3D | E2 | primary | 3 | 77.88 | 0.03 | 93.31 | 0.07 | 84.35 | 83.89 | 43512.33 | 61832.33 | -18320.00 | 1.65 | 87.39 |
