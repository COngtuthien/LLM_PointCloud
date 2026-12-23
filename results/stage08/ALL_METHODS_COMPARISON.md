# Stage 08 — all methods, held-out

Primary comparison: one validation-selected checkpoint per seed at the method's canonical operating point (E1: ungated; others: 5 % gate, 0.5). Paired differences with spatial-tile bootstrap CIs (uncertainty within ONE held-out scene, not independent replication).

**T05_primary_heldout_comparison** — Held-out results, validation-selected checkpoint per seed, canonical operating point (mean ± sample SD over refinement seeds; %)

| method | Toronto3D mIoU | Toronto3D OA | Toronto3D n | ParisLille3D mIoU | ParisLille3D OA | ParisLille3D n |
|---|---|---|---|---|---|---|
| PointNet++ MSG | 66.98 | 94.00 | 1 | 78.45 | 98.29 | 1 |
| DGCNN | 69.26 | 94.65 | 1 | 71.50 | 98.03 | 1 |
| RandLA-Net | 68.43 | 95.11 | 1 | 73.51 | 98.03 | 1 |
| KPConv | 67.35 | 94.61 | 1 | 70.54 | 95.81 | 1 |
| E0 (PointNet++ R2) | 68.05 | 94.30 | 1 | 80.04 | 98.35 | 1 |
| E1 | 69.11 ± 0.30 | 91.14 ± 0.06 | 3 | 81.23 ± 0.22 | 98.42 ± 0.03 | 3 |
| E2 | 69.17 ± 0.08 | 93.68 ± 0.07 | 3 | 81.39 ± 0.42 | 98.41 ± 0.02 | 3 |
| E3-CPAR | 69.23 ± 0.06 | 93.65 ± 0.14 | 3 | 81.50 ± 0.20 | 98.44 ± 0.02 | 3 |
| E4-Rule | 69.26 ± 0.06 | 93.53 ± 0.16 | 3 | 81.50 ± 0.20 | 98.43 ± 0.01 | 3 |
| E4-LG-CPAR | 69.25 ± 0.09 | 93.66 ± 0.16 | 3 | 81.60 ± 0.15 | 98.42 ± 0.02 | 3 |
| E5-Dynamic | 69.26 ± 0.06 | 93.64 ± 0.24 | 3 | 81.35 ± 0.17 | 98.41 ± 0.00 | 3 |
| E6-Dynamic-Rule | 69.19 ± 0.10 | 93.74 ± 0.09 | 3 | 81.56 ± 0.13 | 98.43 ± 0.01 | 3 |
| E6-Dynamic-LG | 69.24 ± 0.07 | 93.70 ± 0.07 | 3 | 81.42 ± 0.27 | 98.43 ± 0.01 | 3 |
| E1 (gated 5 %) | 69.21 ± 0.18 | 93.44 ± 0.14 | 3 | 81.46 ± 0.23 | 98.43 ± 0.03 | 3 |
| E2-CrossFit (suppl.) | 69.34 | 93.34 | 1 | 82.02 | 98.47 | 1 |


**T16_paired_differences** — Held-out paired differences (pp); CI = 25 m spatial-tile paired bootstrap (B=2000) of the seed-mean difference — spatial uncertainty within ONE scene

| dataset | comparison | paired_seeds | d_mIoU_pp_mean | d_mIoU_pp_sd | per_seed_d_mIoU_pp | W/T/L (±0.05pp) | d_OA_pp_mean | d_mAcc_pp_mean | d_macroF1_pp_mean | boot_CI95_mIoU_pp | boot_CI95_OA_pp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto3D | E0 (PointNet++ R2) − PointNet++ MSG | False | 1.0646 | N/A | 42:+1.065 | 1/0/0 | 0.2971 | 0.9890 | 0.9046 | [+0.620, +1.669] | [+0.183, +0.491] |
| Toronto3D | E1 − E0 (PointNet++ R2) | False | 1.0590 | 0.3049 | 123:+0.770; 2027:+1.378; 42:+1.029 | 3/0/0 | -3.1569 | 1.3334 | 1.8520 | [-0.562, +2.810] | [-4.349, -1.797] |
| Toronto3D | E1 (gated 5 %) − E0 (PointNet++ R2) | False | 1.1613 | 0.1821 | 123:+1.262; 2027:+1.271; 42:+0.951 | 3/0/0 | -0.8581 | 0.9932 | 1.6665 | [+0.632, +1.779] | [-1.326, -0.367] |
| Toronto3D | E2 − E0 (PointNet++ R2) | False | 1.1198 | 0.0796 | 123:+1.201; 2027:+1.042; 42:+1.116 | 3/0/0 | -0.6196 | 0.3958 | 1.4524 | [+0.573, +1.769] | [-0.982, -0.224] |
| Toronto3D | E2 − E1 | True | 0.0608 | 0.3841 | 123:+0.431; 2027:-0.336; 42:+0.087 | 2/0/1 | 2.5374 | -0.9376 | -0.3997 | [-1.319, +1.431] | [+1.581, +3.404] |
| Toronto3D | E3-CPAR − E2 | True | 0.0630 | 0.0247 | 123:+0.035; 2027:+0.075; 42:+0.080 | 2/1/0 | -0.0330 | 0.1853 | 0.1206 | [+0.014, +0.102] | [-0.109, +0.042] |
| Toronto3D | E4-Rule − E3-CPAR | True | 0.0292 | 0.0760 | 123:+0.038; 2027:+0.100; 42:-0.051 | 1/1/1 | -0.1165 | 0.1557 | 0.0417 | [-0.042, +0.133] | [-0.184, -0.049] |
| Toronto3D | E4-LG-CPAR − E3-CPAR | True | 0.0202 | 0.0248 | 123:+0.043; 2027:-0.006; 42:+0.023 | 0/3/0 | 0.0172 | 0.0106 | 0.0034 | [-0.029, +0.065] | [-0.010, +0.052] |
| Toronto3D | E4-LG-CPAR − E4-Rule | True | -0.0090 | 0.0911 | 123:+0.005; 2027:-0.106; 42:+0.074 | 1/1/1 | 0.1337 | -0.1451 | -0.0383 | [-0.102, +0.066] | [+0.065, +0.204] |
| Toronto3D | E5-Dynamic − E2 | True | 0.0900 | 0.1240 | 123:-0.002; 2027:+0.231; 42:+0.041 | 1/2/0 | -0.0362 | 0.1893 | 0.1417 | [+0.019, +0.170] | [-0.100, +0.018] |
| Toronto3D | E5-Dynamic − E3-CPAR | True | 0.0270 | 0.1118 | 123:-0.037; 2027:+0.156; 42:-0.038 | 1/2/0 | -0.0032 | 0.0040 | 0.0211 | [-0.023, +0.092] | [-0.043, +0.026] |
| Toronto3D | E6-Dynamic-Rule − E5-Dynamic | True | -0.0685 | 0.1249 | 123:-0.165; 2027:-0.113; 42:+0.073 | 1/0/2 | 0.0943 | -0.1780 | -0.1380 | [-0.164, +0.045] | [+0.008, +0.210] |
| Toronto3D | E6-Dynamic-LG − E5-Dynamic | True | -0.0177 | 0.0719 | 123:-0.087; 2027:-0.023; 42:+0.057 | 1/1/1 | 0.0527 | -0.0544 | -0.0339 | [-0.095, +0.043] | [+0.006, +0.097] |
| Toronto3D | E6-Dynamic-LG − E6-Dynamic-Rule | True | 0.0508 | 0.0579 | 123:+0.079; 2027:+0.090; 42:-0.016 | 2/1/0 | -0.0416 | 0.1235 | 0.1041 | [-0.050, +0.144] | [-0.147, +0.052] |
| Toronto3D | E6-Dynamic-LG − E4-LG-CPAR | True | -0.0109 | 0.1527 | 123:-0.167; 2027:+0.139; 42:-0.005 | 1/1/1 | 0.0324 | -0.0610 | -0.0162 | [-0.061, +0.044] | [-0.021, +0.095] |
| ParisLille3D | E0 (PointNet++ R2) − PointNet++ MSG | False | 1.5856 | N/A | 42:+1.586 | 1/0/0 | 0.0684 | 0.8812 | 0.9123 | [+0.659, +2.601] | [-0.048, +0.152] |
| ParisLille3D | E1 − E0 (PointNet++ R2) | False | 1.1874 | 0.2176 | 123:+0.998; 2027:+1.425; 42:+1.138 | 3/0/0 | 0.0617 | -1.5303 | 0.6889 | [+0.304, +2.510] | [-0.010, +0.124] |
| ParisLille3D | E1 (gated 5 %) − E0 (PointNet++ R2) | False | 1.4190 | 0.2278 | 123:+1.240; 2027:+1.676; 42:+1.341 | 3/0/0 | 0.0748 | -1.2409 | 0.8486 | [+0.659, +2.543] | [+0.016, +0.134] |
| ParisLille3D | E2 − E0 (PointNet++ R2) | False | 1.3538 | 0.4250 | 123:+1.040; 2027:+1.837; 42:+1.184 | 3/0/0 | 0.0597 | -1.7048 | 0.7907 | [+0.546, +2.423] | [+0.006, +0.110] |
| ParisLille3D | E2 − E1 | True | 0.1664 | 0.2128 | 123:+0.041; 2027:+0.412; 42:+0.046 | 1/2/0 | -0.0020 | -0.1745 | 0.1018 | [-0.443, +0.589] | [-0.036, +0.027] |
| ParisLille3D | E3-CPAR − E2 | True | 0.1124 | 0.4256 | 123:+0.563; 2027:-0.283; 42:+0.058 | 2/0/1 | 0.0210 | 0.3320 | 0.0973 | [-0.135, +0.680] | [+0.004, +0.042] |
| ParisLille3D | E4-Rule − E3-CPAR | True | -0.0071 | 0.2860 | 123:-0.333; 2027:+0.110; 42:+0.202 | 2/0/1 | -0.0056 | -0.3539 | -0.0446 | [-0.464, +0.227] | [-0.037, +0.021] |
| ParisLille3D | E4-LG-CPAR − E3-CPAR | True | 0.0985 | 0.1948 | 123:-0.125; 2027:+0.189; 42:+0.232 | 2/0/1 | -0.0120 | -0.4178 | 0.0147 | [-0.449, +0.554] | [-0.078, +0.039] |
| ParisLille3D | E4-LG-CPAR − E4-Rule | True | 0.1056 | 0.0920 | 123:+0.208; 2027:+0.079; 42:+0.030 | 2/1/0 | -0.0063 | -0.0639 | 0.0593 | [-0.141, +0.406] | [-0.042, +0.019] |
| ParisLille3D | E5-Dynamic − E2 | True | -0.0387 | 0.4839 | 123:+0.150; 2027:-0.588; 42:+0.323 | 2/0/1 | -0.0028 | 0.1539 | -0.0627 | [-0.188, +0.346] | [-0.025, +0.020] |
| ParisLille3D | E5-Dynamic − E3-CPAR | True | -0.1511 | 0.3641 | 123:-0.413; 2027:-0.305; 42:+0.265 | 1/0/2 | -0.0237 | -0.1781 | -0.1600 | [-0.436, +0.135] | [-0.053, +0.001] |
| ParisLille3D | E6-Dynamic-Rule − E5-Dynamic | True | 0.2064 | 0.2967 | 123:+0.422; 2027:+0.329; 42:-0.132 | 2/0/1 | 0.0184 | -0.2886 | 0.1628 | [-0.231, +0.625] | [-0.011, +0.063] |
| ParisLille3D | E6-Dynamic-LG − E5-Dynamic | True | 0.0623 | 0.3377 | 123:+0.452; 2027:-0.144; 42:-0.121 | 1/0/2 | 0.0154 | 0.2240 | 0.0407 | [-0.236, +0.443] | [-0.004, +0.039] |
| ParisLille3D | E6-Dynamic-LG − E6-Dynamic-Rule | True | -0.1442 | 0.2851 | 123:+0.030; 2027:-0.473; 42:+0.011 | 0/2/1 | -0.0030 | 0.5127 | -0.1222 | [-0.391, +0.321] | [-0.027, +0.020] |
| ParisLille3D | E6-Dynamic-LG − E4-LG-CPAR | True | -0.1873 | 0.4099 | 123:+0.164; 2027:-0.638; 42:-0.089 | 1/0/2 | 0.0036 | 0.4637 | -0.1340 | [-0.618, +0.402] | [-0.042, +0.054] |


**T14_static_vs_dynamic** — Static vs dynamic CPAR (held-out, pp)

| dataset | comparison | paired_seeds | d_mIoU_pp_mean | d_mIoU_pp_sd | per_seed_d_mIoU_pp | W/T/L (±0.05pp) | d_OA_pp_mean | d_mAcc_pp_mean | d_macroF1_pp_mean | boot_CI95_mIoU_pp | boot_CI95_OA_pp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto3D | E5-Dynamic − E2 | True | 0.0900 | 0.1240 | 123:-0.002; 2027:+0.231; 42:+0.041 | 1/2/0 | -0.0362 | 0.1893 | 0.1417 | [+0.019, +0.170] | [-0.100, +0.018] |
| Toronto3D | E5-Dynamic − E3-CPAR | True | 0.0270 | 0.1118 | 123:-0.037; 2027:+0.156; 42:-0.038 | 1/2/0 | -0.0032 | 0.0040 | 0.0211 | [-0.023, +0.092] | [-0.043, +0.026] |
| Toronto3D | E6-Dynamic-Rule − E5-Dynamic | True | -0.0685 | 0.1249 | 123:-0.165; 2027:-0.113; 42:+0.073 | 1/0/2 | 0.0943 | -0.1780 | -0.1380 | [-0.164, +0.045] | [+0.008, +0.210] |
| Toronto3D | E6-Dynamic-LG − E5-Dynamic | True | -0.0177 | 0.0719 | 123:-0.087; 2027:-0.023; 42:+0.057 | 1/1/1 | 0.0527 | -0.0544 | -0.0339 | [-0.095, +0.043] | [+0.006, +0.097] |
| Toronto3D | E6-Dynamic-LG − E6-Dynamic-Rule | True | 0.0508 | 0.0579 | 123:+0.079; 2027:+0.090; 42:-0.016 | 2/1/0 | -0.0416 | 0.1235 | 0.1041 | [-0.050, +0.144] | [-0.147, +0.052] |
| Toronto3D | E6-Dynamic-LG − E4-LG-CPAR | True | -0.0109 | 0.1527 | 123:-0.167; 2027:+0.139; 42:-0.005 | 1/1/1 | 0.0324 | -0.0610 | -0.0162 | [-0.061, +0.044] | [-0.021, +0.095] |
| ParisLille3D | E5-Dynamic − E2 | True | -0.0387 | 0.4839 | 123:+0.150; 2027:-0.588; 42:+0.323 | 2/0/1 | -0.0028 | 0.1539 | -0.0627 | [-0.188, +0.346] | [-0.025, +0.020] |
| ParisLille3D | E5-Dynamic − E3-CPAR | True | -0.1511 | 0.3641 | 123:-0.413; 2027:-0.305; 42:+0.265 | 1/0/2 | -0.0237 | -0.1781 | -0.1600 | [-0.436, +0.135] | [-0.053, +0.001] |
| ParisLille3D | E6-Dynamic-Rule − E5-Dynamic | True | 0.2064 | 0.2967 | 123:+0.422; 2027:+0.329; 42:-0.132 | 2/0/1 | 0.0184 | -0.2886 | 0.1628 | [-0.231, +0.625] | [-0.011, +0.063] |
| ParisLille3D | E6-Dynamic-LG − E5-Dynamic | True | 0.0623 | 0.3377 | 123:+0.452; 2027:-0.144; 42:-0.121 | 1/0/2 | 0.0154 | 0.2240 | 0.0407 | [-0.236, +0.443] | [-0.004, +0.039] |
| ParisLille3D | E6-Dynamic-LG − E6-Dynamic-Rule | True | -0.1442 | 0.2851 | 123:+0.030; 2027:-0.473; 42:+0.011 | 0/2/1 | -0.0030 | 0.5127 | -0.1222 | [-0.391, +0.321] | [-0.027, +0.020] |
| ParisLille3D | E6-Dynamic-LG − E4-LG-CPAR | True | -0.1873 | 0.4099 | 123:+0.164; 2027:-0.638; 42:-0.089 | 1/0/2 | 0.0036 | 0.4637 | -0.1340 | [-0.618, +0.402] | [-0.042, +0.054] |


**T15_rule_vs_gpt** — GPT-derived vs rule vs neutral priors (pp)

| dataset | family | split | LG_minus_Rule_pp_mean | LG_minus_Rule_pp_sd | per_seed | LG_minus_Neutral_pp_mean | W/T/L_vs_Rule |
|---|---|---|---|---|---|---|---|
| Toronto3D | static | held-out | -0.0090 | 0.0911 | 123:+0.005; 2027:-0.106; 42:+0.074 | 0.0202 | 1/1/1 |
| Toronto3D | static | validation | 0.0317 | 0.0310 | 123:+0.043; 2027:-0.003; 42:+0.056 | 0.0261 | 1/2/0 |
| Toronto3D | dynamic | held-out | 0.0508 | 0.0579 | 123:+0.079; 2027:+0.090; 42:-0.016 | -0.0177 | 2/1/0 |
| Toronto3D | dynamic | validation | -0.0531 | 0.0167 | 123:-0.039; 2027:-0.050; 42:-0.071 | 0.0070 | 0/2/1 |
| ParisLille3D | static | held-out | 0.1056 | 0.0920 | 123:+0.208; 2027:+0.079; 42:+0.030 | 0.0985 | 2/1/0 |
| ParisLille3D | static | validation | 0.0483 | 0.1327 | 123:-0.039; 2027:+0.201; 42:-0.018 | 0.0298 | 1/2/0 |
| ParisLille3D | dynamic | held-out | -0.1442 | 0.2851 | 123:+0.030; 2027:-0.473; 42:+0.011 | 0.0623 | 0/2/1 |
| ParisLille3D | dynamic | validation | 0.0006 | 0.0997 | 123:+0.034; 2027:-0.111; 42:+0.079 | 0.0194 | 1/1/1 |


**T24_operating_points** — Primary vs historical secondary / supplementary operating points

| dataset | method | op | role | heldout_mIoU_mean | heldout_mIoU_sd | heldout_OA_mean | val_mIoU_mean | val_OA_mean |
|---|---|---|---|---|---|---|---|---|
| Toronto3D | E1 | P | primary protocol (Stage 05 E2 operating point) | 0.6921 | 0.0018 | 0.9344 | 0.7774 | 0.9300 |
| Toronto3D | E1 | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.6862 | 0.0004 | 0.9421 | 0.7712 | 0.9363 |
| Toronto3D | E1 | b02 | supplementary historical budget (Stage 05) | 0.6868 | 0.0008 | 0.9417 | 0.7714 | 0.9360 |
| Toronto3D | E1 | b10 | supplementary historical budget (Stage 05) | 0.6944 | 0.0028 | 0.9212 | 0.7789 | 0.9176 |
| Toronto3D | E1 | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.6911 | 0.0030 | 0.9114 | 0.7728 | 0.9047 |
| Toronto3D | E2 | P | primary protocol (Stage 05 E2 operating point) | 0.6917 | 0.0008 | 0.9368 | 0.7788 | 0.9331 |
| Toronto3D | E2 | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.6863 | 0.0005 | 0.9425 | 0.7719 | 0.9375 |
| Toronto3D | E2 | b02 | supplementary historical budget (Stage 05) | 0.6863 | 0.0005 | 0.9425 | 0.7721 | 0.9374 |
| Toronto3D | E2 | b10 | supplementary historical budget (Stage 05) | 0.6938 | 0.0012 | 0.9234 | 0.7811 | 0.9218 |
| Toronto3D | E2 | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.6195 | 0.0576 | 0.8800 | 0.7079 | 0.8774 |
| Toronto3D | E3_CPAR | P | primary protocol (Stage 05 E2 operating point) | 0.6923 | 0.0006 | 0.9365 | 0.7785 | 0.9324 |
| Toronto3D | E3_CPAR | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.6864 | 0.0001 | 0.9424 | 0.7718 | 0.9370 |
| Toronto3D | E3_CPAR | b02 | supplementary historical budget (Stage 05) | 0.6866 | 0.0003 | 0.9423 | 0.7720 | 0.9370 |
| Toronto3D | E3_CPAR | b10 | supplementary historical budget (Stage 05) | 0.6951 | 0.0009 | 0.9234 | 0.7806 | 0.9203 |
| Toronto3D | E3_CPAR | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.6628 | 0.0169 | 0.8971 | 0.7435 | 0.8919 |
| Toronto3D | E4_Rule | P | primary protocol (Stage 05 E2 operating point) | 0.6926 | 0.0006 | 0.9353 | 0.7785 | 0.9315 |
| Toronto3D | E4_Rule | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.6868 | 0.0002 | 0.9421 | 0.7718 | 0.9366 |
| Toronto3D | E4_Rule | b02 | supplementary historical budget (Stage 05) | 0.6870 | 0.0004 | 0.9420 | 0.7719 | 0.9365 |
| Toronto3D | E4_Rule | b10 | supplementary historical budget (Stage 05) | 0.6955 | 0.0008 | 0.9213 | 0.7805 | 0.9192 |
| Toronto3D | E4_Rule | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.6605 | 0.0400 | 0.8980 | 0.7367 | 0.8952 |
| Toronto3D | E4_LG_CPAR | P | primary protocol (Stage 05 E2 operating point) | 0.6925 | 0.0009 | 0.9366 | 0.7788 | 0.9326 |
| Toronto3D | E4_LG_CPAR | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.6865 | 0.0005 | 0.9425 | 0.7719 | 0.9371 |
| Toronto3D | E4_LG_CPAR | b02 | supplementary historical budget (Stage 05) | 0.6866 | 0.0007 | 0.9423 | 0.7722 | 0.9370 |
| Toronto3D | E4_LG_CPAR | b10 | supplementary historical budget (Stage 05) | 0.6958 | 0.0008 | 0.9247 | 0.7811 | 0.9217 |
| Toronto3D | E4_LG_CPAR | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.6514 | 0.0294 | 0.8988 | 0.7270 | 0.8947 |
| Toronto3D | E5_Dynamic | P | primary protocol (Stage 05 E2 operating point) | 0.6926 | 0.0006 | 0.9364 | 0.7785 | 0.9323 |
| Toronto3D | E5_Dynamic | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.6864 | 0.0002 | 0.9424 | 0.7718 | 0.9372 |
| Toronto3D | E5_Dynamic | b02 | supplementary historical budget (Stage 05) | 0.6867 | 0.0004 | 0.9424 | 0.7720 | 0.9371 |
| Toronto3D | E5_Dynamic | b10 | supplementary historical budget (Stage 05) | 0.6947 | 0.0015 | 0.9224 | 0.7805 | 0.9195 |
| Toronto3D | E5_Dynamic | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.6663 | 0.0155 | 0.8977 | 0.7373 | 0.8902 |
| Toronto3D | E6_Dynamic_Rule | P | primary protocol (Stage 05 E2 operating point) | 0.6919 | 0.0010 | 0.9374 | 0.7791 | 0.9341 |
| Toronto3D | E6_Dynamic_Rule | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.6861 | 0.0003 | 0.9426 | 0.7719 | 0.9375 |
| Toronto3D | E6_Dynamic_Rule | b02 | supplementary historical budget (Stage 05) | 0.6863 | 0.0003 | 0.9425 | 0.7721 | 0.9375 |
| Toronto3D | E6_Dynamic_Rule | b10 | supplementary historical budget (Stage 05) | 0.6949 | 0.0011 | 0.9258 | 0.7815 | 0.9233 |
| Toronto3D | E6_Dynamic_Rule | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.6514 | 0.0131 | 0.8947 | 0.7205 | 0.8866 |
| Toronto3D | E6_Dynamic_LG | P | primary protocol (Stage 05 E2 operating point) | 0.6924 | 0.0007 | 0.9370 | 0.7785 | 0.9326 |
| Toronto3D | E6_Dynamic_LG | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.6863 | 0.0001 | 0.9426 | 0.7718 | 0.9372 |
| Toronto3D | E6_Dynamic_LG | b02 | supplementary historical budget (Stage 05) | 0.6867 | 0.0005 | 0.9424 | 0.7720 | 0.9370 |
| Toronto3D | E6_Dynamic_LG | b10 | supplementary historical budget (Stage 05) | 0.6954 | 0.0009 | 0.9252 | 0.7807 | 0.9214 |
| Toronto3D | E6_Dynamic_LG | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.6579 | 0.0205 | 0.8947 | 0.7313 | 0.8867 |
| Toronto3D | E2_CrossFit | P | primary protocol (Stage 05 E2 operating point) | 0.6934 | N/A | 0.9334 | 0.7759 | 0.9265 |
| Toronto3D | E2_CrossFit | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.6866 | N/A | 0.9421 | 0.7711 | 0.9361 |
| Toronto3D | E2_CrossFit | b02 | supplementary historical budget (Stage 05) | 0.6877 | N/A | 0.9416 | 0.7712 | 0.9353 |
| Toronto3D | E2_CrossFit | b10 | supplementary historical budget (Stage 05) | 0.6945 | N/A | 0.9133 | 0.7737 | 0.9044 |
| Toronto3D | E2_CrossFit | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.6788 | N/A | 0.8655 | 0.7505 | 0.8532 |
| ParisLille3D | E1 | P | primary protocol (Stage 05 E2 operating point) | 0.8146 | 0.0023 | 0.9843 | 0.9137 | 0.9886 |
| ParisLille3D | E1 | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.8139 | 0.0010 | 0.9842 | 0.9130 | 0.9886 |
| ParisLille3D | E1 | b02 | supplementary historical budget (Stage 05) | 0.8144 | 0.0014 | 0.9844 | 0.9132 | 0.9887 |
| ParisLille3D | E1 | b10 | supplementary historical budget (Stage 05) | 0.8123 | 0.0022 | 0.9842 | 0.9133 | 0.9886 |
| ParisLille3D | E1 | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.8123 | 0.0022 | 0.9842 | 0.9133 | 0.9886 |
| ParisLille3D | E2 | P | primary protocol (Stage 05 E2 operating point) | 0.8139 | 0.0042 | 0.9841 | 0.9129 | 0.9886 |
| ParisLille3D | E2 | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.8144 | 0.0023 | 0.9843 | 0.9124 | 0.9887 |
| ParisLille3D | E2 | b02 | supplementary historical budget (Stage 05) | 0.8143 | 0.0020 | 0.9843 | 0.9126 | 0.9888 |
| ParisLille3D | E2 | b10 | supplementary historical budget (Stage 05) | 0.8105 | 0.0051 | 0.9839 | 0.9127 | 0.9886 |
| ParisLille3D | E2 | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.8102 | 0.0051 | 0.9839 | 0.9125 | 0.9886 |
| ParisLille3D | E3_CPAR | P | primary protocol (Stage 05 E2 operating point) | 0.8150 | 0.0020 | 0.9844 | 0.9134 | 0.9887 |
| ParisLille3D | E3_CPAR | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.8145 | 0.0016 | 0.9843 | 0.9126 | 0.9887 |
| ParisLille3D | E3_CPAR | b02 | supplementary historical budget (Stage 05) | 0.8149 | 0.0014 | 0.9844 | 0.9130 | 0.9888 |
| ParisLille3D | E3_CPAR | b10 | supplementary historical budget (Stage 05) | 0.8122 | 0.0013 | 0.9842 | 0.9127 | 0.9887 |
| ParisLille3D | E3_CPAR | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.8119 | 0.0012 | 0.9842 | 0.9125 | 0.9887 |
| ParisLille3D | E4_Rule | P | primary protocol (Stage 05 E2 operating point) | 0.8150 | 0.0020 | 0.9843 | 0.9132 | 0.9886 |
| ParisLille3D | E4_Rule | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.8155 | 0.0005 | 0.9844 | 0.9129 | 0.9887 |
| ParisLille3D | E4_Rule | b02 | supplementary historical budget (Stage 05) | 0.8155 | 0.0003 | 0.9844 | 0.9129 | 0.9887 |
| ParisLille3D | E4_Rule | b10 | supplementary historical budget (Stage 05) | 0.8111 | 0.0025 | 0.9841 | 0.9127 | 0.9886 |
| ParisLille3D | E4_Rule | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.8108 | 0.0023 | 0.9841 | 0.9125 | 0.9886 |
| ParisLille3D | E4_LG_CPAR | P | primary protocol (Stage 05 E2 operating point) | 0.8160 | 0.0015 | 0.9842 | 0.9137 | 0.9886 |
| ParisLille3D | E4_LG_CPAR | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.8154 | 0.0005 | 0.9843 | 0.9133 | 0.9888 |
| ParisLille3D | E4_LG_CPAR | b02 | supplementary historical budget (Stage 05) | 0.8156 | 0.0008 | 0.9843 | 0.9133 | 0.9888 |
| ParisLille3D | E4_LG_CPAR | b10 | supplementary historical budget (Stage 05) | 0.8130 | 0.0020 | 0.9841 | 0.9132 | 0.9886 |
| ParisLille3D | E4_LG_CPAR | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.8128 | 0.0021 | 0.9841 | 0.9130 | 0.9886 |
| ParisLille3D | E5_Dynamic | P | primary protocol (Stage 05 E2 operating point) | 0.8135 | 0.0017 | 0.9841 | 0.9128 | 0.9886 |
| ParisLille3D | E5_Dynamic | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.8145 | 0.0003 | 0.9843 | 0.9127 | 0.9887 |
| ParisLille3D | E5_Dynamic | b02 | supplementary historical budget (Stage 05) | 0.8147 | 0.0003 | 0.9843 | 0.9127 | 0.9887 |
| ParisLille3D | E5_Dynamic | b10 | supplementary historical budget (Stage 05) | 0.8101 | 0.0023 | 0.9839 | 0.9125 | 0.9885 |
| ParisLille3D | E5_Dynamic | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.8099 | 0.0023 | 0.9839 | 0.9123 | 0.9885 |
| ParisLille3D | E6_Dynamic_Rule | P | primary protocol (Stage 05 E2 operating point) | 0.8156 | 0.0013 | 0.9843 | 0.9130 | 0.9886 |
| ParisLille3D | E6_Dynamic_Rule | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.8155 | 0.0009 | 0.9844 | 0.9127 | 0.9888 |
| ParisLille3D | E6_Dynamic_Rule | b02 | supplementary historical budget (Stage 05) | 0.8157 | 0.0011 | 0.9844 | 0.9126 | 0.9888 |
| ParisLille3D | E6_Dynamic_Rule | b10 | supplementary historical budget (Stage 05) | 0.8128 | 0.0010 | 0.9841 | 0.9126 | 0.9886 |
| ParisLille3D | E6_Dynamic_Rule | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.8125 | 0.0009 | 0.9841 | 0.9125 | 0.9886 |
| ParisLille3D | E6_Dynamic_LG | P | primary protocol (Stage 05 E2 operating point) | 0.8142 | 0.0027 | 0.9843 | 0.9130 | 0.9886 |
| ParisLille3D | E6_Dynamic_LG | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.8137 | 0.0021 | 0.9842 | 0.9122 | 0.9887 |
| ParisLille3D | E6_Dynamic_LG | b02 | supplementary historical budget (Stage 05) | 0.8142 | 0.0019 | 0.9844 | 0.9128 | 0.9888 |
| ParisLille3D | E6_Dynamic_LG | b10 | supplementary historical budget (Stage 05) | 0.8113 | 0.0024 | 0.9841 | 0.9123 | 0.9886 |
| ParisLille3D | E6_Dynamic_LG | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.8111 | 0.0024 | 0.9841 | 0.9122 | 0.9886 |
| ParisLille3D | E2_CrossFit | P | primary protocol (Stage 05 E2 operating point) | 0.8202 | N/A | 0.9847 | 0.9123 | 0.9886 |
| ParisLille3D | E2_CrossFit | S | historical secondary protocol (Stage 05B calibrated, calibration subset of validation) | 0.8180 | N/A | 0.9845 | 0.9123 | 0.9887 |
| ParisLille3D | E2_CrossFit | b02 | supplementary historical budget (Stage 05) | 0.8188 | N/A | 0.9846 | 0.9125 | 0.9887 |
| ParisLille3D | E2_CrossFit | b10 | supplementary historical budget (Stage 05) | 0.8179 | N/A | 0.9845 | 0.9121 | 0.9886 |
| ParisLille3D | E2_CrossFit | all | no gate (E1 canonical operating mode; ungated diagnostic for the other heads) | 0.8179 | N/A | 0.9845 | 0.9119 | 0.9886 |

