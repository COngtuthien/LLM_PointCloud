**R02. Absolute differences multi-pass minus single-pass on validation (percentage points; ratios for compute). Single seed: not a significance test.**

| dataset | split | protocol | d_OA_pp | d_mIoU_pp | d_mAcc_pp | d_macro_F1_pp | d_top1_pp | d_top2_pp | d_top3_pp | d_top2_rec_err_pp | d_top3_rec_err_pp | d_ECE15_pp | d_AUROC_margin_pp | d_voxel_direct_cov_pp | forward_inputs_ratio | e2e_time_ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | validation | multipass_r1 - single_pass | 0.0607 | -0.2436 | -0.1480 | -0.1531 | 0.0607 | 0.0318 | 0.0162 | 0.4102 | 0.2232 | 0.4094 | 0.1176 | 50.6601 | 4.0000 | 2.6331 |
| Toronto-3D | validation | multipass_r2 - single_pass | 0.2886 | 0.4452 | 0.0936 | 0.1579 | 0.2886 | 0.0690 | 0.0378 | 0.7056 | 0.4687 | 0.4820 | 0.1829 | 50.6601 | 8.0000 | 5.0496 |
| Toronto-3D | validation | propagated_x8 - single_pass | 0.4043 | 1.1189 | 0.2139 | 0.4704 | 0.4043 | 0.0674 | 0.0312 | 0.5290 | 0.3123 | 0.4093 | 0.3282 | 48.8730 | 8.0000 | 5.4580 |
| Paris-Lille-3D | validation | multipass_r1 - single_pass | 0.1373 | -0.0275 | -0.0695 | -0.0021 | 0.1373 | 0.0110 | -0.0028 | -0.5144 | -0.5879 | -0.1373 | -0.3735 | 49.8973 | 4.0000 | 3.0606 |
| Paris-Lille-3D | validation | multipass_r2 - single_pass | 0.1948 | 0.6358 | 0.0589 | 0.3777 | 0.1948 | 0.0420 | 0.0063 | 1.5005 | 0.0087 | -0.1682 | -0.1273 | 49.8973 | 8.0000 | 6.0281 |
| Paris-Lille-3D | validation | propagated_x8 - single_pass | 0.2009 | 1.3032 | 0.3805 | 0.7776 | 0.2009 | 0.0611 | 0.0147 | 3.0805 | 0.7119 | -0.1420 | -0.1327 | 48.2488 | 8.0000 | 6.3475 |
