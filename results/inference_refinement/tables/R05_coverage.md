**R05. Direct prediction coverage at block, voxel (0.06 m sub-sampled scene) and raw level. Raw points are never predicted directly: they inherit their voxel's prediction (raw_to_sub reprojection).**

| dataset | split | protocol | block_level_direct_mean | block_level_direct_min | voxel_level_direct | direct_preds_per_voxel_mean | direct_preds_per_voxel_min | raw_level_share_inheriting_direct_voxel | voxels | raw_labelled_points |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | validation | single_pass | 0.2500 | 0.2500 | 0.4934 | 0.6218 | 0 | 0.4802 | 1877530 | 3986395.0000 |
| Toronto-3D | validation | multipass_r1 | 1.0000 | 1.0000 | 1.0000 | 2.4870 | 1 | 1.0000 | 1877530 | 3986395.0000 |
| Toronto-3D | validation | multipass_r2 | 1.0000 | 1.0000 | 1.0000 | 4.9740 | 2 | 1.0000 | 1877530 | 3986395.0000 |
| Toronto-3D | validation | propagated_x8 | 0.8998 | 0.8942 | 0.9821 | 4.9740 | 0 | 0.9801 | 1877530 | 3986395.0000 |
| Toronto-3D | heldout | single_pass | 0.2500 | 0.2500 | 0.4989 | 0.6305 | 0 | 0.4936 | 4255054 | 9987518.0000 |
| Toronto-3D | heldout | multipass_r2 | 1.0000 | 1.0000 | 1.0000 | 5.0441 | 2 | 1.0000 | 4255054 | 9987518.0000 |
| Paris-Lille-3D | validation | single_pass | 0.2500 | 0.2500 | 0.5010 | 0.6346 | 0 | 0.4916 | 4576297 | 13838649.0000 |
| Paris-Lille-3D | validation | multipass_r1 | 1.0000 | 1.0000 | 1.0000 | 2.5384 | 1 | 1.0000 | 4576297 | 13838649.0000 |
| Paris-Lille-3D | validation | multipass_r2 | 1.0000 | 1.0000 | 1.0000 | 5.0767 | 2 | 1.0000 | 4576297 | 13838649.0000 |
| Paris-Lille-3D | validation | propagated_x8 | 0.8998 | 0.8942 | 0.9835 | 5.0767 | 0 | 0.9825 | 4576297 | 13838649.0000 |
| Paris-Lille-3D | heldout | single_pass | 0.2500 | 0.2500 | 0.4986 | 0.6300 | 0 | 0.4897 | 5558814 | 21222580.0000 |
| Paris-Lille-3D | heldout | multipass_r2 | 1.0000 | 1.0000 | 1.0000 | 5.0400 | 2 | 1.0000 | 5558814 | 21222580.0000 |
