**C13_train_validation_shift** — Training cache (IN-SAMPLE backbone predictions) vs validation cache; voxel-level, labelled voxels; gates use each split's own scene-wise ranking

| dataset | split | domain | voxels | E0_error_rate_voxel | top2_recoverable_rate_voxel | outside_top2_share_of_errors | SWITCH_target_fraction | margin_q50 | p_top1_mean | entropy_norm_mean |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | train | all | 9740206 | 0.0447 | 0.0405 | 0.0931 | 0.0405 | 0.9927 | 0.9206 | 0.0980 |
| Toronto-3D | validation | all | 1684978 | 0.0612 | 0.0514 | 0.1593 | 0.0514 | 0.9588 | 0.8986 | 0.1250 |
| Toronto-3D | train | gate_0.10 | 913244 | 0.3000 | 0.2640 | 0.1201 | 0.2640 | 0.2449 | 0.5940 | 0.3931 |
| Toronto-3D | validation | gate_0.10 | 158527 | 0.3368 | 0.2950 | 0.1240 | 0.2950 | 0.2174 | 0.5713 | 0.4065 |
| Toronto-3D | train | gate_0.05 | 446149 | 0.3938 | 0.3361 | 0.1465 | 0.3361 | 0.1229 | 0.5230 | 0.4389 |
| Toronto-3D | validation | gate_0.05 | 76913 | 0.4281 | 0.3671 | 0.1423 | 0.3671 | 0.1093 | 0.5089 | 0.4448 |
| Paris-Lille-3D | train | all | 24915128 | 0.0065 | 0.0061 | 0.0644 | 0.0061 | 0.9999 | 0.9915 | 0.0116 |
| Paris-Lille-3D | validation | all | 4503503 | 0.0177 | 0.0157 | 0.1150 | 0.0157 | 0.9999 | 0.9874 | 0.0167 |
| Paris-Lille-3D | train | gate_0.10 | 2286866 | 0.0710 | 0.0664 | 0.0640 | 0.0664 | 0.9562 | 0.9102 | 0.1149 |
| Paris-Lille-3D | validation | gate_0.10 | 403600 | 0.1732 | 0.1535 | 0.1138 | 0.1535 | 0.8802 | 0.8649 | 0.1676 |
| Paris-Lille-3D | train | gate_0.05 | 1074320 | 0.1459 | 0.1366 | 0.0632 | 0.1366 | 0.7674 | 0.8212 | 0.2107 |
| Paris-Lille-3D | validation | gate_0.05 | 191224 | 0.2856 | 0.2518 | 0.1185 | 0.2518 | 0.5838 | 0.7482 | 0.2793 |
