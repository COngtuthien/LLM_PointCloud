**T13. Calibration (validation; 15 equal-width bins; temperature fitted on the first half of each validation window, evaluated on the second half).**

| dataset | model | ECE15 | MCE15 | NLL | Brier | mean_conf | accuracy | overconf_part_of_ECE | T_fitted | ECE_eval_before | ECE_eval_after | NLL_eval_before | NLL_eval_after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | 0.0663 | 0.1398 | 0.2178 | 0.1035 | 0.8855 | 0.9504 | 0.0007 | 0.7126 | 0.0696 | 0.0285 | 0.2042 | 0.1818 |
| Toronto-3D | PointNet++ MSG | 0.0648 | 0.1575 | 0.2344 | 0.1198 | 0.8724 | 0.9352 | 0.0010 | 0.7132 | 0.0717 | 0.0360 | 0.2234 | 0.2080 |
| Toronto-3D | DGCNN | 0.0720 | 0.1685 | 0.2229 | 0.1089 | 0.8767 | 0.9486 | 0.0001 | 0.6766 | 0.0738 | 0.0295 | 0.2151 | 0.1930 |
| Toronto-3D | KPConv (rigid) | 0.0074 | 0.0666 | 0.2070 | 0.0961 | 0.9429 | 0.9453 | 0.0025 | 0.9668 | 0.0065 | 0.0079 | 0.2074 | 0.2066 |
| Paris-Lille-3D | RandLA-Net | 0.0016 | 0.0568 | 0.0448 | 0.0218 | 0.9840 | 0.9855 | 0.0000 | 0.8693 | 0.0022 | 0.0037 | 0.0460 | 0.0471 |
| Paris-Lille-3D | PointNet++ MSG | 0.0050 | 0.1119 | 0.0439 | 0.0211 | 0.9914 | 0.9864 | 0.0050 | 1.1079 | 0.0072 | 0.0060 | 0.0516 | 0.0489 |
| Paris-Lille-3D | DGCNN | 0.0032 | 0.0301 | 0.0626 | 0.0314 | 0.9821 | 0.9791 | 0.0031 | 1.0287 | 0.0069 | 0.0064 | 0.0594 | 0.0589 |
| Paris-Lille-3D | KPConv (rigid) | 0.0092 | 0.0562 | 0.1086 | 0.0504 | 0.9568 | 0.9660 | 0.0000 | 0.8116 | 0.0095 | 0.0039 | 0.1149 | 0.1127 |
