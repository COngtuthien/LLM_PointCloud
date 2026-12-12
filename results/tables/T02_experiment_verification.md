**T02. Experiment verification (all checks recomputed independently from saved artifacts).**

| dataset | model | status | epochs | history_checks_ok | stopping_rule_replayed | checkpoints_ok | eval_reproduces_best_score | val_cm_exact | heldout_cm_exact | sklearn_max_abs_diff | fp16_argmax_agreement | fp16_dmIoU | all_classes_predicted_val | all_checks_passed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | COMPLETED | 60 | True | True | True | True | True | True | 0.00e+00 | 1.00e+00 | 4.68e-05 | False | True |
| Toronto-3D | PointNet++ MSG | COMPLETED | 80 | True | True | True | True | True | True | 0.00e+00 | 1.00e+00 | 1.04e-04 | True | True |
| Toronto-3D | DGCNN | COMPLETED | 117 | True | True | True | True | True | True | 0.00e+00 | 1.00e+00 | 9.37e-05 | True | True |
| Toronto-3D | KPConv (rigid) | COMPLETED | 66 | True | True | True | True | True | True | 0.00e+00 | 1.00e+00 | 3.21e-05 | False | True |
| Paris-Lille-3D | RandLA-Net | COMPLETED | 93 | True | True | True | True | True | True | 2.22e-16 | 1.00e+00 | 4.27e-05 | True | True |
| Paris-Lille-3D | PointNet++ MSG | COMPLETED | 100 | True | True | True | True | True | True | 2.22e-16 | 1.00e+00 | 3.95e-05 | True | True |
| Paris-Lille-3D | DGCNN | COMPLETED | 100 | True | True | True | True | True | True | 0.00e+00 | 1.00e+00 | 1.67e-04 | True | True |
| Paris-Lille-3D | KPConv (rigid) | COMPLETED | 65 | True | True | True | True | True | True | 2.22e-16 | 1.00e+00 | 1.10e-04 | True | True |
