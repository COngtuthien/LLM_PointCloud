**T04. Actual training configuration of every run (XYZ-only, voxel 0.06 m, bf16, weighted CE, min 50 / max 100 (ext. 200) epochs, patience 20, min delta 0.001).**

| dataset | model | seed | patch_M | input_N | batch | accum | steps_per_epoch | optimizer | lr | momentum | weight_decay | scheduler | epochs_run | best_epoch | stop | extended | optimizer_updates | sampled_points_seen_1e9 | matches_frozen_config |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | 42 | 65536 | 65536 | 4 | 1 | 500 | adam | 0.01 | n/a | 0 | {"name": "exp", "gamma": 0.95} | 60 | 40 | early_stopping | False | 30000 | 7.864 | True |
| Toronto-3D | PointNet++ MSG | 42 | 16384 | 4096 | 16 | 1 | 500 | adam | 0.001 | n/a | 0.0001 | {"name": "step", "step_size": 10, "gamma": 0.7, "min_lr": 1e-05} | 80 | 60 | early_stopping | False | 40000 | 2.621 | True |
| Toronto-3D | DGCNN | 42 | 16384 | 4096 | 16 | 1 | 500 | sgd | 0.1 | 0.9 | 0.0001 | {"name": "cosine", "t_max": 100, "min_lr": 0.001} | 117 | 115 | early_stopping | True | 58500 | 3.834 | True |
| Toronto-3D | KPConv (rigid) | 42 | 16384 | 16384 | 6 | 1 | 500 | sgd | 0.01 | 0.98 | 0.001 | {"name": "exp", "gamma": 0.98477} | 66 | 46 | early_stopping | False | 33000 | 3.244 | True |
| Paris-Lille-3D | RandLA-Net | 42 | 65536 | 65536 | 4 | 1 | 500 | adam | 0.01 | n/a | 0 | {"name": "exp", "gamma": 0.95} | 93 | 73 | early_stopping | False | 46500 | 12.19 | True |
| Paris-Lille-3D | PointNet++ MSG | 42 | 16384 | 4096 | 16 | 1 | 500 | adam | 0.001 | n/a | 0.0001 | {"name": "step", "step_size": 10, "gamma": 0.7, "min_lr": 1e-05} | 100 | 82 | max_epochs | False | 50000 | 3.277 | True |
| Paris-Lille-3D | DGCNN | 42 | 16384 | 4096 | 16 | 1 | 500 | sgd | 0.1 | 0.9 | 0.0001 | {"name": "cosine", "t_max": 100, "min_lr": 0.001} | 100 | 100 | max_epochs | False | 50000 | 3.277 | True |
| Paris-Lille-3D | KPConv (rigid) | 42 | 16384 | 16384 | 6 | 1 | 500 | sgd | 0.01 | 0.98 | 0.001 | {"name": "exp", "gamma": 0.98477} | 65 | 45 | early_stopping | False | 32500 | 3.195 | True |
