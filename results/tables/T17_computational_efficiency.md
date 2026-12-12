**T17. Computational efficiency (recorded measurements; forward latency = GPU forward only, bf16, after warm-up, data loading excluded; val inference = full coverage inference of the validation split incl. data pipeline; RTX 3090 shared server).**

| dataset | model | params_M | checkpoint_MB | train_hours | epochs | s_per_epoch | hours_to_best | updates | points_seen_1e9 | peak_GPU_GB | fwd_ms_per_batch | batch_input_points | fwd_Mpts_per_s | val_inference_s_end_to_end | final_eval_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | 4.984 | 60.09 | 2.167 | 60 | 130 | 1.453 | 30000 | 7.864 | 4.858 | 57.29 | 2.499e+05 | 4.361 | 4.227 | 0.7814 |
| Toronto-3D | PointNet++ MSG | 1.882 | 22.83 | 1.202 | 80 | 54.09 | 0.8919 | 40000 | 2.621 | 1.482 | 67.37 | 6.459e+04 | 0.9587 | 1.916 | 0.4483 |
| Toronto-3D | DGCNN | 0.9815 | 7.927 | 2.681 | 117 | 82.48 | 2.638 | 58500 | 3.834 | 5.383 | 88.76 | 6.459e+04 | 0.7277 | 2.283 | 0.5997 |
| Toronto-3D | KPConv (rigid) | 18.34 | 147 | 1.663 | 66 | 90.73 | 1.156 | 33000 | 3.244 | 5.943 | 64.28 | 9.83e+04 | 1.529 | 6.556 | 1.073 |
| Paris-Lille-3D | RandLA-Net | 4.984 | 60.1 | 3.721 | 93 | 144 | 2.924 | 46500 | 12.19 | 4.863 | 60.13 | 2.621e+05 | 4.359 | 8.834 | 1.566 |
| Paris-Lille-3D | PointNet++ MSG | 1.882 | 22.83 | 1.754 | 100 | 63.16 | 1.421 | 50000 | 3.277 | 1.48 | 68.32 | 6.554e+04 | 0.9593 | 4.462 | 0.9764 |
| Paris-Lille-3D | DGCNN | 0.9818 | 7.926 | 2.564 | 100 | 92.32 | 2.564 | 50000 | 3.277 | 5.383 | 90.64 | 6.554e+04 | 0.723 | 5.448 | 1.106 |
| Paris-Lille-3D | KPConv (rigid) | 18.34 | 147 | 1.492 | 65 | 82.64 | 1.042 | 32500 | 3.195 | 3.703 | 48.29 | 9.83e+04 | 2.036 | 12.63 | 2.103 |
