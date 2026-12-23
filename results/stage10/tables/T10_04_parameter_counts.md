**T10_04_parameter_counts** — Parameter counts (Toronto-3D heads; Paris-Lille-3D differs only in the C=9 output layer). Stage 09 checkpoint files include optimizer / scaler state.

| method | parameters_total | trainable_parameters | weights_fp32_MB | checkpoint_file_MB | parameters_M |
|---|---|---|---|---|---|
| PointNet++ MSG | 1882336 | 1882336 | 7.181 | 21.770 | 1.882 |
| DGCNN | 981504 | 981504 | 3.744 | 7.559 | 0.982 |
| RandLA-Net | 4984040 | 4984040 | 19.013 | 57.305 | 4.984 |
| KPConv | 18341000 | 18341000 | 69.965 | 140.201 | 18.341 |
| PTv3 | 46154792 | 46154792 | 176.067 | 528.701 | 46.155 |
| LitePT | 12700016 | 12700016 | 48.447 | 145.603 | 12.700 |
| LG-CPAR | 1992587 | 110251 | 7.601 | 0.437 | 1.993 |
| E0 | 1882336 | 0 | 7.181 | N/A | 1.882 |
