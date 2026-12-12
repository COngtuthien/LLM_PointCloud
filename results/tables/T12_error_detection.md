**T12. Error detection by uncertainty scores (validation): confidence = 1-max p, margin = 1-(p1-p2), entropy = H/ln C; AURC = area under risk-coverage.**

| dataset | model | score | AUROC | AUPRC | AURC | E_AURC | error_rate |
|---|---|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | confidence | 0.7786 | 0.2121 | 0.0163 | 0.0151 | 0.0496 |
| Toronto-3D | RandLA-Net | margin | 0.7736 | 0.2011 | 0.0167 | 0.0154 | 0.0496 |
| Toronto-3D | RandLA-Net | entropy | 0.7840 | 0.2050 | 0.0159 | 0.0146 | 0.0496 |
| Toronto-3D | RandLA-Net | combined_rank | 0.7804 | 0.2127 | 0.0162 | 0.0149 | 0.0496 |
| Toronto-3D | PointNet++ MSG | confidence | 0.8454 | 0.3184 | 0.0154 | 0.0133 | 0.0648 |
| Toronto-3D | PointNet++ MSG | margin | 0.8422 | 0.3006 | 0.0157 | 0.0135 | 0.0648 |
| Toronto-3D | PointNet++ MSG | entropy | 0.8487 | 0.3075 | 0.0151 | 0.0130 | 0.0648 |
| Toronto-3D | PointNet++ MSG | combined_rank | 0.8470 | 0.3208 | 0.0153 | 0.0131 | 0.0648 |
| Toronto-3D | DGCNN | confidence | 0.8038 | 0.2330 | 0.0150 | 0.0136 | 0.0514 |
| Toronto-3D | DGCNN | margin | 0.7986 | 0.2084 | 0.0153 | 0.0140 | 0.0514 |
| Toronto-3D | DGCNN | entropy | 0.8111 | 0.2416 | 0.0144 | 0.0131 | 0.0514 |
| Toronto-3D | DGCNN | combined_rank | 0.8062 | 0.2365 | 0.0148 | 0.0135 | 0.0514 |
| Toronto-3D | KPConv (rigid) | confidence | 0.7912 | 0.2387 | 0.0164 | 0.0149 | 0.0547 |
| Toronto-3D | KPConv (rigid) | margin | 0.7950 | 0.2389 | 0.0161 | 0.0146 | 0.0547 |
| Toronto-3D | KPConv (rigid) | entropy | 0.7844 | 0.2215 | 0.0169 | 0.0154 | 0.0547 |
| Toronto-3D | KPConv (rigid) | combined_rank | 0.7911 | 0.2372 | 0.0164 | 0.0149 | 0.0547 |
| Paris-Lille-3D | RandLA-Net | confidence | 0.9812 | 0.4398 | 0.0004 | 0.0003 | 0.0145 |
| Paris-Lille-3D | RandLA-Net | margin | 0.9812 | 0.4199 | 0.0004 | 0.0003 | 0.0145 |
| Paris-Lille-3D | RandLA-Net | entropy | 0.9801 | 0.4035 | 0.0004 | 0.0003 | 0.0145 |
| Paris-Lille-3D | RandLA-Net | combined_rank | 0.9811 | 0.4381 | 0.0004 | 0.0003 | 0.0145 |
| Paris-Lille-3D | PointNet++ MSG | confidence | 0.9744 | 0.3788 | 0.0005 | 0.0004 | 0.0136 |
| Paris-Lille-3D | PointNet++ MSG | margin | 0.9745 | 0.3709 | 0.0005 | 0.0004 | 0.0136 |
| Paris-Lille-3D | PointNet++ MSG | entropy | 0.9743 | 0.3735 | 0.0005 | 0.0004 | 0.0136 |
| Paris-Lille-3D | PointNet++ MSG | combined_rank | 0.9745 | 0.3801 | 0.0005 | 0.0004 | 0.0136 |
| Paris-Lille-3D | DGCNN | confidence | 0.9746 | 0.4233 | 0.0008 | 0.0006 | 0.0209 |
| Paris-Lille-3D | DGCNN | margin | 0.9746 | 0.4156 | 0.0008 | 0.0006 | 0.0209 |
| Paris-Lille-3D | DGCNN | entropy | 0.9739 | 0.3963 | 0.0008 | 0.0006 | 0.0209 |
| Paris-Lille-3D | DGCNN | combined_rank | 0.9746 | 0.4222 | 0.0008 | 0.0005 | 0.0209 |
| Paris-Lille-3D | KPConv (rigid) | confidence | 0.9602 | 0.4724 | 0.0021 | 0.0015 | 0.0340 |
| Paris-Lille-3D | KPConv (rigid) | margin | 0.9600 | 0.4580 | 0.0021 | 0.0015 | 0.0340 |
| Paris-Lille-3D | KPConv (rigid) | entropy | 0.9584 | 0.4313 | 0.0021 | 0.0015 | 0.0340 |
| Paris-Lille-3D | KPConv (rigid) | combined_rank | 0.9599 | 0.4670 | 0.0021 | 0.0015 | 0.0340 |
