**T11. Most confused semantic pairs (validation; top-5 unordered pairs and top-3 rank-2-recoverable directed pairs per run).**

| dataset | model | pair | raw_points | share_of_errors |
|---|---|---|---|---|
| Toronto-3D | RandLA-Net | Road / Road_marking | 116884.0000 | 0.5906 |
| Toronto-3D | RandLA-Net | Building / Natural | 22786.0000 | 0.1151 |
| Toronto-3D | RandLA-Net | Building / Fence | 15410.0000 | 0.0779 |
| Toronto-3D | RandLA-Net | Building / Road | 12611.0000 | 0.0637 |
| Toronto-3D | RandLA-Net | Car / Road | 5849.0000 | 0.0296 |
| Toronto-3D | RandLA-Net | [recoverable] pred Road -> true Road_marking (rank 2) | 116743.0000 | 0.5899 |
| Toronto-3D | RandLA-Net | [recoverable] pred Building -> true Natural (rank 2) | 14772.0000 | 0.0746 |
| Toronto-3D | RandLA-Net | [recoverable] pred Road -> true Building (rank 2) | 9386.0000 | 0.0474 |
| Toronto-3D | PointNet++ MSG | Road / Road_marking | 166265.0000 | 0.6439 |
| Toronto-3D | PointNet++ MSG | Building / Natural | 33964.0000 | 0.1315 |
| Toronto-3D | PointNet++ MSG | Car / Road | 15250.0000 | 0.0591 |
| Toronto-3D | PointNet++ MSG | Building / Fence | 12414.0000 | 0.0481 |
| Toronto-3D | PointNet++ MSG | Building / Road | 10342.0000 | 0.0401 |
| Toronto-3D | PointNet++ MSG | [recoverable] pred Road -> true Road_marking (rank 2) | 108260.0000 | 0.4193 |
| Toronto-3D | PointNet++ MSG | [recoverable] pred Road_marking -> true Road (rank 2) | 57679.0000 | 0.2234 |
| Toronto-3D | PointNet++ MSG | [recoverable] pred Building -> true Natural (rank 2) | 14144.0000 | 0.0548 |
| Toronto-3D | DGCNN | Road / Road_marking | 123830.0000 | 0.6047 |
| Toronto-3D | DGCNN | Building / Natural | 24177.0000 | 0.1181 |
| Toronto-3D | DGCNN | Building / Road | 12133.0000 | 0.0592 |
| Toronto-3D | DGCNN | Building / Fence | 11315.0000 | 0.0553 |
| Toronto-3D | DGCNN | Car / Road | 5872.0000 | 0.0287 |
| Toronto-3D | DGCNN | [recoverable] pred Road -> true Road_marking (rank 2) | 116218.0000 | 0.5675 |
| Toronto-3D | DGCNN | [recoverable] pred Building -> true Natural (rank 2) | 9208.0000 | 0.0450 |
| Toronto-3D | DGCNN | [recoverable] pred Road -> true Building (rank 2) | 8558.0000 | 0.0418 |
| Toronto-3D | KPConv (rigid) | Road / Road_marking | 116884.0000 | 0.5357 |
| Toronto-3D | KPConv (rigid) | Building / Natural | 21778.0000 | 0.0998 |
| Toronto-3D | KPConv (rigid) | Building / Car | 19143.0000 | 0.0877 |
| Toronto-3D | KPConv (rigid) | Building / Fence | 15635.0000 | 0.0717 |
| Toronto-3D | KPConv (rigid) | Building / Road | 15622.0000 | 0.0716 |
| Toronto-3D | KPConv (rigid) | [recoverable] pred Road -> true Road_marking (rank 2) | 116154.0000 | 0.5324 |
| Toronto-3D | KPConv (rigid) | [recoverable] pred Road -> true Building (rank 2) | 11414.0000 | 0.0523 |
| Toronto-3D | KPConv (rigid) | [recoverable] pred Building -> true Fence (rank 2) | 11303.0000 | 0.0518 |
| Paris-Lille-3D | RandLA-Net | Barrier / Natural | 52407.0000 | 0.2620 |
| Paris-Lille-3D | RandLA-Net | Barrier / Building | 32151.0000 | 0.1608 |
| Paris-Lille-3D | RandLA-Net | Building / Ground | 23292.0000 | 0.1165 |
| Paris-Lille-3D | RandLA-Net | Building / Natural | 21859.0000 | 0.1093 |
| Paris-Lille-3D | RandLA-Net | Ground / Natural | 16259.0000 | 0.0813 |
| Paris-Lille-3D | RandLA-Net | [recoverable] pred Barrier -> true Natural (rank 2) | 34789.0000 | 0.1739 |
| Paris-Lille-3D | RandLA-Net | [recoverable] pred Building -> true Barrier (rank 2) | 25410.0000 | 0.1270 |
| Paris-Lille-3D | RandLA-Net | [recoverable] pred Ground -> true Building (rank 2) | 14699.0000 | 0.0735 |
| Paris-Lille-3D | PointNet++ MSG | Barrier / Building | 64471.0000 | 0.3419 |
| Paris-Lille-3D | PointNet++ MSG | Barrier / Natural | 29278.0000 | 0.1552 |
| Paris-Lille-3D | PointNet++ MSG | Building / Ground | 28070.0000 | 0.1488 |
| Paris-Lille-3D | PointNet++ MSG | Ground / Natural | 17894.0000 | 0.0949 |
| Paris-Lille-3D | PointNet++ MSG | Building / Natural | 15070.0000 | 0.0799 |
| Paris-Lille-3D | PointNet++ MSG | [recoverable] pred Building -> true Barrier (rank 2) | 48137.0000 | 0.2552 |
| Paris-Lille-3D | PointNet++ MSG | [recoverable] pred Ground -> true Building (rank 2) | 19459.0000 | 0.1032 |
| Paris-Lille-3D | PointNet++ MSG | [recoverable] pred Barrier -> true Natural (rank 2) | 17326.0000 | 0.0919 |
| Paris-Lille-3D | DGCNN | Barrier / Building | 81866.0000 | 0.2833 |
| Paris-Lille-3D | DGCNN | Barrier / Natural | 57323.0000 | 0.1984 |
| Paris-Lille-3D | DGCNN | Building / Ground | 25158.0000 | 0.0871 |
| Paris-Lille-3D | DGCNN | Building / Natural | 22441.0000 | 0.0777 |
| Paris-Lille-3D | DGCNN | Ground / Natural | 16920.0000 | 0.0586 |
| Paris-Lille-3D | DGCNN | [recoverable] pred Building -> true Barrier (rank 2) | 71236.0000 | 0.2465 |
| Paris-Lille-3D | DGCNN | [recoverable] pred Barrier -> true Natural (rank 2) | 23011.0000 | 0.0796 |
| Paris-Lille-3D | DGCNN | [recoverable] pred Natural -> true Barrier (rank 2) | 12720.0000 | 0.0440 |
| Paris-Lille-3D | KPConv (rigid) | Building / Natural | 136856.0000 | 0.2906 |
| Paris-Lille-3D | KPConv (rigid) | Barrier / Building | 125563.0000 | 0.2667 |
| Paris-Lille-3D | KPConv (rigid) | Barrier / Natural | 54384.0000 | 0.1155 |
| Paris-Lille-3D | KPConv (rigid) | Building / Ground | 53858.0000 | 0.1144 |
| Paris-Lille-3D | KPConv (rigid) | Ground / Natural | 20392.0000 | 0.0433 |
| Paris-Lille-3D | KPConv (rigid) | [recoverable] pred Natural -> true Building (rank 2) | 87331.0000 | 0.1855 |
| Paris-Lille-3D | KPConv (rigid) | [recoverable] pred Barrier -> true Building (rank 2) | 55369.0000 | 0.1176 |
| Paris-Lille-3D | KPConv (rigid) | [recoverable] pred Ground -> true Building (rank 2) | 42119.0000 | 0.0894 |
