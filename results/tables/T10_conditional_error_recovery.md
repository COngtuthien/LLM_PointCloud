**T10. Where is the true class when the top-1 prediction is wrong? (fractions of validation errors).**

| dataset | model | error_rate | errors_raw | gt_rank2 | gt_rank3 | gt_within_top2 | gt_within_top3 | gt_outside_top3 |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | 0.0496 | 197903.0000 | 0.8925 | 0.0625 | 0.8925 | 0.9549 | 0.0451 |
| Toronto-3D | PointNet++ MSG | 0.0648 | 258201.0000 | 0.9127 | 0.0572 | 0.9127 | 0.9700 | 0.0300 |
| Toronto-3D | DGCNN | 0.0514 | 204795.0000 | 0.8917 | 0.0609 | 0.8917 | 0.9527 | 0.0473 |
| Toronto-3D | KPConv (rigid) | 0.0547 | 218178.0000 | 0.8551 | 0.1102 | 0.8551 | 0.9652 | 0.0348 |
| Paris-Lille-3D | RandLA-Net | 0.0145 | 200005.0000 | 0.7756 | 0.1041 | 0.7756 | 0.8797 | 0.1203 |
| Paris-Lille-3D | PointNet++ MSG | 0.0136 | 188592.0000 | 0.8741 | 0.0939 | 0.8741 | 0.9681 | 0.0319 |
| Paris-Lille-3D | DGCNN | 0.0209 | 288946.0000 | 0.7660 | 0.1615 | 0.7660 | 0.9275 | 0.0725 |
| Paris-Lille-3D | KPConv (rigid) | 0.0340 | 470875.0000 | 0.6612 | 0.2548 | 0.6612 | 0.9160 | 0.0840 |
