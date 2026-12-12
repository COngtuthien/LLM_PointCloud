**T05. Validation performance (local spatial validation windows, full raw-point resolution). Model selection split.**

| dataset | model | OA | mIoU | mAcc | macro_F1 | top2_acc | top3_acc | voxel_mIoU | raw_points |
|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | 0.9503 | 0.7501 | 0.8058 | 0.8011 | 0.9947 | 0.9978 | 0.7370 | 3986395 |
| Toronto-3D | PointNet++ MSG | 0.9348 | 0.7621 | 0.8311 | 0.8202 | 0.9943 | 0.9981 | 0.7410 | 3986395 |
| Toronto-3D | DGCNN | 0.9483 | 0.7554 | 0.8141 | 0.8080 | 0.9944 | 0.9976 | 0.7432 | 3986395 |
| Toronto-3D | KPConv (rigid) | 0.9453 | 0.7292 | 0.7824 | 0.7897 | 0.9921 | 0.9981 | 0.7159 | 3986395 |
| Paris-Lille-3D | RandLA-Net | 0.9856 | 0.8567 | 0.9273 | 0.9180 | 0.9968 | 0.9983 | 0.8380 | 13838649 |
| Paris-Lille-3D | PointNet++ MSG | 0.9864 | 0.8990 | 0.9419 | 0.9443 | 0.9983 | 0.9996 | 0.8837 | 13838649 |
| Paris-Lille-3D | DGCNN | 0.9791 | 0.7915 | 0.8968 | 0.8740 | 0.9951 | 0.9985 | 0.7824 | 13838649 |
| Paris-Lille-3D | KPConv (rigid) | 0.9660 | 0.8229 | 0.9031 | 0.8986 | 0.9885 | 0.9971 | 0.8001 | 13838649 |
