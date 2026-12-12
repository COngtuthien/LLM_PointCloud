**T09. Top-k accuracy (validation, full resolution; train/val voxel-level columns compare the training region (in-sample) with validation).**

| dataset | model | top1 | top2 | top3 | train_voxel_top1 | train_voxel_top2 | val_voxel_top1 | val_voxel_top2 |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | 0.9504 | 0.9947 | 0.9978 | 0.9583 | 0.9942 | 0.9477 | 0.9896 |
| Toronto-3D | PointNet++ MSG | 0.9352 | 0.9943 | 0.9981 | 0.9523 | 0.9951 | 0.9349 | 0.9889 |
| Toronto-3D | DGCNN | 0.9486 | 0.9944 | 0.9976 | 0.9555 | 0.9959 | 0.9476 | 0.9902 |
| Toronto-3D | KPConv (rigid) | 0.9453 | 0.9921 | 0.9981 | 0.9458 | 0.9902 | 0.9432 | 0.9884 |
| Paris-Lille-3D | RandLA-Net | 0.9855 | 0.9968 | 0.9983 | 0.9860 | 0.9972 | 0.9771 | 0.9954 |
| Paris-Lille-3D | PointNet++ MSG | 0.9864 | 0.9983 | 0.9996 | 0.9920 | 0.9994 | 0.9795 | 0.9973 |
| Paris-Lille-3D | DGCNN | 0.9791 | 0.9951 | 0.9985 | 0.9829 | 0.9970 | 0.9705 | 0.9924 |
| Paris-Lille-3D | KPConv (rigid) | 0.9660 | 0.9885 | 0.9971 | 0.9521 | 0.9864 | 0.9429 | 0.9803 |
