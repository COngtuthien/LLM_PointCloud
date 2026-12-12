**T06. HELD-OUT performance (Toronto-3D L002, Paris-Lille-3D Lille2; local evaluation, NOT official benchmark scores; never used for any decision).**

| dataset | model | OA | mIoU | mAcc | macro_F1 | top2_acc | top3_acc | voxel_mIoU | raw_points |
|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | 0.9511 | 0.6843 | 0.7632 | 0.7411 | 0.9943 | 0.9976 | 0.6802 | 9987518 |
| Toronto-3D | PointNet++ MSG | 0.9400 | 0.6698 | 0.7688 | 0.7434 | 0.9925 | 0.9969 | 0.6602 | 9987518 |
| Toronto-3D | DGCNN | 0.9465 | 0.6926 | 0.7899 | 0.7605 | 0.9932 | 0.9965 | 0.6903 | 9987518 |
| Toronto-3D | KPConv (rigid) | 0.9461 | 0.6735 | 0.7409 | 0.7429 | 0.9892 | 0.9962 | 0.6697 | 9987518 |
| Paris-Lille-3D | RandLA-Net | 0.9803 | 0.7351 | 0.8831 | 0.8257 | 0.9915 | 0.9941 | 0.7499 | 21222580 |
| Paris-Lille-3D | PointNet++ MSG | 0.9829 | 0.7845 | 0.9158 | 0.8640 | 0.9956 | 0.9984 | 0.7973 | 21222580 |
| Paris-Lille-3D | DGCNN | 0.9803 | 0.7150 | 0.8808 | 0.8153 | 0.9937 | 0.9972 | 0.7260 | 21222580 |
| Paris-Lille-3D | KPConv (rigid) | 0.9581 | 0.7054 | 0.8709 | 0.7931 | 0.9823 | 0.9956 | 0.7151 | 21222580 |
