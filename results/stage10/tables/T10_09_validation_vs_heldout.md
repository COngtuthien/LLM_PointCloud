**T10_09_validation_vs_heldout** — Development validation vs held-out (raw-point mIoU; gap = val - held-out, pp). PTv3 / LitePT validation: Stage 10 seeded re-evaluation of best.pth.

| dataset | method | seeds | val_mIoU | heldout_mIoU | gap_pp | val_OA | heldout_OA |
|---|---|---|---|---|---|---|---|
| Toronto3D | PointNet++ MSG | 1 | 0.7621 | 0.6698 | 9.2306 | 0.9348 | 0.9400 |
| Toronto3D | DGCNN | 1 | 0.7554 | 0.6926 | 6.2818 | 0.9483 | 0.9465 |
| Toronto3D | RandLA-Net | 1 | 0.7501 | 0.6843 | 6.5818 | 0.9503 | 0.9511 |
| Toronto3D | KPConv | 1 | 0.7292 | 0.6735 | 5.5708 | 0.9453 | 0.9461 |
| Toronto3D | PTv3 | 1 | 0.7892 | 0.7317 | 5.7493 | 0.9341 | 0.9393 |
| Toronto3D | LitePT | 1 | 0.7985 | 0.7231 | 7.5390 | 0.9273 | 0.9318 |
| Toronto3D | LG-CPAR | 3 | 0.7788 | 0.6925 | 8.6270 | 0.9326 | 0.9366 |
| Toronto3D | E0 | 1 | 0.7666 | 0.6805 | 8.6113 | 0.9377 | 0.9430 |
| Toronto3D | E1 | 3 | 0.7728 | 0.6911 | 8.1757 | 0.9047 | 0.9114 |
| Toronto3D | E2 | 3 | 0.7788 | 0.6917 | 8.7137 | 0.9331 | 0.9368 |
| ParisLille3D | PointNet++ MSG | 1 | 0.8990 | 0.7845 | 11.4517 | 0.9864 | 0.9829 |
| ParisLille3D | DGCNN | 1 | 0.7915 | 0.7150 | 7.6489 | 0.9791 | 0.9803 |
| ParisLille3D | RandLA-Net | 1 | 0.8567 | 0.7351 | 12.1605 | 0.9856 | 0.9803 |
| ParisLille3D | KPConv | 1 | 0.8229 | 0.7054 | 11.7534 | 0.9660 | 0.9581 |
| ParisLille3D | PTv3 | 1 | 0.9251 | 0.8166 | 10.8500 | 0.9904 | 0.9863 |
| ParisLille3D | LitePT | 1 | 0.9341 | 0.8649 | 6.9131 | 0.9908 | 0.9879 |
| ParisLille3D | LG-CPAR | 3 | 0.9137 | 0.8160 | 9.7662 | 0.9886 | 0.9842 |
| ParisLille3D | E0 | 1 | 0.9054 | 0.8004 | 10.5019 | 0.9883 | 0.9835 |
| ParisLille3D | E1 | 3 | 0.9133 | 0.8123 | 10.1003 | 0.9886 | 0.9842 |
| ParisLille3D | E2 | 3 | 0.9129 | 0.8139 | 9.8955 | 0.9886 | 0.9841 |
