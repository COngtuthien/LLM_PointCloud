**T10_07_canonical_checkpoints** — Track A - canonical validation-selected checkpoints (selection frozen before held-out evaluation)

| dataset | method | run | checkpoint | aliases | epoch | checkpoint_sha256 | val_mIoU_sub_training | val_mIoU_raw_stage10 | val_mIoU_raw_stage09 | reproduction | reproduction_max_abs_diff | heldout_mIoU | heldout_OA | heldout_mAcc | heldout_macro_F1 | heldout_voxel_mIoU | raw_points_evaluated | raw_prediction_coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto3D | PTv3 | ptv3_toronto_seed42 | best.pth | best.pth | 92 | 81345de3e09933ea | 0.7767 | 0.7892 | 0.7931 | REPRODUCED | 0.0039 | 0.7317 | 0.9393 | 0.8079 | 0.8006 | 0.7296 | 9987518.0000 | 1.0000 |
| Toronto3D | LitePT | litept_toronto_seed42 | best.pth | best.pth | 66 | ee7115315194fb4f | 0.7897 | 0.7985 | 0.8028 | REPRODUCED | 0.0043 | 0.7231 | 0.9318 | 0.7992 | 0.7901 | 0.7222 | 9987518.0000 | 1.0000 |
| ParisLille3D | PTv3 | ptv3_paris_seed42 | best.pth | best.pth | 85 | 0c32beb3fca9c8b2 | 0.9178 | 0.9251 | 0.9283 | REPRODUCED | 0.0032 | 0.8166 | 0.9863 | 0.9567 | 0.8889 | 0.8239 | 21222580.0000 | 1.0000 |
| ParisLille3D | LitePT | litept_paris_seed42 | best.pth | best.pth | 82 | b3ba74aaebce3fd4 | 0.9241 | 0.9341 | 0.9341 | REPRODUCED | 0.0012 | 0.8649 | 0.9879 | 0.9459 | 0.9221 | 0.8747 | 21222580.0000 | 1.0000 |
