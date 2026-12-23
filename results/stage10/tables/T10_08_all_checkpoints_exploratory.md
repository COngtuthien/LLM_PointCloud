**T10_08_all_checkpoints_exploratory** — Track B - every unique trained checkpoint state (exploratory; the best held-out checkpoint is NOT a valid selection and never replaces Track A)

| dataset | model | run_name | checkpoint | aliases | epoch | track | val_mIoU_subsampled_training | val_mIoU_raw | mIoU | OA | mAcc | macro_F1 | is_best_heldout_checkpoint_EXPLORATORY | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto3D | PTv3 | ptv3_toronto_seed42 | epoch_050.pth | epoch_050.pth | 50 | B | 0.7563 | 0.7692 | 0.7185 | 0.9458 | 0.8132 | 0.7874 | False | EXPLORATORY |
| Toronto3D | PTv3 | ptv3_toronto_seed42 | best.pth | best.pth | 92 | A | 0.7767 | 0.7892 | 0.7317 | 0.9393 | 0.8079 | 0.8006 | True | CANONICAL (validation-selected) |
| Toronto3D | PTv3 | ptv3_toronto_seed42 | epoch_100.pth | epoch_100.pth;final.pth;last.pth | 100 | B | 0.7719 | 0.7865 | 0.7313 | 0.9375 | 0.8104 | 0.8018 | False | EXPLORATORY |
| ParisLille3D | PTv3 | ptv3_paris_seed42 | epoch_050.pth | epoch_050.pth | 50 | B | 0.8647 | 0.8812 | 0.7644 | 0.9832 | 0.9501 | 0.8489 | False | EXPLORATORY |
| ParisLille3D | PTv3 | ptv3_paris_seed42 | best.pth | best.pth | 85 | A | 0.9178 | 0.9251 | 0.8166 | 0.9863 | 0.9567 | 0.8889 | False | CANONICAL (validation-selected) |
| ParisLille3D | PTv3 | ptv3_paris_seed42 | epoch_100.pth | epoch_100.pth;final.pth;last.pth | 100 | B | 0.9097 | 0.9208 | 0.8229 | 0.9870 | 0.9560 | 0.8940 | True | EXPLORATORY |
| Toronto3D | LitePT | litept_toronto_seed42 | epoch_050.pth | epoch_050.pth | 50 | B | 0.7737 | 0.7854 | 0.7467 | 0.9459 | 0.8241 | 0.8159 | True | EXPLORATORY |
| Toronto3D | LitePT | litept_toronto_seed42 | best.pth | best.pth | 66 | A | 0.7897 | 0.7985 | 0.7231 | 0.9318 | 0.7992 | 0.7901 | False | CANONICAL (validation-selected) |
| Toronto3D | LitePT | litept_toronto_seed42 | final.pth | final.pth;last.pth | 86 | B | 0.7790 | 0.7895 | 0.7364 | 0.9399 | 0.8049 | 0.8039 | False | EXPLORATORY |
| ParisLille3D | LitePT | litept_paris_seed42 | epoch_050.pth | epoch_050.pth | 50 | B | 0.8902 | 0.8992 | 0.8100 | 0.9855 | 0.9477 | 0.8864 | False | EXPLORATORY |
| ParisLille3D | LitePT | litept_paris_seed42 | best.pth | best.pth | 82 | A | 0.9241 | 0.9341 | 0.8649 | 0.9879 | 0.9459 | 0.9221 | False | CANONICAL (validation-selected) |
| ParisLille3D | LitePT | litept_paris_seed42 | epoch_100.pth | epoch_100.pth;final.pth;last.pth | 100 | B | 0.9123 | 0.9233 | 0.8754 | 0.9890 | 0.9470 | 0.9294 | True | EXPLORATORY |
