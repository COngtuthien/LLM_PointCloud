# Stage 08 — validation vs held-out

Gap = validation − held-out (pp, same checkpoint, same operating point, Stage 08 recomputation). Rank correlations: {'Toronto3D': {'methods_spearman': 0.37912087912087916, 'methods_kendall': 0.25641025641025633, 'refiner_checkpoints_spearman': 0.3727421535833748, 'refiner_checkpoints_kendall': 0.27783862723621755, 'n_refiner_checkpoints': 75, 'note': 'checkpoint-level correlation is descriptive (checkpoints of one run are not independent)'}, 'ParisLille3D': {'methods_spearman': 0.8736263736263737, 'methods_kendall': 0.769230769230769, 'refiner_checkpoints_spearman': 0.14294661921708182, 'refiner_checkpoints_kendall': 0.09243697478991597, 'n_refiner_checkpoints': 75, 'note': 'checkpoint-level correlation is descriptive (checkpoints of one run are not independent)'}}. Validation and held-out scenes differ in distribution, so a gap is not by itself evidence of over-fitting.

**T17_generalization** — Validation vs held-out (validation_best, canonical op; gap = val − held-out, pp)

| dataset | method | val_mIoU_mean | heldout_mIoU_mean | gap_pp_mean | gap_pp_sd | val_rank | heldout_rank | rank_change | spearman_methods | kendall_methods |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto3D | DGCNN | 0.7554 | 0.6926 | 6.2818 | N/A | 11.0000 | 1.0000 | 10.0000 | 0.3791 | 0.2564 |
| Toronto3D | E0 | 0.7666 | 0.6805 | 8.6113 | N/A | 9.0000 | 11.0000 | -2.0000 | 0.3791 | 0.2564 |
| Toronto3D | E1 | 0.7728 | 0.6911 | 8.1757 | 0.3976 | 8.0000 | 9.0000 | -1.0000 | 0.3791 | 0.2564 |
| Toronto3D | E2 | 0.7788 | 0.6917 | 8.7137 | 0.0801 | 2.0000 | 8.0000 | -6.0000 | 0.3791 | 0.2564 |
| Toronto3D | E3_CPAR | 0.7785 | 0.6923 | 8.6211 | 0.0614 | 5.0000 | 6.0000 | -1.0000 | 0.3791 | 0.2564 |
| Toronto3D | E4_LG_CPAR | 0.7788 | 0.6925 | 8.6270 | 0.0574 | 3.0000 | 4.0000 | -1.0000 | 0.3791 | 0.2564 |
| Toronto3D | E4_Rule | 0.7785 | 0.6926 | 8.5863 | 0.0696 | 6.0000 | 2.0000 | 4.0000 | 0.3791 | 0.2564 |
| Toronto3D | E5_Dynamic | 0.7785 | 0.6926 | 8.5879 | 0.0426 | 7.0000 | 3.0000 | 4.0000 | 0.3791 | 0.2564 |
| Toronto3D | E6_Dynamic_LG | 0.7785 | 0.6924 | 8.6126 | 0.0786 | 4.0000 | 5.0000 | -1.0000 | 0.3791 | 0.2564 |
| Toronto3D | E6_Dynamic_Rule | 0.7791 | 0.6919 | 8.7165 | 0.0778 | 1.0000 | 7.0000 | -6.0000 | 0.3791 | 0.2564 |
| Toronto3D | KPConv | 0.7292 | 0.6735 | 5.5708 | N/A | 13.0000 | 12.0000 | 1.0000 | 0.3791 | 0.2564 |
| Toronto3D | PointNet2_MSG | 0.7621 | 0.6698 | 9.2306 | N/A | 10.0000 | 13.0000 | -3.0000 | 0.3791 | 0.2564 |
| Toronto3D | RandLANet | 0.7501 | 0.6843 | 6.5818 | N/A | 12.0000 | 10.0000 | 2.0000 | 0.3791 | 0.2564 |
| ParisLille3D | DGCNN | 0.7915 | 0.7150 | 7.6489 | N/A | 13.0000 | 12.0000 | 1.0000 | 0.8736 | 0.7692 |
| ParisLille3D | E0 | 0.9054 | 0.8004 | 10.5019 | N/A | 9.0000 | 9.0000 | 0.0000 | 0.8736 | 0.7692 |
| ParisLille3D | E1 | 0.9133 | 0.8123 | 10.1003 | 0.2442 | 3.0000 | 8.0000 | -5.0000 | 0.8736 | 0.7692 |
| ParisLille3D | E2 | 0.9129 | 0.8139 | 9.8955 | 0.4374 | 7.0000 | 6.0000 | 1.0000 | 0.8736 | 0.7692 |
| ParisLille3D | E3_CPAR | 0.9134 | 0.8150 | 9.8348 | 0.2004 | 2.0000 | 3.0000 | -1.0000 | 0.8736 | 0.7692 |
| ParisLille3D | E4_LG_CPAR | 0.9137 | 0.8160 | 9.7662 | 0.0242 | 1.0000 | 1.0000 | 0.0000 | 0.8736 | 0.7692 |
| ParisLille3D | E4_Rule | 0.9132 | 0.8150 | 9.8235 | 0.1957 | 4.0000 | 4.0000 | 0.0000 | 0.8736 | 0.7692 |
| ParisLille3D | E5_Dynamic | 0.9128 | 0.8135 | 9.9234 | 0.1928 | 8.0000 | 7.0000 | 1.0000 | 0.8736 | 0.7692 |
| ParisLille3D | E6_Dynamic_LG | 0.9130 | 0.8142 | 9.8805 | 0.2361 | 5.0000 | 5.0000 | 0.0000 | 0.8736 | 0.7692 |
| ParisLille3D | E6_Dynamic_Rule | 0.9130 | 0.8156 | 9.7357 | 0.0986 | 6.0000 | 2.0000 | 4.0000 | 0.8736 | 0.7692 |
| ParisLille3D | KPConv | 0.8229 | 0.7054 | 11.7534 | N/A | 12.0000 | 13.0000 | -1.0000 | 0.8736 | 0.7692 |
| ParisLille3D | PointNet2_MSG | 0.8990 | 0.7845 | 11.4517 | N/A | 10.0000 | 10.0000 | 0.0000 | 0.8736 | 0.7692 |
| ParisLille3D | RandLANet | 0.8567 | 0.7351 | 12.1605 | N/A | 11.0000 | 11.0000 | 0.0000 | 0.8736 | 0.7692 |

