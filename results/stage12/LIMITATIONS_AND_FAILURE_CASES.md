# Limitations and failure cases

- Three seeds only
- one backbone family
- one held-out scene per dataset, already examined in earlier stages
- one shuffled permutation
- E1 exists only on the seed-42 backbone
- points are spatially correlated, so the tile bootstrap is conditional on the trained models

## Failure sources

Coverage: Toronto-3D 99.39 %; Paris-Lille-3D 99.61 %. Toronto-3D: 11.7 % of the backbone errors lie outside Top-2, and 3.93 pp mIoU remain up to the voxel oracle inside the gate; Paris-Lille-3D: 24.9 % of the backbone errors lie outside Top-2, and 6.59 pp mIoU remain up to the voxel oracle inside the gate.

Largest net losses, raw points per seed: Toronto-3D: Road→Road_marking -38,887, Road→Car -5,391, Natural→Car -1,083; Paris-Lille-3D: Natural→Pole -5,273, Natural→Ground -4,061, Building→Natural -2,269.

Full over E0: Toronto-3D ΔmIoU +1.00 / ΔOA -0.28 pp; Paris-Lille-3D ΔmIoU +2.25 / ΔOA +0.09 pp. mIoU weights every class equally, OA weights points, so gains on rare classes can cost many points of large classes.

## Pairs that descriptors do not separate

Best single-descriptor AUROC inside the gate, held-out (0.5 = no separation).

| dataset | split | Top-1 | Top-2 | seeds | voxels (mean) | share needing a switch (%) | best geometric AUROC | geometric descriptor (first seed) | best semantic AUROC | semantic descriptor (first seed) | backbone_margin (inverted) AUROC | LG-CPAR Full score AUROC | w/o LLM Prior score AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | held-out | Ground | Natural | 3 | 35105.3 | 51.335 | 0.714 | col2_z_above_min | 0.636 | s16_support_top1 | 0.649 | 0.637 | 0.621 |
| Paris-Lille-3D | held-out | Ground | Building | 3 | 27128.3 | 23.039 | 0.637 | g16_z_above_min | 0.665 | s16_support_top1 | 0.704 | 0.771 | 0.756 |
| Paris-Lille-3D | held-out | Building | Barrier | 3 | 23967 | 5.632 | 0.929 | col2_z_below_max | 0.836 | s32_support_top2 | 0.760 | 0.691 | 0.611 |
| Paris-Lille-3D | held-out | Natural | Ground | 3 | 20269.3 | 17.478 | 0.730 | col2_z_below_max | 0.674 | s16_agree_top2 | 0.569 | 0.693 | 0.713 |
| Paris-Lille-3D | held-out | Building | Ground | 3 | 17749 | 20.291 | 0.758 | g32_z_above_min | 0.677 | s16_support_top1 | 0.737 | 0.791 | 0.799 |
| Paris-Lille-3D | held-out | Barrier | Building | 1 | 12943 | 73.685 | 0.935 | col2_z_below_max | 0.775 | s16_meanprob_Natural | 0.653 | 0.675 | 0.744 |
| Paris-Lille-3D | held-out | Building | Natural | 2 | 11987.5 | 10.146 | 0.774 | g32_log_mean_dist | 0.821 | s16_meanprob_Pole | 0.507 | 0.556 | 0.515 |
| Toronto-3D | held-out | Road | Road_marking | 3 | 36127.7 | 14.962 | 0.676 | g16_verticality | 0.649 | s16_support_top2 | 0.547 | 0.621 | 0.598 |
| Toronto-3D | held-out | Natural | Building | 3 | 33287.3 | 21.465 | 0.789 | g32_scattering | 0.763 | s32_support_top2 | 0.637 | 0.862 | 0.851 |
| Toronto-3D | held-out | Road_marking | Road | 1 | 20034 | 75.412 | 0.624 | col2_log_count | 0.612 | s16_meanprob_Pole | 0.526 | 0.627 | 0.626 |
| Toronto-3D | held-out | Building | Natural | 3 | 14901.7 | 45.805 | 0.759 | g32_curvature_change | 0.787 | s32_agree_top1 | 0.629 | 0.830 | 0.834 |
| Toronto-3D | held-out | Road | Car | 2 | 11294.5 | 10.795 | 0.708 | g32_z_above_min | 0.681 | s32_agree_top2 | 0.585 | 0.478 | 0.446 |
| Toronto-3D | held-out | Fence | Building | 1 | 7910 | 82.642 | 0.709 | col5_z_above_min | 0.819 | s32_meanprob_Car | 0.536 | 0.767 | 0.785 |
| Toronto-3D | held-out | Building | Fence | 3 | 7689.7 | 17.437 | 0.657 | col5_z_above_min | 0.779 | s32_support_top1 | 0.534 | 0.634 | 0.578 |
| Toronto-3D | held-out | Road | Building | 1 | 6664 | 37.305 | 0.590 | g32_log_ext3 | 0.624 | s16_support_top2 | 0.546 | 0.590 | 0.652 |
| Toronto-3D | held-out | Car | Road | 1 | 6143 | 79.798 | 0.703 | g16_z_above_min | 0.567 | s32_meanprob_Road_marking | 0.560 | 0.518 | 0.551 |

## Qualitative cases (raw points per 25 m tile)

Tiles were chosen by fixed rules, including the worst regression and the largest uncorrectable area.

| dataset | case | corrected | introduced | label outside Top-2 | main switched pair |
|---|---|---|---|---|---|
| Toronto-3D | success | 1621 | 124.000 | 1275 | Building→Natural |
| Toronto-3D | regression | 12319 | 32066 | 8340 | Road→Road_marking |
| Toronto-3D | ambiguous | 7652 | 14096 | 1543 | Road→Road_marking |
| Toronto-3D | failure | 412.000 | 666.000 | 12805 | Building→Road |
| Paris-Lille-3D | success | 4543 | 1856 | 6875 | Ground→Building |
| Paris-Lille-3D | regression | 9818 | 13073 | 16388 | Barrier→Building |
| Paris-Lille-3D | ambiguous | 15122 | 15271 | 15270 | Natural→Pole |
| Paris-Lille-3D | failure | 2083 | 1796 | 9394 | Barrier→Building |
