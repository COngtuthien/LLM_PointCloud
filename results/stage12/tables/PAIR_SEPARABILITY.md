**Descriptor separability of the two candidates (AUROC)**

| dataset | split | Top-1 | Top-2 | seeds | voxels (mean) | share needing a switch (%) | best geometric AUROC | geometric descriptor (first seed) | best semantic AUROC | semantic descriptor (first seed) | backbone_margin (inverted) AUROC | LG-CPAR Full score AUROC | w/o LLM Prior score AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | held-out | Ground | Natural | 3 | 35105.3 | 51.335 | 0.714 | col2_z_above_min | 0.636 | s16_support_top1 | 0.649 | 0.637 | 0.621 |
| Paris-Lille-3D | held-out | Ground | Building | 3 | 27128.3 | 23.039 | 0.637 | g16_z_above_min | 0.665 | s16_support_top1 | 0.704 | 0.771 | 0.756 |
| Paris-Lille-3D | held-out | Building | Barrier | 3 | 23967 | 5.632 | 0.929 | col2_z_below_max | 0.836 | s32_support_top2 | 0.760 | 0.691 | 0.611 |
| Paris-Lille-3D | held-out | Natural | Ground | 3 | 20269.3 | 17.478 | 0.730 | col2_z_below_max | 0.674 | s16_agree_top2 | 0.569 | 0.693 | 0.713 |
| Paris-Lille-3D | held-out | Building | Ground | 3 | 17749 | 20.291 | 0.758 | g32_z_above_min | 0.677 | s16_support_top1 | 0.737 | 0.791 | 0.799 |
| Paris-Lille-3D | held-out | Barrier | Building | 1 | 12943 | 73.685 | 0.935 | col2_z_below_max | 0.775 | s16_meanprob_Natural | 0.653 | 0.675 | 0.744 |
| Paris-Lille-3D | held-out | Building | Natural | 2 | 11987.5 | 10.146 | 0.774 | g32_log_mean_dist | 0.821 | s16_meanprob_Pole | 0.507 | 0.556 | 0.515 |
| Paris-Lille-3D | validation | Natural | Barrier | 3 | 34391 | 7.299 | 0.592 | g32_omnivariance | 0.784 | s32_agree_top2 | 0.707 | 0.797 | 0.794 |
| Paris-Lille-3D | validation | Ground | Building | 3 | 18708.3 | 35.781 | 0.729 | col5_z_above_min | 0.666 | s16_meanprob_Natural | 0.577 | 0.678 | 0.682 |
| Paris-Lille-3D | validation | Barrier | Natural | 3 | 17505 | 44.079 | 0.675 | col2_z_above_min | 0.785 | s16_support_top1 | 0.749 | 0.750 | 0.741 |
| Paris-Lille-3D | validation | Building | Barrier | 2 | 17028 | 39.581 | 0.747 | g16_log_ext3 | 0.810 | s32_support_top2 | 0.728 | 0.504 | 0.491 |
| Paris-Lille-3D | validation | Building | Ground | 3 | 13264.3 | 19.094 | 0.735 | g32_z_above_min | 0.733 | s16_support_top1 | 0.760 | 0.806 | 0.796 |
| Paris-Lille-3D | validation | Barrier | Building | 2 | 12778 | 12.078 | 0.804 | g32_log_ext1 | 0.867 | s16_meanprob_Natural | 0.636 | 0.682 | 0.626 |
| Paris-Lille-3D | validation | Building | Natural | 2 | 11264 | 10.930 | 0.759 | col2_z_below_max | 0.798 | s32_meanprob_Pole | 0.667 | 0.764 | 0.737 |
| Toronto-3D | held-out | Road | Road_marking | 3 | 36127.7 | 14.962 | 0.676 | g16_verticality | 0.649 | s16_support_top2 | 0.547 | 0.621 | 0.598 |
| Toronto-3D | held-out | Natural | Building | 3 | 33287.3 | 21.465 | 0.789 | g32_scattering | 0.763 | s32_support_top2 | 0.637 | 0.862 | 0.851 |
| Toronto-3D | held-out | Road_marking | Road | 1 | 20034 | 75.412 | 0.624 | col2_log_count | 0.612 | s16_meanprob_Pole | 0.526 | 0.627 | 0.626 |
| Toronto-3D | held-out | Building | Natural | 3 | 14901.7 | 45.805 | 0.759 | g32_curvature_change | 0.787 | s32_agree_top1 | 0.629 | 0.830 | 0.834 |
| Toronto-3D | held-out | Road | Car | 2 | 11294.5 | 10.795 | 0.708 | g32_z_above_min | 0.681 | s32_agree_top2 | 0.585 | 0.478 | 0.446 |
| Toronto-3D | held-out | Fence | Building | 1 | 7910 | 82.642 | 0.709 | col5_z_above_min | 0.819 | s32_meanprob_Car | 0.536 | 0.767 | 0.785 |
| Toronto-3D | held-out | Building | Fence | 3 | 7689.7 | 17.437 | 0.657 | col5_z_above_min | 0.779 | s32_support_top1 | 0.534 | 0.634 | 0.578 |
| Toronto-3D | held-out | Road | Building | 1 | 6664 | 37.305 | 0.590 | g32_log_ext3 | 0.624 | s16_support_top2 | 0.546 | 0.590 | 0.652 |
| Toronto-3D | held-out | Car | Road | 1 | 6143 | 79.798 | 0.703 | g16_z_above_min | 0.567 | s32_meanprob_Road_marking | 0.560 | 0.518 | 0.551 |
| Toronto-3D | validation | Road | Road_marking | 3 | 15843.3 | 11.533 | 0.622 | g32_log_ext3 | 0.670 | s16_meanprob_Building | 0.472 | 0.643 | 0.657 |
| Toronto-3D | validation | Natural | Building | 3 | 14104 | 23.606 | 0.745 | col5_z_above_min | 0.768 | s32_agree_top1 | 0.566 | 0.840 | 0.841 |
| Toronto-3D | validation | Road_marking | Road | 1 | 7277 | 83.675 | 0.677 | col2_z_below_max | 0.692 | s16_meanprob_Car | 0.426 | 0.665 | 0.670 |
| Toronto-3D | validation | Building | Natural | 3 | 7004.7 | 50.813 | 0.721 | col5_z_above_min | 0.722 | s32_meanprob_Pole | 0.593 | 0.784 | 0.764 |
| Toronto-3D | validation | Road | Car | 2 | 6501 | 4.434 | 0.881 | g32_verticality | 0.706 | s32_meanprob_Utility_line | 0.563 | 0.525 | 0.513 |
| Toronto-3D | validation | Fence | Building | 1 | 4669 | 61.791 | 0.802 | col2_z_below_max | 0.711 | s32_support_top1 | 0.553 | 0.592 | 0.543 |
| Toronto-3D | validation | Building | Fence | 3 | 4196.3 | 36.483 | 0.767 | col2_z_below_max | 0.723 | s32_agree_top2 | 0.518 | 0.668 | 0.709 |
| Toronto-3D | validation | Car | Road | 1 | 3270 | 90.734 | 0.872 | g32_curvature_change | 0.808 | s32_meanprob_Road_marking | 0.621 | 0.359 | 0.485 |
| Toronto-3D | validation | Road | Building | 1 | 2755 | 56.334 | 0.772 | g16_z_below_max | 0.776 | s16_meanprob_Natural | 0.515 | 0.695 | 0.675 |
