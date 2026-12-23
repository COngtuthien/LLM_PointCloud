# Stage 08 — best seeds

Table A is the prospective choice (best VALIDATION seed). Table B is an EXPLORATORY post-hoc maximum over held-out results and is not an unbiased estimate of prospectively selected performance.

**T08_tableA_validation_selected** — Table A — seed with the best validation mIoU (prospective choice)

| dataset | method | best_val_seed | epoch | val_mIoU | heldout_mIoU | heldout_OA | heldout_mAcc | heldout_macro_F1 |
|---|---|---|---|---|---|---|---|---|
| Toronto3D | PointNet2_MSG | 42 | 60 | 0.7621 | 0.6698 | 0.9400 | 0.7688 | 0.7434 |
| Toronto3D | DGCNN | 42 | 115 | 0.7554 | 0.6926 | 0.9465 | 0.7899 | 0.7605 |
| Toronto3D | RandLANet | 42 | 40 | 0.7501 | 0.6843 | 0.9511 | 0.7632 | 0.7411 |
| Toronto3D | KPConv | 42 | 46 | 0.7292 | 0.6735 | 0.9461 | 0.7409 | 0.7429 |
| Toronto3D | E0 | 42 | 60 | 0.7666 | 0.6805 | 0.9430 | 0.7787 | 0.7525 |
| Toronto3D | E1 | 42 | 1 | 0.7743 | 0.6908 | 0.9119 | 0.7918 | 0.7700 |
| Toronto3D | E2 | 123 | 17 | 0.7790 | 0.6925 | 0.9360 | 0.7842 | 0.7680 |
| Toronto3D | E3_CPAR | 42 | 21 | 0.7786 | 0.6924 | 0.9377 | 0.7834 | 0.7680 |
| Toronto3D | E4_Rule | 42 | 2 | 0.7786 | 0.6919 | 0.9347 | 0.7853 | 0.7676 |
| Toronto3D | E4_LG_CPAR | 42 | 9 | 0.7791 | 0.6927 | 0.9376 | 0.7838 | 0.7682 |
| Toronto3D | E5_Dynamic | 2027 | 33 | 0.7786 | 0.6932 | 0.9387 | 0.7838 | 0.7689 |
| Toronto3D | E6_Dynamic_Rule | 42 | 15 | 0.7795 | 0.6928 | 0.9364 | 0.7846 | 0.7684 |
| Toronto3D | E6_Dynamic_LG | 42 | 25 | 0.7788 | 0.6926 | 0.9376 | 0.7830 | 0.7677 |
| Toronto3D | E1_gated | 123 | 14 | 0.7781 | 0.6931 | 0.9350 | 0.7879 | 0.7701 |
| Toronto3D | E2_CrossFit | 42 | 1 | 0.7759 | 0.6934 | 0.9334 | 0.7890 | 0.7705 |
| ParisLille3D | PointNet2_MSG | 42 | 82 | 0.8990 | 0.7845 | 0.9829 | 0.9158 | 0.8640 |
| ParisLille3D | DGCNN | 42 | 100 | 0.7915 | 0.7150 | 0.9803 | 0.8808 | 0.8153 |
| ParisLille3D | RandLANet | 42 | 73 | 0.8567 | 0.7351 | 0.9803 | 0.8831 | 0.8257 |
| ParisLille3D | KPConv | 42 | 45 | 0.8229 | 0.7054 | 0.9581 | 0.8709 | 0.7931 |
| ParisLille3D | E0 | 42 | 82 | 0.9054 | 0.8004 | 0.9835 | 0.9246 | 0.8732 |
| ParisLille3D | E1 | 123 | 27 | 0.9136 | 0.8104 | 0.9842 | 0.9114 | 0.8795 |
| ParisLille3D | E2 | 123 | 12 | 0.9139 | 0.8108 | 0.9839 | 0.9045 | 0.8783 |
| ParisLille3D | E3_CPAR | 2027 | 3 | 0.9137 | 0.8159 | 0.9845 | 0.9108 | 0.8831 |
| ParisLille3D | E4_Rule | 2027 | 26 | 0.9132 | 0.8170 | 0.9845 | 0.9109 | 0.8836 |
| ParisLille3D | E4_LG_CPAR | 2027 | 22 | 0.9152 | 0.8178 | 0.9844 | 0.9073 | 0.8834 |
| ParisLille3D | E5_Dynamic | 2027 | 10 | 0.9135 | 0.8129 | 0.9841 | 0.9061 | 0.8800 |
| ParisLille3D | E6_Dynamic_Rule | 2027 | 50 | 0.9136 | 0.8162 | 0.9843 | 0.9051 | 0.8822 |
| ParisLille3D | E6_Dynamic_LG | 42 | 4 | 0.9132 | 0.8142 | 0.9842 | 0.9112 | 0.8806 |
| ParisLille3D | E1_gated | 123 | 27 | 0.9139 | 0.8128 | 0.9843 | 0.9143 | 0.8811 |
| ParisLille3D | E2_CrossFit | 42 | 21 | 0.9123 | 0.8202 | 0.9847 | 0.9099 | 0.8860 |


**T09_tableB_best_heldout_seed** — Table B — highest observed held-out seed among validation_best (EXPLORATORY)

| dataset | method | best_heldout_seed | epoch | heldout_mIoU | heldout_OA | heldout_mAcc | heldout_macro_F1 | val_mIoU | label |
|---|---|---|---|---|---|---|---|---|---|
| Toronto3D | PointNet2_MSG | 42 | 60 | 0.6698 | 0.9400 | 0.7688 | 0.7434 | 0.7621 | EXPLORATORY (post-hoc held-out maximum) |
| Toronto3D | DGCNN | 42 | 115 | 0.6926 | 0.9465 | 0.7899 | 0.7605 | 0.7554 | EXPLORATORY (post-hoc held-out maximum) |
| Toronto3D | RandLANet | 42 | 40 | 0.6843 | 0.9511 | 0.7632 | 0.7411 | 0.7501 | EXPLORATORY (post-hoc held-out maximum) |
| Toronto3D | KPConv | 42 | 46 | 0.6735 | 0.9461 | 0.7409 | 0.7429 | 0.7292 | EXPLORATORY (post-hoc held-out maximum) |
| Toronto3D | E0 | 42 | 60 | 0.6805 | 0.9430 | 0.7787 | 0.7525 | 0.7666 | EXPLORATORY (post-hoc held-out maximum) |
| Toronto3D | E1 | 2027 | 4 | 0.6943 | 0.9108 | 0.7987 | 0.7759 | 0.7715 | EXPLORATORY (post-hoc held-out maximum) |
| Toronto3D | E2 | 123 | 17 | 0.6925 | 0.9360 | 0.7842 | 0.7680 | 0.7790 | EXPLORATORY (post-hoc held-out maximum) |
| Toronto3D | E3_CPAR | 123 | 5 | 0.6928 | 0.9350 | 0.7869 | 0.7694 | 0.7785 | EXPLORATORY (post-hoc held-out maximum) |
| Toronto3D | E4_Rule | 123 | 5 | 0.6932 | 0.9341 | 0.7884 | 0.7699 | 0.7785 | EXPLORATORY (post-hoc held-out maximum) |
| Toronto3D | E4_LG_CPAR | 123 | 5 | 0.6933 | 0.9348 | 0.7875 | 0.7698 | 0.7789 | EXPLORATORY (post-hoc held-out maximum) |
| Toronto3D | E5_Dynamic | 2027 | 33 | 0.6932 | 0.9387 | 0.7838 | 0.7689 | 0.7786 | EXPLORATORY (post-hoc held-out maximum) |
| Toronto3D | E6_Dynamic_Rule | 42 | 15 | 0.6928 | 0.9364 | 0.7846 | 0.7684 | 0.7795 | EXPLORATORY (post-hoc held-out maximum) |
| Toronto3D | E6_Dynamic_LG | 2027 | 3 | 0.6930 | 0.9363 | 0.7868 | 0.7697 | 0.7783 | EXPLORATORY (post-hoc held-out maximum) |
| Toronto3D | E1_gated | 2027 | 4 | 0.6932 | 0.9354 | 0.7895 | 0.7703 | 0.7778 | EXPLORATORY (post-hoc held-out maximum) |
| Toronto3D | E2_CrossFit | 42 | 1 | 0.6934 | 0.9334 | 0.7890 | 0.7705 | 0.7759 | EXPLORATORY (post-hoc held-out maximum) |
| ParisLille3D | PointNet2_MSG | 42 | 82 | 0.7845 | 0.9829 | 0.9158 | 0.8640 | 0.8990 | EXPLORATORY (post-hoc held-out maximum) |
| ParisLille3D | DGCNN | 42 | 100 | 0.7150 | 0.9803 | 0.8808 | 0.8153 | 0.7915 | EXPLORATORY (post-hoc held-out maximum) |
| ParisLille3D | RandLANet | 42 | 73 | 0.7351 | 0.9803 | 0.8831 | 0.8257 | 0.8567 | EXPLORATORY (post-hoc held-out maximum) |
| ParisLille3D | KPConv | 42 | 45 | 0.7054 | 0.9581 | 0.8709 | 0.7931 | 0.8229 | EXPLORATORY (post-hoc held-out maximum) |
| ParisLille3D | E0 | 42 | 82 | 0.8004 | 0.9835 | 0.9246 | 0.8732 | 0.9054 | EXPLORATORY (post-hoc held-out maximum) |
| ParisLille3D | E1 | 2027 | 6 | 0.8146 | 0.9845 | 0.9088 | 0.8814 | 0.9130 | EXPLORATORY (post-hoc held-out maximum) |
| ParisLille3D | E2 | 2027 | 27 | 0.8188 | 0.9843 | 0.9107 | 0.8843 | 0.9132 | EXPLORATORY (post-hoc held-out maximum) |
| ParisLille3D | E3_CPAR | 123 | 12 | 0.8164 | 0.9843 | 0.9093 | 0.8827 | 0.9131 | EXPLORATORY (post-hoc held-out maximum) |
| ParisLille3D | E4_Rule | 2027 | 26 | 0.8170 | 0.9845 | 0.9109 | 0.8836 | 0.9132 | EXPLORATORY (post-hoc held-out maximum) |
| ParisLille3D | E4_LG_CPAR | 2027 | 22 | 0.8178 | 0.9844 | 0.9073 | 0.8834 | 0.9152 | EXPLORATORY (post-hoc held-out maximum) |
| ParisLille3D | E5_Dynamic | 42 | 22 | 0.8154 | 0.9841 | 0.9093 | 0.8814 | 0.9125 | EXPLORATORY (post-hoc held-out maximum) |
| ParisLille3D | E6_Dynamic_Rule | 123 | 34 | 0.8165 | 0.9844 | 0.9063 | 0.8831 | 0.9128 | EXPLORATORY (post-hoc held-out maximum) |
| ParisLille3D | E6_Dynamic_LG | 123 | 32 | 0.8168 | 0.9844 | 0.9069 | 0.8831 | 0.9132 | EXPLORATORY (post-hoc held-out maximum) |
| ParisLille3D | E1_gated | 2027 | 6 | 0.8171 | 0.9846 | 0.9119 | 0.8831 | 0.9136 | EXPLORATORY (post-hoc held-out maximum) |
| ParisLille3D | E2_CrossFit | 42 | 21 | 0.8202 | 0.9847 | 0.9099 | 0.8860 | 0.9123 | EXPLORATORY (post-hoc held-out maximum) |

