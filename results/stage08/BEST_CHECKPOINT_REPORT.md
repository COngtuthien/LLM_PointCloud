# Stage 08 — best checkpoints (EXPLORATORY)

Maxima over every eligible trained checkpoint (initial snapshots excluded). OA / F1 always belong to the same checkpoint as the ranked metric; metric-specific maxima are separate tables.

**T10_tableC_best_heldout_checkpoint** — Table C — highest observed held-out checkpoint (EXPLORATORY)

| dataset | method | checkpoint_id | seed | epoch | category | heldout_mIoU | heldout_OA | heldout_mAcc | heldout_macro_F1 | val_mIoU | hist_val_mIoU | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto3D | PointNet2_MSG | PointNet2_MSG|Toronto3D|s42|last | 42 | 80 | final | 0.6725 | 0.9367 | 0.7650 | 0.7502 | 0.7438 | N/A | EXPLORATORY |
| Toronto3D | DGCNN | DGCNN|Toronto3D|s42|last | 42 | 117 | final | 0.6940 | 0.9485 | 0.7711 | 0.7612 | 0.7476 | N/A | EXPLORATORY |
| Toronto3D | RandLANet | RandLANet|Toronto3D|s42|last | 42 | 60 | final | 0.6880 | 0.9520 | 0.7460 | 0.7462 | 0.7353 | N/A | EXPLORATORY |
| Toronto3D | KPConv | KPConv|Toronto3D|s42|best | 42 | 46 | validation_best | 0.6735 | 0.9461 | 0.7409 | 0.7429 | 0.7292 | 0.7292 | EXPLORATORY |
| Toronto3D | E0 | E0|Toronto3D|s42|best.pth(R2) | 42 | 60 | validation_best | 0.6805 | 0.9430 | 0.7787 | 0.7525 | 0.7666 | N/A | EXPLORATORY |
| Toronto3D | E1 | E1|Toronto3D|s2027|best | 2027 | 4 | validation_best | 0.6943 | 0.9108 | 0.7987 | 0.7759 | 0.7715 | 0.7715 | EXPLORATORY |
| Toronto3D | E2 | E2|Toronto3D|s123|best | 123 | 17 | validation_best | 0.6925 | 0.9360 | 0.7842 | 0.7680 | 0.7790 | 0.7790 | EXPLORATORY |
| Toronto3D | E3_CPAR | E3_CPAR|Toronto3D|s123|best | 123 | 5 | validation_best | 0.6928 | 0.9350 | 0.7869 | 0.7694 | 0.7785 | 0.7785 | EXPLORATORY |
| Toronto3D | E4_Rule | E4_Rule|Toronto3D|s123|best | 123 | 5 | validation_best | 0.6932 | 0.9341 | 0.7884 | 0.7699 | 0.7785 | 0.7785 | EXPLORATORY |
| Toronto3D | E4_LG_CPAR | E4_LG_CPAR|Toronto3D|s123|best | 123 | 5 | validation_best | 0.6933 | 0.9348 | 0.7875 | 0.7698 | 0.7789 | 0.7789 | EXPLORATORY |
| Toronto3D | E5_Dynamic | E5_Dynamic|Toronto3D|s2027|best | 2027 | 33 | validation_best | 0.6932 | 0.9387 | 0.7838 | 0.7689 | 0.7786 | 0.7786 | EXPLORATORY |
| Toronto3D | E6_Dynamic_Rule | E6_Dynamic_Rule|Toronto3D|s42|epoch050 | 42 | 50 | epoch_050 | 0.6928 | 0.9386 | 0.7827 | 0.7680 | 0.7782 | 0.7782 | EXPLORATORY |
| Toronto3D | E6_Dynamic_LG | E6_Dynamic_LG|Toronto3D|s2027|best | 2027 | 3 | validation_best | 0.6930 | 0.9363 | 0.7868 | 0.7697 | 0.7783 | 0.7783 | EXPLORATORY |
| Toronto3D | E1_gated | E1|Toronto3D|s2027|best | 2027 | 4 | validation_best | 0.6932 | 0.9354 | 0.7895 | 0.7703 | 0.7778 | 0.7715 | EXPLORATORY |
| Toronto3D | E2_CrossFit | E2_CrossFit|Toronto3D|s42|best | 42 | 1 | validation_best | 0.6934 | 0.9334 | 0.7890 | 0.7705 | 0.7759 | 0.7759 | EXPLORATORY |
| ParisLille3D | PointNet2_MSG | PointNet2_MSG|ParisLille3D|s42|best | 42 | 82 | validation_best | 0.7845 | 0.9829 | 0.9158 | 0.8640 | 0.8990 | 0.8990 | EXPLORATORY |
| ParisLille3D | DGCNN | DGCNN|ParisLille3D|s42|best | 42 | 100 | validation_best | 0.7150 | 0.9803 | 0.8808 | 0.8153 | 0.7915 | 0.7915 | EXPLORATORY |
| ParisLille3D | RandLANet | RandLANet|ParisLille3D|s42|last | 42 | 93 | final | 0.7381 | 0.9807 | 0.8845 | 0.8280 | 0.8552 | N/A | EXPLORATORY |
| ParisLille3D | KPConv | KPConv|ParisLille3D|s42|best | 42 | 45 | validation_best | 0.7054 | 0.9581 | 0.8709 | 0.7931 | 0.8229 | 0.8229 | EXPLORATORY |
| ParisLille3D | E0 | E0|ParisLille3D|s42|best.pth(R2) | 42 | 82 | validation_best | 0.8004 | 0.9835 | 0.9246 | 0.8732 | 0.9054 | N/A | EXPLORATORY |
| ParisLille3D | E1 | E1|ParisLille3D|s2027|best | 2027 | 6 | validation_best | 0.8146 | 0.9845 | 0.9088 | 0.8814 | 0.9130 | 0.9130 | EXPLORATORY |
| ParisLille3D | E2 | E2|ParisLille3D|s2027|last | 2027 | 50 | final | 0.8198 | 0.9846 | 0.9101 | 0.8858 | 0.9113 | 0.9113 | EXPLORATORY |
| ParisLille3D | E3_CPAR | E3_CPAR|ParisLille3D|s123|last | 123 | 50 | final | 0.8199 | 0.9847 | 0.9054 | 0.8856 | 0.9110 | 0.9110 | EXPLORATORY |
| ParisLille3D | E4_Rule | E4_Rule|ParisLille3D|s2027|last | 2027 | 50 | final | 0.8191 | 0.9846 | 0.9095 | 0.8852 | 0.9118 | 0.9118 | EXPLORATORY |
| ParisLille3D | E4_LG_CPAR | E4_LG_CPAR|ParisLille3D|s2027|best | 2027 | 22 | validation_best | 0.8178 | 0.9844 | 0.9073 | 0.8834 | 0.9152 | 0.9152 | EXPLORATORY |
| ParisLille3D | E5_Dynamic | E5_Dynamic|ParisLille3D|s42|best | 42 | 22 | validation_best | 0.8154 | 0.9841 | 0.9093 | 0.8814 | 0.9125 | 0.9125 | EXPLORATORY |
| ParisLille3D | E6_Dynamic_Rule | E6_Dynamic_Rule|ParisLille3D|s123|epoch050 | 123 | 50 | epoch_050 | 0.8175 | 0.9844 | 0.9067 | 0.8837 | 0.9120 | 0.9120 | EXPLORATORY |
| ParisLille3D | E6_Dynamic_LG | E6_Dynamic_LG|ParisLille3D|s123|epoch050 | 123 | 50 | epoch_050 | 0.8178 | 0.9845 | 0.9045 | 0.8837 | 0.9118 | 0.9118 | EXPLORATORY |
| ParisLille3D | E1_gated | E1|ParisLille3D|s2027|best | 2027 | 6 | validation_best | 0.8171 | 0.9846 | 0.9119 | 0.8831 | 0.9136 | 0.9130 | EXPLORATORY |
| ParisLille3D | E2_CrossFit | E2_CrossFit|ParisLille3D|s42|best | 42 | 21 | validation_best | 0.8202 | 0.9847 | 0.9099 | 0.8860 | 0.9123 | 0.9123 | EXPLORATORY |


**T10b_best_OA_checkpoint** — Highest held-out OA (EXPLORATORY)

| dataset | method | checkpoint_id | seed | epoch | category | heldout_OA | heldout_mIoU | label |
|---|---|---|---|---|---|---|---|---|
| Toronto3D | PointNet2_MSG | PointNet2_MSG|Toronto3D|s42|best | 42 | 60 | validation_best | 0.9400 | 0.6698 | EXPLORATORY |
| Toronto3D | DGCNN | DGCNN|Toronto3D|s42|last | 42 | 117 | final | 0.9485 | 0.6940 | EXPLORATORY |
| Toronto3D | RandLANet | RandLANet|Toronto3D|s42|last | 42 | 60 | final | 0.9520 | 0.6880 | EXPLORATORY |
| Toronto3D | KPConv | KPConv|Toronto3D|s42|best | 42 | 46 | validation_best | 0.9461 | 0.6735 | EXPLORATORY |
| Toronto3D | E0 | E0|Toronto3D|s42|best.pth(R2) | 42 | 60 | validation_best | 0.9430 | 0.6805 | EXPLORATORY |
| Toronto3D | E1 | E1|Toronto3D|s42|best | 42 | 1 | validation_best | 0.9119 | 0.6908 | EXPLORATORY |
| Toronto3D | E2 | E2|Toronto3D|s42|last | 42 | 50 | final | 0.9395 | 0.6920 | EXPLORATORY |
| Toronto3D | E3_CPAR | E3_CPAR|Toronto3D|s42|last | 42 | 50 | final | 0.9397 | 0.6925 | EXPLORATORY |
| Toronto3D | E4_Rule | E4_Rule|Toronto3D|s2027|last | 2027 | 50 | final | 0.9387 | 0.6923 | EXPLORATORY |
| Toronto3D | E4_LG_CPAR | E4_LG_CPAR|Toronto3D|s42|last | 42 | 50 | final | 0.9390 | 0.6926 | EXPLORATORY |
| Toronto3D | E5_Dynamic | E5_Dynamic|Toronto3D|s2027|epoch050 | 2027 | 50 | epoch_050 | 0.9404 | 0.6921 | EXPLORATORY |
| Toronto3D | E6_Dynamic_Rule | E6_Dynamic_Rule|Toronto3D|s42|epoch050 | 42 | 50 | epoch_050 | 0.9386 | 0.6928 | EXPLORATORY |
| Toronto3D | E6_Dynamic_LG | E6_Dynamic_LG|Toronto3D|s123|epoch050 | 123 | 50 | epoch_050 | 0.9393 | 0.6915 | EXPLORATORY |
| Toronto3D | E1_gated | E1|Toronto3D|s42|last | 42 | 50 | final | 0.9376 | 0.6930 | EXPLORATORY |
| Toronto3D | E2_CrossFit | E2_CrossFit|Toronto3D|s42|final_budget | 42 | 50 | final_budget | 0.9420 | 0.6904 | EXPLORATORY |
| ParisLille3D | PointNet2_MSG | PointNet2_MSG|ParisLille3D|s42|best | 42 | 82 | validation_best | 0.9829 | 0.7845 | EXPLORATORY |
| ParisLille3D | DGCNN | DGCNN|ParisLille3D|s42|best | 42 | 100 | validation_best | 0.9803 | 0.7150 | EXPLORATORY |
| ParisLille3D | RandLANet | RandLANet|ParisLille3D|s42|last | 42 | 93 | final | 0.9807 | 0.7381 | EXPLORATORY |
| ParisLille3D | KPConv | KPConv|ParisLille3D|s42|last | 42 | 65 | final | 0.9649 | 0.6795 | EXPLORATORY |
| ParisLille3D | E0 | E0|ParisLille3D|s42|best.pth(R2) | 42 | 82 | validation_best | 0.9835 | 0.8004 | EXPLORATORY |
| ParisLille3D | E1 | E1|ParisLille3D|s2027|best | 2027 | 6 | validation_best | 0.9845 | 0.8146 | EXPLORATORY |
| ParisLille3D | E2 | E2|ParisLille3D|s2027|last | 2027 | 50 | final | 0.9846 | 0.8198 | EXPLORATORY |
| ParisLille3D | E3_CPAR | E3_CPAR|ParisLille3D|s123|last | 123 | 50 | final | 0.9847 | 0.8199 | EXPLORATORY |
| ParisLille3D | E4_Rule | E4_Rule|ParisLille3D|s2027|last | 2027 | 50 | final | 0.9846 | 0.8191 | EXPLORATORY |
| ParisLille3D | E4_LG_CPAR | E4_LG_CPAR|ParisLille3D|s2027|best | 2027 | 22 | validation_best | 0.9844 | 0.8178 | EXPLORATORY |
| ParisLille3D | E5_Dynamic | E5_Dynamic|ParisLille3D|s123|epoch050 | 123 | 50 | epoch_050 | 0.9843 | 0.8150 | EXPLORATORY |
| ParisLille3D | E6_Dynamic_Rule | E6_Dynamic_Rule|ParisLille3D|s123|epoch050 | 123 | 50 | epoch_050 | 0.9844 | 0.8175 | EXPLORATORY |
| ParisLille3D | E6_Dynamic_LG | E6_Dynamic_LG|ParisLille3D|s123|epoch050 | 123 | 50 | epoch_050 | 0.9845 | 0.8178 | EXPLORATORY |
| ParisLille3D | E1_gated | E1|ParisLille3D|s2027|best | 2027 | 6 | validation_best | 0.9846 | 0.8171 | EXPLORATORY |
| ParisLille3D | E2_CrossFit | E2_CrossFit|ParisLille3D|s42|final_budget | 42 | 50 | final_budget | 0.9847 | 0.8191 | EXPLORATORY |


**T10c_best_macroF1_checkpoint** — Highest held-out macro F1 (EXPLORATORY)

| dataset | method | checkpoint_id | seed | epoch | category | heldout_macro_F1 | heldout_mIoU | heldout_OA | label |
|---|---|---|---|---|---|---|---|---|---|
| Toronto3D | PointNet2_MSG | PointNet2_MSG|Toronto3D|s42|last | 42 | 80 | final | 0.7502 | 0.6725 | 0.9367 | EXPLORATORY |
| Toronto3D | DGCNN | DGCNN|Toronto3D|s42|last | 42 | 117 | final | 0.7612 | 0.6940 | 0.9485 | EXPLORATORY |
| Toronto3D | RandLANet | RandLANet|Toronto3D|s42|last | 42 | 60 | final | 0.7462 | 0.6880 | 0.9520 | EXPLORATORY |
| Toronto3D | KPConv | KPConv|Toronto3D|s42|best | 42 | 46 | validation_best | 0.7429 | 0.6735 | 0.9461 | EXPLORATORY |
| Toronto3D | E0 | E0|Toronto3D|s42|best.pth(R2) | 42 | 60 | validation_best | 0.7525 | 0.6805 | 0.9430 | EXPLORATORY |
| Toronto3D | E1 | E1|Toronto3D|s2027|best | 2027 | 4 | validation_best | 0.7759 | 0.6943 | 0.9108 | EXPLORATORY |
| Toronto3D | E2 | E2|Toronto3D|s123|best | 123 | 17 | validation_best | 0.7680 | 0.6925 | 0.9360 | EXPLORATORY |
| Toronto3D | E3_CPAR | E3_CPAR|Toronto3D|s123|best | 123 | 5 | validation_best | 0.7694 | 0.6928 | 0.9350 | EXPLORATORY |
| Toronto3D | E4_Rule | E4_Rule|Toronto3D|s123|best | 123 | 5 | validation_best | 0.7699 | 0.6932 | 0.9341 | EXPLORATORY |
| Toronto3D | E4_LG_CPAR | E4_LG_CPAR|Toronto3D|s123|best | 123 | 5 | validation_best | 0.7698 | 0.6933 | 0.9348 | EXPLORATORY |
| Toronto3D | E5_Dynamic | E5_Dynamic|Toronto3D|s2027|best | 2027 | 33 | validation_best | 0.7689 | 0.6932 | 0.9387 | EXPLORATORY |
| Toronto3D | E6_Dynamic_Rule | E6_Dynamic_Rule|Toronto3D|s42|best | 42 | 15 | validation_best | 0.7684 | 0.6928 | 0.9364 | EXPLORATORY |
| Toronto3D | E6_Dynamic_LG | E6_Dynamic_LG|Toronto3D|s2027|best | 2027 | 3 | validation_best | 0.7697 | 0.6930 | 0.9363 | EXPLORATORY |
| Toronto3D | E1_gated | E1|Toronto3D|s2027|best | 2027 | 4 | validation_best | 0.7703 | 0.6932 | 0.9354 | EXPLORATORY |
| Toronto3D | E2_CrossFit | E2_CrossFit|Toronto3D|s42|best | 42 | 1 | validation_best | 0.7705 | 0.6934 | 0.9334 | EXPLORATORY |
| ParisLille3D | PointNet2_MSG | PointNet2_MSG|ParisLille3D|s42|best | 42 | 82 | validation_best | 0.8640 | 0.7845 | 0.9829 | EXPLORATORY |
| ParisLille3D | DGCNN | DGCNN|ParisLille3D|s42|best | 42 | 100 | validation_best | 0.8153 | 0.7150 | 0.9803 | EXPLORATORY |
| ParisLille3D | RandLANet | RandLANet|ParisLille3D|s42|last | 42 | 93 | final | 0.8280 | 0.7381 | 0.9807 | EXPLORATORY |
| ParisLille3D | KPConv | KPConv|ParisLille3D|s42|best | 42 | 45 | validation_best | 0.7931 | 0.7054 | 0.9581 | EXPLORATORY |
| ParisLille3D | E0 | E0|ParisLille3D|s42|best.pth(R2) | 42 | 82 | validation_best | 0.8732 | 0.8004 | 0.9835 | EXPLORATORY |
| ParisLille3D | E1 | E1|ParisLille3D|s2027|best | 2027 | 6 | validation_best | 0.8814 | 0.8146 | 0.9845 | EXPLORATORY |
| ParisLille3D | E2 | E2|ParisLille3D|s2027|last | 2027 | 50 | final | 0.8858 | 0.8198 | 0.9846 | EXPLORATORY |
| ParisLille3D | E3_CPAR | E3_CPAR|ParisLille3D|s123|last | 123 | 50 | final | 0.8856 | 0.8199 | 0.9847 | EXPLORATORY |
| ParisLille3D | E4_Rule | E4_Rule|ParisLille3D|s2027|last | 2027 | 50 | final | 0.8852 | 0.8191 | 0.9846 | EXPLORATORY |
| ParisLille3D | E4_LG_CPAR | E4_LG_CPAR|ParisLille3D|s2027|best | 2027 | 22 | validation_best | 0.8834 | 0.8178 | 0.9844 | EXPLORATORY |
| ParisLille3D | E5_Dynamic | E5_Dynamic|ParisLille3D|s42|best | 42 | 22 | validation_best | 0.8814 | 0.8154 | 0.9841 | EXPLORATORY |
| ParisLille3D | E6_Dynamic_Rule | E6_Dynamic_Rule|ParisLille3D|s123|epoch050 | 123 | 50 | epoch_050 | 0.8837 | 0.8175 | 0.9844 | EXPLORATORY |
| ParisLille3D | E6_Dynamic_LG | E6_Dynamic_LG|ParisLille3D|s123|epoch050 | 123 | 50 | epoch_050 | 0.8837 | 0.8178 | 0.9845 | EXPLORATORY |
| ParisLille3D | E1_gated | E1|ParisLille3D|s2027|best | 2027 | 6 | validation_best | 0.8831 | 0.8171 | 0.9846 | EXPLORATORY |
| ParisLille3D | E2_CrossFit | E2_CrossFit|ParisLille3D|s42|best | 42 | 21 | validation_best | 0.8860 | 0.8202 | 0.9847 | EXPLORATORY |


**T12b_checkpoint_epoch_detail** — Every trained checkpoint: epoch vs metrics

| dataset | method | seed | category | epoch | updates | val_mIoU | mIoU | OA |
|---|---|---|---|---|---|---|---|---|
| ParisLille3D | DGCNN | 42 | validation_best | 100 | 50000.0000 | 0.7915 | 0.7150 | 0.9803 |
| ParisLille3D | DGCNN | 42 | final | 100 | 50000.0000 | 0.7915 | 0.7150 | 0.9803 |
| ParisLille3D | E0 | 42 | validation_best | 82 | N/A | 0.9054 | 0.8004 | 0.9835 |
| ParisLille3D | E0_last | 42 | final | 100 | N/A | 0.9036 | 0.7966 | 0.9833 |
| ParisLille3D | E1 | 42 | validation_best | 42 | 21000.0000 | 0.9132 | 0.8118 | 0.9838 |
| ParisLille3D | E1 | 42 | final | 51 | 25500.0000 | 0.9108 | 0.8060 | 0.9835 |
| ParisLille3D | E1 | 123 | validation_best | 27 | 13500.0000 | 0.9136 | 0.8104 | 0.9842 |
| ParisLille3D | E1 | 123 | final | 50 | 25000.0000 | 0.9091 | 0.8098 | 0.9843 |
| ParisLille3D | E1 | 2027 | validation_best | 6 | 3000.0000 | 0.9130 | 0.8146 | 0.9845 |
| ParisLille3D | E1 | 2027 | final | 50 | 25000.0000 | 0.9100 | 0.8118 | 0.9840 |
| ParisLille3D | E1_gated | 42 | validation_best | 42 | 21000.0000 | 0.9136 | 0.8138 | 0.9840 |
| ParisLille3D | E1_gated | 42 | final | 51 | 25500.0000 | 0.9120 | 0.8111 | 0.9838 |
| ParisLille3D | E1_gated | 123 | validation_best | 27 | 13500.0000 | 0.9139 | 0.8128 | 0.9843 |
| ParisLille3D | E1_gated | 123 | final | 50 | 25000.0000 | 0.9097 | 0.8119 | 0.9844 |
| ParisLille3D | E1_gated | 2027 | validation_best | 6 | 3000.0000 | 0.9136 | 0.8171 | 0.9846 |
| ParisLille3D | E1_gated | 2027 | final | 50 | 25000.0000 | 0.9109 | 0.8144 | 0.9842 |
| ParisLille3D | E2 | 42 | validation_best | 22 | 11000.0000 | 0.9116 | 0.8122 | 0.9842 |
| ParisLille3D | E2 | 42 | final | 50 | 25000.0000 | 0.9108 | 0.8151 | 0.9844 |
| ParisLille3D | E2 | 123 | validation_best | 12 | 6000.0000 | 0.9139 | 0.8108 | 0.9839 |
| ParisLille3D | E2 | 123 | final | 50 | 25000.0000 | 0.9117 | 0.8127 | 0.9841 |
| ParisLille3D | E2 | 2027 | validation_best | 27 | 13500.0000 | 0.9132 | 0.8188 | 0.9843 |
| ParisLille3D | E2 | 2027 | final | 50 | 25000.0000 | 0.9113 | 0.8198 | 0.9846 |
| ParisLille3D | E2_CrossFit | 42 | validation_best | 21 | 10500.0000 | 0.9123 | 0.8202 | 0.9847 |
| ParisLille3D | E2_CrossFit | 42 | final_budget | 50 | 25000.0000 | 0.9110 | 0.8191 | 0.9847 |
| ParisLille3D | E2_CrossFit | 42 | final | 50 | 25000.0000 | 0.9110 | 0.8191 | 0.9847 |
| ParisLille3D | E3_CPAR | 42 | validation_best | 3 | 1500.0000 | 0.9134 | 0.8128 | 0.9842 |
| ParisLille3D | E3_CPAR | 42 | final | 50 | 25000.0000 | 0.9119 | 0.8100 | 0.9840 |
| ParisLille3D | E3_CPAR | 123 | validation_best | 12 | 6000.0000 | 0.9131 | 0.8164 | 0.9843 |
| ParisLille3D | E3_CPAR | 123 | final | 50 | 25000.0000 | 0.9110 | 0.8199 | 0.9847 |
| ParisLille3D | E3_CPAR | 2027 | validation_best | 3 | 1500.0000 | 0.9137 | 0.8159 | 0.9845 |
| ParisLille3D | E3_CPAR | 2027 | final | 50 | 25000.0000 | 0.9119 | 0.8144 | 0.9844 |
| ParisLille3D | E4_LG_CPAR | 42 | validation_best | 22 | 11000.0000 | 0.9130 | 0.8151 | 0.9840 |
| ParisLille3D | E4_LG_CPAR | 42 | final | 50 | 25000.0000 | 0.9115 | 0.8146 | 0.9840 |
| ParisLille3D | E4_LG_CPAR | 123 | validation_best | 45 | 22500.0000 | 0.9128 | 0.8152 | 0.9843 |
| ParisLille3D | E4_LG_CPAR | 123 | final | 50 | 25000.0000 | 0.9125 | 0.8138 | 0.9842 |
| ParisLille3D | E4_LG_CPAR | 2027 | validation_best | 22 | 11000.0000 | 0.9152 | 0.8178 | 0.9844 |
| ParisLille3D | E4_LG_CPAR | 2027 | final | 50 | 25000.0000 | 0.9127 | 0.8162 | 0.9843 |
| ParisLille3D | E4_Rule | 42 | validation_best | 3 | 1500.0000 | 0.9132 | 0.8148 | 0.9842 |
| ParisLille3D | E4_Rule | 42 | final | 50 | 25000.0000 | 0.9108 | 0.8139 | 0.9841 |
| ParisLille3D | E4_Rule | 123 | validation_best | 49 | 24500.0000 | 0.9132 | 0.8131 | 0.9842 |
| ParisLille3D | E4_Rule | 123 | final | 50 | 25000.0000 | 0.9124 | 0.8130 | 0.9841 |
| ParisLille3D | E4_Rule | 2027 | validation_best | 26 | 13000.0000 | 0.9132 | 0.8170 | 0.9845 |
| ParisLille3D | E4_Rule | 2027 | final | 50 | 25000.0000 | 0.9118 | 0.8191 | 0.9846 |
| ParisLille3D | E5_Dynamic | 42 | validation_best | 22 | 11000.0000 | 0.9125 | 0.8154 | 0.9841 |
| ParisLille3D | E5_Dynamic | 42 | best_within_50 | 22 | 11000.0000 | 0.9125 | 0.8154 | 0.9841 |
| ParisLille3D | E5_Dynamic | 42 | best_within_100 | 22 | 11000.0000 | 0.9125 | 0.8154 | 0.9841 |
| ParisLille3D | E5_Dynamic | 42 | epoch_050 | 50 | 25000.0000 | 0.9109 | 0.8151 | 0.9840 |
| ParisLille3D | E5_Dynamic | 42 | final | 50 | 25000.0000 | 0.9109 | 0.8151 | 0.9840 |
| ParisLille3D | E5_Dynamic | 123 | validation_best | 7 | 3500.0000 | 0.9123 | 0.8123 | 0.9841 |
| ParisLille3D | E5_Dynamic | 123 | best_within_50 | 7 | 3500.0000 | 0.9123 | 0.8123 | 0.9841 |
| ParisLille3D | E5_Dynamic | 123 | best_within_100 | 7 | 3500.0000 | 0.9123 | 0.8123 | 0.9841 |
| ParisLille3D | E5_Dynamic | 123 | epoch_050 | 50 | 25000.0000 | 0.9110 | 0.8150 | 0.9843 |
| ParisLille3D | E5_Dynamic | 123 | final | 50 | 25000.0000 | 0.9110 | 0.8150 | 0.9843 |
| ParisLille3D | E5_Dynamic | 2027 | validation_best | 10 | 5000.0000 | 0.9135 | 0.8129 | 0.9841 |
| ParisLille3D | E5_Dynamic | 2027 | best_within_50 | 10 | 5000.0000 | 0.9135 | 0.8129 | 0.9841 |
| ParisLille3D | E5_Dynamic | 2027 | best_within_100 | 10 | 5000.0000 | 0.9135 | 0.8129 | 0.9841 |
| ParisLille3D | E5_Dynamic | 2027 | epoch_050 | 50 | 25000.0000 | 0.9114 | 0.8133 | 0.9842 |
| ParisLille3D | E5_Dynamic | 2027 | final | 50 | 25000.0000 | 0.9114 | 0.8133 | 0.9842 |
| ParisLille3D | E6_Dynamic_LG | 42 | validation_best | 4 | 2000.0000 | 0.9132 | 0.8142 | 0.9842 |
| ParisLille3D | E6_Dynamic_LG | 42 | best_within_50 | 4 | 2000.0000 | 0.9132 | 0.8142 | 0.9842 |
| ParisLille3D | E6_Dynamic_LG | 42 | best_within_100 | 4 | 2000.0000 | 0.9132 | 0.8142 | 0.9842 |
| ParisLille3D | E6_Dynamic_LG | 42 | epoch_050 | 50 | 25000.0000 | 0.9106 | 0.8138 | 0.9840 |
| ParisLille3D | E6_Dynamic_LG | 42 | final | 50 | 25000.0000 | 0.9106 | 0.8138 | 0.9840 |
| ParisLille3D | E6_Dynamic_LG | 123 | validation_best | 32 | 16000.0000 | 0.9132 | 0.8168 | 0.9844 |
| ParisLille3D | E6_Dynamic_LG | 123 | best_within_50 | 32 | 16000.0000 | 0.9132 | 0.8168 | 0.9844 |
| ParisLille3D | E6_Dynamic_LG | 123 | best_within_100 | 32 | 16000.0000 | 0.9132 | 0.8168 | 0.9844 |
| ParisLille3D | E6_Dynamic_LG | 123 | epoch_050 | 50 | 25000.0000 | 0.9118 | 0.8178 | 0.9845 |
| ParisLille3D | E6_Dynamic_LG | 123 | final | 50 | 25000.0000 | 0.9118 | 0.8178 | 0.9845 |
| ParisLille3D | E6_Dynamic_LG | 2027 | validation_best | 1 | 500.0000 | 0.9125 | 0.8114 | 0.9842 |
| ParisLille3D | E6_Dynamic_LG | 2027 | best_within_50 | 1 | 500.0000 | 0.9125 | 0.8114 | 0.9842 |
| ParisLille3D | E6_Dynamic_LG | 2027 | best_within_100 | 1 | 500.0000 | 0.9125 | 0.8114 | 0.9842 |
| ParisLille3D | E6_Dynamic_LG | 2027 | epoch_050 | 50 | 25000.0000 | 0.9116 | 0.8138 | 0.9842 |
| ParisLille3D | E6_Dynamic_LG | 2027 | final | 50 | 25000.0000 | 0.9116 | 0.8138 | 0.9842 |
| ParisLille3D | E6_Dynamic_Rule | 42 | validation_best | 23 | 11500.0000 | 0.9124 | 0.8141 | 0.9842 |
| ParisLille3D | E6_Dynamic_Rule | 42 | best_within_50 | 23 | 11500.0000 | 0.9124 | 0.8141 | 0.9842 |
| ParisLille3D | E6_Dynamic_Rule | 42 | best_within_100 | 23 | 11500.0000 | 0.9124 | 0.8141 | 0.9842 |
| ParisLille3D | E6_Dynamic_Rule | 42 | epoch_050 | 50 | 25000.0000 | 0.9115 | 0.8147 | 0.9844 |
| ParisLille3D | E6_Dynamic_Rule | 42 | final | 50 | 25000.0000 | 0.9115 | 0.8147 | 0.9844 |
| ParisLille3D | E6_Dynamic_Rule | 123 | validation_best | 34 | 17000.0000 | 0.9128 | 0.8165 | 0.9844 |
| ParisLille3D | E6_Dynamic_Rule | 123 | best_within_50 | 34 | 17000.0000 | 0.9128 | 0.8165 | 0.9844 |
| ParisLille3D | E6_Dynamic_Rule | 123 | best_within_100 | 34 | 17000.0000 | 0.9128 | 0.8165 | 0.9844 |
| ParisLille3D | E6_Dynamic_Rule | 123 | epoch_050 | 50 | 25000.0000 | 0.9120 | 0.8175 | 0.9844 |
| ParisLille3D | E6_Dynamic_Rule | 123 | final | 50 | 25000.0000 | 0.9120 | 0.8175 | 0.9844 |
| ParisLille3D | E6_Dynamic_Rule | 2027 | validation_best | 50 | 25000.0000 | 0.9136 | 0.8162 | 0.9843 |
| ParisLille3D | E6_Dynamic_Rule | 2027 | best_within_50 | 50 | 25000.0000 | 0.9136 | 0.8162 | 0.9843 |
| ParisLille3D | E6_Dynamic_Rule | 2027 | best_within_100 | 50 | 25000.0000 | 0.9136 | 0.8162 | 0.9843 |
| ParisLille3D | E6_Dynamic_Rule | 2027 | epoch_050 | 50 | 25000.0000 | 0.9136 | 0.8162 | 0.9843 |
| ParisLille3D | E6_Dynamic_Rule | 2027 | final | 61 | 30500.0000 | 0.9126 | 0.8156 | 0.9843 |
| ParisLille3D | KPConv | 42 | validation_best | 45 | 22500.0000 | 0.8229 | 0.7054 | 0.9581 |
| ParisLille3D | KPConv | 42 | final | 65 | 32500.0000 | 0.7940 | 0.6795 | 0.9649 |
| ParisLille3D | PointNet2_MSG | 42 | validation_best | 82 | 41000.0000 | 0.8990 | 0.7845 | 0.9829 |
| ParisLille3D | PointNet2_MSG | 42 | final | 100 | 50000.0000 | 0.8939 | 0.7797 | 0.9819 |
| ParisLille3D | RandLANet | 42 | validation_best | 73 | 36500.0000 | 0.8567 | 0.7351 | 0.9803 |
| ParisLille3D | RandLANet | 42 | final | 93 | 46500.0000 | 0.8552 | 0.7381 | 0.9807 |
| Toronto3D | DGCNN | 42 | validation_best | 115 | 57500.0000 | 0.7554 | 0.6926 | 0.9465 |
| Toronto3D | DGCNN | 42 | final | 117 | 58500.0000 | 0.7476 | 0.6940 | 0.9485 |
| Toronto3D | E0 | 42 | validation_best | 60 | N/A | 0.7666 | 0.6805 | 0.9430 |
| Toronto3D | E0_last | 42 | final | 80 | N/A | 0.7498 | 0.6836 | 0.9397 |
| Toronto3D | E1 | 42 | validation_best | 1 | 500.0000 | 0.7743 | 0.6908 | 0.9119 |
| Toronto3D | E1 | 42 | final | 50 | 25000.0000 | 0.7715 | 0.6878 | 0.9110 |
| Toronto3D | E1 | 123 | validation_best | 14 | 7000.0000 | 0.7728 | 0.6882 | 0.9115 |
| Toronto3D | E1 | 123 | final | 50 | 25000.0000 | 0.7700 | 0.6851 | 0.9065 |
| Toronto3D | E1 | 2027 | validation_best | 4 | 2000.0000 | 0.7715 | 0.6943 | 0.9108 |
| Toronto3D | E1 | 2027 | final | 50 | 25000.0000 | 0.7648 | 0.6809 | 0.8963 |
| Toronto3D | E1_gated | 42 | validation_best | 1 | 500.0000 | 0.7762 | 0.6900 | 0.9328 |
| Toronto3D | E1_gated | 42 | final | 50 | 25000.0000 | 0.7775 | 0.6930 | 0.9376 |
| Toronto3D | E1_gated | 123 | validation_best | 14 | 7000.0000 | 0.7781 | 0.6931 | 0.9350 |
| Toronto3D | E1_gated | 123 | final | 50 | 25000.0000 | 0.7772 | 0.6925 | 0.9362 |
| Toronto3D | E1_gated | 2027 | validation_best | 4 | 2000.0000 | 0.7778 | 0.6932 | 0.9354 |
| Toronto3D | E1_gated | 2027 | final | 50 | 25000.0000 | 0.7779 | 0.6920 | 0.9348 |
| Toronto3D | E2 | 42 | validation_best | 23 | 11500.0000 | 0.7785 | 0.6916 | 0.9370 |
| Toronto3D | E2 | 42 | final | 50 | 25000.0000 | 0.7779 | 0.6920 | 0.9395 |
| Toronto3D | E2 | 123 | validation_best | 17 | 8500.0000 | 0.7790 | 0.6925 | 0.9360 |
| Toronto3D | E2 | 123 | final | 50 | 25000.0000 | 0.7782 | 0.6915 | 0.9386 |
| Toronto3D | E2 | 2027 | validation_best | 44 | 22000.0000 | 0.7789 | 0.6909 | 0.9374 |
| Toronto3D | E2 | 2027 | final | 50 | 25000.0000 | 0.7784 | 0.6911 | 0.9382 |
| Toronto3D | E2_CrossFit | 42 | validation_best | 1 | 500.0000 | 0.7759 | 0.6934 | 0.9334 |
| Toronto3D | E2_CrossFit | 42 | final_budget | 50 | 25000.0000 | 0.7737 | 0.6904 | 0.9420 |
| Toronto3D | E2_CrossFit | 42 | final | 50 | 25000.0000 | 0.7737 | 0.6904 | 0.9420 |
| Toronto3D | E3_CPAR | 42 | validation_best | 21 | 10500.0000 | 0.7786 | 0.6924 | 0.9377 |
| Toronto3D | E3_CPAR | 42 | final | 50 | 25000.0000 | 0.7778 | 0.6925 | 0.9397 |
| Toronto3D | E3_CPAR | 123 | validation_best | 5 | 2500.0000 | 0.7785 | 0.6928 | 0.9350 |
| Toronto3D | E3_CPAR | 123 | final | 50 | 25000.0000 | 0.7776 | 0.6914 | 0.9387 |
| Toronto3D | E3_CPAR | 2027 | validation_best | 26 | 13000.0000 | 0.7785 | 0.6916 | 0.9366 |
| Toronto3D | E3_CPAR | 2027 | final | 50 | 25000.0000 | 0.7782 | 0.6916 | 0.9389 |
| Toronto3D | E4_LG_CPAR | 42 | validation_best | 9 | 4500.0000 | 0.7791 | 0.6927 | 0.9376 |
| Toronto3D | E4_LG_CPAR | 42 | final | 50 | 25000.0000 | 0.7788 | 0.6926 | 0.9390 |
| Toronto3D | E4_LG_CPAR | 123 | validation_best | 5 | 2500.0000 | 0.7789 | 0.6933 | 0.9348 |
| Toronto3D | E4_LG_CPAR | 123 | final | 50 | 25000.0000 | 0.7771 | 0.6919 | 0.9386 |
| Toronto3D | E4_LG_CPAR | 2027 | validation_best | 22 | 11000.0000 | 0.7783 | 0.6916 | 0.9375 |
| Toronto3D | E4_LG_CPAR | 2027 | final | 50 | 25000.0000 | 0.7772 | 0.6913 | 0.9389 |
| Toronto3D | E4_Rule | 42 | validation_best | 2 | 1000.0000 | 0.7786 | 0.6919 | 0.9347 |
| Toronto3D | E4_Rule | 42 | final | 50 | 25000.0000 | 0.7782 | 0.6908 | 0.9384 |
| Toronto3D | E4_Rule | 123 | validation_best | 5 | 2500.0000 | 0.7785 | 0.6932 | 0.9341 |
| Toronto3D | E4_Rule | 123 | final | 50 | 25000.0000 | 0.7775 | 0.6918 | 0.9381 |
| Toronto3D | E4_Rule | 2027 | validation_best | 27 | 13500.0000 | 0.7784 | 0.6926 | 0.9371 |
| Toronto3D | E4_Rule | 2027 | final | 50 | 25000.0000 | 0.7778 | 0.6923 | 0.9387 |
| Toronto3D | E5_Dynamic | 42 | validation_best | 23 | 11500.0000 | 0.7783 | 0.6921 | 0.9368 |
| Toronto3D | E5_Dynamic | 42 | best_within_50 | 23 | 11500.0000 | 0.7783 | 0.6921 | 0.9368 |
| Toronto3D | E5_Dynamic | 42 | best_within_100 | 23 | 11500.0000 | 0.7783 | 0.6921 | 0.9368 |
| Toronto3D | E5_Dynamic | 42 | epoch_050 | 50 | 25000.0000 | 0.7776 | 0.6915 | 0.9388 |
| Toronto3D | E5_Dynamic | 42 | final | 50 | 25000.0000 | 0.7776 | 0.6915 | 0.9388 |
| Toronto3D | E5_Dynamic | 123 | validation_best | 3 | 1500.0000 | 0.7785 | 0.6925 | 0.9338 |
| Toronto3D | E5_Dynamic | 123 | best_within_50 | 3 | 1500.0000 | 0.7785 | 0.6925 | 0.9338 |
| Toronto3D | E5_Dynamic | 123 | best_within_100 | 3 | 1500.0000 | 0.7785 | 0.6925 | 0.9338 |
| Toronto3D | E5_Dynamic | 123 | epoch_050 | 50 | 25000.0000 | 0.7773 | 0.6920 | 0.9391 |
| Toronto3D | E5_Dynamic | 123 | final | 50 | 25000.0000 | 0.7773 | 0.6920 | 0.9391 |
| Toronto3D | E5_Dynamic | 2027 | validation_best | 33 | 16500.0000 | 0.7786 | 0.6932 | 0.9387 |
| Toronto3D | E5_Dynamic | 2027 | best_within_50 | 33 | 16500.0000 | 0.7786 | 0.6932 | 0.9387 |
| Toronto3D | E5_Dynamic | 2027 | best_within_100 | 33 | 16500.0000 | 0.7786 | 0.6932 | 0.9387 |
| Toronto3D | E5_Dynamic | 2027 | epoch_050 | 50 | 25000.0000 | 0.7775 | 0.6921 | 0.9404 |
| Toronto3D | E5_Dynamic | 2027 | final | 50 | 25000.0000 | 0.7775 | 0.6921 | 0.9404 |
| Toronto3D | E6_Dynamic_LG | 42 | validation_best | 25 | 12500.0000 | 0.7788 | 0.6926 | 0.9376 |
| Toronto3D | E6_Dynamic_LG | 42 | best_within_50 | 25 | 12500.0000 | 0.7788 | 0.6926 | 0.9376 |
| Toronto3D | E6_Dynamic_LG | 42 | best_within_100 | 25 | 12500.0000 | 0.7788 | 0.6926 | 0.9376 |
| Toronto3D | E6_Dynamic_LG | 42 | epoch_050 | 50 | 25000.0000 | 0.7778 | 0.6914 | 0.9386 |
| Toronto3D | E6_Dynamic_LG | 42 | final | 50 | 25000.0000 | 0.7778 | 0.6914 | 0.9386 |
| Toronto3D | E6_Dynamic_LG | 123 | validation_best | 21 | 10500.0000 | 0.7785 | 0.6916 | 0.9370 |
| Toronto3D | E6_Dynamic_LG | 123 | best_within_50 | 21 | 10500.0000 | 0.7785 | 0.6916 | 0.9370 |
| Toronto3D | E6_Dynamic_LG | 123 | best_within_100 | 21 | 10500.0000 | 0.7785 | 0.6916 | 0.9370 |
| Toronto3D | E6_Dynamic_LG | 123 | epoch_050 | 50 | 25000.0000 | 0.7774 | 0.6915 | 0.9393 |
| Toronto3D | E6_Dynamic_LG | 123 | final | 50 | 25000.0000 | 0.7774 | 0.6915 | 0.9393 |
| Toronto3D | E6_Dynamic_LG | 2027 | validation_best | 3 | 1500.0000 | 0.7783 | 0.6930 | 0.9363 |
| Toronto3D | E6_Dynamic_LG | 2027 | best_within_50 | 3 | 1500.0000 | 0.7783 | 0.6930 | 0.9363 |
| Toronto3D | E6_Dynamic_LG | 2027 | best_within_100 | 3 | 1500.0000 | 0.7783 | 0.6930 | 0.9363 |
| Toronto3D | E6_Dynamic_LG | 2027 | epoch_050 | 50 | 25000.0000 | 0.7775 | 0.6922 | 0.9387 |
| Toronto3D | E6_Dynamic_LG | 2027 | final | 50 | 25000.0000 | 0.7775 | 0.6922 | 0.9387 |
| Toronto3D | E6_Dynamic_Rule | 42 | validation_best | 15 | 7500.0000 | 0.7795 | 0.6928 | 0.9364 |
| Toronto3D | E6_Dynamic_Rule | 42 | best_within_50 | 15 | 7500.0000 | 0.7795 | 0.6928 | 0.9364 |
| Toronto3D | E6_Dynamic_Rule | 42 | best_within_100 | 15 | 7500.0000 | 0.7795 | 0.6928 | 0.9364 |
| Toronto3D | E6_Dynamic_Rule | 42 | epoch_050 | 50 | 25000.0000 | 0.7782 | 0.6928 | 0.9386 |
| Toronto3D | E6_Dynamic_Rule | 42 | final | 50 | 25000.0000 | 0.7782 | 0.6928 | 0.9386 |
| Toronto3D | E6_Dynamic_Rule | 123 | validation_best | 45 | 22500.0000 | 0.7789 | 0.6908 | 0.9379 |
| Toronto3D | E6_Dynamic_Rule | 123 | best_within_50 | 45 | 22500.0000 | 0.7789 | 0.6908 | 0.9379 |
| Toronto3D | E6_Dynamic_Rule | 123 | best_within_100 | 45 | 22500.0000 | 0.7789 | 0.6908 | 0.9379 |
| Toronto3D | E6_Dynamic_Rule | 123 | epoch_050 | 50 | 25000.0000 | 0.7785 | 0.6904 | 0.9378 |
| Toronto3D | E6_Dynamic_Rule | 123 | final | 50 | 25000.0000 | 0.7785 | 0.6904 | 0.9378 |
| Toronto3D | E6_Dynamic_Rule | 2027 | validation_best | 19 | 9500.0000 | 0.7788 | 0.6921 | 0.9379 |
| Toronto3D | E6_Dynamic_Rule | 2027 | best_within_50 | 19 | 9500.0000 | 0.7788 | 0.6921 | 0.9379 |
| Toronto3D | E6_Dynamic_Rule | 2027 | best_within_100 | 19 | 9500.0000 | 0.7788 | 0.6921 | 0.9379 |
| Toronto3D | E6_Dynamic_Rule | 2027 | epoch_050 | 50 | 25000.0000 | 0.7785 | 0.6925 | 0.9384 |
| Toronto3D | E6_Dynamic_Rule | 2027 | final | 50 | 25000.0000 | 0.7785 | 0.6925 | 0.9384 |
| Toronto3D | KPConv | 42 | validation_best | 46 | 23000.0000 | 0.7292 | 0.6735 | 0.9461 |
| Toronto3D | KPConv | 42 | final | 66 | 33000.0000 | 0.7109 | 0.6467 | 0.9387 |
| Toronto3D | PointNet2_MSG | 42 | validation_best | 60 | 30000.0000 | 0.7621 | 0.6698 | 0.9400 |
| Toronto3D | PointNet2_MSG | 42 | final | 80 | 40000.0000 | 0.7438 | 0.6725 | 0.9367 |
| Toronto3D | RandLANet | 42 | validation_best | 40 | 20000.0000 | 0.7501 | 0.6843 | 0.9511 |
| Toronto3D | RandLANet | 42 | final | 60 | 30000.0000 | 0.7353 | 0.6880 | 0.9520 |

