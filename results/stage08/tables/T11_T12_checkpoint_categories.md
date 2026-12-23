**T11_T12_checkpoint_categories** — Held-out mIoU by predefined checkpoint category (mean/SD over seeds)

| dataset | method | validation_best_mIoU_mean | validation_best_mIoU_sd | validation_best_n | first50_best_mIoU_mean | first50_best_mIoU_sd | first50_best_n | final_mIoU_mean | final_mIoU_sd | final_n | epoch50_mIoU_mean | epoch50_mIoU_sd | epoch50_n | final_minus_valbest_pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto3D | PointNet2_MSG | 0.6698 | N/A | 1 | N/A | N/A | 0 | 0.6725 | N/A | 1 | N/A | N/A | 0 | 0.2710 |
| Toronto3D | DGCNN | 0.6926 | N/A | 1 | N/A | N/A | 0 | 0.6940 | N/A | 1 | N/A | N/A | 0 | 0.1393 |
| Toronto3D | RandLANet | 0.6843 | N/A | 1 | 0.6843 | N/A | 1 | 0.6880 | N/A | 1 | N/A | N/A | 0 | 0.3775 |
| Toronto3D | KPConv | 0.6735 | N/A | 1 | 0.6735 | N/A | 1 | 0.6467 | N/A | 1 | N/A | N/A | 0 | -2.6821 |
| Toronto3D | E0 | 0.6805 | N/A | 1 | N/A | N/A | 0 | N/A | N/A | 0 | N/A | N/A | 0 | N/A |
| Toronto3D | E1 | 0.6911 | 0.0030 | 3 | 0.6911 | 0.0030 | 3 | 0.6846 | 0.0034 | 3 | 0.6846 | 0.0034 | 3 | -0.6473 |
| Toronto3D | E2 | 0.6917 | 0.0008 | 3 | 0.6917 | 0.0008 | 3 | 0.6916 | 0.0004 | 3 | 0.6916 | 0.0004 | 3 | -0.0119 |
| Toronto3D | E3_CPAR | 0.6923 | 0.0006 | 3 | 0.6923 | 0.0006 | 3 | 0.6919 | 0.0006 | 3 | 0.6919 | 0.0006 | 3 | -0.0448 |
| Toronto3D | E4_Rule | 0.6926 | 0.0006 | 3 | 0.6926 | 0.0006 | 3 | 0.6916 | 0.0008 | 3 | 0.6916 | 0.0008 | 3 | -0.0971 |
| Toronto3D | E4_LG_CPAR | 0.6925 | 0.0009 | 3 | 0.6925 | 0.0009 | 3 | 0.6919 | 0.0006 | 3 | 0.6919 | 0.0006 | 3 | -0.0571 |
| Toronto3D | E5_Dynamic | 0.6926 | 0.0006 | 3 | 0.6926 | 0.0006 | 3 | 0.6918 | 0.0003 | 3 | 0.6918 | 0.0003 | 3 | -0.0731 |
| Toronto3D | E6_Dynamic_Rule | 0.6919 | 0.0010 | 3 | 0.6919 | 0.0010 | 3 | 0.6919 | 0.0013 | 3 | 0.6919 | 0.0013 | 3 | -0.0013 |
| Toronto3D | E6_Dynamic_LG | 0.6924 | 0.0007 | 3 | 0.6924 | 0.0007 | 3 | 0.6917 | 0.0004 | 3 | 0.6917 | 0.0004 | 3 | -0.0690 |
| Toronto3D | E1_gated | 0.6921 | 0.0018 | 3 | 0.6921 | 0.0018 | 3 | 0.6925 | 0.0005 | 3 | 0.6925 | 0.0005 | 3 | 0.0401 |
| Toronto3D | E0_last | N/A | N/A | 0 | N/A | N/A | 0 | 0.6836 | N/A | 1 | N/A | N/A | 0 | N/A |
| Toronto3D | E2_CrossFit | 0.6934 | N/A | 1 | 0.6934 | N/A | 1 | 0.6904 | N/A | 1 | 0.6904 | N/A | 1 | -0.2985 |
| ParisLille3D | PointNet2_MSG | 0.7845 | N/A | 1 | N/A | N/A | 0 | 0.7797 | N/A | 1 | N/A | N/A | 0 | -0.4807 |
| ParisLille3D | DGCNN | 0.7150 | N/A | 1 | N/A | N/A | 0 | 0.7150 | N/A | 1 | N/A | N/A | 0 | 0.0000 |
| ParisLille3D | RandLANet | 0.7351 | N/A | 1 | N/A | N/A | 0 | 0.7381 | N/A | 1 | N/A | N/A | 0 | 0.2944 |
| ParisLille3D | KPConv | 0.7054 | N/A | 1 | 0.7054 | N/A | 1 | 0.6795 | N/A | 1 | N/A | N/A | 0 | -2.5916 |
| ParisLille3D | E0 | 0.8004 | N/A | 1 | N/A | N/A | 0 | N/A | N/A | 0 | N/A | N/A | 0 | N/A |
| ParisLille3D | E1 | 0.8123 | 0.0022 | 3 | 0.8123 | 0.0022 | 3 | 0.8092 | 0.0029 | 3 | 0.8108 | 0.0014 | 2 | -0.3023 |
| ParisLille3D | E2 | 0.8139 | 0.0042 | 3 | 0.8139 | 0.0042 | 3 | 0.8159 | 0.0036 | 3 | 0.8159 | 0.0036 | 3 | 0.1958 |
| ParisLille3D | E3_CPAR | 0.8150 | 0.0020 | 3 | 0.8150 | 0.0020 | 3 | 0.8148 | 0.0050 | 3 | 0.8148 | 0.0050 | 3 | -0.0286 |
| ParisLille3D | E4_Rule | 0.8150 | 0.0020 | 3 | 0.8150 | 0.0020 | 3 | 0.8153 | 0.0033 | 3 | 0.8153 | 0.0033 | 3 | 0.0360 |
| ParisLille3D | E4_LG_CPAR | 0.8160 | 0.0015 | 3 | 0.8160 | 0.0015 | 3 | 0.8149 | 0.0012 | 3 | 0.8149 | 0.0012 | 3 | -0.1170 |
| ParisLille3D | E5_Dynamic | 0.8135 | 0.0017 | 3 | 0.8135 | 0.0017 | 3 | 0.8145 | 0.0010 | 3 | 0.8145 | 0.0010 | 3 | 0.0940 |
| ParisLille3D | E6_Dynamic_Rule | 0.8156 | 0.0013 | 3 | 0.8156 | 0.0013 | 3 | 0.8160 | 0.0014 | 3 | 0.8161 | 0.0014 | 3 | 0.0362 |
| ParisLille3D | E6_Dynamic_LG | 0.8142 | 0.0027 | 3 | 0.8142 | 0.0027 | 3 | 0.8151 | 0.0023 | 3 | 0.8151 | 0.0023 | 3 | 0.0972 |
| ParisLille3D | E1_gated | 0.8146 | 0.0023 | 3 | 0.8146 | 0.0023 | 3 | 0.8125 | 0.0017 | 3 | 0.8132 | 0.0017 | 2 | -0.2103 |
| ParisLille3D | E0_last | N/A | N/A | 0 | N/A | N/A | 0 | 0.7966 | N/A | 1 | N/A | N/A | 0 | N/A |
| ParisLille3D | E2_CrossFit | 0.8202 | N/A | 1 | 0.8202 | N/A | 1 | 0.8191 | N/A | 1 | 0.8191 | N/A | 1 | -0.1067 |
