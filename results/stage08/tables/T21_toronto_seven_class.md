**T21_toronto_seven_class** — Toronto-3D held-out: official 8-class mIoU and supplementary 7-class mean IoU excluding Road_marking (same confusion matrix)

| method | mIoU8 | mIoU7 | IoU_Road | IoU_Road_marking |
|---|---|---|---|---|
| E0 (reference) | 0.6805 | 0.7671 | 0.9371 | 0.0744 |
| DGCNN | 0.6926 | N/A | 0.9428 | 0.0023 |
| E0 | 0.6805 | N/A | 0.9371 | 0.0744 |
| E1 | 0.6911 | 0.7676 | 0.8838 | 0.1553 |
| E1_gated | 0.6921 | 0.7720 | 0.9214 | 0.1324 |
| E2 | 0.6917 | 0.7735 | 0.9253 | 0.1190 |
| E2_CrossFit | 0.6934 | 0.7724 | 0.9196 | 0.1399 |
| E3_CPAR | 0.6923 | 0.7734 | 0.9247 | 0.1250 |
| E4_LG_CPAR | 0.6925 | 0.7736 | 0.9249 | 0.1246 |
| E4_Rule | 0.6926 | 0.7737 | 0.9227 | 0.1250 |
| E5_Dynamic | 0.6926 | 0.7735 | 0.9245 | 0.1261 |
| E6_Dynamic_LG | 0.6924 | 0.7735 | 0.9254 | 0.1246 |
| E6_Dynamic_Rule | 0.6919 | 0.7741 | 0.9261 | 0.1165 |
| KPConv | 0.6735 | N/A | 0.9447 | 0.0000 |
| PointNet2_MSG | 0.6698 | N/A | 0.9347 | 0.0808 |
| RandLANet | 0.6843 | N/A | 0.9459 | 0.0006 |
