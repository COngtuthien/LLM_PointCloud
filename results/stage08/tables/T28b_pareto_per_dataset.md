**T28b_pareto_per_dataset** — Per-dataset Pareto efficiency (mIoU, OA, end-to-end time)

| dataset | method | mIoU | OA | end_to_end_seconds | pareto |
|---|---|---|---|---|---|
| Toronto3D | PointNet2_MSG | 0.6698 | 0.9400 | 8.6145 | False |
| ParisLille3D | PointNet2_MSG | 0.7845 | 0.9829 | 8.5269 | True |
| Toronto3D | DGCNN | 0.6926 | 0.9465 | 6.6921 | True |
| ParisLille3D | DGCNN | 0.7150 | 0.9803 | 8.4793 | True |
| Toronto3D | RandLANet | 0.6843 | 0.9511 | 10.5076 | True |
| ParisLille3D | RandLANet | 0.7351 | 0.9803 | 12.8333 | False |
| Toronto3D | KPConv | 0.6735 | 0.9461 | 17.6459 | False |
| ParisLille3D | KPConv | 0.7054 | 0.9581 | 16.2208 | False |
| Toronto3D | E0 | 0.6805 | 0.9430 | 31.3596 | False |
| ParisLille3D | E0 | 0.8004 | 0.9835 | 39.7994 | True |
| Toronto3D | E1 | 0.6911 | 0.9114 | 87.4680 | False |
| ParisLille3D | E1 | 0.8123 | 0.9842 | 100.2338 | True |
| Toronto3D | E2 | 0.6917 | 0.9368 | 87.4690 | False |
| ParisLille3D | E2 | 0.8139 | 0.9841 | 100.2356 | True |
| Toronto3D | E3_CPAR | 0.6923 | 0.9365 | 87.4846 | False |
| ParisLille3D | E3_CPAR | 0.8150 | 0.9844 | 100.2576 | True |
| Toronto3D | E4_Rule | 0.6926 | 0.9353 | 87.4835 | False |
| ParisLille3D | E4_Rule | 0.8150 | 0.9843 | 100.2538 | True |
| Toronto3D | E4_LG_CPAR | 0.6925 | 0.9366 | 87.4851 | False |
| ParisLille3D | E4_LG_CPAR | 0.8160 | 0.9842 | 100.2551 | True |
| Toronto3D | E5_Dynamic | 0.6926 | 0.9364 | 87.4967 | False |
| ParisLille3D | E5_Dynamic | 0.8135 | 0.9841 | 100.2721 | False |
| Toronto3D | E6_Dynamic_Rule | 0.6919 | 0.9374 | 87.4977 | False |
| ParisLille3D | E6_Dynamic_Rule | 0.8156 | 0.9843 | 100.2742 | True |
| Toronto3D | E6_Dynamic_LG | 0.6924 | 0.9370 | 87.5002 | False |
| ParisLille3D | E6_Dynamic_LG | 0.8142 | 0.9843 | 100.2714 | False |
