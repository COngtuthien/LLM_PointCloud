**T14b. Threshold-based selection policies (validation; analytical grid, preliminary).**

| dataset | model | policy | score | rule | selected_pct | errors_captured_pct | error_rate_in_selection | top2_recovery_sel_errors | top3_recovery_sel_errors | recoverable_top2_raw | recoverable_top3_raw | correct_selected_raw |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | threshold | margin | p1-p2 < 0.01 | 0.05057 | 0.5664 | 0.5561 | 0.76 | 0.8787 | 852 | 985 | 895 |
| Toronto-3D | RandLA-Net | threshold | margin | p1-p2 < 0.025 | 0.1222 | 1.342 | 0.5452 | 0.7526 | 0.8656 | 1999 | 2299 | 2216 |
| Toronto-3D | RandLA-Net | threshold | margin | p1-p2 < 0.05 | 0.2377 | 2.574 | 0.5378 | 0.7531 | 0.8656 | 3837 | 4410 | 4379 |
| Toronto-3D | RandLA-Net | threshold | margin | p1-p2 < 0.075 | 0.3508 | 3.746 | 0.5301 | 0.751 | 0.8709 | 5567 | 6456 | 6570 |
| Toronto-3D | RandLA-Net | threshold | margin | p1-p2 < 0.1 | 0.4639 | 4.888 | 0.5231 | 0.7526 | 0.8756 | 7281 | 8471 | 8820 |
| Toronto-3D | RandLA-Net | threshold | margin | p1-p2 < 0.15 | 0.6907 | 7.085 | 0.5092 | 0.755 | 0.8787 | 10587 | 12321 | 13514 |
| Toronto-3D | RandLA-Net | threshold | margin | p1-p2 < 0.2 | 0.9158 | 9.043 | 0.4902 | 0.7571 | 0.8832 | 13549 | 15806 | 18609 |
| Toronto-3D | RandLA-Net | threshold | margin | p1-p2 < 0.3 | 1.385 | 12.17 | 0.4362 | 0.7564 | 0.8845 | 18215 | 21299 | 31121 |
| Toronto-3D | RandLA-Net | threshold | margin | p1-p2 < 0.5 | 8.873 | 34.26 | 0.1917 | 0.8626 | 0.9353 | 58479 | 63410 | 285918 |
| Toronto-3D | RandLA-Net | threshold | confidence | max prob < 0.4 | 0.2137 | 2.701 | 0.6275 | 0.4645 | 0.7273 | 2483 | 3888 | 3173 |
| Toronto-3D | RandLA-Net | threshold | confidence | max prob < 0.5 | 0.5924 | 6.375 | 0.5342 | 0.5926 | 0.8095 | 7476 | 10213 | 10999 |
| Toronto-3D | RandLA-Net | threshold | confidence | max prob < 0.6 | 1.431 | 12.57 | 0.4363 | 0.6957 | 0.8586 | 17313 | 21365 | 32153 |
| Toronto-3D | RandLA-Net | threshold | confidence | max prob < 0.7 | 2.823 | 19.18 | 0.3372 | 0.7366 | 0.8754 | 27955 | 33221 | 74592 |
| Toronto-3D | RandLA-Net | threshold | confidence | max prob < 0.8 | 23.9 | 62.3 | 0.1294 | 0.9001 | 0.9532 | 110976 | 117524 | 829506 |
| Toronto-3D | RandLA-Net | threshold | confidence | max prob < 0.9 | 50.74 | 83 | 0.0812 | 0.9066 | 0.9574 | 148928 | 157265 | 1858620 |
| Toronto-3D | RandLA-Net | threshold | confidence | max prob < 0.95 | 60.36 | 88.95 | 0.07315 | 0.9007 | 0.9563 | 158541 | 168327 | 2230258 |
| Toronto-3D | RandLA-Net | threshold | entropy | H/lnC > 0.1 | 60.84 | 89.81 | 0.07329 | 0.8976 | 0.955 | 159551 | 169743 | 2247577 |
| Toronto-3D | RandLA-Net | threshold | entropy | H/lnC > 0.2 | 41.26 | 79.08 | 0.09515 | 0.9025 | 0.9547 | 141249 | 149428 | 1488461 |
| Toronto-3D | RandLA-Net | threshold | entropy | H/lnC > 0.3 | 4.219 | 23.5 | 0.2765 | 0.7147 | 0.8652 | 33243 | 40245 | 121688 |
| Toronto-3D | RandLA-Net | threshold | entropy | H/lnC > 0.4 | 2.011 | 14.71 | 0.3631 | 0.6103 | 0.8181 | 17769 | 23817 | 51058 |
| Toronto-3D | RandLA-Net | threshold | entropy | H/lnC > 0.5 | 1.169 | 9.787 | 0.4156 | 0.5263 | 0.7773 | 10194 | 15055 | 27233 |
| Toronto-3D | RandLA-Net | threshold | entropy | H/lnC > 0.6 | 0.6584 | 6.233 | 0.47 | 0.4612 | 0.7469 | 5689 | 9213 | 13911 |
| Toronto-3D | RandLA-Net | threshold | entropy | H/lnC > 0.7 | 0.3013 | 3.422 | 0.5638 | 0.4451 | 0.7082 | 3014 | 4796 | 5239 |
| Toronto-3D | RandLA-Net | threshold | entropy | H/lnC > 0.8 | 0.07879 | 1.045 | 0.6587 | 0.3958 | 0.6448 | 819 | 1334 | 1072 |
| Toronto-3D | RandLA-Net | threshold | combined | margin < 0.1 OR H/lnC > 0.3 | 4.219 | 23.5 | 0.2765 | 0.7147 | 0.8652 | 33243 | 40245 | 121688 |
| Toronto-3D | RandLA-Net | threshold | combined | max prob < 0.7 AND margin < 0.2 | 0.9158 | 9.043 | 0.4902 | 0.7571 | 0.8832 | 13549 | 15806 | 18609 |
| Toronto-3D | RandLA-Net | global | all | all points (global oracle) | 100 | 100 | 0.04964 | 0.8925 | 0.9549 | 176621 | 188982 | 3788492 |
| Toronto-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.01 | 0.2502 | 1.634 | 0.4231 | 0.8957 | 0.955 | 3779 | 4029 | 5753 |
| Toronto-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.025 | 0.5921 | 4.27 | 0.4671 | 0.9069 | 0.9613 | 9999 | 10599 | 12578 |
| Toronto-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.05 | 1.169 | 8.28 | 0.4587 | 0.9133 | 0.9659 | 19525 | 20650 | 25233 |
| Toronto-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.075 | 1.734 | 12.07 | 0.4507 | 0.9187 | 0.9666 | 28619 | 30110 | 37971 |
| Toronto-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.1 | 2.338 | 15.81 | 0.4379 | 0.918 | 0.967 | 37464 | 39464 | 52374 |
| Toronto-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.15 | 3.548 | 22.97 | 0.4194 | 0.9245 | 0.9699 | 54840 | 57537 | 82112 |
| Toronto-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.2 | 4.859 | 30.04 | 0.4003 | 0.9268 | 0.971 | 71877 | 75306 | 116161 |
| Toronto-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.3 | 8.456 | 44.64 | 0.3419 | 0.935 | 0.9737 | 107755 | 112217 | 221823 |
| Toronto-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.5 | 19.18 | 69.59 | 0.2349 | 0.9403 | 0.9769 | 168945 | 175527 | 585048 |
| Toronto-3D | PointNet++ MSG | threshold | confidence | max prob < 0.4 | 0.2984 | 2.71 | 0.5883 | 0.554 | 0.8061 | 3877 | 5641 | 4898 |
| Toronto-3D | PointNet++ MSG | threshold | confidence | max prob < 0.5 | 0.9508 | 6.911 | 0.4708 | 0.6725 | 0.8701 | 11999 | 15525 | 20059 |
| Toronto-3D | PointNet++ MSG | threshold | confidence | max prob < 0.6 | 5.37 | 33.08 | 0.399 | 0.9024 | 0.9619 | 77089 | 82171 | 128648 |
| Toronto-3D | PointNet++ MSG | threshold | confidence | max prob < 0.7 | 13.62 | 59.93 | 0.285 | 0.929 | 0.9727 | 143741 | 150501 | 388220 |
| Toronto-3D | PointNet++ MSG | threshold | confidence | max prob < 0.8 | 27.11 | 78.5 | 0.1876 | 0.934 | 0.9754 | 189320 | 197711 | 877971 |
| Toronto-3D | PointNet++ MSG | threshold | confidence | max prob < 0.9 | 47.78 | 88.22 | 0.1196 | 0.9279 | 0.9748 | 211377 | 222055 | 1676737 |
| Toronto-3D | PointNet++ MSG | threshold | confidence | max prob < 0.95 | 56.81 | 91.91 | 0.1048 | 0.9228 | 0.9733 | 218996 | 230966 | 2027228 |
| Toronto-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.1 | 56.84 | 92.08 | 0.1049 | 0.9219 | 0.9729 | 219187 | 231308 | 2027934 |
| Toronto-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.2 | 38.53 | 85.35 | 0.1435 | 0.927 | 0.9742 | 204293 | 214695 | 1315490 |
| Toronto-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.3 | 13.54 | 60.69 | 0.2902 | 0.9122 | 0.9676 | 142947 | 151617 | 383185 |
| Toronto-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.4 | 1.944 | 12.2 | 0.4066 | 0.6524 | 0.868 | 20559 | 27350 | 45988 |
| Toronto-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.5 | 1.212 | 8.45 | 0.4516 | 0.632 | 0.8548 | 13789 | 18651 | 26497 |
| Toronto-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.6 | 0.6978 | 5.283 | 0.4904 | 0.6469 | 0.8449 | 8825 | 11525 | 14176 |
| Toronto-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.7 | 0.2357 | 2.045 | 0.5618 | 0.5598 | 0.7912 | 2955 | 4177 | 4117 |
| Toronto-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.8 | 0.04473 | 0.4729 | 0.6848 | 0.3464 | 0.5577 | 423 | 681 | 562 |
| Toronto-3D | PointNet++ MSG | threshold | combined | margin < 0.1 OR H/lnC > 0.3 | 13.54 | 60.69 | 0.2902 | 0.9122 | 0.9676 | 142947 | 151617 | 383185 |
| Toronto-3D | PointNet++ MSG | threshold | combined | max prob < 0.7 AND margin < 0.2 | 4.859 | 30.04 | 0.4003 | 0.9268 | 0.971 | 71877 | 75306 | 116161 |
| Toronto-3D | PointNet++ MSG | global | all | all points (global oracle) | 100 | 100 | 0.06477 | 0.9127 | 0.97 | 235672 | 250445 | 3728194 |
| Toronto-3D | DGCNN | threshold | margin | p1-p2 < 0.01 | 0.08607 | 0.5235 | 0.3124 | 0.8022 | 0.9216 | 860 | 988 | 2359 |
| Toronto-3D | DGCNN | threshold | margin | p1-p2 < 0.025 | 0.1597 | 1.339 | 0.431 | 0.7966 | 0.9205 | 2185 | 2525 | 3622 |
| Toronto-3D | DGCNN | threshold | margin | p1-p2 < 0.05 | 0.3685 | 3.336 | 0.4651 | 0.8226 | 0.9322 | 5620 | 6369 | 7858 |
| Toronto-3D | DGCNN | threshold | margin | p1-p2 < 0.075 | 0.5578 | 5.211 | 0.4799 | 0.8246 | 0.9349 | 8800 | 9977 | 11565 |
| Toronto-3D | DGCNN | threshold | margin | p1-p2 < 0.1 | 0.7903 | 7.252 | 0.4714 | 0.8341 | 0.9378 | 12387 | 13928 | 16653 |
| Toronto-3D | DGCNN | threshold | margin | p1-p2 < 0.15 | 1.206 | 10.03 | 0.4273 | 0.8312 | 0.9339 | 17078 | 19188 | 27538 |
| Toronto-3D | DGCNN | threshold | margin | p1-p2 < 0.2 | 1.861 | 13.28 | 0.3664 | 0.8383 | 0.9366 | 22793 | 25464 | 47007 |
| Toronto-3D | DGCNN | threshold | margin | p1-p2 < 0.3 | 4.039 | 21.86 | 0.2781 | 0.8622 | 0.9454 | 38605 | 42330 | 116248 |
| Toronto-3D | DGCNN | threshold | margin | p1-p2 < 0.5 | 15.7 | 53.68 | 0.1756 | 0.9158 | 0.9648 | 100678 | 106062 | 516037 |
| Toronto-3D | DGCNN | threshold | confidence | max prob < 0.4 | 0.07739 | 1.068 | 0.7089 | 0.3855 | 0.6854 | 843 | 1499 | 898 |
| Toronto-3D | DGCNN | threshold | confidence | max prob < 0.5 | 0.3778 | 4.002 | 0.5442 | 0.5448 | 0.7963 | 4465 | 6526 | 6865 |
| Toronto-3D | DGCNN | threshold | confidence | max prob < 0.6 | 2.132 | 15.83 | 0.3814 | 0.7879 | 0.9127 | 25546 | 29590 | 52583 |
| Toronto-3D | DGCNN | threshold | confidence | max prob < 0.7 | 8.768 | 39.42 | 0.231 | 0.8812 | 0.949 | 71138 | 76617 | 268804 |
| Toronto-3D | DGCNN | threshold | confidence | max prob < 0.8 | 26.9 | 70.14 | 0.134 | 0.9148 | 0.9626 | 131404 | 138266 | 928705 |
| Toronto-3D | DGCNN | threshold | confidence | max prob < 0.9 | 49.27 | 86.14 | 0.08982 | 0.9129 | 0.9605 | 161059 | 169443 | 1787664 |
| Toronto-3D | DGCNN | threshold | confidence | max prob < 0.95 | 59.78 | 91.73 | 0.07883 | 0.9057 | 0.9578 | 170134 | 179933 | 2195017 |
| Toronto-3D | DGCNN | threshold | entropy | H/lnC > 0.1 | 59.96 | 92.12 | 0.07892 | 0.9031 | 0.9565 | 170381 | 180455 | 2201776 |
| Toronto-3D | DGCNN | threshold | entropy | H/lnC > 0.2 | 41.68 | 82.59 | 0.1018 | 0.9103 | 0.9588 | 153971 | 162180 | 1492477 |
| Toronto-3D | DGCNN | threshold | entropy | H/lnC > 0.3 | 9.215 | 41.1 | 0.2291 | 0.8481 | 0.9318 | 71394 | 78442 | 283185 |
| Toronto-3D | DGCNN | threshold | entropy | H/lnC > 0.4 | 1.134 | 10.29 | 0.4662 | 0.5525 | 0.7875 | 11648 | 16601 | 24138 |
| Toronto-3D | DGCNN | threshold | entropy | H/lnC > 0.5 | 0.4455 | 5.215 | 0.6013 | 0.4445 | 0.7279 | 4747 | 7774 | 7081 |
| Toronto-3D | DGCNN | threshold | entropy | H/lnC > 0.6 | 0.16 | 2.039 | 0.6544 | 0.3533 | 0.6292 | 1475 | 2627 | 2205 |
| Toronto-3D | DGCNN | threshold | entropy | H/lnC > 0.7 | 0.03507 | 0.5576 | 0.8169 | 0.2285 | 0.4466 | 261 | 510 | 256 |
| Toronto-3D | DGCNN | threshold | entropy | H/lnC > 0.8 | 0.003813 | 0.07178 | 0.9671 | 0.2177 | 0.3537 | 32 | 52 | 5 |
| Toronto-3D | DGCNN | threshold | combined | margin < 0.1 OR H/lnC > 0.3 | 9.215 | 41.1 | 0.2291 | 0.8481 | 0.9318 | 71394 | 78442 | 283185 |
| Toronto-3D | DGCNN | threshold | combined | max prob < 0.7 AND margin < 0.2 | 1.861 | 13.28 | 0.3664 | 0.8383 | 0.9366 | 22793 | 25464 | 47007 |
| Toronto-3D | DGCNN | global | all | all points (global oracle) | 100 | 100 | 0.05137 | 0.8917 | 0.9527 | 182624 | 195102 | 3781600 |
| Toronto-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.01 | 0.05203 | 0.5693 | 0.5988 | 0.682 | 0.9082 | 847 | 1128 | 832 |
| Toronto-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.025 | 0.1307 | 1.411 | 0.5907 | 0.6858 | 0.9123 | 2111 | 2808 | 2133 |
| Toronto-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.05 | 0.2628 | 2.773 | 0.5775 | 0.6888 | 0.9127 | 4167 | 5522 | 4427 |
| Toronto-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.075 | 0.3958 | 4.131 | 0.5711 | 0.6894 | 0.9115 | 6213 | 8214 | 6767 |
| Toronto-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.1 | 0.5215 | 5.304 | 0.5566 | 0.6883 | 0.9095 | 7966 | 10526 | 9218 |
| Toronto-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.15 | 0.78 | 7.57 | 0.5312 | 0.6865 | 0.9098 | 11339 | 15026 | 14577 |
| Toronto-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.2 | 1.066 | 10.01 | 0.5141 | 0.6846 | 0.9125 | 14952 | 19931 | 20645 |
| Toronto-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.3 | 1.628 | 14.06 | 0.4727 | 0.6872 | 0.9108 | 21082 | 27942 | 34219 |
| Toronto-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.5 | 3.041 | 22.09 | 0.3976 | 0.6977 | 0.9157 | 33631 | 44144 | 73027 |
| Toronto-3D | KPConv (rigid) | threshold | confidence | max prob < 0.4 | 0.2172 | 2.305 | 0.581 | 0.4952 | 0.8372 | 2491 | 4211 | 3627 |
| Toronto-3D | KPConv (rigid) | threshold | confidence | max prob < 0.5 | 0.8602 | 8.369 | 0.5325 | 0.6057 | 0.8823 | 11060 | 16110 | 16031 |
| Toronto-3D | KPConv (rigid) | threshold | confidence | max prob < 0.6 | 1.828 | 15.48 | 0.4633 | 0.6613 | 0.9024 | 22332 | 30473 | 39110 |
| Toronto-3D | KPConv (rigid) | threshold | confidence | max prob < 0.7 | 3.107 | 22.3 | 0.3928 | 0.6839 | 0.9127 | 33273 | 44401 | 75193 |
| Toronto-3D | KPConv (rigid) | threshold | confidence | max prob < 0.8 | 5.098 | 29.26 | 0.3141 | 0.701 | 0.9208 | 44750 | 58777 | 139395 |
| Toronto-3D | KPConv (rigid) | threshold | confidence | max prob < 0.9 | 10.42 | 38.93 | 0.2045 | 0.7026 | 0.9265 | 59672 | 78690 | 330447 |
| Toronto-3D | KPConv (rigid) | threshold | confidence | max prob < 0.95 | 24.28 | 59.69 | 0.1346 | 0.771 | 0.9474 | 100418 | 123389 | 837460 |
| Toronto-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.1 | 32.62 | 68.96 | 0.1157 | 0.7963 | 0.9531 | 119807 | 143394 | 1149884 |
| Toronto-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.2 | 10.64 | 38.66 | 0.1989 | 0.6931 | 0.9238 | 58453 | 77912 | 339715 |
| Toronto-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.3 | 6.058 | 31.41 | 0.2838 | 0.6833 | 0.9184 | 46831 | 62946 | 172974 |
| Toronto-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.4 | 3.641 | 23.75 | 0.3571 | 0.6644 | 0.9087 | 34435 | 47095 | 93307 |
| Toronto-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.5 | 1.899 | 14.51 | 0.418 | 0.6009 | 0.8809 | 19018 | 27880 | 44067 |
| Toronto-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.6 | 0.7885 | 6.804 | 0.4723 | 0.5079 | 0.8382 | 7540 | 12443 | 16589 |
| Toronto-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.7 | 0.1772 | 1.786 | 0.5518 | 0.4596 | 0.7454 | 1791 | 2905 | 3165 |
| Toronto-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.8 | 0.02599 | 0.2842 | 0.5985 | 0.5048 | 0.7661 | 313 | 475 | 416 |
| Toronto-3D | KPConv (rigid) | threshold | combined | margin < 0.1 OR H/lnC > 0.3 | 6.058 | 31.41 | 0.2838 | 0.6833 | 0.9184 | 46831 | 62946 | 172974 |
| Toronto-3D | KPConv (rigid) | threshold | combined | max prob < 0.7 AND margin < 0.2 | 1.066 | 10.01 | 0.5141 | 0.6846 | 0.9125 | 14952 | 19931 | 20645 |
| Toronto-3D | KPConv (rigid) | global | all | all points (global oracle) | 100 | 100 | 0.05473 | 0.8551 | 0.9652 | 186561 | 210596 | 3768217 |
| Paris-Lille-3D | RandLA-Net | threshold | margin | p1-p2 < 0.01 | 0.04338 | 1.782 | 0.5937 | 0.7615 | 0.8423 | 2714 | 3002 | 2439 |
| Paris-Lille-3D | RandLA-Net | threshold | margin | p1-p2 < 0.025 | 0.111 | 4.514 | 0.5876 | 0.7236 | 0.8139 | 6533 | 7348 | 6336 |
| Paris-Lille-3D | RandLA-Net | threshold | margin | p1-p2 < 0.05 | 0.2289 | 9.285 | 0.5862 | 0.6984 | 0.8012 | 12970 | 14879 | 13108 |
| Paris-Lille-3D | RandLA-Net | threshold | margin | p1-p2 < 0.075 | 0.3495 | 14.09 | 0.5827 | 0.6646 | 0.7756 | 18730 | 21859 | 20183 |
| Paris-Lille-3D | RandLA-Net | threshold | margin | p1-p2 < 0.1 | 0.4566 | 18.23 | 0.577 | 0.6564 | 0.7707 | 23933 | 28101 | 26734 |
| Paris-Lille-3D | RandLA-Net | threshold | margin | p1-p2 < 0.15 | 0.6592 | 25.07 | 0.5497 | 0.6738 | 0.7901 | 33792 | 39623 | 41074 |
| Paris-Lille-3D | RandLA-Net | threshold | margin | p1-p2 < 0.2 | 0.8558 | 31.02 | 0.5239 | 0.6963 | 0.8048 | 43203 | 49934 | 56384 |
| Paris-Lille-3D | RandLA-Net | threshold | margin | p1-p2 < 0.3 | 1.218 | 40.59 | 0.4818 | 0.7229 | 0.8288 | 58685 | 67283 | 87327 |
| Paris-Lille-3D | RandLA-Net | threshold | margin | p1-p2 < 0.5 | 1.998 | 56.26 | 0.4069 | 0.7421 | 0.8445 | 83506 | 95024 | 164007 |
| Paris-Lille-3D | RandLA-Net | threshold | confidence | max prob < 0.4 | 0.2474 | 11.35 | 0.6634 | 0.3338 | 0.5423 | 7581 | 12315 | 11522 |
| Paris-Lille-3D | RandLA-Net | threshold | confidence | max prob < 0.5 | 0.5548 | 21.77 | 0.5672 | 0.5107 | 0.6872 | 22242 | 29927 | 33232 |
| Paris-Lille-3D | RandLA-Net | threshold | confidence | max prob < 0.6 | 1.209 | 40.61 | 0.4853 | 0.675 | 0.799 | 54820 | 64891 | 86151 |
| Paris-Lille-3D | RandLA-Net | threshold | confidence | max prob < 0.7 | 1.894 | 54.38 | 0.4149 | 0.7207 | 0.831 | 78380 | 90375 | 153401 |
| Paris-Lille-3D | RandLA-Net | threshold | confidence | max prob < 0.8 | 2.836 | 68.4 | 0.3485 | 0.7501 | 0.8539 | 102617 | 116816 | 255698 |
| Paris-Lille-3D | RandLA-Net | threshold | confidence | max prob < 0.9 | 4.422 | 83 | 0.2713 | 0.7632 | 0.8677 | 126701 | 144050 | 445942 |
| Paris-Lille-3D | RandLA-Net | threshold | confidence | max prob < 0.95 | 6.1 | 90.51 | 0.2145 | 0.7713 | 0.8735 | 139633 | 158122 | 663124 |
| Paris-Lille-3D | RandLA-Net | threshold | entropy | H/lnC > 0.1 | 6.313 | 90.98 | 0.2083 | 0.7711 | 0.8738 | 140320 | 159002 | 691682 |
| Paris-Lille-3D | RandLA-Net | threshold | entropy | H/lnC > 0.2 | 4.034 | 79.63 | 0.2853 | 0.7539 | 0.8616 | 120058 | 137221 | 399002 |
| Paris-Lille-3D | RandLA-Net | threshold | entropy | H/lnC > 0.3 | 2.556 | 63 | 0.3562 | 0.7168 | 0.8344 | 90317 | 105128 | 227772 |
| Paris-Lille-3D | RandLA-Net | threshold | entropy | H/lnC > 0.4 | 1.317 | 38.23 | 0.4194 | 0.5849 | 0.7476 | 44721 | 57158 | 105827 |
| Paris-Lille-3D | RandLA-Net | threshold | entropy | H/lnC > 0.5 | 0.7559 | 25.48 | 0.4871 | 0.465 | 0.6588 | 23692 | 33567 | 53653 |
| Paris-Lille-3D | RandLA-Net | threshold | entropy | H/lnC > 0.6 | 0.4195 | 16.5 | 0.5685 | 0.3453 | 0.5537 | 11398 | 18274 | 25053 |
| Paris-Lille-3D | RandLA-Net | threshold | entropy | H/lnC > 0.7 | 0.2435 | 10.61 | 0.6294 | 0.2617 | 0.452 | 5552 | 9589 | 12488 |
| Paris-Lille-3D | RandLA-Net | threshold | entropy | H/lnC > 0.8 | 0.1365 | 6.393 | 0.6769 | 0.2349 | 0.418 | 3003 | 5344 | 6104 |
| Paris-Lille-3D | RandLA-Net | threshold | combined | margin < 0.1 OR H/lnC > 0.3 | 2.556 | 63 | 0.3562 | 0.7168 | 0.8344 | 90317 | 105128 | 227772 |
| Paris-Lille-3D | RandLA-Net | threshold | combined | max prob < 0.7 AND margin < 0.2 | 0.8558 | 31.02 | 0.5239 | 0.6963 | 0.8048 | 43203 | 49934 | 56384 |
| Paris-Lille-3D | RandLA-Net | global | all | all points (global oracle) | 100 | 100 | 0.01445 | 0.7756 | 0.8797 | 155117 | 175942 | 13638644 |
| Paris-Lille-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.01 | 0.02228 | 0.8898 | 0.5443 | 0.879 | 0.9809 | 1475 | 1646 | 1405 |
| Paris-Lille-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.025 | 0.05425 | 2.124 | 0.5336 | 0.8784 | 0.9705 | 3519 | 3888 | 3502 |
| Paris-Lille-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.05 | 0.1105 | 4.321 | 0.5329 | 0.884 | 0.9714 | 7205 | 7917 | 7144 |
| Paris-Lille-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.075 | 0.1656 | 6.337 | 0.5216 | 0.888 | 0.9758 | 10613 | 11663 | 10960 |
| Paris-Lille-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.1 | 0.218 | 8.176 | 0.5111 | 0.89 | 0.9774 | 13724 | 15071 | 14750 |
| Paris-Lille-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.15 | 0.3268 | 12.19 | 0.5083 | 0.8873 | 0.9771 | 20395 | 22458 | 22236 |
| Paris-Lille-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.2 | 0.4313 | 15.71 | 0.4966 | 0.8849 | 0.974 | 26226 | 28867 | 30048 |
| Paris-Lille-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.3 | 0.6572 | 23.08 | 0.4787 | 0.8781 | 0.9728 | 38225 | 42348 | 47409 |
| Paris-Lille-3D | PointNet++ MSG | threshold | margin | p1-p2 < 0.5 | 1.172 | 37.52 | 0.4362 | 0.8698 | 0.9711 | 61556 | 68724 | 91477 |
| Paris-Lille-3D | PointNet++ MSG | threshold | confidence | max prob < 0.4 | 0.02576 | 1.152 | 0.6093 | 0.4922 | 0.8407 | 1069 | 1826 | 1393 |
| Paris-Lille-3D | PointNet++ MSG | threshold | confidence | max prob < 0.5 | 0.1212 | 5.031 | 0.5659 | 0.679 | 0.9152 | 6443 | 8684 | 7278 |
| Paris-Lille-3D | PointNet++ MSG | threshold | confidence | max prob < 0.6 | 0.5319 | 19.38 | 0.4965 | 0.8353 | 0.9623 | 30532 | 35175 | 37062 |
| Paris-Lille-3D | PointNet++ MSG | threshold | confidence | max prob < 0.7 | 0.9915 | 33.17 | 0.4559 | 0.8518 | 0.967 | 53283 | 60489 | 74653 |
| Paris-Lille-3D | PointNet++ MSG | threshold | confidence | max prob < 0.8 | 1.571 | 47.16 | 0.409 | 0.8597 | 0.9681 | 76460 | 86107 | 128532 |
| Paris-Lille-3D | PointNet++ MSG | threshold | confidence | max prob < 0.9 | 2.513 | 64.74 | 0.3511 | 0.8655 | 0.9689 | 105674 | 118291 | 225604 |
| Paris-Lille-3D | PointNet++ MSG | threshold | confidence | max prob < 0.95 | 3.504 | 76.2 | 0.2964 | 0.8734 | 0.9705 | 125518 | 139478 | 341167 |
| Paris-Lille-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.1 | 3.524 | 76.04 | 0.2941 | 0.8715 | 0.9699 | 124982 | 139099 | 344285 |
| Paris-Lille-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.2 | 2.132 | 58.39 | 0.3732 | 0.8538 | 0.9658 | 94011 | 106344 | 184967 |
| Paris-Lille-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.3 | 1.095 | 36.46 | 0.4538 | 0.8139 | 0.9552 | 55960 | 65677 | 82757 |
| Paris-Lille-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.4 | 0.3405 | 12.53 | 0.5015 | 0.64 | 0.9143 | 15127 | 21610 | 23491 |
| Paris-Lille-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.5 | 0.1367 | 5.275 | 0.526 | 0.5993 | 0.8689 | 5962 | 8645 | 8966 |
| Paris-Lille-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.6 | 0.04321 | 1.685 | 0.5313 | 0.5335 | 0.802 | 1695 | 2548 | 2803 |
| Paris-Lille-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.7 | 0.0121 | 0.4974 | 0.5603 | 0.3646 | 0.678 | 342 | 636 | 736 |
| Paris-Lille-3D | PointNet++ MSG | threshold | entropy | H/lnC > 0.8 | 0.002124 | 0.09332 | 0.5986 | 0.642 | 0.7386 | 113 | 130 | 118 |
| Paris-Lille-3D | PointNet++ MSG | threshold | combined | margin < 0.1 OR H/lnC > 0.3 | 1.095 | 36.46 | 0.4538 | 0.8139 | 0.9552 | 55960 | 65677 | 82757 |
| Paris-Lille-3D | PointNet++ MSG | threshold | combined | max prob < 0.7 AND margin < 0.2 | 0.4313 | 15.71 | 0.4966 | 0.8849 | 0.974 | 26226 | 28867 | 30048 |
| Paris-Lille-3D | PointNet++ MSG | global | all | all points (global oracle) | 100 | 100 | 0.01363 | 0.8741 | 0.9681 | 164853 | 182570 | 13650057 |
| Paris-Lille-3D | DGCNN | threshold | margin | p1-p2 < 0.01 | 0.05359 | 1.564 | 0.6095 | 0.7628 | 0.9139 | 3448 | 4131 | 2896 |
| Paris-Lille-3D | DGCNN | threshold | margin | p1-p2 < 0.025 | 0.1303 | 3.62 | 0.5802 | 0.7499 | 0.9113 | 7843 | 9531 | 7566 |
| Paris-Lille-3D | DGCNN | threshold | margin | p1-p2 < 0.05 | 0.2589 | 6.961 | 0.5613 | 0.76 | 0.9158 | 15286 | 18419 | 15718 |
| Paris-Lille-3D | DGCNN | threshold | margin | p1-p2 < 0.075 | 0.3842 | 10.27 | 0.5582 | 0.757 | 0.9195 | 22464 | 27286 | 23489 |
| Paris-Lille-3D | DGCNN | threshold | margin | p1-p2 < 0.1 | 0.5085 | 13.36 | 0.5486 | 0.76 | 0.922 | 29338 | 35593 | 31765 |
| Paris-Lille-3D | DGCNN | threshold | margin | p1-p2 < 0.15 | 0.7468 | 18.99 | 0.531 | 0.7594 | 0.9257 | 41676 | 50799 | 48463 |
| Paris-Lille-3D | DGCNN | threshold | margin | p1-p2 < 0.2 | 0.9805 | 24.24 | 0.5162 | 0.7592 | 0.9282 | 53173 | 65006 | 65650 |
| Paris-Lille-3D | DGCNN | threshold | margin | p1-p2 < 0.3 | 1.446 | 34.05 | 0.4917 | 0.7625 | 0.9327 | 75027 | 91778 | 101712 |
| Paris-Lille-3D | DGCNN | threshold | margin | p1-p2 < 0.5 | 2.459 | 51.3 | 0.4357 | 0.7644 | 0.9378 | 113310 | 139011 | 192022 |
| Paris-Lille-3D | DGCNN | threshold | confidence | max prob < 0.4 | 0.1609 | 4.899 | 0.6358 | 0.469 | 0.7852 | 6638 | 11114 | 8109 |
| Paris-Lille-3D | DGCNN | threshold | confidence | max prob < 0.5 | 0.5211 | 13.88 | 0.5562 | 0.598 | 0.8584 | 23984 | 34430 | 32007 |
| Paris-Lille-3D | DGCNN | threshold | confidence | max prob < 0.6 | 1.357 | 32.24 | 0.496 | 0.7172 | 0.9154 | 66802 | 85260 | 94647 |
| Paris-Lille-3D | DGCNN | threshold | confidence | max prob < 0.7 | 2.241 | 48.28 | 0.4498 | 0.745 | 0.9294 | 103930 | 129648 | 170650 |
| Paris-Lille-3D | DGCNN | threshold | confidence | max prob < 0.8 | 3.347 | 62.85 | 0.3921 | 0.7606 | 0.9331 | 138124 | 169450 | 281552 |
| Paris-Lille-3D | DGCNN | threshold | confidence | max prob < 0.9 | 5.074 | 77.02 | 0.3169 | 0.7641 | 0.9298 | 170043 | 206931 | 479622 |
| Paris-Lille-3D | DGCNN | threshold | confidence | max prob < 0.95 | 6.808 | 85.52 | 0.2623 | 0.7594 | 0.9278 | 187631 | 229255 | 695068 |
| Paris-Lille-3D | DGCNN | threshold | entropy | H/lnC > 0.1 | 6.91 | 86.02 | 0.2599 | 0.7562 | 0.9265 | 187955 | 230282 | 707700 |
| Paris-Lille-3D | DGCNN | threshold | entropy | H/lnC > 0.2 | 4.498 | 73.32 | 0.3403 | 0.7559 | 0.9271 | 160140 | 196405 | 410674 |
| Paris-Lille-3D | DGCNN | threshold | entropy | H/lnC > 0.3 | 2.718 | 54.03 | 0.4151 | 0.7191 | 0.9175 | 112273 | 143254 | 220005 |
| Paris-Lille-3D | DGCNN | threshold | entropy | H/lnC > 0.4 | 1.264 | 27.7 | 0.4576 | 0.6035 | 0.8687 | 48295 | 69522 | 94856 |
| Paris-Lille-3D | DGCNN | threshold | entropy | H/lnC > 0.5 | 0.652 | 15.9 | 0.509 | 0.5278 | 0.8263 | 24242 | 37951 | 44300 |
| Paris-Lille-3D | DGCNN | threshold | entropy | H/lnC > 0.6 | 0.2857 | 7.528 | 0.5501 | 0.4584 | 0.7636 | 9970 | 16609 | 17787 |
| Paris-Lille-3D | DGCNN | threshold | entropy | H/lnC > 0.7 | 0.08585 | 2.289 | 0.5567 | 0.4094 | 0.6956 | 2708 | 4601 | 5267 |
| Paris-Lille-3D | DGCNN | threshold | entropy | H/lnC > 0.8 | 0.01416 | 0.3914 | 0.5773 | 0.3899 | 0.6295 | 441 | 712 | 828 |
| Paris-Lille-3D | DGCNN | threshold | combined | margin < 0.1 OR H/lnC > 0.3 | 2.718 | 54.03 | 0.4151 | 0.7191 | 0.9175 | 112273 | 143254 | 220005 |
| Paris-Lille-3D | DGCNN | threshold | combined | max prob < 0.7 AND margin < 0.2 | 0.9805 | 24.24 | 0.5162 | 0.7592 | 0.9282 | 53173 | 65006 | 65650 |
| Paris-Lille-3D | DGCNN | global | all | all points (global oracle) | 100 | 100 | 0.02088 | 0.766 | 0.9275 | 221341 | 268007 | 13549703 |
| Paris-Lille-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.01 | 0.09972 | 1.732 | 0.5909 | 0.6359 | 0.9046 | 5186 | 7377 | 5645 |
| Paris-Lille-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.025 | 0.2426 | 4.33 | 0.6073 | 0.638 | 0.9059 | 13006 | 18468 | 13183 |
| Paris-Lille-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.05 | 0.4817 | 8.471 | 0.5984 | 0.6454 | 0.9049 | 25744 | 36096 | 26773 |
| Paris-Lille-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.075 | 0.7139 | 12.4 | 0.5911 | 0.6443 | 0.9073 | 37624 | 52981 | 40400 |
| Paris-Lille-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.1 | 0.9392 | 16.12 | 0.584 | 0.6438 | 0.907 | 48863 | 68840 | 54068 |
| Paris-Lille-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.15 | 1.396 | 23.38 | 0.57 | 0.6413 | 0.9054 | 70603 | 99682 | 83053 |
| Paris-Lille-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.2 | 1.843 | 30.08 | 0.5554 | 0.6435 | 0.9062 | 91150 | 128356 | 113367 |
| Paris-Lille-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.3 | 2.728 | 41.96 | 0.5233 | 0.6453 | 0.9097 | 127487 | 179714 | 179964 |
| Paris-Lille-3D | KPConv (rigid) | threshold | margin | p1-p2 < 0.5 | 4.649 | 62.2 | 0.4552 | 0.6451 | 0.9094 | 188938 | 266351 | 350521 |
| Paris-Lille-3D | KPConv (rigid) | threshold | confidence | max prob < 0.4 | 0.5262 | 9.812 | 0.6345 | 0.468 | 0.8063 | 21621 | 37252 | 26619 |
| Paris-Lille-3D | KPConv (rigid) | threshold | confidence | max prob < 0.5 | 1.733 | 28.88 | 0.5671 | 0.5801 | 0.8758 | 78893 | 119102 | 103796 |
| Paris-Lille-3D | KPConv (rigid) | threshold | confidence | max prob < 0.6 | 3.221 | 47.91 | 0.5061 | 0.6221 | 0.8978 | 140346 | 202532 | 220150 |
| Paris-Lille-3D | KPConv (rigid) | threshold | confidence | max prob < 0.7 | 4.88 | 64.17 | 0.4475 | 0.6333 | 0.9018 | 191343 | 272495 | 373119 |
| Paris-Lille-3D | KPConv (rigid) | threshold | confidence | max prob < 0.8 | 6.959 | 77.36 | 0.3783 | 0.646 | 0.9082 | 235314 | 330865 | 598722 |
| Paris-Lille-3D | KPConv (rigid) | threshold | confidence | max prob < 0.9 | 11.14 | 88.14 | 0.2691 | 0.6575 | 0.9128 | 272863 | 378828 | 1127039 |
| Paris-Lille-3D | KPConv (rigid) | threshold | confidence | max prob < 0.95 | 17.1 | 93.72 | 0.1864 | 0.6615 | 0.9155 | 291904 | 404002 | 1925757 |
| Paris-Lille-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.1 | 19.44 | 94.84 | 0.166 | 0.6615 | 0.9156 | 295404 | 408909 | 2243648 |
| Paris-Lille-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.2 | 11.15 | 88.08 | 0.2688 | 0.656 | 0.9123 | 272057 | 378342 | 1128242 |
| Paris-Lille-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.3 | 7.574 | 79.5 | 0.3572 | 0.6434 | 0.9064 | 240869 | 339304 | 673783 |
| Paris-Lille-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.4 | 5.173 | 64.62 | 0.425 | 0.6177 | 0.8945 | 187962 | 272159 | 411625 |
| Paris-Lille-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.5 | 2.911 | 41.15 | 0.4811 | 0.5685 | 0.857 | 110175 | 166081 | 209029 |
| Paris-Lille-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.6 | 1.196 | 18.38 | 0.5231 | 0.4832 | 0.7683 | 41823 | 66509 | 78904 |
| Paris-Lille-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.7 | 0.349 | 5.778 | 0.5632 | 0.4186 | 0.7313 | 11387 | 19896 | 21096 |
| Paris-Lille-3D | KPConv (rigid) | threshold | entropy | H/lnC > 0.8 | 0.05443 | 0.9945 | 0.6217 | 0.2951 | 0.5958 | 1382 | 2790 | 2850 |
| Paris-Lille-3D | KPConv (rigid) | threshold | combined | margin < 0.1 OR H/lnC > 0.3 | 7.574 | 79.5 | 0.3572 | 0.6434 | 0.9064 | 240869 | 339304 | 673783 |
| Paris-Lille-3D | KPConv (rigid) | threshold | combined | max prob < 0.7 AND margin < 0.2 | 1.843 | 30.08 | 0.5554 | 0.6435 | 0.9062 | 91150 | 128356 | 113367 |
| Paris-Lille-3D | KPConv (rigid) | global | all | all points (global oracle) | 100 | 100 | 0.03403 | 0.6612 | 0.916 | 311355 | 431321 | 13367774 |
