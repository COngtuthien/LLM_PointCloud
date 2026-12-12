**T14. Uncertainty-selection budgets vs matched random selection (validation).**

| dataset | model | policy | score | rule | selected_pct | errors_captured_pct | error_rate_in_selection | top2_recovery_sel_errors | top3_recovery_sel_errors | recoverable_top2_raw | recoverable_top3_raw | correct_selected_raw |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | budget | margin | top 1% most uncertain | 1 | 9.666 | 0.4799 | 0.7599 | 0.885 | 14536 | 16930 | 20735 |
| Toronto-3D | RandLA-Net | budget | margin | top 2% most uncertain | 2 | 15.45 | 0.3836 | 0.7628 | 0.8873 | 23326 | 27134 | 49148 |
| Toronto-3D | RandLA-Net | budget | margin | top 5% most uncertain | 5 | 24.23 | 0.2406 | 0.8187 | 0.9139 | 39267 | 43831 | 151361 |
| Toronto-3D | RandLA-Net | budget | margin | top 10% most uncertain | 10 | 37.09 | 0.1841 | 0.8709 | 0.9391 | 63920 | 68925 | 325244 |
| Toronto-3D | RandLA-Net | budget | margin | top 15% most uncertain | 15 | 47.68 | 0.1578 | 0.8949 | 0.95 | 84449 | 89644 | 503595 |
| Toronto-3D | RandLA-Net | budget | margin | top 20% most uncertain | 20 | 55.67 | 0.1382 | 0.9052 | 0.9548 | 99733 | 105201 | 687101 |
| Toronto-3D | RandLA-Net | budget | margin | top 30% most uncertain | 30 | 68.65 | 0.1136 | 0.9144 | 0.9596 | 124226 | 130372 | 1060060 |
| Toronto-3D | RandLA-Net | budget | confidence | top 1% most uncertain | 1 | 9.674 | 0.4802 | 0.6691 | 0.845 | 12810 | 16178 | 20721 |
| Toronto-3D | RandLA-Net | budget | confidence | top 2% most uncertain | 2 | 15.76 | 0.3911 | 0.7087 | 0.864 | 22102 | 26943 | 48543 |
| Toronto-3D | RandLA-Net | budget | confidence | top 5% most uncertain | 5 | 25.2 | 0.2502 | 0.7865 | 0.8997 | 39230 | 44873 | 149445 |
| Toronto-3D | RandLA-Net | budget | confidence | top 10% most uncertain | 10 | 37.8 | 0.1876 | 0.8507 | 0.9301 | 63637 | 69572 | 323837 |
| Toronto-3D | RandLA-Net | budget | confidence | top 15% most uncertain | 15 | 48.37 | 0.1601 | 0.8801 | 0.9438 | 84243 | 90338 | 502239 |
| Toronto-3D | RandLA-Net | budget | confidence | top 20% most uncertain | 20 | 56.67 | 0.1407 | 0.8934 | 0.95 | 100188 | 106540 | 685135 |
| Toronto-3D | RandLA-Net | budget | confidence | top 30% most uncertain | 30 | 69.65 | 0.1153 | 0.9064 | 0.9563 | 124936 | 131805 | 1058087 |
| Toronto-3D | RandLA-Net | budget | entropy | top 1% most uncertain | 1 | 8.67 | 0.4304 | 0.5042 | 0.7696 | 8651 | 13205 | 22707 |
| Toronto-3D | RandLA-Net | budget | entropy | top 2% most uncertain | 2 | 14.66 | 0.364 | 0.6093 | 0.8177 | 17682 | 23728 | 50709 |
| Toronto-3D | RandLA-Net | budget | entropy | top 5% most uncertain | 5 | 25.66 | 0.2548 | 0.7342 | 0.8749 | 37287 | 44436 | 148531 |
| Toronto-3D | RandLA-Net | budget | entropy | top 10% most uncertain | 10 | 37.51 | 0.1862 | 0.8135 | 0.9122 | 60393 | 67725 | 324398 |
| Toronto-3D | RandLA-Net | budget | entropy | top 15% most uncertain | 15 | 48.72 | 0.1612 | 0.8541 | 0.9314 | 82348 | 89802 | 501542 |
| Toronto-3D | RandLA-Net | budget | entropy | top 20% most uncertain | 20 | 57.49 | 0.1427 | 0.8748 | 0.9412 | 99538 | 107087 | 683502 |
| Toronto-3D | RandLA-Net | budget | entropy | top 30% most uncertain | 30 | 71 | 0.1175 | 0.8956 | 0.9511 | 125846 | 133654 | 1055401 |
| Toronto-3D | RandLA-Net | budget | combined_rank | top 1% most uncertain | 1 | 9.644 | 0.4788 | 0.6416 | 0.831 | 12244 | 15859 | 20779 |
| Toronto-3D | RandLA-Net | budget | combined_rank | top 2% most uncertain | 2 | 15.83 | 0.393 | 0.7148 | 0.8665 | 22400 | 27155 | 48391 |
| Toronto-3D | RandLA-Net | budget | combined_rank | top 5% most uncertain | 5 | 25.17 | 0.2499 | 0.7965 | 0.9032 | 39675 | 44990 | 149513 |
| Toronto-3D | RandLA-Net | budget | combined_rank | top 10% most uncertain | 10 | 37.74 | 0.1874 | 0.8533 | 0.931 | 63729 | 69538 | 323954 |
| Toronto-3D | RandLA-Net | budget | combined_rank | top 15% most uncertain | 15 | 48.57 | 0.1608 | 0.8796 | 0.9434 | 84555 | 90687 | 501837 |
| Toronto-3D | RandLA-Net | budget | combined_rank | top 20% most uncertain | 20 | 56.78 | 0.141 | 0.8915 | 0.9493 | 100183 | 106678 | 684901 |
| Toronto-3D | RandLA-Net | budget | combined_rank | top 30% most uncertain | 30 | 70.21 | 0.1162 | 0.903 | 0.9545 | 125469 | 132628 | 1056972 |
| Toronto-3D | RandLA-Net | budget | random | random 1% (seed 0) | 1 | 0.9606 | 0.04769 | 0.8743 | 0.9537 | 1662 | 1813 | 37963 |
| Toronto-3D | RandLA-Net | budget | random | random 2% (seed 0) | 2 | 1.872 | 0.04647 | 0.885 | 0.9522 | 3279 | 3528 | 76024 |
| Toronto-3D | RandLA-Net | budget | random | random 5% (seed 0) | 5 | 4.796 | 0.04762 | 0.8838 | 0.9508 | 8389 | 9025 | 189840 |
| Toronto-3D | RandLA-Net | budget | random | random 10% (seed 0) | 10 | 9.841 | 0.04886 | 0.8884 | 0.9535 | 17302 | 18570 | 379166 |
| Toronto-3D | RandLA-Net | budget | random | random 15% (seed 0) | 15 | 14.95 | 0.04948 | 0.8902 | 0.9562 | 26342 | 28293 | 568371 |
| Toronto-3D | RandLA-Net | budget | random | random 20% (seed 0) | 20 | 19.99 | 0.04961 | 0.8926 | 0.9559 | 35307 | 37809 | 757732 |
| Toronto-3D | RandLA-Net | budget | random | random 30% (seed 0) | 30 | 29.9 | 0.04948 | 0.8936 | 0.9557 | 52882 | 56557 | 1136741 |
| Toronto-3D | PointNet++ MSG | budget | margin | top 1% most uncertain | 1 | 7.112 | 0.4607 | 0.9116 | 0.9636 | 16741 | 17696 | 21500 |
| Toronto-3D | PointNet++ MSG | budget | margin | top 2% most uncertain | 2 | 13.62 | 0.4412 | 0.9158 | 0.9666 | 32216 | 34003 | 44555 |
| Toronto-3D | PointNet++ MSG | budget | margin | top 5% most uncertain | 5 | 30.58 | 0.3961 | 0.928 | 0.9715 | 73269 | 76703 | 120374 |
| Toronto-3D | PointNet++ MSG | budget | margin | top 10% most uncertain | 10 | 49.45 | 0.3203 | 0.9367 | 0.9745 | 119586 | 124412 | 270972 |
| Toronto-3D | PointNet++ MSG | budget | margin | top 15% most uncertain | 15 | 62.21 | 0.2686 | 0.9391 | 0.9762 | 150842 | 156810 | 437333 |
| Toronto-3D | PointNet++ MSG | budget | margin | top 20% most uncertain | 20 | 70.87 | 0.2295 | 0.9404 | 0.977 | 172086 | 178772 | 614296 |
| Toronto-3D | PointNet++ MSG | budget | margin | top 30% most uncertain | 30 | 79.66 | 0.172 | 0.9375 | 0.9763 | 192821 | 200816 | 990239 |
| Toronto-3D | PointNet++ MSG | budget | confidence | top 1% most uncertain | 1 | 7.294 | 0.4724 | 0.6874 | 0.876 | 12945 | 16496 | 21032 |
| Toronto-3D | PointNet++ MSG | budget | confidence | top 2% most uncertain | 2 | 14.11 | 0.4571 | 0.8218 | 0.9302 | 29948 | 33900 | 43285 |
| Toronto-3D | PointNet++ MSG | budget | confidence | top 5% most uncertain | 5 | 31.2 | 0.4042 | 0.899 | 0.9605 | 72422 | 77379 | 118762 |
| Toronto-3D | PointNet++ MSG | budget | confidence | top 10% most uncertain | 10 | 50.2 | 0.3251 | 0.9231 | 0.9698 | 119638 | 125691 | 269037 |
| Toronto-3D | PointNet++ MSG | budget | confidence | top 15% most uncertain | 15 | 62.93 | 0.2717 | 0.9307 | 0.9733 | 151217 | 158141 | 435484 |
| Toronto-3D | PointNet++ MSG | budget | confidence | top 20% most uncertain | 20 | 71.5 | 0.2316 | 0.9339 | 0.9747 | 172417 | 179939 | 612662 |
| Toronto-3D | PointNet++ MSG | budget | confidence | top 30% most uncertain | 30 | 80.31 | 0.1734 | 0.9335 | 0.9754 | 193585 | 202264 | 988549 |
| Toronto-3D | PointNet++ MSG | budget | entropy | top 1% most uncertain | 1 | 7.256 | 0.4699 | 0.6322 | 0.8521 | 11843 | 15963 | 21130 |
| Toronto-3D | PointNet++ MSG | budget | entropy | top 2% most uncertain | 2 | 12.45 | 0.4032 | 0.6547 | 0.8683 | 21047 | 27914 | 47581 |
| Toronto-3D | PointNet++ MSG | budget | entropy | top 5% most uncertain | 5 | 29.43 | 0.3812 | 0.8317 | 0.9366 | 63201 | 71173 | 123332 |
| Toronto-3D | PointNet++ MSG | budget | entropy | top 10% most uncertain | 10 | 51.03 | 0.3305 | 0.8991 | 0.9622 | 118474 | 126791 | 266897 |
| Toronto-3D | PointNet++ MSG | budget | entropy | top 15% most uncertain | 15 | 64.05 | 0.2766 | 0.9159 | 0.9691 | 151470 | 160257 | 432591 |
| Toronto-3D | PointNet++ MSG | budget | entropy | top 20% most uncertain | 20 | 72.76 | 0.2356 | 0.9237 | 0.9723 | 173531 | 182658 | 609419 |
| Toronto-3D | PointNet++ MSG | budget | entropy | top 30% most uncertain | 30 | 81.42 | 0.1758 | 0.9271 | 0.9739 | 194899 | 204733 | 985691 |
| Toronto-3D | PointNet++ MSG | budget | combined_rank | top 1% most uncertain | 1.001 | 7.609 | 0.4924 | 0.7079 | 0.8851 | 13908 | 17389 | 20257 |
| Toronto-3D | PointNet++ MSG | budget | combined_rank | top 2% most uncertain | 2 | 14.14 | 0.4579 | 0.8211 | 0.9302 | 29977 | 33962 | 43218 |
| Toronto-3D | PointNet++ MSG | budget | combined_rank | top 5% most uncertain | 5 | 31.3 | 0.4055 | 0.8968 | 0.9591 | 72482 | 77513 | 118498 |
| Toronto-3D | PointNet++ MSG | budget | combined_rank | top 10% most uncertain | 10 | 50.54 | 0.3274 | 0.9206 | 0.9691 | 120141 | 126476 | 268136 |
| Toronto-3D | PointNet++ MSG | budget | combined_rank | top 15% most uncertain | 15 | 63.29 | 0.2733 | 0.9286 | 0.9727 | 151749 | 158963 | 434539 |
| Toronto-3D | PointNet++ MSG | budget | combined_rank | top 20% most uncertain | 20 | 72 | 0.2332 | 0.9313 | 0.9739 | 173125 | 181061 | 611373 |
| Toronto-3D | PointNet++ MSG | budget | combined_rank | top 30% most uncertain | 30 | 80.65 | 0.1741 | 0.9313 | 0.9749 | 193942 | 203012 | 987673 |
| Toronto-3D | PointNet++ MSG | budget | random | random 1% (seed 0) | 1 | 0.9872 | 0.06394 | 0.918 | 0.9761 | 2340 | 2488 | 37315 |
| Toronto-3D | PointNet++ MSG | budget | random | random 2% (seed 0) | 2 | 1.857 | 0.06015 | 0.9116 | 0.9706 | 4372 | 4655 | 74933 |
| Toronto-3D | PointNet++ MSG | budget | random | random 5% (seed 0) | 5 | 4.823 | 0.06247 | 0.9089 | 0.9712 | 11318 | 12094 | 186880 |
| Toronto-3D | PointNet++ MSG | budget | random | random 10% (seed 0) | 10 | 9.816 | 0.06358 | 0.9086 | 0.9696 | 23029 | 24574 | 373297 |
| Toronto-3D | PointNet++ MSG | budget | random | random 15% (seed 0) | 15 | 14.84 | 0.06408 | 0.9112 | 0.9708 | 34916 | 37200 | 559643 |
| Toronto-3D | PointNet++ MSG | budget | random | random 20% (seed 0) | 20 | 19.81 | 0.06417 | 0.9127 | 0.9707 | 46692 | 49663 | 746127 |
| Toronto-3D | PointNet++ MSG | budget | random | random 30% (seed 0) | 30 | 29.74 | 0.06421 | 0.9121 | 0.9698 | 70038 | 74470 | 1119129 |
| Toronto-3D | DGCNN | budget | margin | top 1% most uncertain | 1 | 8.698 | 0.4468 | 0.8336 | 0.9358 | 14849 | 16670 | 22057 |
| Toronto-3D | DGCNN | budget | margin | top 2% most uncertain | 2 | 13.8 | 0.3543 | 0.8383 | 0.9363 | 23685 | 26451 | 51478 |
| Toronto-3D | DGCNN | budget | margin | top 5% most uncertain | 5 | 25.81 | 0.2652 | 0.8725 | 0.9487 | 46120 | 50145 | 146465 |
| Toronto-3D | DGCNN | budget | margin | top 10% most uncertain | 10 | 41.6 | 0.2137 | 0.9049 | 0.9611 | 77101 | 81888 | 313441 |
| Toronto-3D | DGCNN | budget | margin | top 15% most uncertain | 15 | 52.41 | 0.1795 | 0.9148 | 0.9645 | 98185 | 103524 | 490631 |
| Toronto-3D | DGCNN | budget | margin | top 20% most uncertain | 20 | 60.72 | 0.156 | 0.9203 | 0.966 | 114440 | 120131 | 672930 |
| Toronto-3D | DGCNN | budget | margin | top 30% most uncertain | 30 | 72.25 | 0.1237 | 0.9227 | 0.9662 | 136521 | 142961 | 1047961 |
| Toronto-3D | DGCNN | budget | confidence | top 1% most uncertain | 1 | 9.668 | 0.4966 | 0.7363 | 0.8893 | 14578 | 17609 | 20070 |
| Toronto-3D | DGCNN | budget | confidence | top 2% most uncertain | 2 | 15.12 | 0.3885 | 0.7846 | 0.9119 | 24303 | 28245 | 48754 |
| Toronto-3D | DGCNN | budget | confidence | top 5% most uncertain | 5 | 26.5 | 0.2723 | 0.8452 | 0.9352 | 45875 | 50760 | 145045 |
| Toronto-3D | DGCNN | budget | confidence | top 10% most uncertain | 10 | 42.43 | 0.218 | 0.8868 | 0.9512 | 77056 | 82654 | 311748 |
| Toronto-3D | DGCNN | budget | confidence | top 15% most uncertain | 15 | 53.3 | 0.1825 | 0.9021 | 0.9572 | 98468 | 104481 | 488808 |
| Toronto-3D | DGCNN | budget | confidence | top 20% most uncertain | 20 | 61.86 | 0.1589 | 0.9101 | 0.9604 | 115297 | 121674 | 670593 |
| Toronto-3D | DGCNN | budget | confidence | top 30% most uncertain | 30 | 73.14 | 0.1252 | 0.9157 | 0.9628 | 137158 | 144208 | 1046141 |
| Toronto-3D | DGCNN | budget | entropy | top 1% most uncertain | 1 | 9.501 | 0.4881 | 0.5368 | 0.7794 | 10445 | 15164 | 20407 |
| Toronto-3D | DGCNN | budget | entropy | top 2% most uncertain | 2 | 14.68 | 0.377 | 0.6225 | 0.8289 | 18714 | 24917 | 49667 |
| Toronto-3D | DGCNN | budget | entropy | top 5% most uncertain | 5 | 27.14 | 0.2788 | 0.7777 | 0.9002 | 43219 | 50027 | 143748 |
| Toronto-3D | DGCNN | budget | entropy | top 10% most uncertain | 10 | 43.29 | 0.2224 | 0.8549 | 0.9347 | 75793 | 82870 | 309987 |
| Toronto-3D | DGCNN | budget | entropy | top 15% most uncertain | 15 | 54.95 | 0.1882 | 0.8823 | 0.947 | 99295 | 106582 | 485420 |
| Toronto-3D | DGCNN | budget | entropy | top 20% most uncertain | 20 | 63.66 | 0.1635 | 0.896 | 0.9531 | 116820 | 124264 | 666905 |
| Toronto-3D | DGCNN | budget | entropy | top 30% most uncertain | 30 | 74.97 | 0.1284 | 0.907 | 0.9574 | 139257 | 146998 | 1042389 |
| Toronto-3D | DGCNN | budget | combined_rank | top 1% most uncertain | 1 | 9.69 | 0.4978 | 0.7105 | 0.8813 | 14100 | 17489 | 20023 |
| Toronto-3D | DGCNN | budget | combined_rank | top 2% most uncertain | 2 | 15.64 | 0.4018 | 0.7808 | 0.9102 | 25015 | 29160 | 47690 |
| Toronto-3D | DGCNN | budget | combined_rank | top 5% most uncertain | 5 | 26.73 | 0.2747 | 0.8427 | 0.9346 | 46139 | 51170 | 144575 |
| Toronto-3D | DGCNN | budget | combined_rank | top 10% most uncertain | 10 | 42.66 | 0.2191 | 0.8851 | 0.9504 | 77325 | 83029 | 311283 |
| Toronto-3D | DGCNN | budget | combined_rank | top 15% most uncertain | 15 | 53.77 | 0.1841 | 0.9004 | 0.9564 | 99147 | 105305 | 487849 |
| Toronto-3D | DGCNN | budget | combined_rank | top 20% most uncertain | 20 | 62.47 | 0.1605 | 0.9076 | 0.9592 | 116121 | 122723 | 669346 |
| Toronto-3D | DGCNN | budget | combined_rank | top 30% most uncertain | 30 | 73.77 | 0.1263 | 0.9132 | 0.9612 | 137958 | 145205 | 1044851 |
| Toronto-3D | DGCNN | budget | random | random 1% (seed 0) | 1 | 0.9595 | 0.04929 | 0.8804 | 0.9537 | 1730 | 1874 | 37899 |
| Toronto-3D | DGCNN | budget | random | random 2% (seed 0) | 2 | 1.862 | 0.04784 | 0.8912 | 0.9523 | 3399 | 3632 | 75915 |
| Toronto-3D | DGCNN | budget | random | random 5% (seed 0) | 5 | 4.793 | 0.04924 | 0.8891 | 0.951 | 8727 | 9335 | 189516 |
| Toronto-3D | DGCNN | budget | random | random 10% (seed 0) | 10 | 9.912 | 0.05092 | 0.8861 | 0.9518 | 17987 | 19321 | 378342 |
| Toronto-3D | DGCNN | budget | random | random 15% (seed 0) | 15 | 15 | 0.05139 | 0.8899 | 0.9537 | 27344 | 29304 | 567233 |
| Toronto-3D | DGCNN | budget | random | random 20% (seed 0) | 20 | 20.03 | 0.05146 | 0.8909 | 0.9535 | 36549 | 39120 | 756261 |
| Toronto-3D | DGCNN | budget | random | random 30% (seed 0) | 30 | 29.89 | 0.05119 | 0.8916 | 0.9534 | 54585 | 58369 | 1134698 |
| Toronto-3D | KPConv (rigid) | budget | margin | top 1% most uncertain | 1 | 9.466 | 0.5181 | 0.6866 | 0.9124 | 14181 | 18843 | 19211 |
| Toronto-3D | KPConv (rigid) | budget | margin | top 2% most uncertain | 2 | 16.39 | 0.4484 | 0.6875 | 0.9112 | 24576 | 32573 | 43979 |
| Toronto-3D | KPConv (rigid) | budget | margin | top 5% most uncertain | 5 | 29.09 | 0.3184 | 0.7101 | 0.9224 | 45062 | 58537 | 135858 |
| Toronto-3D | KPConv (rigid) | budget | margin | top 10% most uncertain | 10 | 38.43 | 0.2103 | 0.7103 | 0.9279 | 59548 | 77788 | 314808 |
| Toronto-3D | KPConv (rigid) | budget | margin | top 15% most uncertain | 15 | 46.24 | 0.1687 | 0.7338 | 0.9359 | 74028 | 94410 | 497085 |
| Toronto-3D | KPConv (rigid) | budget | margin | top 20% most uncertain | 20 | 54.48 | 0.1491 | 0.7628 | 0.944 | 90666 | 112202 | 678417 |
| Toronto-3D | KPConv (rigid) | budget | margin | top 30% most uncertain | 30 | 67.75 | 0.1236 | 0.8008 | 0.9537 | 118373 | 140974 | 1048110 |
| Toronto-3D | KPConv (rigid) | budget | confidence | top 1% most uncertain | 1 | 9.538 | 0.522 | 0.626 | 0.8877 | 13027 | 18472 | 19057 |
| Toronto-3D | KPConv (rigid) | budget | confidence | top 2% most uncertain | 2 | 16.54 | 0.4527 | 0.6641 | 0.9035 | 23968 | 32611 | 43635 |
| Toronto-3D | KPConv (rigid) | budget | confidence | top 5% most uncertain | 5 | 28.95 | 0.3169 | 0.7015 | 0.9205 | 44313 | 58146 | 136150 |
| Toronto-3D | KPConv (rigid) | budget | confidence | top 10% most uncertain | 10 | 38.39 | 0.2101 | 0.7014 | 0.926 | 58743 | 77549 | 314890 |
| Toronto-3D | KPConv (rigid) | budget | confidence | top 15% most uncertain | 15 | 45.24 | 0.1651 | 0.7179 | 0.9325 | 70856 | 92040 | 499258 |
| Toronto-3D | KPConv (rigid) | budget | confidence | top 20% most uncertain | 20 | 53.5 | 0.1464 | 0.7493 | 0.942 | 87464 | 109957 | 680556 |
| Toronto-3D | KPConv (rigid) | budget | confidence | top 30% most uncertain | 30 | 66.96 | 0.1222 | 0.7931 | 0.9523 | 115871 | 139128 | 1049835 |
| Toronto-3D | KPConv (rigid) | budget | entropy | top 1% most uncertain | 1 | 8.319 | 0.4553 | 0.5258 | 0.8497 | 9544 | 15423 | 21713 |
| Toronto-3D | KPConv (rigid) | budget | entropy | top 2% most uncertain | 2 | 15.23 | 0.4167 | 0.6061 | 0.8841 | 20136 | 29373 | 46505 |
| Toronto-3D | KPConv (rigid) | budget | entropy | top 5% most uncertain | 5 | 28.34 | 0.3102 | 0.6806 | 0.9154 | 42086 | 56604 | 137489 |
| Toronto-3D | KPConv (rigid) | budget | entropy | top 10% most uncertain | 10 | 37.92 | 0.2075 | 0.6921 | 0.9231 | 57261 | 76377 | 315904 |
| Toronto-3D | KPConv (rigid) | budget | entropy | top 15% most uncertain | 15 | 44.22 | 0.1614 | 0.7048 | 0.9304 | 68007 | 89769 | 501472 |
| Toronto-3D | KPConv (rigid) | budget | entropy | top 20% most uncertain | 20 | 51.98 | 0.1422 | 0.7357 | 0.9395 | 83429 | 106543 | 683874 |
| Toronto-3D | KPConv (rigid) | budget | entropy | top 30% most uncertain | 30 | 65.8 | 0.12 | 0.7873 | 0.9511 | 113019 | 136529 | 1052366 |
| Toronto-3D | KPConv (rigid) | budget | combined_rank | top 1% most uncertain | 1 | 9.387 | 0.5137 | 0.6043 | 0.8805 | 12376 | 18033 | 19385 |
| Toronto-3D | KPConv (rigid) | budget | combined_rank | top 2% most uncertain | 2 | 16.51 | 0.4518 | 0.6511 | 0.8987 | 23452 | 32371 | 43709 |
| Toronto-3D | KPConv (rigid) | budget | combined_rank | top 5% most uncertain | 5 | 28.78 | 0.315 | 0.6989 | 0.9197 | 43885 | 57751 | 136530 |
| Toronto-3D | KPConv (rigid) | budget | combined_rank | top 10% most uncertain | 10 | 38.24 | 0.2093 | 0.701 | 0.9257 | 58487 | 77237 | 315205 |
| Toronto-3D | KPConv (rigid) | budget | combined_rank | top 15% most uncertain | 15 | 45.26 | 0.1651 | 0.7185 | 0.9327 | 70945 | 92099 | 499220 |
| Toronto-3D | KPConv (rigid) | budget | combined_rank | top 20% most uncertain | 20 | 53.62 | 0.1467 | 0.7515 | 0.9423 | 87916 | 110246 | 680286 |
| Toronto-3D | KPConv (rigid) | budget | combined_rank | top 30% most uncertain | 30 | 67.1 | 0.1224 | 0.7941 | 0.9525 | 116258 | 139449 | 1049522 |
| Toronto-3D | KPConv (rigid) | budget | random | random 1% (seed 0) | 1 | 0.9634 | 0.05273 | 0.8478 | 0.9662 | 1782 | 2031 | 37762 |
| Toronto-3D | KPConv (rigid) | budget | random | random 2% (seed 0) | 2 | 1.931 | 0.05285 | 0.8552 | 0.9682 | 3604 | 4080 | 75515 |
| Toronto-3D | KPConv (rigid) | budget | random | random 5% (seed 0) | 5 | 4.902 | 0.05366 | 0.8506 | 0.9646 | 9098 | 10317 | 188636 |
| Toronto-3D | KPConv (rigid) | budget | random | random 10% (seed 0) | 10 | 9.962 | 0.05452 | 0.8528 | 0.966 | 18536 | 20995 | 376907 |
| Toronto-3D | KPConv (rigid) | budget | random | random 15% (seed 0) | 15 | 15.12 | 0.05516 | 0.8546 | 0.967 | 28189 | 31896 | 564975 |
| Toronto-3D | KPConv (rigid) | budget | random | random 20% (seed 0) | 20 | 20.14 | 0.05511 | 0.8568 | 0.9665 | 37646 | 42469 | 753348 |
| Toronto-3D | KPConv (rigid) | budget | random | random 30% (seed 0) | 30 | 29.96 | 0.05466 | 0.8577 | 0.9655 | 56067 | 63113 | 1130550 |
| Paris-Lille-3D | RandLA-Net | budget | margin | top 1% most uncertain | 1 | 35.15 | 0.508 | 0.7115 | 0.8169 | 50014 | 57421 | 68093 |
| Paris-Lille-3D | RandLA-Net | budget | margin | top 2% most uncertain | 2 | 56.29 | 0.4068 | 0.7421 | 0.8445 | 83560 | 95085 | 164181 |
| Paris-Lille-3D | RandLA-Net | budget | margin | top 5% most uncertain | 5 | 86.45 | 0.2499 | 0.7693 | 0.8722 | 133014 | 150799 | 519037 |
| Paris-Lille-3D | RandLA-Net | budget | margin | top 10% most uncertain | 10 | 96.8 | 0.1399 | 0.7774 | 0.8795 | 150509 | 170263 | 1190273 |
| Paris-Lille-3D | RandLA-Net | budget | margin | top 15% most uncertain | 15 | 99.13 | 0.09551 | 0.7773 | 0.8803 | 154110 | 174532 | 1877542 |
| Paris-Lille-3D | RandLA-Net | budget | margin | top 20% most uncertain | 20 | 99.76 | 0.07209 | 0.7764 | 0.8798 | 154899 | 175541 | 2568212 |
| Paris-Lille-3D | RandLA-Net | budget | margin | top 30% most uncertain | 30 | 99.99 | 0.04817 | 0.7756 | 0.8797 | 155115 | 175939 | 3951605 |
| Paris-Lille-3D | RandLA-Net | budget | confidence | top 1% most uncertain | 1 | 34.97 | 0.5055 | 0.6438 | 0.7777 | 45035 | 54401 | 68439 |
| Paris-Lille-3D | RandLA-Net | budget | confidence | top 2% most uncertain | 2 | 56.22 | 0.4063 | 0.7263 | 0.8346 | 81665 | 93850 | 164332 |
| Paris-Lille-3D | RandLA-Net | budget | confidence | top 5% most uncertain | 5 | 86.21 | 0.2492 | 0.7665 | 0.8701 | 132162 | 150034 | 519503 |
| Paris-Lille-3D | RandLA-Net | budget | confidence | top 10% most uncertain | 10 | 96.88 | 0.14 | 0.7767 | 0.8795 | 150500 | 170403 | 1190118 |
| Paris-Lille-3D | RandLA-Net | budget | confidence | top 15% most uncertain | 15 | 99.15 | 0.09553 | 0.7773 | 0.8804 | 154138 | 174576 | 1877499 |
| Paris-Lille-3D | RandLA-Net | budget | confidence | top 20% most uncertain | 20 | 99.78 | 0.07211 | 0.7764 | 0.8798 | 154947 | 175592 | 2568159 |
| Paris-Lille-3D | RandLA-Net | budget | confidence | top 30% most uncertain | 30 | 99.99 | 0.04817 | 0.7756 | 0.8797 | 155116 | 175940 | 3951603 |
| Paris-Lille-3D | RandLA-Net | budget | entropy | top 1% most uncertain | 1 | 31.47 | 0.4548 | 0.5262 | 0.7056 | 33118 | 44405 | 75452 |
| Paris-Lille-3D | RandLA-Net | budget | entropy | top 2% most uncertain | 2 | 51.61 | 0.3729 | 0.6654 | 0.8025 | 68687 | 82830 | 173556 |
| Paris-Lille-3D | RandLA-Net | budget | entropy | top 5% most uncertain | 5 | 85.82 | 0.2481 | 0.7632 | 0.8679 | 130990 | 148961 | 520297 |
| Paris-Lille-3D | RandLA-Net | budget | entropy | top 10% most uncertain | 10 | 96.88 | 0.14 | 0.7765 | 0.8794 | 150464 | 170394 | 1190099 |
| Paris-Lille-3D | RandLA-Net | budget | entropy | top 15% most uncertain | 15 | 99.16 | 0.09554 | 0.7773 | 0.8804 | 154148 | 174589 | 1877481 |
| Paris-Lille-3D | RandLA-Net | budget | entropy | top 20% most uncertain | 20 | 99.79 | 0.07211 | 0.7764 | 0.8798 | 154947 | 175596 | 2568150 |
| Paris-Lille-3D | RandLA-Net | budget | entropy | top 30% most uncertain | 30 | 99.99 | 0.04817 | 0.7756 | 0.8797 | 155116 | 175940 | 3951603 |
| Paris-Lille-3D | RandLA-Net | budget | combined_rank | top 1% most uncertain | 1 | 34.8 | 0.503 | 0.6297 | 0.7697 | 43827 | 53573 | 68784 |
| Paris-Lille-3D | RandLA-Net | budget | combined_rank | top 2% most uncertain | 2 | 56.26 | 0.4066 | 0.7202 | 0.8314 | 81049 | 93556 | 164243 |
| Paris-Lille-3D | RandLA-Net | budget | combined_rank | top 5% most uncertain | 5 | 86.19 | 0.2491 | 0.7666 | 0.8703 | 132148 | 150028 | 519541 |
| Paris-Lille-3D | RandLA-Net | budget | combined_rank | top 10% most uncertain | 10 | 96.87 | 0.14 | 0.7768 | 0.8795 | 150497 | 170387 | 1190126 |
| Paris-Lille-3D | RandLA-Net | budget | combined_rank | top 15% most uncertain | 15 | 99.15 | 0.09553 | 0.7773 | 0.8803 | 154133 | 174569 | 1877504 |
| Paris-Lille-3D | RandLA-Net | budget | combined_rank | top 20% most uncertain | 20 | 99.78 | 0.0721 | 0.7764 | 0.8798 | 154934 | 175581 | 2568174 |
| Paris-Lille-3D | RandLA-Net | budget | combined_rank | top 30% most uncertain | 30 | 99.99 | 0.04817 | 0.7756 | 0.8797 | 155116 | 175940 | 3951608 |
| Paris-Lille-3D | RandLA-Net | budget | random | random 1% (seed 0) | 1 | 1.042 | 0.01506 | 0.7893 | 0.8901 | 1645 | 1855 | 136304 |
| Paris-Lille-3D | RandLA-Net | budget | random | random 2% (seed 0) | 2 | 2.078 | 0.01502 | 0.7907 | 0.8877 | 3287 | 3690 | 272617 |
| Paris-Lille-3D | RandLA-Net | budget | random | random 5% (seed 0) | 5 | 5.162 | 0.01492 | 0.7681 | 0.8733 | 7931 | 9017 | 681608 |
| Paris-Lille-3D | RandLA-Net | budget | random | random 10% (seed 0) | 10 | 10.02 | 0.01448 | 0.7722 | 0.877 | 15471 | 17572 | 1363830 |
| Paris-Lille-3D | RandLA-Net | budget | random | random 15% (seed 0) | 15 | 15.07 | 0.01452 | 0.7771 | 0.8812 | 23422 | 26561 | 2045659 |
| Paris-Lille-3D | RandLA-Net | budget | random | random 20% (seed 0) | 20 | 20 | 0.01446 | 0.7763 | 0.8789 | 31060 | 35164 | 2727722 |
| Paris-Lille-3D | RandLA-Net | budget | random | random 30% (seed 0) | 30 | 30 | 0.01445 | 0.7769 | 0.8801 | 46613 | 52800 | 4091602 |
| Paris-Lille-3D | PointNet++ MSG | budget | margin | top 1% most uncertain | 1 | 32.91 | 0.4486 | 0.8691 | 0.9703 | 53949 | 60229 | 76313 |
| Paris-Lille-3D | PointNet++ MSG | budget | margin | top 2% most uncertain | 2 | 55.43 | 0.3777 | 0.8721 | 0.971 | 91171 | 101512 | 172233 |
| Paris-Lille-3D | PointNet++ MSG | budget | margin | top 5% most uncertain | 5 | 84.11 | 0.2293 | 0.8781 | 0.9709 | 139283 | 154011 | 533307 |
| Paris-Lille-3D | PointNet++ MSG | budget | margin | top 10% most uncertain | 10 | 93.02 | 0.1268 | 0.879 | 0.9714 | 154194 | 170405 | 1208448 |
| Paris-Lille-3D | PointNet++ MSG | budget | margin | top 15% most uncertain | 15 | 95.68 | 0.08693 | 0.8778 | 0.9703 | 158405 | 175081 | 1895350 |
| Paris-Lille-3D | PointNet++ MSG | budget | margin | top 20% most uncertain | 20 | 97.95 | 0.06674 | 0.8779 | 0.97 | 162163 | 179172 | 2583010 |
| Paris-Lille-3D | PointNet++ MSG | budget | margin | top 30% most uncertain | 30 | 99.65 | 0.04527 | 0.876 | 0.9692 | 164633 | 182151 | 3963658 |
| Paris-Lille-3D | PointNet++ MSG | budget | confidence | top 1% most uncertain | 1 | 33.36 | 0.4547 | 0.8522 | 0.9672 | 53623 | 60857 | 75464 |
| Paris-Lille-3D | PointNet++ MSG | budget | confidence | top 2% most uncertain | 2 | 55.91 | 0.381 | 0.8621 | 0.9675 | 90894 | 102014 | 171336 |
| Paris-Lille-3D | PointNet++ MSG | budget | confidence | top 5% most uncertain | 5 | 84.02 | 0.229 | 0.8771 | 0.9707 | 138989 | 153818 | 533472 |
| Paris-Lille-3D | PointNet++ MSG | budget | confidence | top 10% most uncertain | 10 | 93 | 0.1267 | 0.8785 | 0.9714 | 154073 | 170369 | 1208475 |
| Paris-Lille-3D | PointNet++ MSG | budget | confidence | top 15% most uncertain | 15 | 95.59 | 0.08684 | 0.8772 | 0.97 | 158124 | 174856 | 1895529 |
| Paris-Lille-3D | PointNet++ MSG | budget | confidence | top 20% most uncertain | 20 | 97.8 | 0.06664 | 0.8777 | 0.9698 | 161891 | 178887 | 2583283 |
| Paris-Lille-3D | PointNet++ MSG | budget | confidence | top 30% most uncertain | 30 | 99.68 | 0.04528 | 0.8758 | 0.9689 | 164627 | 182145 | 3963616 |
| Paris-Lille-3D | PointNet++ MSG | budget | entropy | top 1% most uncertain | 1 | 33.82 | 0.4609 | 0.8047 | 0.953 | 51331 | 60789 | 74603 |
| Paris-Lille-3D | PointNet++ MSG | budget | entropy | top 2% most uncertain | 2 | 56.35 | 0.3839 | 0.8518 | 0.965 | 90519 | 102546 | 170510 |
| Paris-Lille-3D | PointNet++ MSG | budget | entropy | top 5% most uncertain | 5 | 83.87 | 0.2286 | 0.8764 | 0.9707 | 138620 | 153539 | 533759 |
| Paris-Lille-3D | PointNet++ MSG | budget | entropy | top 10% most uncertain | 10 | 92.98 | 0.1267 | 0.8783 | 0.9714 | 154017 | 170333 | 1208511 |
| Paris-Lille-3D | PointNet++ MSG | budget | entropy | top 15% most uncertain | 15 | 95.56 | 0.08682 | 0.877 | 0.9699 | 158039 | 174779 | 1895588 |
| Paris-Lille-3D | PointNet++ MSG | budget | entropy | top 20% most uncertain | 20 | 97.71 | 0.06658 | 0.8775 | 0.9698 | 161709 | 178708 | 2583453 |
| Paris-Lille-3D | PointNet++ MSG | budget | entropy | top 30% most uncertain | 30 | 99.67 | 0.04528 | 0.8758 | 0.9689 | 164624 | 182142 | 3963618 |
| Paris-Lille-3D | PointNet++ MSG | budget | combined_rank | top 1% most uncertain | 1 | 33.74 | 0.4598 | 0.8406 | 0.9642 | 53496 | 61356 | 74752 |
| Paris-Lille-3D | PointNet++ MSG | budget | combined_rank | top 2% most uncertain | 2 | 56 | 0.3816 | 0.8599 | 0.967 | 90822 | 102133 | 171154 |
| Paris-Lille-3D | PointNet++ MSG | budget | combined_rank | top 5% most uncertain | 5 | 84.03 | 0.229 | 0.8772 | 0.9707 | 139010 | 153831 | 533465 |
| Paris-Lille-3D | PointNet++ MSG | budget | combined_rank | top 10% most uncertain | 10 | 93.02 | 0.1268 | 0.8785 | 0.9713 | 154101 | 170397 | 1208445 |
| Paris-Lille-3D | PointNet++ MSG | budget | combined_rank | top 15% most uncertain | 15 | 95.61 | 0.08686 | 0.8772 | 0.97 | 158171 | 174896 | 1895491 |
| Paris-Lille-3D | PointNet++ MSG | budget | combined_rank | top 20% most uncertain | 20 | 97.84 | 0.06667 | 0.8778 | 0.9699 | 161967 | 178973 | 2583205 |
| Paris-Lille-3D | PointNet++ MSG | budget | combined_rank | top 30% most uncertain | 30 | 99.66 | 0.04527 | 0.8759 | 0.9691 | 164623 | 182141 | 3963655 |
| Paris-Lille-3D | PointNet++ MSG | budget | random | random 1% (seed 0) | 1 | 0.9635 | 0.01313 | 0.8723 | 0.9631 | 1585 | 1750 | 136571 |
| Paris-Lille-3D | PointNet++ MSG | budget | random | random 2% (seed 0) | 2 | 2.035 | 0.01387 | 0.8765 | 0.9677 | 3364 | 3714 | 272936 |
| Paris-Lille-3D | PointNet++ MSG | budget | random | random 5% (seed 0) | 5 | 5.052 | 0.01377 | 0.8727 | 0.9716 | 8315 | 9257 | 682405 |
| Paris-Lille-3D | PointNet++ MSG | budget | random | random 10% (seed 0) | 10 | 9.94 | 0.01355 | 0.8725 | 0.9698 | 16356 | 18180 | 1365120 |
| Paris-Lille-3D | PointNet++ MSG | budget | random | random 15% (seed 0) | 15 | 15 | 0.01363 | 0.8714 | 0.9693 | 24648 | 27419 | 2047514 |
| Paris-Lille-3D | PointNet++ MSG | budget | random | random 20% (seed 0) | 20 | 19.93 | 0.01358 | 0.8714 | 0.9695 | 32760 | 36447 | 2730138 |
| Paris-Lille-3D | PointNet++ MSG | budget | random | random 30% (seed 0) | 30 | 29.86 | 0.01357 | 0.8735 | 0.9695 | 49192 | 54600 | 4095279 |
| Paris-Lille-3D | DGCNN | budget | margin | top 1% most uncertain | 1 | 24.66 | 0.5149 | 0.7593 | 0.9287 | 54104 | 66170 | 67136 |
| Paris-Lille-3D | DGCNN | budget | margin | top 2% most uncertain | 2 | 44.28 | 0.4623 | 0.7615 | 0.9354 | 97422 | 119678 | 148834 |
| Paris-Lille-3D | DGCNN | budget | margin | top 5% most uncertain | 5 | 76.37 | 0.3189 | 0.7693 | 0.9325 | 169764 | 205775 | 471257 |
| Paris-Lille-3D | DGCNN | budget | margin | top 10% most uncertain | 10 | 94.16 | 0.1966 | 0.7609 | 0.9266 | 207024 | 252114 | 1111794 |
| Paris-Lille-3D | DGCNN | budget | margin | top 15% most uncertain | 15 | 98.02 | 0.1364 | 0.7643 | 0.9274 | 216467 | 262655 | 1792582 |
| Paris-Lille-3D | DGCNN | budget | margin | top 20% most uncertain | 20 | 99.4 | 0.1038 | 0.766 | 0.9276 | 220020 | 266419 | 2480513 |
| Paris-Lille-3D | DGCNN | budget | margin | top 30% most uncertain | 30 | 99.95 | 0.06957 | 0.7661 | 0.9276 | 221254 | 267898 | 3862790 |
| Paris-Lille-3D | DGCNN | budget | confidence | top 1% most uncertain | 1 | 24.76 | 0.517 | 0.6914 | 0.9016 | 49473 | 64510 | 66839 |
| Paris-Lille-3D | DGCNN | budget | confidence | top 2% most uncertain | 2 | 44.27 | 0.4622 | 0.7391 | 0.9274 | 94540 | 118624 | 148860 |
| Paris-Lille-3D | DGCNN | budget | confidence | top 5% most uncertain | 5 | 76.58 | 0.3198 | 0.7642 | 0.9299 | 169101 | 205772 | 470660 |
| Paris-Lille-3D | DGCNN | budget | confidence | top 10% most uncertain | 10 | 94.09 | 0.1965 | 0.7602 | 0.9264 | 206668 | 251868 | 1111993 |
| Paris-Lille-3D | DGCNN | budget | confidence | top 15% most uncertain | 15 | 98.03 | 0.1365 | 0.7642 | 0.9274 | 216453 | 262675 | 1792552 |
| Paris-Lille-3D | DGCNN | budget | confidence | top 20% most uncertain | 20 | 99.38 | 0.1037 | 0.7658 | 0.9275 | 219890 | 266326 | 2480589 |
| Paris-Lille-3D | DGCNN | budget | confidence | top 30% most uncertain | 30 | 99.95 | 0.06957 | 0.7661 | 0.9276 | 221254 | 267898 | 3862785 |
| Paris-Lille-3D | DGCNN | budget | entropy | top 1% most uncertain | 1 | 22.85 | 0.4771 | 0.5774 | 0.8555 | 38128 | 56489 | 72356 |
| Paris-Lille-3D | DGCNN | budget | entropy | top 2% most uncertain | 2 | 41.13 | 0.4294 | 0.6619 | 0.898 | 78658 | 106713 | 157937 |
| Paris-Lille-3D | DGCNN | budget | entropy | top 5% most uncertain | 5 | 76.74 | 0.3204 | 0.7581 | 0.9274 | 168083 | 205631 | 470210 |
| Paris-Lille-3D | DGCNN | budget | entropy | top 10% most uncertain | 10 | 93.96 | 0.1962 | 0.7595 | 0.9261 | 206194 | 251434 | 1112379 |
| Paris-Lille-3D | DGCNN | budget | entropy | top 15% most uncertain | 15 | 98.02 | 0.1364 | 0.7641 | 0.9273 | 216414 | 262647 | 1792567 |
| Paris-Lille-3D | DGCNN | budget | entropy | top 20% most uncertain | 20 | 99.32 | 0.1037 | 0.7656 | 0.9274 | 219700 | 266147 | 2480758 |
| Paris-Lille-3D | DGCNN | budget | entropy | top 30% most uncertain | 30 | 99.95 | 0.06957 | 0.7661 | 0.9276 | 221255 | 267900 | 3862780 |
| Paris-Lille-3D | DGCNN | budget | combined_rank | top 1% most uncertain | 1 | 24.69 | 0.5155 | 0.6748 | 0.8965 | 48136 | 63950 | 67051 |
| Paris-Lille-3D | DGCNN | budget | combined_rank | top 2% most uncertain | 2 | 44.19 | 0.4613 | 0.7285 | 0.9235 | 93011 | 117911 | 149091 |
| Paris-Lille-3D | DGCNN | budget | combined_rank | top 5% most uncertain | 5 | 76.67 | 0.3202 | 0.7636 | 0.9296 | 169163 | 205939 | 470400 |
| Paris-Lille-3D | DGCNN | budget | combined_rank | top 10% most uncertain | 10 | 94.1 | 0.1965 | 0.7602 | 0.9264 | 206685 | 251870 | 1111981 |
| Paris-Lille-3D | DGCNN | budget | combined_rank | top 15% most uncertain | 15 | 98.03 | 0.1365 | 0.7643 | 0.9274 | 216487 | 262701 | 1792545 |
| Paris-Lille-3D | DGCNN | budget | combined_rank | top 20% most uncertain | 20 | 99.39 | 0.1038 | 0.7658 | 0.9275 | 219925 | 266355 | 2480562 |
| Paris-Lille-3D | DGCNN | budget | combined_rank | top 30% most uncertain | 30 | 99.95 | 0.06957 | 0.7661 | 0.9276 | 221255 | 267899 | 3862782 |
| Paris-Lille-3D | DGCNN | budget | random | random 1% (seed 0) | 1 | 1.043 | 0.02178 | 0.7545 | 0.9194 | 2274 | 2771 | 135374 |
| Paris-Lille-3D | DGCNN | budget | random | random 2% (seed 0) | 2 | 2.053 | 0.02144 | 0.7457 | 0.9198 | 4424 | 5457 | 270841 |
| Paris-Lille-3D | DGCNN | budget | random | random 5% (seed 0) | 5 | 5.005 | 0.0209 | 0.7589 | 0.9234 | 10974 | 13354 | 677472 |
| Paris-Lille-3D | DGCNN | budget | random | random 10% (seed 0) | 10 | 10.02 | 0.02091 | 0.7629 | 0.924 | 22079 | 26742 | 1354924 |
| Paris-Lille-3D | DGCNN | budget | random | random 15% (seed 0) | 15 | 15.05 | 0.02095 | 0.7651 | 0.9247 | 33272 | 40211 | 2032314 |
| Paris-Lille-3D | DGCNN | budget | random | random 20% (seed 0) | 20 | 19.96 | 0.02084 | 0.7642 | 0.9255 | 44070 | 53375 | 2710062 |
| Paris-Lille-3D | DGCNN | budget | random | random 30% (seed 0) | 30 | 29.85 | 0.02078 | 0.7616 | 0.9265 | 65696 | 79919 | 4065336 |
| Paris-Lille-3D | KPConv (rigid) | budget | margin | top 1% most uncertain | 1 | 17.1 | 0.5817 | 0.6421 | 0.9064 | 51690 | 72961 | 57890 |
| Paris-Lille-3D | KPConv (rigid) | budget | margin | top 2% most uncertain | 2 | 32.37 | 0.5507 | 0.644 | 0.9068 | 98162 | 138214 | 124362 |
| Paris-Lille-3D | KPConv (rigid) | budget | margin | top 5% most uncertain | 5 | 65.09 | 0.443 | 0.6454 | 0.9092 | 197816 | 278662 | 385437 |
| Paris-Lille-3D | KPConv (rigid) | budget | margin | top 10% most uncertain | 10 | 86.07 | 0.2928 | 0.6572 | 0.9122 | 266357 | 369684 | 978602 |
| Paris-Lille-3D | KPConv (rigid) | budget | margin | top 15% most uncertain | 15 | 92.31 | 0.2094 | 0.6619 | 0.9152 | 287685 | 397799 | 1641132 |
| Paris-Lille-3D | KPConv (rigid) | budget | margin | top 20% most uncertain | 20 | 95.18 | 0.1619 | 0.6626 | 0.9161 | 296966 | 410587 | 2319557 |
| Paris-Lille-3D | KPConv (rigid) | budget | margin | top 30% most uncertain | 30 | 97.74 | 0.1109 | 0.6626 | 0.9165 | 304937 | 421806 | 3691381 |
| Paris-Lille-3D | KPConv (rigid) | budget | confidence | top 1% most uncertain | 1 | 17.84 | 0.6071 | 0.523 | 0.8422 | 43943 | 70760 | 54373 |
| Paris-Lille-3D | KPConv (rigid) | budget | confidence | top 2% most uncertain | 2 | 32.63 | 0.5552 | 0.5929 | 0.8819 | 91098 | 135515 | 123119 |
| Paris-Lille-3D | KPConv (rigid) | budget | confidence | top 5% most uncertain | 5 | 65.15 | 0.4433 | 0.6339 | 0.9021 | 194439 | 276721 | 385176 |
| Paris-Lille-3D | KPConv (rigid) | budget | confidence | top 10% most uncertain | 10 | 86.16 | 0.2932 | 0.6554 | 0.9117 | 265894 | 369868 | 978164 |
| Paris-Lille-3D | KPConv (rigid) | budget | confidence | top 15% most uncertain | 15 | 92.35 | 0.2095 | 0.6607 | 0.9149 | 287297 | 397830 | 1640965 |
| Paris-Lille-3D | KPConv (rigid) | budget | confidence | top 20% most uncertain | 20 | 95.15 | 0.1619 | 0.662 | 0.9159 | 296602 | 410341 | 2319697 |
| Paris-Lille-3D | KPConv (rigid) | budget | confidence | top 30% most uncertain | 30 | 97.69 | 0.1108 | 0.6624 | 0.9163 | 304700 | 421540 | 3691585 |
| Paris-Lille-3D | KPConv (rigid) | budget | entropy | top 1% most uncertain | 1 | 15.7 | 0.5343 | 0.4642 | 0.7528 | 34324 | 55659 | 64451 |
| Paris-Lille-3D | KPConv (rigid) | budget | entropy | top 2% most uncertain | 2 | 29.48 | 0.5016 | 0.5294 | 0.8231 | 73500 | 114274 | 137940 |
| Paris-Lille-3D | KPConv (rigid) | budget | entropy | top 5% most uncertain | 5 | 63.16 | 0.4298 | 0.6147 | 0.8927 | 182799 | 265490 | 394531 |
| Paris-Lille-3D | KPConv (rigid) | budget | entropy | top 10% most uncertain | 10 | 86.11 | 0.293 | 0.6536 | 0.9111 | 265020 | 369403 | 978408 |
| Paris-Lille-3D | KPConv (rigid) | budget | entropy | top 15% most uncertain | 15 | 92.23 | 0.2092 | 0.6599 | 0.9146 | 286574 | 397188 | 1641520 |
| Paris-Lille-3D | KPConv (rigid) | budget | entropy | top 20% most uncertain | 20 | 95.08 | 0.1618 | 0.6615 | 0.9157 | 296163 | 409962 | 2320011 |
| Paris-Lille-3D | KPConv (rigid) | budget | entropy | top 30% most uncertain | 30 | 97.64 | 0.1107 | 0.6622 | 0.9163 | 304483 | 421293 | 3691821 |
| Paris-Lille-3D | KPConv (rigid) | budget | combined_rank | top 1% most uncertain | 1 | 17.67 | 0.6011 | 0.5317 | 0.8364 | 44234 | 69579 | 55197 |
| Paris-Lille-3D | KPConv (rigid) | budget | combined_rank | top 2% most uncertain | 2 | 32.19 | 0.5477 | 0.5848 | 0.8743 | 88642 | 132530 | 125191 |
| Paris-Lille-3D | KPConv (rigid) | budget | combined_rank | top 5% most uncertain | 5 | 64.88 | 0.4415 | 0.6319 | 0.9002 | 193053 | 275009 | 386443 |
| Paris-Lille-3D | KPConv (rigid) | budget | combined_rank | top 10% most uncertain | 10 | 86.15 | 0.2931 | 0.6555 | 0.9117 | 265895 | 369820 | 978214 |
| Paris-Lille-3D | KPConv (rigid) | budget | combined_rank | top 15% most uncertain | 15 | 92.32 | 0.2094 | 0.6609 | 0.9149 | 287299 | 397747 | 1641065 |
| Paris-Lille-3D | KPConv (rigid) | budget | combined_rank | top 20% most uncertain | 20 | 95.14 | 0.1619 | 0.6621 | 0.9159 | 296601 | 410335 | 2319729 |
| Paris-Lille-3D | KPConv (rigid) | budget | combined_rank | top 30% most uncertain | 30 | 97.7 | 0.1108 | 0.6624 | 0.9164 | 304714 | 421558 | 3691564 |
| Paris-Lille-3D | KPConv (rigid) | budget | random | random 1% (seed 0) | 1 | 1.004 | 0.03416 | 0.6775 | 0.9213 | 3203 | 4356 | 133660 |
| Paris-Lille-3D | KPConv (rigid) | budget | random | random 2% (seed 0) | 2 | 2.006 | 0.03414 | 0.6708 | 0.9189 | 6338 | 8682 | 267326 |
| Paris-Lille-3D | KPConv (rigid) | budget | random | random 5% (seed 0) | 5 | 5.055 | 0.0344 | 0.6635 | 0.9153 | 15792 | 21787 | 668131 |
| Paris-Lille-3D | KPConv (rigid) | budget | random | random 10% (seed 0) | 10 | 10.09 | 0.03432 | 0.6643 | 0.9176 | 31552 | 43581 | 1336372 |
| Paris-Lille-3D | KPConv (rigid) | budget | random | random 15% (seed 0) | 15 | 15.14 | 0.03434 | 0.6628 | 0.9177 | 47249 | 65423 | 2004511 |
| Paris-Lille-3D | KPConv (rigid) | budget | random | random 20% (seed 0) | 20 | 20.09 | 0.03418 | 0.6627 | 0.9182 | 62684 | 86856 | 2673138 |
| Paris-Lille-3D | KPConv (rigid) | budget | random | random 30% (seed 0) | 30 | 29.98 | 0.034 | 0.6607 | 0.9172 | 93249 | 129455 | 4010452 |
