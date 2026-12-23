# Class-pair analysis

| dataset | method | Road | Road_marking | Natural | Building | Utility_line | Pole | Car | Fence | Ground | Bollard | Trash_can | Barrier | Pedestrian |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E0 | 92.9733 | 4.4752 | 90.8706 | 89.6364 | 91.4315 | 89.5887 | 91.5507 | 62.7456 | – | – | – | – | – |
| Toronto-3D | E2 | 92.0602 | 11.3312 | 91.6523 | 90.5249 | 92.2508 | 90.4278 | 90.6329 | 64.1700 | – | – | – | – | – |
| Toronto-3D | E3-CPAR | 91.9579 | 11.4790 | 91.6400 | 90.5077 | 92.1324 | 90.4729 | 90.4330 | 64.1908 | – | – | – | – | – |
| Toronto-3D | E4-Rule | 91.8254 | 11.7349 | 91.6765 | 90.5343 | 92.1405 | 90.4459 | 90.2474 | 64.1637 | – | – | – | – | – |
| Toronto-3D | E4-LG-CPAR | 91.9820 | 11.4041 | 91.6757 | 90.5425 | 92.2931 | 90.3827 | 90.5724 | 64.1699 | – | – | – | – | – |
| Paris-Lille-3D | E0 | – | – | 94.7874 | 97.3550 | – | 93.2767 | 99.2777 | – | 99.2802 | 71.7374 | 88.9842 | 80.7341 | 89.4250 |
| Paris-Lille-3D | E2 | – | – | 94.8393 | 97.2857 | – | 93.9649 | 99.4854 | – | 99.4040 | 73.9210 | 92.3662 | 79.9036 | 90.4144 |
| Paris-Lille-3D | E3-CPAR | – | – | 94.9034 | 97.2984 | – | 93.8079 | 99.4734 | – | 99.4095 | 74.2654 | 92.1777 | 80.2062 | 90.5083 |
| Paris-Lille-3D | E4-Rule | – | – | 94.8308 | 97.2782 | – | 93.8617 | 99.4640 | – | 99.4012 | 74.8715 | 92.0167 | 79.9264 | 90.2338 |
| Paris-Lille-3D | E4-LG-CPAR | – | – | 94.8133 | 97.2796 | – | 93.8098 | 99.4985 | – | 99.4014 | 74.3767 | 92.5357 | 79.8508 | 90.7530 |


| dataset | pair | net_E2 | net_E3-CPAR | net_E4-Rule | net_E4-LG-CPAR |
|---|---|---|---|---|---|
| Toronto-3D | Road–Road_marking | -22479 | -24897 | -27994 | -24554 |
| Toronto-3D | Natural–Building | 2991 | 2923 | 3082 | 3079 |
| Toronto-3D | Road–Car | -1866 | -2257 | -2676 | -1940 |
| Toronto-3D | Building–Fence | 1594 | 1554 | 1536 | 1568 |
| Toronto-3D | Road–Building | 490 | 522 | 536 | 532 |
| Toronto-3D | Natural–Pole | 359 | 377 | 374 | 373 |
| Toronto-3D | Road–Fence | 190 | 221 | 225 | 216 |
| Toronto-3D | Natural–Utility_line | 170 | 161 | 138 | 166 |
| Toronto-3D | Building–Pole | 99 | 96 | 102 | 104 |
| Toronto-3D | Road–Pole | -103 | -74 | -81 | -127 |
| Paris-Lille-3D | Building–Barrier | -6682 | -6197 | -6752 | -6949 |
| Paris-Lille-3D | Ground–Barrier | 3452 | 3845 | 3684 | 3516 |
| Paris-Lille-3D | Ground–Building | 3193 | 3252 | 2867 | 3180 |
| Paris-Lille-3D | Ground–Trash_can | 920 | 866 | 887 | 919 |
| Paris-Lille-3D | Ground–Car | 644 | 637 | 627 | 650 |
| Paris-Lille-3D | Building–Natural | 582 | 536 | 734 | 661 |
| Paris-Lille-3D | Ground–Bollard | 577 | 580 | 589 | 590 |
| Paris-Lille-3D | Ground–Natural | 683 | 715 | 517 | 354 |
| Paris-Lille-3D | Ground–Pedestrian | 458 | 467 | 450 | 472 |
| Paris-Lille-3D | Building–Pole | 429 | 393 | 387 | 357 |


| dataset | method | switch_rate_voxels_% | corrected_points | corrupted_points | net_points | ECR | HCR |
|---|---|---|---|---|---|---|---|
| Toronto-3D | E2 | 2.2803 | 43512 | 61832 | -18320 | 0.1752 | 0.0165 |
| Toronto-3D | E3-CPAR | 2.1770 | 41091 | 62275 | -21184 | 0.1655 | 0.0167 |
| Toronto-3D | E4-Rule | 2.1915 | 40630 | 65187 | -24556 | 0.1636 | 0.0174 |
| Toronto-3D | E4-LG-CPAR | 2.1804 | 41389 | 61761 | -20371 | 0.1667 | 0.0165 |
| Paris-Lille-3D | E2 | 0.9632 | 34400 | 30093 | 4306 | 0.2129 | 0.0022 |
| Paris-Lille-3D | E3-CPAR | 0.8287 | 31254 | 25401 | 5852 | 0.1935 | 0.0019 |
| Paris-Lille-3D | E4-Rule | 0.9716 | 34851 | 30846 | 4004 | 0.2157 | 0.0023 |
| Paris-Lille-3D | E4-LG-CPAR | 1.0020 | 35888 | 31862 | 4025 | 0.2222 | 0.0023 |


Most improved pairs vs E2: Toronto-3D E3-CPAR: Road–Building (+32 pts vs E2); Toronto-3D E4-Rule: Natural–Building (+91 pts vs E2); Toronto-3D E4-LG-CPAR: Natural–Building (+88 pts vs E2); Paris-Lille-3D E3-CPAR: Building–Barrier (+485 pts vs E2); Paris-Lille-3D E4-Rule: Ground–Barrier (+232 pts vs E2); Paris-Lille-3D E4-LG-CPAR: Building–Natural (+79 pts vs E2)

Most harmed pairs vs E2: Toronto-3D E3-CPAR: Road–Road_marking (-2418 pts vs E2); Toronto-3D E4-Rule: Road–Road_marking (-5515 pts vs E2); Toronto-3D E4-LG-CPAR: Road–Road_marking (-2075 pts vs E2); Paris-Lille-3D E3-CPAR: Ground–Trash_can (-54 pts vs E2); Paris-Lille-3D E4-Rule: Ground–Building (-326 pts vs E2); Paris-Lille-3D E4-LG-CPAR: Ground–Natural (-329 pts vs E2)
