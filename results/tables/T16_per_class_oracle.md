**T16. THEORETICAL UPPER BOUND - per-class IoU change (pp) under oracle candidate correction (validation).**

| dataset | model | class | IoU_before | d_global_top2_pp | d_global_top3_pp | d_margin10_top2_pp | d_margin10_top3_pp | d_random10_top2_pp |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | Road | 0.948 | 4.990 | 5.088 | 1.657 | 1.680 | 0.469 |
| Toronto-3D | RandLA-Net | Road_marking | 0.000 | 99.879 | 100.000 | 31.773 | 31.777 | 9.761 |
| Toronto-3D | RandLA-Net | Natural | 0.919 | 5.937 | 7.095 | 2.851 | 3.574 | 0.570 |
| Toronto-3D | RandLA-Net | Building | 0.904 | 7.003 | 8.495 | 2.405 | 2.953 | 0.663 |
| Toronto-3D | RandLA-Net | Utility_line | 0.897 | 9.462 | 10.156 | 2.931 | 3.216 | 0.873 |
| Toronto-3D | RandLA-Net | Pole | 0.881 | 9.962 | 10.904 | 4.208 | 4.475 | 0.806 |
| Toronto-3D | RandLA-Net | Car | 0.941 | 4.086 | 5.221 | 2.795 | 3.241 | 0.456 |
| Toronto-3D | RandLA-Net | Fence | 0.511 | 25.659 | 40.001 | 10.609 | 14.101 | 1.966 |
| Toronto-3D | PointNet++ MSG | Road | 0.928 | 7.062 | 7.132 | 3.589 | 3.605 | 0.660 |
| Toronto-3D | PointNet++ MSG | Road_marking | 0.048 | 94.964 | 95.247 | 37.060 | 37.062 | 6.404 |
| Toronto-3D | PointNet++ MSG | Natural | 0.899 | 6.574 | 9.102 | 2.978 | 3.732 | 0.645 |
| Toronto-3D | PointNet++ MSG | Building | 0.891 | 8.200 | 10.056 | 3.510 | 4.113 | 0.798 |
| Toronto-3D | PointNet++ MSG | Utility_line | 0.904 | 7.952 | 8.611 | 2.706 | 3.056 | 0.726 |
| Toronto-3D | PointNet++ MSG | Pole | 0.890 | 8.416 | 10.412 | 3.513 | 4.761 | 0.712 |
| Toronto-3D | PointNet++ MSG | Car | 0.906 | 8.051 | 8.841 | 4.286 | 4.580 | 0.771 |
| Toronto-3D | PointNet++ MSG | Fence | 0.632 | 22.885 | 31.301 | 9.039 | 10.815 | 2.006 |
| Toronto-3D | DGCNN | Road | 0.945 | 5.269 | 5.396 | 2.190 | 2.223 | 0.493 |
| Toronto-3D | DGCNN | Road_marking | 0.003 | 99.450 | 99.685 | 39.267 | 39.276 | 9.179 |
| Toronto-3D | DGCNN | Natural | 0.912 | 6.007 | 7.716 | 2.352 | 3.035 | 0.612 |
| Toronto-3D | DGCNN | Building | 0.907 | 6.769 | 8.031 | 2.152 | 2.672 | 0.663 |
| Toronto-3D | DGCNN | Utility_line | 0.902 | 8.523 | 9.551 | 3.726 | 4.093 | 0.783 |
| Toronto-3D | DGCNN | Pole | 0.817 | 14.457 | 17.067 | 6.914 | 8.195 | 1.365 |
| Toronto-3D | DGCNN | Car | 0.940 | 3.564 | 4.905 | 2.174 | 2.479 | 0.345 |
| Toronto-3D | DGCNN | Fence | 0.617 | 25.005 | 31.448 | 10.432 | 12.443 | 2.120 |
| Toronto-3D | KPConv (rigid) | Road | 0.947 | 4.965 | 5.169 | 0.688 | 0.838 | 0.468 |
| Toronto-3D | KPConv (rigid) | Road_marking | 0.000 | 99.375 | 99.994 | 1.401 | 1.516 | 9.711 |
| Toronto-3D | KPConv (rigid) | Natural | 0.918 | 5.310 | 7.457 | 4.417 | 6.242 | 0.542 |
| Toronto-3D | KPConv (rigid) | Building | 0.866 | 9.786 | 12.670 | 7.654 | 9.635 | 0.927 |
| Toronto-3D | KPConv (rigid) | Utility_line | 0.899 | 6.958 | 8.405 | 6.668 | 7.899 | 0.741 |
| Toronto-3D | KPConv (rigid) | Pole | 0.831 | 8.527 | 13.890 | 8.042 | 13.020 | 0.825 |
| Toronto-3D | KPConv (rigid) | Car | 0.852 | 8.095 | 13.884 | 7.387 | 11.278 | 0.853 |
| Toronto-3D | KPConv (rigid) | Fence | 0.520 | 34.475 | 43.075 | 24.263 | 31.028 | 3.090 |
| Paris-Lille-3D | RandLA-Net | Ground | 0.993 | 0.545 | 0.623 | 0.528 | 0.600 | 0.054 |
| Paris-Lille-3D | RandLA-Net | Building | 0.978 | 1.986 | 2.117 | 1.908 | 2.031 | 0.199 |
| Paris-Lille-3D | RandLA-Net | Pole | 0.888 | 6.320 | 8.358 | 5.686 | 7.667 | 0.523 |
| Paris-Lille-3D | RandLA-Net | Bollard | 0.612 | 6.309 | 17.158 | 6.286 | 17.130 | 0.514 |
| Paris-Lille-3D | RandLA-Net | Trash_can | 0.736 | 11.844 | 16.011 | 11.844 | 16.008 | 1.028 |
| Paris-Lille-3D | RandLA-Net | Barrier | 0.772 | 17.597 | 20.103 | 17.008 | 19.368 | 1.616 |
| Paris-Lille-3D | RandLA-Net | Pedestrian | 0.860 | 5.616 | 9.976 | 5.616 | 9.970 | 0.573 |
| Paris-Lille-3D | RandLA-Net | Car | 0.964 | 0.892 | 1.321 | 0.880 | 1.305 | 0.086 |
| Paris-Lille-3D | RandLA-Net | Natural | 0.907 | 7.509 | 8.521 | 7.354 | 8.304 | 0.729 |
| Paris-Lille-3D | PointNet++ MSG | Ground | 0.992 | 0.759 | 0.821 | 0.732 | 0.788 | 0.074 |
| Paris-Lille-3D | PointNet++ MSG | Building | 0.970 | 2.655 | 2.915 | 2.392 | 2.615 | 0.265 |
| Paris-Lille-3D | PointNet++ MSG | Pole | 0.944 | 4.302 | 5.276 | 4.302 | 5.276 | 0.385 |
| Paris-Lille-3D | PointNet++ MSG | Bollard | 0.720 | 11.317 | 19.889 | 11.317 | 19.577 | 0.884 |
| Paris-Lille-3D | PointNet++ MSG | Trash_can | 0.870 | 9.423 | 12.234 | 9.417 | 12.228 | 0.879 |
| Paris-Lille-3D | PointNet++ MSG | Barrier | 0.769 | 20.017 | 22.420 | 18.088 | 20.221 | 1.870 |
| Paris-Lille-3D | PointNet++ MSG | Pedestrian | 0.899 | 6.292 | 6.934 | 6.292 | 6.931 | 0.449 |
| Paris-Lille-3D | PointNet++ MSG | Car | 0.988 | 1.123 | 1.183 | 1.102 | 1.153 | 0.106 |
| Paris-Lille-3D | PointNet++ MSG | Natural | 0.940 | 5.128 | 5.785 | 5.053 | 5.704 | 0.494 |
| Paris-Lille-3D | DGCNN | Ground | 0.992 | 0.580 | 0.709 | 0.551 | 0.670 | 0.058 |
| Paris-Lille-3D | DGCNN | Building | 0.962 | 3.171 | 3.652 | 2.854 | 3.303 | 0.315 |
| Paris-Lille-3D | DGCNN | Pole | 0.787 | 16.436 | 19.405 | 16.141 | 19.094 | 1.442 |
| Paris-Lille-3D | DGCNN | Bollard | 0.582 | 17.592 | 29.355 | 17.347 | 28.964 | 1.506 |
| Paris-Lille-3D | DGCNN | Trash_can | 0.515 | 36.672 | 42.895 | 36.138 | 42.282 | 2.198 |
| Paris-Lille-3D | DGCNN | Barrier | 0.667 | 25.714 | 31.256 | 23.106 | 28.322 | 2.419 |
| Paris-Lille-3D | DGCNN | Pedestrian | 0.781 | 10.656 | 15.951 | 10.504 | 15.578 | 1.094 |
| Paris-Lille-3D | DGCNN | Car | 0.943 | 4.726 | 5.262 | 4.593 | 5.096 | 0.426 |
| Paris-Lille-3D | DGCNN | Natural | 0.892 | 7.094 | 9.811 | 6.970 | 9.671 | 0.698 |
| Paris-Lille-3D | KPConv (rigid) | Ground | 0.989 | 0.860 | 1.048 | 0.556 | 0.678 | 0.086 |
| Paris-Lille-3D | KPConv (rigid) | Building | 0.912 | 5.769 | 8.464 | 4.936 | 7.282 | 0.579 |
| Paris-Lille-3D | KPConv (rigid) | Pole | 0.768 | 13.724 | 19.003 | 13.179 | 18.147 | 1.276 |
| Paris-Lille-3D | KPConv (rigid) | Bollard | 0.668 | 13.810 | 23.399 | 13.230 | 22.610 | 1.524 |
| Paris-Lille-3D | KPConv (rigid) | Trash_can | 0.812 | 8.879 | 15.265 | 8.844 | 15.055 | 0.983 |
| Paris-Lille-3D | KPConv (rigid) | Barrier | 0.633 | 22.767 | 32.987 | 20.010 | 28.736 | 2.014 |
| Paris-Lille-3D | KPConv (rigid) | Pedestrian | 0.901 | 3.664 | 4.336 | 3.148 | 3.777 | 0.351 |
| Paris-Lille-3D | KPConv (rigid) | Car | 0.916 | 2.362 | 3.832 | 2.127 | 3.288 | 0.243 |
| Paris-Lille-3D | KPConv (rigid) | Natural | 0.809 | 12.576 | 17.784 | 10.990 | 15.335 | 1.156 |
