**Table F17 - Full-scene runtime statistics (P95 is interpolated from n = 5 warm / n = 3 cold runs)**

| dataset | Method | measure | n | mean s | SD s | median s | P95 s | min s | max s |
|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | PointNet++ MSG = E0 (single-pass) | warm: end-to-end | 5 | 5.913 | 0.023 | 5.917 | 5.934 | 5.877 | 5.935 |
| Toronto-3D | PointNet++ MSG = E0 (single-pass) | cold: pipeline | 3 | 6.151 | 0.110 | 6.094 | 6.260 | 6.082 | 6.278 |
| Toronto-3D | PointNet++ MSG = E0 (single-pass) | cold: whole process | 3 | 8.352 | 0.202 | 8.246 | 8.551 | 8.224 | 8.585 |
| Toronto-3D | DGCNN | warm: end-to-end | 5 | 6.685 | 0.023 | 6.681 | 6.715 | 6.662 | 6.722 |
| Toronto-3D | DGCNN | cold: pipeline | 3 | 6.948 | 0.013 | 6.951 | 6.958 | 6.934 | 6.959 |
| Toronto-3D | DGCNN | cold: whole process | 3 | 9.116 | 0.079 | 9.086 | 9.194 | 9.057 | 9.206 |
| Toronto-3D | RandLA-Net | warm: end-to-end | 5 | 10.285 | 0.309 | 10.315 | 10.600 | 9.822 | 10.631 |
| Toronto-3D | RandLA-Net | cold: pipeline | 3 | 10.740 | 0.400 | 10.926 | 11.005 | 10.281 | 11.013 |
| Toronto-3D | RandLA-Net | cold: whole process | 3 | 13.031 | 0.415 | 13.224 | 13.306 | 12.555 | 13.315 |
| Toronto-3D | KPConv | warm: end-to-end | 5 | 16.405 | 0.045 | 16.402 | 16.460 | 16.349 | 16.468 |
| Toronto-3D | KPConv | cold: pipeline | 3 | 16.955 | 0.066 | 16.979 | 17.002 | 16.880 | 17.005 |
| Toronto-3D | KPConv | cold: whole process | 3 | 19.763 | 0.073 | 19.772 | 19.826 | 19.686 | 19.832 |
| Toronto-3D | Point Transformer V3 | warm: end-to-end | 5 | 10.072 | 0.024 | 10.063 | 10.100 | 10.050 | 10.102 |
| Toronto-3D | Point Transformer V3 | cold: pipeline | 3 | 10.867 | 0.117 | 10.801 | 10.982 | 10.799 | 11.002 |
| Toronto-3D | Point Transformer V3 | cold: whole process | 3 | 16.604 | 0.098 | 16.657 | 16.663 | 16.491 | 16.663 |
| Toronto-3D | LitePT | warm: end-to-end | 5 | 8.147 | 0.019 | 8.142 | 8.170 | 8.127 | 8.174 |
| Toronto-3D | LitePT | cold: pipeline | 3 | 8.702 | 0.081 | 8.739 | 8.754 | 8.609 | 8.756 |
| Toronto-3D | LitePT | cold: whole process | 3 | 13.666 | 0.054 | 13.697 | 13.698 | 13.604 | 13.698 |
| Toronto-3D | E1 Context Refinement (single-pass) | warm: end-to-end | 5 | 46.593 | 0.384 | 46.497 | 47.089 | 46.249 | 47.168 |
| Toronto-3D | E1 Context Refinement (single-pass) | cold: pipeline | 3 | 47.614 | 0.094 | 47.667 | 47.669 | 47.506 | 47.670 |
| Toronto-3D | E1 Context Refinement (single-pass) | cold: whole process | 3 | 49.819 | 0.026 | 49.821 | 49.841 | 49.792 | 49.843 |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | warm: end-to-end | 5 | 44.050 | 0.175 | 44.018 | 44.264 | 43.889 | 44.289 |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | cold: pipeline | 3 | 44.203 | 0.071 | 44.197 | 44.269 | 44.135 | 44.277 |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | cold: whole process | 3 | 46.363 | 0.073 | 46.384 | 46.420 | 46.282 | 46.424 |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | warm: end-to-end | 5 | 44.129 | 0.174 | 44.133 | 44.294 | 43.851 | 44.309 |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | cold: pipeline | 3 | 45.035 | 1.223 | 44.333 | 46.235 | 44.324 | 46.447 |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | cold: whole process | 3 | 47.244 | 1.270 | 46.516 | 48.491 | 46.505 | 48.710 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | warm: end-to-end | 5 | 43.881 | 0.040 | 43.889 | 43.924 | 43.825 | 43.932 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | cold: pipeline | 3 | 44.703 | 1.452 | 43.883 | 46.129 | 43.846 | 46.379 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | cold: whole process | 3 | 46.923 | 1.496 | 46.074 | 48.393 | 46.045 | 48.651 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | warm: end-to-end | 5 | 9.336 | 0.046 | 9.334 | 9.391 | 9.275 | 9.404 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | cold: pipeline | 3 | 9.750 | 0.343 | 9.602 | 10.088 | 9.505 | 10.142 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | cold: whole process | 3 | 11.965 | 0.401 | 11.788 | 12.361 | 11.684 | 12.425 |
| Toronto-3D | E0 (multipass_r2) | warm: end-to-end | 5 | 27.377 | 0.052 | 27.356 | 27.440 | 27.318 | 27.447 |
| Toronto-3D | E0 (multipass_r2) | cold: pipeline | 3 | 27.220 | 0.057 | 27.249 | 27.256 | 27.154 | 27.257 |
| Toronto-3D | E0 (multipass_r2) | cold: whole process | 3 | 29.382 | 0.065 | 29.394 | 29.436 | 29.312 | 29.440 |
| Toronto-3D | E1 Context Refinement (multipass_r2) | warm: end-to-end | 5 | 68.169 | 0.451 | 68.081 | 68.747 | 67.643 | 68.886 |
| Toronto-3D | E1 Context Refinement (multipass_r2) | cold: pipeline | 3 | 69.953 | 1.565 | 70.110 | 71.301 | 68.315 | 71.433 |
| Toronto-3D | E1 Context Refinement (multipass_r2) | cold: whole process | 3 | 72.116 | 1.569 | 72.259 | 73.474 | 70.480 | 73.609 |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | warm: end-to-end | 5 | 64.087 | 0.237 | 64.165 | 64.276 | 63.682 | 64.303 |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | cold: pipeline | 3 | 66.408 | 1.863 | 66.128 | 68.169 | 64.702 | 68.396 |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | cold: whole process | 3 | 68.613 | 1.926 | 68.275 | 70.445 | 66.879 | 70.686 |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | warm: end-to-end | 5 | 67.016 | 0.219 | 67.013 | 67.298 | 66.779 | 67.364 |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | cold: pipeline | 3 | 64.747 | 0.054 | 64.721 | 64.800 | 64.711 | 64.809 |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | cold: whole process | 3 | 66.914 | 0.047 | 66.889 | 66.961 | 66.884 | 66.968 |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | warm: end-to-end | 5 | 64.587 | 0.176 | 64.500 | 64.779 | 64.391 | 64.783 |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | cold: pipeline | 3 | 65.067 | 0.172 | 65.155 | 65.174 | 64.869 | 65.176 |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | cold: whole process | 3 | 67.229 | 0.171 | 67.317 | 67.337 | 67.032 | 67.339 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | warm: end-to-end | 5 | 29.922 | 0.248 | 29.818 | 30.227 | 29.693 | 30.256 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | cold: pipeline | 3 | 29.941 | 0.241 | 30.055 | 30.098 | 29.664 | 30.103 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | cold: whole process | 3 | 32.101 | 0.257 | 32.216 | 32.273 | 31.807 | 32.280 |
| Paris-Lille-3D | PointNet++ MSG = E0 (single-pass) | warm: end-to-end | 5 | 8.000 | 0.016 | 8.002 | 8.017 | 7.976 | 8.019 |
| Paris-Lille-3D | PointNet++ MSG = E0 (single-pass) | cold: pipeline | 3 | 8.256 | 0.158 | 8.174 | 8.411 | 8.155 | 8.438 |
| Paris-Lille-3D | PointNet++ MSG = E0 (single-pass) | cold: whole process | 3 | 10.572 | 0.225 | 10.444 | 10.793 | 10.439 | 10.831 |
| Paris-Lille-3D | DGCNN | warm: end-to-end | 5 | 9.090 | 0.019 | 9.088 | 9.113 | 9.072 | 9.117 |
| Paris-Lille-3D | DGCNN | cold: pipeline | 3 | 9.292 | 0.022 | 9.282 | 9.314 | 9.275 | 9.317 |
| Paris-Lille-3D | DGCNN | cold: whole process | 3 | 11.534 | 0.031 | 11.542 | 11.558 | 11.499 | 11.560 |
| Paris-Lille-3D | RandLA-Net | warm: end-to-end | 5 | 13.365 | 0.290 | 13.270 | 13.752 | 13.082 | 13.851 |
| Paris-Lille-3D | RandLA-Net | cold: pipeline | 3 | 13.488 | 0.211 | 13.521 | 13.665 | 13.263 | 13.682 |
| Paris-Lille-3D | RandLA-Net | cold: whole process | 3 | 15.903 | 0.208 | 15.932 | 16.079 | 15.682 | 16.095 |
| Paris-Lille-3D | KPConv | warm: end-to-end | 5 | 17.016 | 0.206 | 17.043 | 17.244 | 16.748 | 17.271 |
| Paris-Lille-3D | KPConv | cold: pipeline | 3 | 17.459 | 0.484 | 17.188 | 17.934 | 17.171 | 18.017 |
| Paris-Lille-3D | KPConv | cold: whole process | 3 | 20.354 | 0.577 | 20.026 | 20.921 | 20.017 | 21.020 |
| Paris-Lille-3D | Point Transformer V3 | warm: end-to-end | 5 | 11.749 | 0.013 | 11.745 | 11.766 | 11.740 | 11.771 |
| Paris-Lille-3D | Point Transformer V3 | cold: pipeline | 3 | 11.955 | 0.040 | 11.973 | 11.982 | 11.909 | 11.983 |
| Paris-Lille-3D | Point Transformer V3 | cold: whole process | 3 | 17.869 | 0.116 | 17.936 | 17.936 | 17.734 | 17.936 |
| Paris-Lille-3D | LitePT | warm: end-to-end | 5 | 9.206 | 0.033 | 9.195 | 9.251 | 9.176 | 9.260 |
| Paris-Lille-3D | LitePT | cold: pipeline | 3 | 9.537 | 0.012 | 9.542 | 9.544 | 9.523 | 9.545 |
| Paris-Lille-3D | LitePT | cold: whole process | 3 | 14.639 | 0.015 | 14.634 | 14.654 | 14.628 | 14.656 |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | warm: end-to-end | 5 | 64.630 | 0.327 | 64.683 | 65.001 | 64.252 | 65.048 |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | cold: pipeline | 3 | 65.160 | 3.120 | 63.696 | 68.238 | 63.040 | 68.743 |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | cold: whole process | 3 | 68.181 | 2.805 | 68.091 | 70.736 | 65.422 | 71.030 |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | warm: end-to-end | 5 | 61.041 | 0.128 | 61.034 | 61.196 | 60.876 | 61.228 |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | cold: pipeline | 3 | 58.122 | 1.407 | 57.448 | 59.509 | 57.178 | 59.739 |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | cold: whole process | 3 | 60.467 | 1.485 | 59.741 | 61.932 | 59.485 | 62.175 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | warm: end-to-end | 5 | 61.303 | 0.156 | 61.277 | 61.487 | 61.090 | 61.519 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | cold: pipeline | 3 | 56.835 | 0.174 | 56.812 | 56.998 | 56.674 | 57.019 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | cold: whole process | 3 | 59.131 | 0.173 | 59.111 | 59.293 | 58.969 | 59.314 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | warm: end-to-end | 5 | 58.356 | 0.380 | 58.421 | 58.809 | 57.983 | 58.887 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | cold: pipeline | 3 | 56.581 | 0.242 | 56.612 | 56.787 | 56.325 | 56.806 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | cold: whole process | 3 | 58.909 | 0.212 | 58.917 | 59.096 | 58.693 | 59.116 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | warm: end-to-end | 5 | 12.226 | 0.064 | 12.210 | 12.312 | 12.166 | 12.334 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | cold: pipeline | 3 | 12.912 | 0.345 | 12.745 | 13.252 | 12.682 | 13.308 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | cold: whole process | 3 | 15.444 | 0.401 | 15.374 | 15.825 | 15.082 | 15.875 |
| Paris-Lille-3D | E0 (multipass_r2) | warm: end-to-end | 5 | 35.662 | 0.054 | 35.645 | 35.727 | 35.606 | 35.732 |
| Paris-Lille-3D | E0 (multipass_r2) | cold: pipeline | 3 | 35.626 | 0.371 | 35.831 | 35.849 | 35.198 | 35.850 |
| Paris-Lille-3D | E0 (multipass_r2) | cold: whole process | 3 | 37.953 | 0.410 | 38.147 | 38.221 | 37.481 | 38.229 |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | warm: end-to-end | 5 | 98.557 | 0.550 | 98.390 | 99.299 | 98.082 | 99.505 |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | cold: pipeline | 3 | 90.103 | 1.052 | 89.602 | 91.141 | 89.396 | 91.312 |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | cold: whole process | 3 | 92.416 | 1.029 | 91.928 | 93.431 | 91.721 | 93.598 |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | warm: end-to-end | 5 | 86.994 | 1.087 | 87.240 | 87.851 | 85.128 | 87.935 |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | cold: pipeline | 3 | 82.845 | 0.075 | 82.844 | 82.913 | 82.770 | 82.920 |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | cold: whole process | 3 | 85.190 | 0.057 | 85.214 | 85.230 | 85.126 | 85.231 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | warm: end-to-end | 5 | 85.696 | 1.524 | 86.145 | 86.740 | 83.030 | 86.790 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | cold: pipeline | 3 | 83.182 | 0.265 | 83.218 | 83.406 | 82.900 | 83.427 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | cold: whole process | 3 | 85.481 | 0.256 | 85.530 | 85.691 | 85.205 | 85.709 |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | warm: end-to-end | 5 | 86.605 | 1.333 | 86.010 | 88.316 | 85.392 | 88.542 |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | cold: pipeline | 3 | 83.135 | 0.282 | 83.274 | 83.316 | 82.811 | 83.320 |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | cold: whole process | 3 | 85.420 | 0.276 | 85.563 | 85.592 | 85.102 | 85.595 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | warm: end-to-end | 5 | 40.483 | 0.057 | 40.481 | 40.542 | 40.398 | 40.550 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | cold: pipeline | 3 | 39.354 | 0.046 | 39.332 | 39.399 | 39.323 | 39.407 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | cold: whole process | 3 | 41.650 | 0.046 | 41.625 | 41.695 | 41.622 | 41.703 |
