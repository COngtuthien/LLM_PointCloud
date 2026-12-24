**Fixed seed-42 backbone, three head seeds**

| dataset | split | method | mIoU mean | mIoU SD (head seeds) | OA mean | OA SD (head seeds) | mAcc mean | mAcc SD (head seeds) | Macro-F1 mean | Macro-F1 SD (head seeds) | ΔmIoU vs E0 | ΔOA vs E0 | net corrected mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | validation | E0 - Backbone | 76.659 | 0.000 | 93.770 | 0.000 | 83.206 | 0.000 | 82.176 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | E1 - Context Refinement (Without LLM) | 77.282 | 0.140 | 90.467 | 0.695 | 85.745 | 0.171 | 83.940 | 0.116 | 0.623 | -3.303 | -131679.3 |
| Toronto-3D | validation | E2 - Uncertainty-Guided | 77.881 | 0.029 | 93.311 | 0.067 | 84.354 | 0.070 | 83.887 | 0.036 | 1.222 | -0.460 | -18320 |
| Toronto-3D | validation | LG-CPAR w/o LLM Prior | 77.852 | 0.007 | 93.239 | 0.197 | 84.412 | 0.170 | 83.891 | 0.041 | 1.193 | -0.531 | -21184.3 |
| Toronto-3D | validation | LG-CPAR Full | 77.878 | 0.041 | 93.259 | 0.181 | 84.411 | 0.222 | 83.894 | 0.086 | 1.219 | -0.511 | -20371.7 |
| Toronto-3D | held-out | E0 - Backbone | 68.048 | 0.000 | 94.298 | 0.000 | 77.867 | 0.000 | 75.247 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | E1 - Context Refinement (Without LLM) | 69.107 | 0.305 | 91.141 | 0.057 | 79.200 | 0.658 | 77.099 | 0.451 | 1.059 | -3.157 | -315300 |
| Toronto-3D | held-out | E2 - Uncertainty-Guided | 69.168 | 0.080 | 93.679 | 0.073 | 78.263 | 0.192 | 76.699 | 0.128 | 1.120 | -0.620 | -61879.3 |
| Toronto-3D | held-out | LG-CPAR w/o LLM Prior | 69.231 | 0.061 | 93.646 | 0.136 | 78.448 | 0.213 | 76.820 | 0.106 | 1.183 | -0.653 | -65178.7 |
| Toronto-3D | held-out | LG-CPAR Full | 69.251 | 0.085 | 93.663 | 0.159 | 78.459 | 0.260 | 76.823 | 0.149 | 1.203 | -0.635 | -63459.7 |
| Paris-Lille-3D | validation | E0 - Backbone | 90.540 | 0.000 | 98.833 | 0.000 | 94.246 | 0.000 | 94.806 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | E1 - Context Refinement (Without LLM) | 91.326 | 0.029 | 98.856 | 0.009 | 93.571 | 0.070 | 95.263 | 0.019 | 0.786 | 0.023 | 3246.7 |
| Paris-Lille-3D | validation | E2 - Uncertainty-Guided | 91.287 | 0.119 | 98.864 | 0.002 | 93.424 | 0.096 | 95.238 | 0.068 | 0.747 | 0.031 | 4306.3 |
| Paris-Lille-3D | validation | LG-CPAR w/o LLM Prior | 91.339 | 0.028 | 98.875 | 0.006 | 93.569 | 0.086 | 95.273 | 0.019 | 0.799 | 0.042 | 5852.7 |
| Paris-Lille-3D | validation | LG-CPAR Full | 91.369 | 0.134 | 98.862 | 0.011 | 93.401 | 0.122 | 95.287 | 0.087 | 0.829 | 0.029 | 4025.7 |
| Paris-Lille-3D | held-out | E0 - Backbone | 80.038 | 0.000 | 98.354 | 0.000 | 92.457 | 0.000 | 87.316 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | E1 - Context Refinement (Without LLM) | 81.225 | 0.218 | 98.416 | 0.032 | 90.927 | 0.197 | 88.005 | 0.115 | 1.187 | 0.062 | 13089.7 |
| Paris-Lille-3D | held-out | E2 - Uncertainty-Guided | 81.392 | 0.425 | 98.414 | 0.023 | 90.752 | 0.310 | 88.107 | 0.305 | 1.354 | 0.060 | 12663.3 |
| Paris-Lille-3D | held-out | LG-CPAR w/o LLM Prior | 81.504 | 0.195 | 98.435 | 0.016 | 91.084 | 0.161 | 88.204 | 0.153 | 1.466 | 0.081 | 17118 |
| Paris-Lille-3D | held-out | LG-CPAR Full | 81.603 | 0.154 | 98.423 | 0.020 | 90.667 | 0.301 | 88.219 | 0.104 | 1.565 | 0.069 | 14581.3 |
