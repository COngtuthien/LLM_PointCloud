# Dynamic modulation analysis

Validation split only (the held-out scenes were never evaluated). No API request was made in Stage 07B (USD 0.00). Practical screening thresholds, not significance tests; the spatial-block bootstrap captures spatial evaluation uncertainty only, not seed variability.

Population: validation voxels selected by the primary uncertainty gate (5 % per scene). Gate values are descriptive; they are not evidence of causal feature importance.

| dataset | method | seed | gate mean | gate SD | gate saturation (<0.05 or >0.95) | within-pair share of log-w variance | within-pair SD (mean) | between-pair SD of means | |learned| term | |effective prior| term | weight range |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E5-Dynamic | 42 | 0.879 | 0.261 | 0.770 | 0.323 | 0.1595 | 0.1543 | 0.2418 | 0.0000 | 0.619–1.750 |
| Toronto-3D | E5-Dynamic | 123 | 0.869 | 0.166 | 0.437 | 0.188 | 0.0899 | 0.1260 | 0.2235 | 0.0000 | 0.704–1.617 |
| Toronto-3D | E5-Dynamic | 2027 | 0.938 | 0.154 | 0.786 | 0.321 | 0.1397 | 0.1495 | 0.2609 | 0.0000 | 0.605–1.800 |
| Toronto-3D | E6-Dyn-Rule | 42 | 0.841 | 0.303 | 0.734 | 0.195 | 0.1233 | 0.1955 | 0.2425 | 0.0633 | 0.528–2.107 |
| Toronto-3D | E6-Dyn-Rule | 123 | 0.932 | 0.153 | 0.761 | 0.318 | 0.1520 | 0.1887 | 0.2603 | 0.0747 | 0.496–2.227 |
| Toronto-3D | E6-Dyn-Rule | 2027 | 0.896 | 0.208 | 0.713 | 0.239 | 0.1292 | 0.1874 | 0.2474 | 0.0707 | 0.517–2.111 |
| Toronto-3D | E6-Dyn-LG | 42 | 0.801 | 0.348 | 0.774 | 0.273 | 0.1585 | 0.1769 | 0.2319 | 0.0820 | 0.489–2.138 |
| Toronto-3D | E6-Dyn-LG | 123 | 0.964 | 0.083 | 0.812 | 0.227 | 0.1282 | 0.1872 | 0.2642 | 0.1003 | 0.471–2.201 |
| Toronto-3D | E6-Dyn-LG | 2027 | 0.872 | 0.197 | 0.575 | 0.197 | 0.1046 | 0.1681 | 0.2304 | 0.0897 | 0.556–2.046 |
| Paris-Lille-3D | E5-Dynamic | 42 | 0.834 | 0.259 | 0.597 | 0.442 | 0.1315 | 0.1667 | 0.2023 | 0.0000 | 0.582–1.847 |
| Paris-Lille-3D | E5-Dynamic | 123 | 0.854 | 0.234 | 0.593 | 0.387 | 0.1031 | 0.1517 | 0.1910 | 0.0000 | 0.568–1.789 |
| Paris-Lille-3D | E5-Dynamic | 2027 | 0.843 | 0.238 | 0.555 | 0.391 | 0.1056 | 0.1473 | 0.1929 | 0.0000 | 0.619–1.795 |
| Paris-Lille-3D | E6-Dyn-Rule | 42 | 0.849 | 0.248 | 0.623 | 0.342 | 0.1215 | 0.1942 | 0.2057 | 0.0981 | 0.499–2.377 |
| Paris-Lille-3D | E6-Dyn-Rule | 123 | 0.874 | 0.239 | 0.690 | 0.357 | 0.1256 | 0.1863 | 0.2136 | 0.1008 | 0.523–2.288 |
| Paris-Lille-3D | E6-Dyn-Rule | 2027 | 0.853 | 0.260 | 0.664 | 0.425 | 0.1381 | 0.1765 | 0.2098 | 0.0978 | 0.505–2.341 |
| Paris-Lille-3D | E6-Dyn-LG | 42 | 0.896 | 0.174 | 0.636 | 0.303 | 0.0968 | 0.1735 | 0.2015 | 0.0997 | 0.510–2.057 |
| Paris-Lille-3D | E6-Dyn-LG | 123 | 0.853 | 0.266 | 0.691 | 0.344 | 0.1263 | 0.1840 | 0.2205 | 0.0917 | 0.466–2.123 |
| Paris-Lille-3D | E6-Dyn-LG | 2027 | 0.752 | 0.249 | 0.272 | 0.243 | 0.0751 | 0.1452 | 0.1576 | 0.0852 | 0.535–1.936 |

| dataset | method | ρ(gate, uncertainty_margin) | ρ(gate, column_height) | ρ(gate, local_vertical_offset) | ρ(gate, linearity) | ρ(gate, planarity) | ρ(gate, candidate_support) | gate given E2_correct | gate given E2_wrong | gate given gt_is_top1 | gate given gt_is_top2 | gate given gt_neither |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E5-Dynamic | -0.254 | 0.389 | 0.611 | 0.408 | -0.434 | -0.338 | 0.901 | 0.889 | 0.886 | 0.901 | 0.958 |
| Toronto-3D | E6-Dyn-Rule | -0.187 | -0.058 | 0.000 | 0.003 | 0.002 | 0.134 | 0.892 | 0.896 | 0.889 | 0.900 | 0.893 |
| Toronto-3D | E6-Dyn-LG | -0.223 | 0.294 | 0.338 | 0.193 | -0.226 | -0.114 | 0.878 | 0.875 | 0.872 | 0.882 | 0.889 |
| Paris-Lille-3D | E5-Dynamic | -0.313 | -0.128 | 0.018 | 0.030 | -0.183 | 0.043 | 0.836 | 0.847 | 0.835 | 0.851 | 0.845 |
| Paris-Lille-3D | E6-Dyn-Rule | -0.219 | -0.110 | 0.029 | 0.141 | -0.206 | -0.042 | 0.854 | 0.863 | 0.852 | 0.868 | 0.876 |
| Paris-Lille-3D | E6-Dyn-LG | -0.442 | 0.035 | 0.155 | 0.078 | -0.197 | 0.061 | 0.828 | 0.844 | 0.826 | 0.846 | 0.850 |
