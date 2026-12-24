**Hypothesis tests with predeclared rules**

| hypothesis | comparison | dataset | split | seed 42 | seed 123 | seed 2027 | mean ΔmIoU (pp) | SD | t95 low | t95 high | tile95 low | tile95 high | mean ΔOA (pp) | verdict | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1 | A3 - E0 | Toronto-3D | held-out | 1.116 | 1.046 | 0.940 | 1.034 | 0.089 | 0.814 | 1.255 | 0.639 | 1.454 | -0.266 | SUPPORTED |  |
| H2 | A1 - A3 | Toronto-3D | held-out | 0.080 | 0.065 | -0.131 | 0.005 | 0.118 | -0.287 | 0.297 | -0.121 | 0.112 | -0.024 | INCONCLUSIVE |  |
| H3 | A0 - A1 | Toronto-3D | held-out | 0.023 | -0.124 | -0.016 | -0.039 | 0.076 | -0.229 | 0.151 | -0.119 | 0.051 | 0.009 | UNSUPPORTED |  |
| H4 | A0 - A8 | Toronto-3D | held-out | 0.139 | 0.198 | -0.053 | 0.094 | 0.131 | -0.231 | 0.420 | -0.014 | 0.205 | 0.067 | INCONCLUSIVE |  |
| H5 | A5 - A0 introduced errors (% of points) | Toronto-3D | held-out | 3.612 | 6.177 | 4.187 | 2.095 | 1.346 | 1.315 | 8.003 |  |  | 3.778 | SUPPORTED | seed values, SD and interval refer to introduced errors; ΔmIoU / ΔOA are gated minus ungated |
| H6 | range over grid: alpha 0.067, gamma 0.153 pp | Toronto-3D | held-out |  |  |  |  |  |  |  |  |  |  | SUPPORTED |  |
| H1 | A3 - E0 | Toronto-3D | validation | 1.189 | 0.254 | 0.243 | 0.562 | 0.543 | -0.787 | 1.911 | 0.185 | 1.089 | -0.331 | INCONCLUSIVE |  |
| H2 | A1 - A3 | Toronto-3D | validation | 0.011 | 0.050 | 0.055 | 0.039 | 0.024 | -0.022 | 0.099 | -0.027 | 0.117 | 0.002 | UNSUPPORTED |  |
| H3 | A0 - A1 | Toronto-3D | validation | 0.052 | 0.056 | -0.028 | 0.026 | 0.047 | -0.091 | 0.144 | -0.069 | 0.111 | 0.007 | INCONCLUSIVE |  |
| H4 | A0 - A8 | Toronto-3D | validation | 0.012 | 0.072 | -0.121 | -0.012 | 0.098 | -0.257 | 0.232 | -0.132 | 0.083 | 0.012 | UNSUPPORTED |  |
| H5 | A5 - A0 introduced errors (% of points) | Toronto-3D | validation | 4.565 | 6.327 | 5.354 | 2.218 | 0.883 | 3.223 | 7.608 |  |  | 4.262 | SUPPORTED | seed values, SD and interval refer to introduced errors; ΔmIoU / ΔOA are gated minus ungated |
| H6 | range over grid: alpha 0.052, gamma 0.027 pp | Toronto-3D | validation |  |  |  |  |  |  |  |  |  |  | SUPPORTED |  |
| H1 | A3 - E0 | Paris-Lille-3D | held-out | 1.184 | 2.714 | 2.358 | 2.085 | 0.801 | 0.097 | 4.074 | 1.436 | 2.736 | 0.102 | SUPPORTED |  |
| H2 | A1 - A3 | Paris-Lille-3D | held-out | 0.058 | 0.314 | 0.189 | 0.187 | 0.128 | -0.131 | 0.505 | -0.015 | 0.635 | -0.000 | INCONCLUSIVE |  |
| H3 | A0 - A1 | Paris-Lille-3D | held-out | 0.232 | 0.126 | -0.435 | -0.026 | 0.358 | -0.915 | 0.864 | -0.496 | 0.153 | -0.014 | UNSUPPORTED |  |
| H4 | A0 - A8 | Paris-Lille-3D | held-out | -0.297 | 0.081 | 0.342 | 0.042 | 0.321 | -0.757 | 0.840 | -0.468 | 0.204 | -0.018 | INCONCLUSIVE |  |
| H5 | A5 - A0 introduced errors (% of points) | Paris-Lille-3D | held-out | 0.027 | 0.023 | 0.010 | 0.123 | 0.009 | -0.002 | 0.041 |  |  | 0.012 | UNSUPPORTED | seed values, SD and interval refer to introduced errors; ΔmIoU / ΔOA are gated minus ungated |
| H6 | range over grid: alpha 0.427, gamma 0.197 pp | Paris-Lille-3D | held-out |  |  |  |  |  |  |  |  |  |  | SUPPORTED |  |
| H1 | A3 - E0 | Paris-Lille-3D | validation | 0.617 | 1.462 | 1.062 | 1.047 | 0.423 | -0.004 | 2.097 | 0.297 | 1.661 | 0.049 | INCONCLUSIVE |  |
| H2 | A1 - A3 | Paris-Lille-3D | validation | 0.182 | 0.075 | -0.023 | 0.078 | 0.103 | -0.177 | 0.333 | -0.115 | 0.230 | 0.001 | INCONCLUSIVE |  |
| H3 | A0 - A1 | Paris-Lille-3D | validation | -0.035 | -0.072 | 0.015 | -0.031 | 0.044 | -0.139 | 0.077 | -0.181 | 0.137 | -0.003 | UNSUPPORTED |  |
| H4 | A0 - A8 | Paris-Lille-3D | validation | 0.058 | -0.003 | -0.034 | 0.007 | 0.047 | -0.109 | 0.123 | -0.095 | 0.147 | 0.003 | INCONCLUSIVE |  |
| H5 | A5 - A0 introduced errors (% of points) | Paris-Lille-3D | validation | 0.015 | 0.036 | 0.013 | 0.070 | 0.013 | -0.011 | 0.054 |  |  | 0.014 | UNSUPPORTED | seed values, SD and interval refer to introduced errors; ΔmIoU / ΔOA are gated minus ungated |
| H6 | range over grid: alpha 0.091, gamma 0.054 pp | Paris-Lille-3D | validation |  |  |  |  |  |  |  |  |  |  | SUPPORTED |  |
