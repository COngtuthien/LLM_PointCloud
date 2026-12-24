**Backbone forward-only latency (native batch and matched single-sample inputs)**

| dataset | backbone | input | status | batch size | input points | processed points | mean ms | std ms | median ms | p95 ms | input points/s | peak alloc MB | parameters |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | PointNet++ MSG | native | OK | 16 | 65536 | 65536 | 66.431 | 0.528 | 66.256 | 66.956 | 986529 | 536 | 1882336 |
| Toronto-3D | PointNet++ MSG | matched_4096 | OK | 1 | 4096 | 4096 | 48.753 | 1.338 | 48.311 | 50.135 | 84015 | 48 | 1882336 |
| Toronto-3D | PointNet++ MSG | matched_16384 | OK | 1 | 16384 | 16384 | 49.411 | 0.681 | 49.296 | 50.655 | 331583 | 144 | 1882336 |
| Toronto-3D | DGCNN | native | OK | 16 | 65536 | 65536 | 89.060 | 0.107 | 89.009 | 89.259 | 735865 | 3117 | 981504 |
| Toronto-3D | DGCNN | matched_4096 | OK | 1 | 4096 | 4096 | 6.245 | 0.066 | 6.257 | 6.332 | 655874 | 206 | 981504 |
| Toronto-3D | DGCNN | matched_16384 | OK | 1 | 16384 | 16384 | 61.743 | 0.103 | 61.737 | 61.907 | 265359 | 3092 | 981504 |
| Toronto-3D | RandLA-Net | native | OK | 4 | 262144 | 262144 | 59.848 | 0.290 | 59.789 | 60.284 | 4380152 | 1206 | 4984040 |
| Toronto-3D | RandLA-Net | matched_4096 | OK | 1 | 4096 | 4096 | 3.560 | 0.239 | 3.507 | 3.947 | 1150675 | 47 | 4984040 |
| Toronto-3D | RandLA-Net | matched_16384 | OK | 1 | 16384 | 16384 | 4.846 | 0.132 | 4.812 | 5.106 | 3380993 | 102 | 4984040 |
| Toronto-3D | KPConv | native | OK | 6 | 98304 | 98304 | 48.177 | 0.251 | 48.137 | 48.603 | 2040492 | 1616 | 18341000 |
| Toronto-3D | KPConv | matched_4096 | OK | 1 | 4096 | 4096 | 7.090 | 1.246 | 6.818 | 7.895 | 577720 | 153 | 18341000 |
| Toronto-3D | KPConv | matched_16384 | OK | 1 | 16384 | 16384 | 10.105 | 0.195 | 10.057 | 10.412 | 1621341 | 336 | 18341000 |
| Toronto-3D | Point Transformer V3 | native | OK | 4 | 131072 | 116328 | 59.713 | 0.995 | 59.938 | 60.997 | 2195025 | 544 | 46154792 |
| Toronto-3D | Point Transformer V3 | matched_4096 | OK | 1 | 4096 | 3965 | 26.745 | 1.283 | 26.568 | 27.655 | 153150 | 213 | 46154792 |
| Toronto-3D | Point Transformer V3 | matched_16384 | OK | 1 | 16384 | 14626 | 28.561 | 7.862 | 27.018 | 28.872 | 573652 | 234 | 46154792 |
| Toronto-3D | LitePT | native | OK | 4 | 131072 | 116328 | 38.701 | 0.678 | 38.839 | 39.674 | 3386812 | 647 | 12700016 |
| Toronto-3D | LitePT | matched_4096 | OK | 1 | 4096 | 3965 | 19.909 | 0.733 | 19.986 | 21.035 | 205731 | 73 | 12700016 |
| Toronto-3D | LitePT | matched_16384 | OK | 1 | 16384 | 14626 | 19.816 | 0.580 | 19.842 | 20.632 | 826800 | 92 | 12700016 |
| Paris-Lille-3D | PointNet++ MSG | native | OK | 16 | 65536 | 65536 | 66.624 | 0.731 | 66.319 | 67.767 | 983670 | 536 | 1882465 |
| Paris-Lille-3D | PointNet++ MSG | matched_4096 | OK | 1 | 4096 | 4096 | 48.445 | 1.032 | 48.225 | 50.077 | 84549 | 48 | 1882465 |
| Paris-Lille-3D | PointNet++ MSG | matched_16384 | OK | 1 | 16384 | 16384 | 50.184 | 2.804 | 49.396 | 53.251 | 326475 | 144 | 1882465 |
| Paris-Lille-3D | DGCNN | native | OK | 16 | 65536 | 65536 | 89.209 | 0.039 | 89.209 | 89.258 | 734633 | 3117 | 981760 |
| Paris-Lille-3D | DGCNN | matched_4096 | OK | 1 | 4096 | 4096 | 6.238 | 0.053 | 6.220 | 6.305 | 656655 | 206 | 981760 |
| Paris-Lille-3D | DGCNN | matched_16384 | OK | 1 | 16384 | 16384 | 61.857 | 0.112 | 61.878 | 61.980 | 264870 | 3092 | 981760 |
| Paris-Lille-3D | RandLA-Net | native | OK | 4 | 262144 | 262144 | 59.818 | 0.269 | 59.797 | 60.326 | 4382378 | 1206 | 4984073 |
| Paris-Lille-3D | RandLA-Net | matched_4096 | OK | 1 | 4096 | 4096 | 3.580 | 0.265 | 3.484 | 4.247 | 1144043 | 47 | 4984073 |
| Paris-Lille-3D | RandLA-Net | matched_16384 | OK | 1 | 16384 | 16384 | 4.802 | 0.010 | 4.800 | 4.817 | 3411993 | 102 | 4984073 |
| Paris-Lille-3D | KPConv | native | OK | 6 | 98304 | 98304 | 58.307 | 0.403 | 58.178 | 59.265 | 1685961 | 1626 | 18341129 |
| Paris-Lille-3D | KPConv | matched_4096 | OK | 1 | 4096 | 4096 | 6.692 | 0.234 | 6.689 | 7.115 | 612031 | 154 | 18341129 |
| Paris-Lille-3D | KPConv | matched_16384 | OK | 1 | 16384 | 16384 | 10.521 | 0.210 | 10.392 | 10.900 | 1557222 | 337 | 18341129 |
| Paris-Lille-3D | Point Transformer V3 | native | OK | 4 | 131072 | 115469 | 64.427 | 1.412 | 64.089 | 66.082 | 2034430 | 546 | 46154857 |
| Paris-Lille-3D | Point Transformer V3 | matched_4096 | OK | 1 | 4096 | 3977 | 26.915 | 1.234 | 26.905 | 29.269 | 152181 | 213 | 46154857 |
| Paris-Lille-3D | Point Transformer V3 | matched_16384 | OK | 1 | 16384 | 14779 | 28.891 | 8.149 | 27.222 | 29.351 | 567089 | 234 | 46154857 |
| Paris-Lille-3D | LitePT | native | OK | 4 | 131072 | 115469 | 42.925 | 0.439 | 42.988 | 43.588 | 3053504 | 720 | 12700089 |
| Paris-Lille-3D | LitePT | matched_4096 | OK | 1 | 4096 | 3977 | 19.980 | 0.669 | 20.070 | 20.980 | 205003 | 73 | 12700089 |
| Paris-Lille-3D | LitePT | matched_16384 | OK | 1 | 16384 | 14779 | 20.508 | 1.667 | 20.169 | 24.414 | 798902 | 94 | 12700089 |
