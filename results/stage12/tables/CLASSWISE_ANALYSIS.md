**Class-wise analysis**

| dataset | split | family | method | backbone seed | head seed | class | GT raw points | IoU | ΔIoU vs E0 | precision | recall | Top-2 Coverage | gate Top-2 Coverage | Correction Rate | Regression Rate | corrected | introduced |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Road | 2627304 | 92.973 | 0.000 | 95.498 | 97.235 | 99.927 | 99.484 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Road_marking | 116884 | 4.475 | 0.000 | 12.563 | 6.500 | 99.880 | 99.990 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Natural | 433453 | 90.871 | 0.000 | 95.414 | 95.021 | 98.354 | 86.730 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Building | 506175 | 89.636 | 0.000 | 95.318 | 93.764 | 98.725 | 93.779 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Utility_line | 37232 | 91.431 | 0.000 | 94.902 | 96.154 | 99.758 | 100.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Pole | 51356 | 89.589 | 0.000 | 94.068 | 94.953 | 99.202 | 94.712 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Car | 172687 | 91.551 | 0.000 | 92.747 | 98.610 | 99.343 | 79.724 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Fence | 41304 | 62.746 | 0.000 | 71.690 | 83.413 | 93.967 | 83.151 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Road | 2627304 | 94.682 | 0.000 | 95.292 | 99.328 | 99.922 | 98.550 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Road_marking | 116884 | 0.063 | 0.000 | 1.366 | 0.066 | 99.979 | 100.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Natural | 433453 | 91.395 | 0.000 | 95.870 | 95.141 | 99.105 | 94.573 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Building | 506175 | 89.882 | 0.000 | 94.538 | 94.806 | 98.750 | 90.412 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Utility_line | 37232 | 90.720 | 0.000 | 93.865 | 96.439 | 99.863 | 99.856 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Pole | 51356 | 89.067 | 0.000 | 91.221 | 97.418 | 99.544 | 97.252 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Car | 172687 | 94.703 | 0.000 | 96.412 | 98.163 | 98.901 | 70.840 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Fence | 41304 | 63.114 | 0.000 | 83.742 | 71.928 | 91.311 | 75.558 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Road | 2627304 | 94.451 | 0.000 | 95.325 | 99.039 | 99.913 | 98.999 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Road_marking | 116884 | 0.195 | 0.000 | 2.668 | 0.210 | 99.825 | 99.980 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Natural | 433453 | 90.733 | 0.000 | 94.901 | 95.382 | 99.502 | 97.438 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Building | 506175 | 89.395 | 0.000 | 95.033 | 93.777 | 98.637 | 91.143 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Utility_line | 37232 | 91.453 | 0.000 | 96.219 | 94.862 | 99.836 | 99.288 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Pole | 51356 | 89.039 | 0.000 | 91.664 | 96.884 | 99.418 | 94.910 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Car | 172687 | 91.218 | 0.000 | 92.879 | 98.078 | 98.911 | 73.575 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Fence | 41304 | 52.713 | 0.000 | 71.020 | 67.158 | 89.725 | 70.248 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Road | 2627304 | 92.172 | -0.801 | 95.993 | 95.860 | 99.927 | 99.484 | 21.264 | 2.019 | 15445 | 51587 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Road_marking | 116884 | 11.165 | 6.690 | 20.693 | 19.517 | 99.880 | 99.990 | 15.154 | 17.718 | 16561 | 1346 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Natural | 433453 | 91.640 | 0.769 | 95.682 | 95.594 | 98.354 | 86.730 | 16.820 | 0.279 | 3630 | 1148 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Building | 506175 | 90.497 | 0.860 | 95.297 | 94.727 | 98.725 | 93.779 | 18.877 | 0.229 | 5958 | 1086 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Utility_line | 37232 | 92.121 | 0.690 | 95.891 | 95.907 | 99.758 | 100.000 | 5.028 | 0.458 | 72.000 | 164.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Pole | 51356 | 90.585 | 0.996 | 94.397 | 95.732 | 99.202 | 94.712 | 22.184 | 0.359 | 575.000 | 175.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Car | 172687 | 90.525 | -1.026 | 91.720 | 98.582 | 99.343 | 79.724 | 6.667 | 0.123 | 160.000 | 209.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Fence | 41304 | 64.169 | 1.423 | 78.104 | 78.244 | 93.967 | 83.151 | 1.606 | 6.516 | 110.000 | 2245 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Road | 2627304 | 94.258 | -0.424 | 95.320 | 98.832 | 99.922 | 98.550 | 33.101 | 0.724 | 5840 | 18881 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Road_marking | 116884 | 0.783 | 0.721 | 6.741 | 0.879 | 99.979 | 100.000 | 0.824 | 16.883 | 963.000 | 13.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Natural | 433453 | 91.878 | 0.484 | 95.781 | 95.754 | 99.105 | 94.573 | 20.771 | 0.416 | 4375 | 1717 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Building | 506175 | 90.410 | 0.528 | 94.725 | 95.203 | 98.750 | 90.412 | 16.373 | 0.478 | 4305 | 2294 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Utility_line | 37232 | 92.810 | 2.090 | 96.440 | 96.103 | 99.863 | 99.856 | 5.807 | 0.563 | 77.000 | 202.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Pole | 51356 | 90.335 | 1.268 | 92.221 | 97.786 | 99.544 | 97.252 | 22.474 | 0.218 | 298.000 | 109.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Car | 172687 | 92.591 | -2.112 | 94.085 | 98.314 | 98.901 | 70.840 | 11.535 | 0.061 | 366.000 | 104.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Fence | 41304 | 62.995 | -0.119 | 87.043 | 69.514 | 91.311 | 75.558 | 2.794 | 4.446 | 324.000 | 1321 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Road | 2627304 | 93.765 | -0.686 | 95.358 | 98.250 | 99.913 | 98.999 | 19.163 | 0.983 | 4838 | 25573 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Road_marking | 116884 | 1.379 | 1.184 | 7.421 | 1.666 | 99.825 | 99.980 | 1.547 | 41.633 | 1804 | 102.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Natural | 433453 | 91.019 | 0.286 | 95.187 | 95.410 | 99.502 | 97.438 | 13.329 | 0.616 | 2668 | 2548 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Building | 506175 | 89.754 | 0.359 | 95.042 | 94.163 | 98.637 | 91.143 | 14.200 | 0.531 | 4473 | 2521 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Utility_line | 37232 | 92.326 | 0.874 | 97.102 | 94.943 | 99.836 | 99.288 | 11.971 | 0.563 | 229.000 | 199.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Pole | 51356 | 89.060 | 0.021 | 91.219 | 97.412 | 99.418 | 94.910 | 27.562 | 0.342 | 441.000 | 170.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Car | 172687 | 88.900 | -2.318 | 90.355 | 98.220 | 98.911 | 73.575 | 12.654 | 0.103 | 420.000 | 174.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Fence | 41304 | 55.378 | 2.666 | 74.122 | 68.652 | 89.725 | 70.248 | 8.124 | 1.748 | 1102 | 485.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Road | 2627304 | 92.082 | -0.891 | 96.012 | 95.744 | 99.927 | 99.484 | 18.290 | 2.054 | 13285 | 52468 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Road_marking | 116884 | 11.195 | 6.720 | 20.365 | 19.912 | 99.880 | 99.990 | 15.247 | 12.979 | 16663 | 986.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Natural | 433453 | 91.686 | 0.816 | 95.717 | 95.609 | 98.354 | 86.730 | 17.028 | 0.274 | 3675 | 1128 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Building | 506175 | 90.566 | 0.930 | 95.346 | 94.754 | 98.725 | 93.779 | 19.333 | 0.230 | 6102 | 1091 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Utility_line | 37232 | 92.361 | 0.930 | 96.030 | 96.028 | 99.758 | 100.000 | 6.075 | 0.374 | 87.000 | 134.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Pole | 51356 | 90.474 | 0.885 | 94.216 | 95.794 | 99.202 | 94.712 | 22.415 | 0.306 | 581.000 | 149.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Car | 172687 | 90.773 | -0.778 | 91.947 | 98.613 | 99.343 | 79.724 | 6.125 | 0.084 | 147.000 | 143.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Fence | 41304 | 64.151 | 1.405 | 77.975 | 78.348 | 93.967 | 83.151 | 1.606 | 6.391 | 110.000 | 2202 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Road | 2627304 | 94.329 | -0.353 | 95.321 | 98.909 | 99.922 | 98.550 | 34.739 | 0.657 | 6129 | 17154 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Road_marking | 116884 | 0.635 | 0.572 | 6.162 | 0.702 | 99.979 | 100.000 | 0.650 | 19.481 | 759.000 | 15.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Natural | 433453 | 91.955 | 0.560 | 95.751 | 95.868 | 99.105 | 94.573 | 21.331 | 0.325 | 4493 | 1342 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Building | 506175 | 90.430 | 0.548 | 94.789 | 95.160 | 98.750 | 90.412 | 15.411 | 0.470 | 4052 | 2256 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Utility_line | 37232 | 92.801 | 2.081 | 96.354 | 96.178 | 99.863 | 99.856 | 7.391 | 0.543 | 98.000 | 195.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Pole | 51356 | 90.347 | 1.280 | 92.322 | 97.687 | 99.544 | 97.252 | 23.002 | 0.334 | 305.000 | 167.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Car | 172687 | 92.828 | -1.875 | 94.300 | 98.347 | 98.901 | 70.840 | 12.890 | 0.054 | 409.000 | 91.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Fence | 41304 | 63.183 | 0.069 | 86.988 | 69.778 | 91.311 | 75.558 | 2.596 | 4.002 | 301.000 | 1189 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Road | 2627304 | 93.817 | -0.634 | 95.366 | 98.298 | 99.913 | 98.999 | 17.812 | 0.921 | 4497 | 23959 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Road_marking | 116884 | 1.598 | 1.403 | 8.624 | 1.923 | 99.825 | 99.980 | 1.866 | 70.612 | 2176 | 173.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Natural | 433453 | 91.003 | 0.270 | 95.282 | 95.297 | 99.502 | 97.438 | 13.854 | 0.760 | 2773 | 3142 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Building | 506175 | 89.705 | 0.309 | 94.997 | 94.153 | 98.637 | 91.143 | 14.543 | 0.565 | 4581 | 2680 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Utility_line | 37232 | 92.356 | 0.904 | 97.054 | 95.020 | 99.836 | 99.288 | 12.075 | 0.487 | 231.000 | 172.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Pole | 51356 | 88.753 | -0.286 | 91.025 | 97.264 | 99.418 | 94.910 | 23.875 | 0.376 | 382.000 | 187.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Car | 172687 | 88.961 | -2.257 | 90.438 | 98.198 | 98.911 | 73.575 | 11.509 | 0.103 | 382.000 | 175.000 |
| Toronto-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Fence | 41304 | 55.164 | 2.452 | 73.983 | 68.441 | 89.725 | 70.248 | 8.175 | 2.087 | 1109 | 579.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Road | 2627304 | 92.973 | 0.000 | 95.498 | 97.235 | 99.927 | 99.484 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Road_marking | 116884 | 4.475 | 0.000 | 12.563 | 6.500 | 99.880 | 99.990 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Natural | 433453 | 90.871 | 0.000 | 95.414 | 95.021 | 98.354 | 86.730 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Building | 506175 | 89.636 | 0.000 | 95.318 | 93.764 | 98.725 | 93.779 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Utility_line | 37232 | 91.431 | 0.000 | 94.902 | 96.154 | 99.758 | 100.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Pole | 51356 | 89.589 | 0.000 | 94.068 | 94.953 | 99.202 | 94.712 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Car | 172687 | 91.551 | 0.000 | 92.747 | 98.610 | 99.343 | 79.724 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Fence | 41304 | 62.746 | 0.000 | 71.690 | 83.413 | 93.967 | 83.151 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Road | 2627304 | 92.973 | 0.000 | 95.498 | 97.235 | 99.927 | 99.484 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Road_marking | 116884 | 4.475 | 0.000 | 12.563 | 6.500 | 99.880 | 99.990 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Natural | 433453 | 90.871 | 0.000 | 95.414 | 95.021 | 98.354 | 86.730 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Building | 506175 | 89.636 | 0.000 | 95.318 | 93.764 | 98.725 | 93.779 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Utility_line | 37232 | 91.431 | 0.000 | 94.902 | 96.154 | 99.758 | 100.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Pole | 51356 | 89.589 | 0.000 | 94.068 | 94.953 | 99.202 | 94.712 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Car | 172687 | 91.551 | 0.000 | 92.747 | 98.610 | 99.343 | 79.724 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Fence | 41304 | 62.746 | 0.000 | 71.690 | 83.413 | 93.967 | 83.151 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Road | 2627304 | 92.973 | 0.000 | 95.498 | 97.235 | 99.927 | 99.484 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Road_marking | 116884 | 4.475 | 0.000 | 12.563 | 6.500 | 99.880 | 99.990 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Natural | 433453 | 90.871 | 0.000 | 95.414 | 95.021 | 98.354 | 86.730 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Building | 506175 | 89.636 | 0.000 | 95.318 | 93.764 | 98.725 | 93.779 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Utility_line | 37232 | 91.431 | 0.000 | 94.902 | 96.154 | 99.758 | 100.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Pole | 51356 | 89.589 | 0.000 | 94.068 | 94.953 | 99.202 | 94.712 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Car | 172687 | 91.551 | 0.000 | 92.747 | 98.610 | 99.343 | 79.724 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Fence | 41304 | 62.746 | 0.000 | 71.690 | 83.413 | 93.967 | 83.151 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Road | 2627304 | 88.901 | -4.073 | 96.866 | 91.534 | 99.927 | 99.927 | 16.611 | 6.336 | 12065 | 161867 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Road_marking | 116884 | 15.123 | 10.648 | 19.450 | 40.466 | 99.880 | 99.880 | 36.982 | 9.425 | 40417 | 716.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Natural | 433453 | 91.697 | 0.826 | 95.839 | 95.499 | 98.354 | 98.354 | 22.968 | 0.700 | 4957 | 2885 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Building | 506175 | 90.868 | 1.232 | 94.493 | 95.950 | 98.725 | 98.725 | 38.555 | 0.233 | 12169 | 1108 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Utility_line | 37232 | 91.631 | 0.199 | 96.022 | 95.246 | 99.758 | 99.758 | 9.218 | 1.313 | 132.000 | 470.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Pole | 51356 | 89.909 | 0.321 | 91.871 | 97.681 | 99.202 | 99.202 | 63.272 | 0.490 | 1640 | 239.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Car | 172687 | 89.263 | -2.288 | 90.370 | 98.646 | 99.343 | 99.343 | 10.708 | 0.115 | 257.000 | 195.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Fence | 41304 | 62.017 | -0.729 | 83.967 | 70.347 | 93.967 | 93.967 | 3.270 | 16.315 | 224.000 | 5621 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Road | 2627304 | 87.530 | -5.443 | 96.958 | 90.001 | 99.927 | 99.927 | 38.786 | 8.543 | 28172 | 218237 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Road_marking | 116884 | 14.943 | 10.468 | 18.211 | 45.437 | 99.880 | 99.880 | 42.628 | 14.150 | 46587 | 1075 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Natural | 433453 | 91.742 | 0.871 | 95.989 | 95.399 | 98.354 | 98.354 | 24.567 | 0.890 | 5302 | 3664 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Building | 506175 | 90.439 | 0.802 | 94.179 | 95.793 | 98.725 | 98.725 | 38.843 | 0.420 | 12260 | 1993 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Utility_line | 37232 | 92.371 | 0.939 | 96.799 | 95.281 | 99.758 | 99.758 | 16.201 | 1.556 | 232.000 | 557.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Pole | 51356 | 90.478 | 0.890 | 92.784 | 97.327 | 99.202 | 99.202 | 60.185 | 0.699 | 1560 | 341.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Car | 172687 | 89.554 | -1.996 | 90.603 | 98.724 | 99.343 | 99.343 | 15.042 | 0.096 | 361.000 | 164.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Fence | 41304 | 61.144 | -1.602 | 87.450 | 67.025 | 93.967 | 93.967 | 2.423 | 20.129 | 166.000 | 6935 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Road | 2627304 | 86.840 | -6.133 | 97.028 | 89.213 | 99.927 | 99.927 | 35.488 | 9.260 | 25776 | 236551 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Road_marking | 116884 | 14.526 | 10.051 | 17.451 | 46.428 | 99.880 | 99.880 | 43.394 | 9.925 | 47424 | 754.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Natural | 433453 | 91.924 | 1.053 | 96.153 | 95.434 | 98.354 | 98.354 | 23.774 | 0.811 | 5131 | 3341 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Building | 506175 | 90.821 | 1.185 | 94.309 | 96.088 | 98.725 | 98.725 | 41.796 | 0.302 | 13192 | 1433 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Utility_line | 37232 | 92.040 | 0.609 | 95.900 | 95.810 | 99.758 | 99.758 | 14.874 | 0.953 | 213.000 | 341.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Pole | 51356 | 90.278 | 0.689 | 93.199 | 96.645 | 99.202 | 99.202 | 50.270 | 0.890 | 1303 | 434.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Car | 172687 | 88.717 | -2.833 | 89.732 | 98.741 | 99.343 | 99.343 | 14.250 | 0.068 | 342.000 | 116.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Fence | 41304 | 62.024 | -0.722 | 85.721 | 69.170 | 93.967 | 93.967 | 3.372 | 17.746 | 231.000 | 6114 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Road | 2627304 | 92.172 | -0.801 | 95.993 | 95.860 | 99.927 | 99.484 | 21.264 | 2.019 | 15445 | 51587 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Road_marking | 116884 | 11.165 | 6.690 | 20.693 | 19.517 | 99.880 | 99.990 | 15.154 | 17.718 | 16561 | 1346 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Natural | 433453 | 91.640 | 0.769 | 95.682 | 95.594 | 98.354 | 86.730 | 16.820 | 0.279 | 3630 | 1148 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Building | 506175 | 90.497 | 0.860 | 95.297 | 94.727 | 98.725 | 93.779 | 18.877 | 0.229 | 5958 | 1086 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Utility_line | 37232 | 92.121 | 0.690 | 95.891 | 95.907 | 99.758 | 100.000 | 5.028 | 0.458 | 72.000 | 164.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Pole | 51356 | 90.585 | 0.996 | 94.397 | 95.732 | 99.202 | 94.712 | 22.184 | 0.359 | 575.000 | 175.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Car | 172687 | 90.525 | -1.026 | 91.720 | 98.582 | 99.343 | 79.724 | 6.667 | 0.123 | 160.000 | 209.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Fence | 41304 | 64.169 | 1.423 | 78.104 | 78.244 | 93.967 | 83.151 | 1.606 | 6.516 | 110.000 | 2245 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Road | 2627304 | 91.622 | -1.351 | 96.100 | 95.160 | 99.927 | 99.484 | 13.006 | 2.504 | 9447 | 63966 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Road_marking | 116884 | 11.826 | 7.350 | 19.973 | 22.474 | 99.880 | 99.990 | 17.502 | 5.989 | 19127 | 455.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Natural | 433453 | 91.633 | 0.763 | 95.680 | 95.588 | 98.354 | 86.730 | 16.435 | 0.265 | 3547 | 1091 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Building | 506175 | 90.529 | 0.893 | 95.335 | 94.725 | 98.725 | 93.779 | 19.044 | 0.242 | 6011 | 1148 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Utility_line | 37232 | 92.137 | 0.705 | 95.798 | 96.017 | 99.758 | 100.000 | 5.377 | 0.358 | 77.000 | 128.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Pole | 51356 | 90.455 | 0.866 | 94.222 | 95.767 | 99.202 | 94.712 | 21.489 | 0.285 | 557.000 | 139.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Car | 172687 | 90.341 | -1.209 | 91.465 | 98.658 | 99.343 | 79.724 | 7.333 | 0.055 | 176.000 | 94.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Fence | 41304 | 64.227 | 1.482 | 78.023 | 78.414 | 93.967 | 83.151 | 1.401 | 6.272 | 96.000 | 2161 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Road | 2627304 | 92.080 | -0.894 | 96.026 | 95.728 | 99.927 | 99.484 | 19.381 | 2.101 | 14077 | 53684 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Road_marking | 116884 | 11.446 | 6.971 | 20.762 | 20.325 | 99.880 | 99.990 | 15.672 | 12.729 | 17127 | 967.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Natural | 433453 | 91.647 | 0.776 | 95.625 | 95.658 | 98.354 | 86.730 | 17.227 | 0.232 | 3718 | 957.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Building | 506175 | 90.497 | 0.861 | 95.370 | 94.656 | 98.725 | 93.779 | 18.601 | 0.286 | 5871 | 1359 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Utility_line | 37232 | 92.140 | 0.708 | 95.952 | 95.866 | 99.758 | 100.000 | 4.888 | 0.494 | 70.000 | 177.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Pole | 51356 | 90.379 | 0.791 | 94.235 | 95.669 | 99.202 | 94.712 | 20.910 | 0.357 | 542.000 | 174.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Car | 172687 | 90.433 | -1.118 | 91.588 | 98.624 | 99.343 | 79.724 | 8.292 | 0.103 | 199.000 | 175.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Fence | 41304 | 64.176 | 1.431 | 77.961 | 78.399 | 93.967 | 83.151 | 1.766 | 6.362 | 121.000 | 2192 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Road | 2627304 | 92.082 | -0.891 | 96.012 | 95.744 | 99.927 | 99.484 | 18.290 | 2.054 | 13285 | 52468 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Road_marking | 116884 | 11.195 | 6.720 | 20.365 | 19.912 | 99.880 | 99.990 | 15.247 | 12.979 | 16663 | 986.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Natural | 433453 | 91.686 | 0.816 | 95.717 | 95.609 | 98.354 | 86.730 | 17.028 | 0.274 | 3675 | 1128 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Building | 506175 | 90.566 | 0.930 | 95.346 | 94.754 | 98.725 | 93.779 | 19.333 | 0.230 | 6102 | 1091 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Utility_line | 37232 | 92.361 | 0.930 | 96.030 | 96.028 | 99.758 | 100.000 | 6.075 | 0.374 | 87.000 | 134.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Pole | 51356 | 90.474 | 0.885 | 94.216 | 95.794 | 99.202 | 94.712 | 22.415 | 0.306 | 581.000 | 149.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Car | 172687 | 90.773 | -0.778 | 91.947 | 98.613 | 99.343 | 79.724 | 6.125 | 0.084 | 147.000 | 143.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Fence | 41304 | 64.151 | 1.405 | 77.975 | 78.348 | 93.967 | 83.151 | 1.606 | 6.391 | 110.000 | 2202 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Road | 2627304 | 91.668 | -1.305 | 96.109 | 95.201 | 99.927 | 99.484 | 15.401 | 2.530 | 11186 | 64631 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Road_marking | 116884 | 12.025 | 7.549 | 20.350 | 22.716 | 99.880 | 99.990 | 17.998 | 9.425 | 19670 | 716.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Natural | 433453 | 91.700 | 0.830 | 95.720 | 95.621 | 98.354 | 86.730 | 16.954 | 0.257 | 3659 | 1058 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Building | 506175 | 90.576 | 0.939 | 95.378 | 94.733 | 98.725 | 93.779 | 18.994 | 0.230 | 5995 | 1090 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Utility_line | 37232 | 92.318 | 0.887 | 96.014 | 95.998 | 99.758 | 100.000 | 6.145 | 0.408 | 88.000 | 146.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Pole | 51356 | 90.408 | 0.820 | 94.151 | 95.788 | 99.202 | 94.712 | 23.110 | 0.349 | 599.000 | 170.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Car | 172687 | 90.193 | -1.358 | 91.317 | 98.654 | 99.343 | 79.724 | 6.625 | 0.049 | 159.000 | 84.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Fence | 41304 | 64.230 | 1.485 | 77.893 | 78.549 | 93.967 | 83.151 | 2.569 | 6.342 | 176.000 | 2185 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Road | 2627304 | 92.195 | -0.778 | 95.976 | 95.903 | 99.927 | 99.484 | 21.154 | 1.972 | 15365 | 50378 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Road_marking | 116884 | 10.992 | 6.517 | 20.509 | 19.152 | 99.880 | 99.990 | 14.889 | 19.521 | 16272 | 1483 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Natural | 433453 | 91.641 | 0.770 | 95.693 | 95.583 | 98.354 | 86.730 | 16.727 | 0.285 | 3610 | 1172 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Building | 506175 | 90.486 | 0.850 | 95.313 | 94.700 | 98.725 | 93.779 | 18.566 | 0.237 | 5860 | 1126 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Utility_line | 37232 | 92.200 | 0.768 | 95.974 | 95.909 | 99.758 | 100.000 | 4.539 | 0.436 | 65.000 | 156.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Pole | 51356 | 90.266 | 0.677 | 94.081 | 95.701 | 99.202 | 94.712 | 22.377 | 0.402 | 580.000 | 196.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Car | 172687 | 90.752 | -0.799 | 91.944 | 98.591 | 99.343 | 79.724 | 6.292 | 0.108 | 151.000 | 184.000 |
| Toronto-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Fence | 41304 | 64.128 | 1.383 | 78.018 | 78.271 | 93.967 | 83.151 | 1.212 | 6.406 | 83.000 | 2207 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Road | 6305463 | 93.712 | 0.000 | 95.390 | 98.158 | 99.865 | 98.820 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Road_marking | 296140 | 7.441 | 0.000 | 27.604 | 9.246 | 99.071 | 99.595 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Natural | 1921653 | 93.750 | 0.000 | 97.945 | 95.631 | 98.112 | 78.396 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Building | 883714 | 88.529 | 0.000 | 93.615 | 94.218 | 99.311 | 96.115 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Utility_line | 85041 | 80.576 | 0.000 | 87.205 | 91.379 | 97.045 | 82.992 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Pole | 154246 | 73.517 | 0.000 | 86.816 | 82.756 | 94.541 | 83.561 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Car | 323003 | 86.362 | 0.000 | 88.071 | 97.802 | 98.989 | 66.513 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Fence | 18258 | 20.495 | 0.000 | 24.884 | 53.746 | 68.239 | 67.530 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Road | 6305463 | 94.568 | 0.000 | 95.089 | 99.424 | 99.873 | 95.789 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Road_marking | 296140 | 0.811 | 0.000 | 60.070 | 0.816 | 99.490 | 99.715 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Natural | 1921653 | 94.551 | 0.000 | 98.426 | 96.003 | 98.558 | 94.455 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Building | 883714 | 90.101 | 0.000 | 93.731 | 95.879 | 99.099 | 93.648 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Utility_line | 85041 | 81.273 | 0.000 | 88.243 | 91.142 | 98.458 | 87.620 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Pole | 154246 | 74.041 | 0.000 | 81.362 | 89.163 | 96.789 | 85.900 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Car | 323003 | 90.222 | 0.000 | 92.362 | 97.496 | 98.722 | 69.653 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Fence | 18258 | 26.967 | 0.000 | 48.180 | 37.983 | 67.516 | 57.492 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Road | 6305463 | 94.563 | 0.000 | 95.127 | 99.378 | 99.853 | 96.302 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Road_marking | 296140 | 0.099 | 0.000 | 15.401 | 0.100 | 99.006 | 98.290 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Natural | 1921653 | 94.359 | 0.000 | 97.967 | 96.244 | 99.369 | 96.398 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Building | 883714 | 90.354 | 0.000 | 94.271 | 95.603 | 99.445 | 97.599 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Utility_line | 85041 | 81.434 | 0.000 | 89.733 | 89.801 | 98.129 | 89.077 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Pole | 154246 | 73.021 | 0.000 | 80.970 | 88.149 | 97.064 | 85.673 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Car | 323003 | 88.653 | 0.000 | 90.826 | 97.371 | 98.653 | 65.898 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Fence | 18258 | 21.119 | 0.000 | 38.686 | 31.745 | 58.736 | 54.428 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Road | 6305463 | 92.664 | -1.048 | 95.754 | 96.635 | 99.865 | 98.820 | 18.139 | 1.892 | 21073 | 117094 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Road_marking | 296140 | 12.180 | 4.739 | 25.243 | 19.053 | 99.071 | 99.595 | 13.000 | 21.527 | 34939 | 5894 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Natural | 1921653 | 94.104 | 0.354 | 98.052 | 95.897 | 98.112 | 78.396 | 10.776 | 0.214 | 9047 | 3929 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Building | 883714 | 89.625 | 1.096 | 93.834 | 95.234 | 99.311 | 96.115 | 23.068 | 0.337 | 11787 | 2810 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Utility_line | 85041 | 82.336 | 1.760 | 89.395 | 91.249 | 97.045 | 82.992 | 3.656 | 0.488 | 268.000 | 379.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Pole | 154246 | 74.338 | 0.821 | 86.775 | 83.836 | 94.541 | 83.561 | 9.091 | 0.589 | 2418 | 752.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Car | 323003 | 86.103 | -0.258 | 87.764 | 97.850 | 98.989 | 66.513 | 8.507 | 0.142 | 604.000 | 450.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Fence | 18258 | 22.599 | 2.104 | 30.330 | 46.993 | 68.239 | 67.530 | 1.456 | 13.818 | 123.000 | 1356 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Road | 6305463 | 94.106 | -0.462 | 95.211 | 98.781 | 99.873 | 95.789 | 13.977 | 0.728 | 5074 | 45628 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Road_marking | 296140 | 4.130 | 3.319 | 27.866 | 4.625 | 99.490 | 99.715 | 3.881 | 4.925 | 11399 | 119.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Natural | 1921653 | 94.930 | 0.380 | 98.407 | 96.412 | 98.558 | 94.455 | 16.936 | 0.278 | 13009 | 5136 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Building | 883714 | 90.857 | 0.755 | 94.109 | 96.335 | 99.099 | 93.648 | 23.996 | 0.556 | 8738 | 4711 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Utility_line | 85041 | 84.106 | 2.833 | 91.919 | 90.821 | 98.458 | 87.620 | 7.195 | 1.052 | 542.000 | 815.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Pole | 154246 | 75.795 | 1.755 | 83.318 | 89.356 | 96.789 | 85.900 | 9.794 | 0.974 | 1637 | 1340 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Car | 323003 | 88.763 | -1.459 | 90.680 | 97.674 | 98.722 | 69.653 | 14.455 | 0.189 | 1169 | 595.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Fence | 18258 | 28.740 | 1.774 | 56.843 | 36.762 | 67.516 | 57.492 | 1.599 | 5.826 | 181.000 | 404.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Road | 6305463 | 94.134 | -0.429 | 95.191 | 98.835 | 99.853 | 96.302 | 15.278 | 0.642 | 5995 | 40241 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Road_marking | 296140 | 2.296 | 2.197 | 20.967 | 2.514 | 99.006 | 98.290 | 2.437 | 20.270 | 7209 | 60.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Natural | 1921653 | 94.748 | 0.390 | 98.160 | 96.462 | 99.369 | 96.398 | 18.199 | 0.484 | 13137 | 8943 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Building | 883714 | 90.922 | 0.568 | 94.478 | 96.024 | 99.445 | 97.599 | 24.360 | 0.680 | 9465 | 5743 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Utility_line | 85041 | 82.895 | 1.461 | 90.919 | 90.379 | 98.129 | 89.077 | 13.271 | 0.864 | 1151 | 660.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Pole | 154246 | 75.038 | 2.016 | 83.566 | 88.028 | 97.064 | 85.673 | 11.970 | 1.747 | 2188 | 2376 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Car | 323003 | 86.636 | -2.017 | 88.555 | 97.559 | 98.653 | 65.898 | 13.497 | 0.171 | 1146 | 539.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Fence | 18258 | 23.408 | 2.289 | 40.969 | 35.322 | 58.736 | 54.428 | 9.397 | 8.937 | 1171 | 518.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Road | 6305463 | 92.646 | -1.066 | 95.770 | 96.599 | 99.865 | 98.820 | 16.124 | 1.890 | 18732 | 116992 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Road_marking | 296140 | 12.330 | 4.889 | 25.285 | 19.397 | 99.071 | 99.595 | 12.940 | 17.221 | 34778 | 4715 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Natural | 1921653 | 94.108 | 0.358 | 98.075 | 95.880 | 98.112 | 78.396 | 10.821 | 0.234 | 9085 | 4303 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Building | 883714 | 89.648 | 1.119 | 93.856 | 95.236 | 99.311 | 96.115 | 23.325 | 0.351 | 11918 | 2919 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Utility_line | 85041 | 82.589 | 2.013 | 89.682 | 91.261 | 97.045 | 82.992 | 3.738 | 0.483 | 274.000 | 375.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Pole | 154246 | 74.245 | 0.729 | 86.422 | 84.050 | 94.541 | 83.561 | 9.362 | 0.388 | 2490 | 495.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Car | 323003 | 86.124 | -0.237 | 87.778 | 97.860 | 98.989 | 66.513 | 8.845 | 0.140 | 628.000 | 441.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Fence | 18258 | 22.445 | 1.950 | 30.167 | 46.719 | 68.239 | 67.530 | 1.599 | 14.450 | 135.000 | 1418 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Road | 6305463 | 94.177 | -0.391 | 95.215 | 98.856 | 99.873 | 95.789 | 13.479 | 0.650 | 4893 | 40727 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Road_marking | 296140 | 4.054 | 3.242 | 30.210 | 4.473 | 99.490 | 99.715 | 3.857 | 20.654 | 11328 | 499.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Natural | 1921653 | 94.922 | 0.372 | 98.351 | 96.458 | 98.558 | 94.455 | 17.233 | 0.244 | 13237 | 4496 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Building | 883714 | 90.805 | 0.703 | 94.194 | 96.188 | 99.099 | 93.648 | 19.666 | 0.523 | 7161 | 4434 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Utility_line | 85041 | 84.083 | 2.810 | 91.822 | 90.889 | 98.458 | 87.620 | 7.036 | 0.961 | 530.000 | 745.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Pole | 154246 | 75.858 | 1.817 | 83.508 | 89.224 | 96.789 | 85.900 | 9.524 | 1.089 | 1592 | 1498 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Car | 323003 | 88.801 | -1.421 | 90.690 | 97.707 | 98.722 | 69.653 | 14.628 | 0.159 | 1183 | 501.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Fence | 18258 | 27.736 | 0.769 | 52.146 | 37.206 | 67.516 | 57.492 | 2.738 | 6.518 | 310.000 | 452.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Road | 6305463 | 94.150 | -0.413 | 95.213 | 98.829 | 99.853 | 96.302 | 15.344 | 0.649 | 6021 | 40643 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Road_marking | 296140 | 2.824 | 2.724 | 23.108 | 3.117 | 99.006 | 98.290 | 3.030 | 10.473 | 8965 | 31.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Natural | 1921653 | 94.742 | 0.383 | 98.142 | 96.472 | 99.369 | 96.398 | 17.879 | 0.460 | 12906 | 8510 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Building | 883714 | 90.790 | 0.436 | 94.424 | 95.933 | 99.445 | 97.599 | 24.802 | 0.796 | 9637 | 6723 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Utility_line | 85041 | 82.920 | 1.486 | 90.795 | 90.530 | 98.129 | 89.077 | 14.159 | 0.796 | 1228 | 608.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Pole | 154246 | 74.847 | 1.825 | 83.727 | 87.589 | 97.064 | 85.673 | 8.841 | 1.825 | 1616 | 2481 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Car | 323003 | 87.005 | -1.647 | 88.968 | 97.527 | 98.653 | 65.898 | 13.037 | 0.192 | 1107 | 604.000 |
| Toronto-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Fence | 18258 | 22.675 | 1.555 | 40.081 | 34.303 | 58.736 | 54.428 | 9.204 | 11.732 | 1147 | 680.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Road | 6305463 | 93.712 | 0.000 | 95.390 | 98.158 | 99.865 | 98.820 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Road_marking | 296140 | 7.441 | 0.000 | 27.604 | 9.246 | 99.071 | 99.595 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Natural | 1921653 | 93.750 | 0.000 | 97.945 | 95.631 | 98.112 | 78.396 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Building | 883714 | 88.529 | 0.000 | 93.615 | 94.218 | 99.311 | 96.115 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Utility_line | 85041 | 80.576 | 0.000 | 87.205 | 91.379 | 97.045 | 82.992 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Pole | 154246 | 73.517 | 0.000 | 86.816 | 82.756 | 94.541 | 83.561 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Car | 323003 | 86.362 | 0.000 | 88.071 | 97.802 | 98.989 | 66.513 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Fence | 18258 | 20.495 | 0.000 | 24.884 | 53.746 | 68.239 | 67.530 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Road | 6305463 | 93.712 | 0.000 | 95.390 | 98.158 | 99.865 | 98.820 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Road_marking | 296140 | 7.441 | 0.000 | 27.604 | 9.246 | 99.071 | 99.595 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Natural | 1921653 | 93.750 | 0.000 | 97.945 | 95.631 | 98.112 | 78.396 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Building | 883714 | 88.529 | 0.000 | 93.615 | 94.218 | 99.311 | 96.115 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Utility_line | 85041 | 80.576 | 0.000 | 87.205 | 91.379 | 97.045 | 82.992 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Pole | 154246 | 73.517 | 0.000 | 86.816 | 82.756 | 94.541 | 83.561 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Car | 323003 | 86.362 | 0.000 | 88.071 | 97.802 | 98.989 | 66.513 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Fence | 18258 | 20.495 | 0.000 | 24.884 | 53.746 | 68.239 | 67.530 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Road | 6305463 | 93.712 | 0.000 | 95.390 | 98.158 | 99.865 | 98.820 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Road_marking | 296140 | 7.441 | 0.000 | 27.604 | 9.246 | 99.071 | 99.595 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Natural | 1921653 | 93.750 | 0.000 | 97.945 | 95.631 | 98.112 | 78.396 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Building | 883714 | 88.529 | 0.000 | 93.615 | 94.218 | 99.311 | 96.115 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Utility_line | 85041 | 80.576 | 0.000 | 87.205 | 91.379 | 97.045 | 82.992 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Pole | 154246 | 73.517 | 0.000 | 86.816 | 82.756 | 94.541 | 83.561 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Car | 323003 | 86.362 | 0.000 | 88.071 | 97.802 | 98.989 | 66.513 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Fence | 18258 | 20.495 | 0.000 | 24.884 | 53.746 | 68.239 | 67.530 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Road | 6305463 | 88.459 | -5.253 | 96.473 | 91.416 | 99.865 | 99.865 | 12.766 | 7.108 | 14831 | 439927 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Road_marking | 296140 | 14.214 | 6.773 | 18.650 | 37.405 | 99.071 | 99.071 | 31.927 | 8.820 | 85806 | 2415 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Natural | 1921653 | 94.257 | 0.507 | 98.248 | 95.868 | 98.112 | 98.112 | 15.822 | 0.475 | 13284 | 8729 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Building | 883714 | 90.909 | 2.380 | 93.703 | 96.825 | 99.311 | 99.311 | 51.832 | 0.414 | 26484 | 3450 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Utility_line | 85041 | 82.705 | 2.129 | 90.361 | 90.708 | 97.045 | 97.045 | 8.525 | 1.539 | 625.000 | 1196 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Pole | 154246 | 73.857 | 0.340 | 82.731 | 87.318 | 94.541 | 94.541 | 32.773 | 1.317 | 8717 | 1681 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Car | 323003 | 85.171 | -1.191 | 86.637 | 98.052 | 98.989 | 98.989 | 18.803 | 0.167 | 1335 | 527.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Fence | 18258 | 23.046 | 2.551 | 39.261 | 35.814 | 68.239 | 68.239 | 1.729 | 34.852 | 146.000 | 3420 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Road | 6305463 | 88.417 | -5.295 | 96.678 | 91.187 | 99.865 | 99.865 | 17.781 | 7.435 | 20657 | 460167 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Road_marking | 296140 | 16.393 | 8.952 | 20.659 | 44.254 | 99.071 | 99.071 | 39.552 | 9.595 | 106300 | 2627 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Natural | 1921653 | 94.047 | 0.297 | 98.281 | 95.620 | 98.112 | 98.112 | 15.770 | 0.732 | 13240 | 13445 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Building | 883714 | 90.169 | 1.640 | 93.103 | 96.622 | 99.311 | 99.311 | 53.689 | 0.743 | 27433 | 6185 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Utility_line | 85041 | 82.988 | 2.412 | 90.971 | 90.436 | 97.045 | 97.045 | 10.722 | 2.043 | 786.000 | 1588 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Pole | 154246 | 74.350 | 0.833 | 84.075 | 86.538 | 94.541 | 94.541 | 29.732 | 1.626 | 7908 | 2075 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Car | 323003 | 85.243 | -1.119 | 86.813 | 97.923 | 98.989 | 98.989 | 20.690 | 0.341 | 1469 | 1078 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Fence | 18258 | 18.935 | -1.560 | 41.414 | 25.863 | 68.239 | 68.239 | 3.339 | 54.754 | 282.000 | 5373 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Road | 6305463 | 88.278 | -5.434 | 96.687 | 91.032 | 99.865 | 99.865 | 15.925 | 7.558 | 18501 | 467814 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Road_marking | 296140 | 15.992 | 8.550 | 20.175 | 43.542 | 99.071 | 99.071 | 38.625 | 8.196 | 103809 | 2244 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Natural | 1921653 | 94.142 | 0.392 | 98.404 | 95.602 | 98.112 | 98.112 | 15.631 | 0.745 | 13123 | 13688 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Building | 883714 | 90.619 | 2.090 | 93.386 | 96.834 | 99.311 | 99.311 | 53.329 | 0.497 | 27249 | 4134 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Utility_line | 85041 | 81.989 | 1.413 | 89.136 | 91.093 | 97.045 | 97.045 | 10.626 | 1.316 | 779.000 | 1023 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Pole | 154246 | 74.546 | 1.029 | 83.835 | 87.060 | 94.541 | 94.541 | 33.589 | 1.799 | 8934 | 2296 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Car | 323003 | 84.827 | -1.534 | 86.291 | 98.040 | 98.989 | 98.989 | 20.746 | 0.223 | 1473 | 705.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Fence | 18258 | 25.010 | 4.515 | 45.413 | 35.760 | 68.239 | 68.239 | 1.871 | 35.076 | 158.000 | 3442 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Road | 6305463 | 92.664 | -1.048 | 95.754 | 96.635 | 99.865 | 98.820 | 18.139 | 1.892 | 21073 | 117094 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Road_marking | 296140 | 12.180 | 4.739 | 25.243 | 19.053 | 99.071 | 99.595 | 13.000 | 21.527 | 34939 | 5894 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Natural | 1921653 | 94.104 | 0.354 | 98.052 | 95.897 | 98.112 | 78.396 | 10.776 | 0.214 | 9047 | 3929 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Building | 883714 | 89.625 | 1.096 | 93.834 | 95.234 | 99.311 | 96.115 | 23.068 | 0.337 | 11787 | 2810 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Utility_line | 85041 | 82.336 | 1.760 | 89.395 | 91.249 | 97.045 | 82.992 | 3.656 | 0.488 | 268.000 | 379.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Pole | 154246 | 74.338 | 0.821 | 86.775 | 83.836 | 94.541 | 83.561 | 9.091 | 0.589 | 2418 | 752.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Car | 323003 | 86.103 | -0.258 | 87.764 | 97.850 | 98.989 | 66.513 | 8.507 | 0.142 | 604.000 | 450.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Fence | 18258 | 22.599 | 2.104 | 30.330 | 46.993 | 68.239 | 67.530 | 1.456 | 13.818 | 123.000 | 1356 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Road | 6305463 | 92.243 | -1.469 | 95.883 | 96.047 | 99.865 | 98.820 | 9.834 | 2.335 | 11425 | 144528 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Road_marking | 296140 | 13.242 | 5.800 | 24.542 | 22.335 | 99.071 | 99.595 | 15.251 | 8.123 | 40988 | 2224 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Natural | 1921653 | 94.119 | 0.369 | 98.079 | 95.887 | 98.112 | 78.396 | 10.621 | 0.218 | 8917 | 4006 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Building | 883714 | 89.673 | 1.144 | 93.893 | 95.227 | 99.311 | 96.115 | 22.763 | 0.326 | 11631 | 2715 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Utility_line | 85041 | 82.545 | 1.969 | 89.482 | 91.415 | 97.045 | 82.992 | 4.515 | 0.387 | 331.000 | 301.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Pole | 154246 | 74.141 | 0.624 | 86.275 | 84.055 | 94.541 | 83.561 | 9.061 | 0.318 | 2410 | 406.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Car | 323003 | 85.908 | -0.454 | 87.514 | 97.908 | 98.989 | 66.513 | 9.620 | 0.108 | 683.000 | 341.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Fence | 18258 | 22.397 | 1.902 | 30.099 | 46.675 | 68.239 | 67.530 | 1.089 | 14.094 | 92.000 | 1383 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Road | 6305463 | 92.504 | -1.208 | 95.753 | 96.461 | 99.865 | 98.820 | 18.134 | 2.069 | 21068 | 128041 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Road_marking | 296140 | 12.069 | 4.628 | 24.334 | 19.319 | 99.071 | 99.595 | 12.740 | 16.096 | 34239 | 4407 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Natural | 1921653 | 94.049 | 0.299 | 98.033 | 95.858 | 98.112 | 78.396 | 10.680 | 0.250 | 8967 | 4601 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Building | 883714 | 89.628 | 1.099 | 93.885 | 95.185 | 99.311 | 96.115 | 22.372 | 0.347 | 11431 | 2890 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Utility_line | 85041 | 82.498 | 1.922 | 89.486 | 91.354 | 97.045 | 82.992 | 4.024 | 0.408 | 295.000 | 317.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Pole | 154246 | 74.244 | 0.728 | 86.610 | 83.871 | 94.541 | 83.561 | 8.873 | 0.501 | 2360 | 640.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Car | 323003 | 85.873 | -0.488 | 87.528 | 97.846 | 98.989 | 66.513 | 8.704 | 0.150 | 618.000 | 475.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Fence | 18258 | 22.450 | 1.955 | 30.240 | 46.566 | 68.239 | 67.530 | 1.397 | 14.562 | 118.000 | 1429 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Road | 6305463 | 92.646 | -1.066 | 95.770 | 96.599 | 99.865 | 98.820 | 16.124 | 1.890 | 18732 | 116992 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Road_marking | 296140 | 12.330 | 4.889 | 25.285 | 19.397 | 99.071 | 99.595 | 12.940 | 17.221 | 34778 | 4715 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Natural | 1921653 | 94.108 | 0.358 | 98.075 | 95.880 | 98.112 | 78.396 | 10.821 | 0.234 | 9085 | 4303 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Building | 883714 | 89.648 | 1.119 | 93.856 | 95.236 | 99.311 | 96.115 | 23.325 | 0.351 | 11918 | 2919 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Utility_line | 85041 | 82.589 | 2.013 | 89.682 | 91.261 | 97.045 | 82.992 | 3.738 | 0.483 | 274.000 | 375.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Pole | 154246 | 74.245 | 0.729 | 86.422 | 84.050 | 94.541 | 83.561 | 9.362 | 0.388 | 2490 | 495.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Car | 323003 | 86.124 | -0.237 | 87.778 | 97.860 | 98.989 | 66.513 | 8.845 | 0.140 | 628.000 | 441.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Fence | 18258 | 22.445 | 1.950 | 30.167 | 46.719 | 68.239 | 67.530 | 1.599 | 14.450 | 135.000 | 1418 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Road | 6305463 | 92.191 | -1.521 | 95.901 | 95.972 | 99.865 | 98.820 | 11.167 | 2.436 | 12974 | 150765 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Road_marking | 296140 | 13.409 | 5.968 | 24.523 | 22.831 | 99.071 | 99.595 | 15.650 | 6.684 | 42061 | 1830 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Natural | 1921653 | 94.168 | 0.418 | 98.084 | 95.933 | 98.112 | 78.396 | 11.525 | 0.211 | 9676 | 3881 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Building | 883714 | 89.707 | 1.178 | 93.904 | 95.254 | 99.311 | 96.115 | 23.325 | 0.331 | 11918 | 2760 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Utility_line | 85041 | 82.583 | 2.007 | 89.608 | 91.330 | 97.045 | 82.992 | 4.365 | 0.466 | 320.000 | 362.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Pole | 154246 | 74.120 | 0.603 | 86.299 | 84.005 | 94.541 | 83.561 | 9.151 | 0.398 | 2434 | 508.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Car | 323003 | 86.087 | -0.274 | 87.719 | 97.885 | 98.989 | 66.513 | 8.775 | 0.113 | 623.000 | 356.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Fence | 18258 | 22.349 | 1.854 | 29.964 | 46.790 | 68.239 | 67.530 | 1.528 | 14.257 | 129.000 | 1399 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Road | 6305463 | 92.629 | -1.083 | 95.716 | 96.635 | 99.865 | 98.820 | 20.590 | 1.937 | 23921 | 119903 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Road_marking | 296140 | 11.628 | 4.186 | 24.353 | 18.202 | 99.071 | 99.595 | 12.024 | 21.161 | 32317 | 5794 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Natural | 1921653 | 94.081 | 0.331 | 98.065 | 95.861 | 98.112 | 78.396 | 10.794 | 0.253 | 9062 | 4642 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Building | 883714 | 89.719 | 1.190 | 93.890 | 95.283 | 99.311 | 96.115 | 23.372 | 0.304 | 11942 | 2533 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Utility_line | 85041 | 82.349 | 1.772 | 89.380 | 91.280 | 97.045 | 82.992 | 3.778 | 0.466 | 277.000 | 362.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Pole | 154246 | 74.128 | 0.611 | 86.417 | 83.903 | 94.541 | 83.561 | 9.681 | 0.631 | 2575 | 806.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Car | 323003 | 86.134 | -0.227 | 87.799 | 97.846 | 98.989 | 66.513 | 8.493 | 0.146 | 603.000 | 460.000 |
| Toronto-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Fence | 18258 | 22.601 | 2.106 | 30.332 | 46.999 | 68.239 | 67.530 | 1.208 | 13.594 | 102.000 | 1334 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Ground | 8105518 | 99.280 | 0.000 | 99.528 | 99.750 | 99.982 | 98.856 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Building | 3674253 | 97.355 | 0.000 | 98.438 | 98.883 | 99.905 | 97.558 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Pole | 84353 | 93.277 | 0.000 | 95.422 | 97.647 | 98.909 | 92.329 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Bollard | 10603 | 71.737 | 0.000 | 89.627 | 78.233 | 82.071 | 51.691 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Trash_can | 31954 | 88.984 | 0.000 | 90.279 | 98.413 | 99.715 | 96.521 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Barrier | 432795 | 80.734 | 0.000 | 92.023 | 86.809 | 99.069 | 97.479 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Pedestrian | 31728 | 89.425 | 0.000 | 96.842 | 92.111 | 94.796 | 73.066 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Car | 403591 | 99.278 | 0.000 | 99.694 | 99.581 | 99.953 | 97.316 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 42 | 42 | Natural | 1063854 | 94.787 | 0.000 | 97.865 | 96.789 | 99.605 | 96.727 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Ground | 8105518 | 99.248 | 0.000 | 99.520 | 99.725 | 99.979 | 98.976 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Building | 3674253 | 97.780 | 0.000 | 98.698 | 99.057 | 99.764 | 95.109 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Pole | 84353 | 91.996 | 0.000 | 94.112 | 97.615 | 98.557 | 86.305 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Bollard | 10603 | 72.299 | 0.000 | 83.982 | 83.863 | 87.023 | 61.254 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Trash_can | 31954 | 88.060 | 0.000 | 92.125 | 95.228 | 99.061 | 94.982 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Barrier | 432795 | 83.346 | 0.000 | 92.248 | 89.623 | 99.498 | 98.016 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Pedestrian | 31728 | 89.480 | 0.000 | 94.879 | 94.021 | 96.366 | 57.233 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Car | 403591 | 98.752 | 0.000 | 99.108 | 99.638 | 99.985 | 99.309 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 123 | 123 | Natural | 1063854 | 94.326 | 0.000 | 98.193 | 95.992 | 99.712 | 98.153 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Ground | 8105518 | 99.302 | 0.000 | 99.574 | 99.725 | 99.980 | 98.986 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Building | 3674253 | 97.529 | 0.000 | 98.492 | 99.007 | 99.865 | 97.409 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Pole | 84353 | 92.015 | 0.000 | 93.792 | 97.983 | 98.708 | 87.881 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Bollard | 10603 | 71.902 | 0.000 | 86.884 | 80.656 | 86.296 | 68.358 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Trash_can | 31954 | 90.627 | 0.000 | 92.273 | 98.069 | 99.308 | 95.154 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Barrier | 432795 | 80.665 | 0.000 | 91.435 | 87.259 | 99.388 | 98.189 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Pedestrian | 31728 | 88.184 | 0.000 | 97.358 | 90.346 | 94.336 | 75.175 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Car | 403591 | 99.283 | 0.000 | 99.542 | 99.739 | 99.966 | 96.936 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | E0 - Backbone | 2027 | 2027 | Natural | 1063854 | 94.485 | 0.000 | 97.872 | 96.467 | 99.627 | 97.220 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Ground | 8105518 | 99.416 | 0.135 | 99.605 | 99.809 | 99.982 | 98.856 | 41.961 | 0.046 | 8495 | 3750 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Building | 3674253 | 97.311 | -0.044 | 98.146 | 99.133 | 99.905 | 97.558 | 28.251 | 0.066 | 11599 | 2393 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Pole | 84353 | 93.669 | 0.393 | 96.016 | 97.457 | 98.909 | 92.329 | 11.083 | 0.461 | 220.000 | 380.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Bollard | 10603 | 73.743 | 2.006 | 96.651 | 75.677 | 82.071 | 51.691 | 3.206 | 4.159 | 74.000 | 345.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Trash_can | 31954 | 92.446 | 3.462 | 95.634 | 96.520 | 99.715 | 96.521 | 16.963 | 2.197 | 86.000 | 691.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Barrier | 432795 | 80.198 | -0.536 | 93.185 | 85.195 | 99.069 | 97.479 | 6.239 | 2.808 | 3562 | 10548 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Pedestrian | 31728 | 90.786 | 1.361 | 98.197 | 92.325 | 94.796 | 73.066 | 9.628 | 0.592 | 241.000 | 173.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Car | 403591 | 99.482 | 0.204 | 99.800 | 99.681 | 99.953 | 97.316 | 37.138 | 0.056 | 628.000 | 225.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Natural | 1063854 | 94.995 | 0.207 | 98.049 | 96.825 | 99.605 | 96.727 | 14.655 | 0.449 | 5006 | 4623 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Ground | 8105518 | 99.383 | 0.136 | 99.597 | 99.785 | 99.979 | 98.976 | 44.525 | 0.063 | 9917 | 5103 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Building | 3674253 | 97.741 | -0.039 | 98.576 | 99.141 | 99.764 | 95.109 | 20.820 | 0.113 | 7214 | 4121 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Pole | 84353 | 94.582 | 2.586 | 96.669 | 97.769 | 98.557 | 86.305 | 25.994 | 0.477 | 523.000 | 393.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Bollard | 10603 | 77.221 | 4.923 | 96.164 | 79.676 | 87.023 | 61.254 | 0.234 | 5.038 | 4.000 | 448.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Trash_can | 31954 | 90.360 | 2.300 | 95.815 | 94.073 | 99.061 | 94.982 | 13.311 | 1.880 | 203.000 | 572.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Barrier | 432795 | 83.400 | 0.054 | 93.704 | 88.351 | 99.498 | 98.016 | 11.040 | 2.698 | 4958 | 10465 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Pedestrian | 31728 | 92.303 | 2.822 | 99.393 | 92.827 | 96.366 | 57.233 | 2.003 | 1.398 | 38.000 | 417.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Car | 403591 | 99.080 | 0.328 | 99.510 | 99.565 | 99.985 | 99.309 | 41.695 | 0.224 | 610.000 | 901.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Natural | 1063854 | 95.047 | 0.721 | 97.844 | 97.080 | 99.712 | 98.153 | 36.720 | 0.400 | 15655 | 4084 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Ground | 8105518 | 99.405 | 0.103 | 99.641 | 99.762 | 99.980 | 98.986 | 41.031 | 0.076 | 9143 | 6111 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Building | 3674253 | 97.330 | -0.198 | 98.087 | 99.213 | 99.865 | 97.409 | 31.535 | 0.108 | 11502 | 3928 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Pole | 84353 | 93.412 | 1.397 | 95.869 | 97.330 | 98.708 | 87.881 | 10.523 | 0.883 | 179.000 | 730.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Bollard | 10603 | 76.984 | 5.083 | 96.474 | 79.213 | 86.296 | 68.358 | 8.874 | 3.917 | 182.000 | 335.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Trash_can | 31954 | 92.891 | 2.264 | 96.739 | 95.894 | 99.308 | 95.154 | 13.776 | 2.489 | 85.000 | 780.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Barrier | 432795 | 79.117 | -1.548 | 92.598 | 84.458 | 99.388 | 98.189 | 7.151 | 4.254 | 3943 | 16065 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Pedestrian | 31728 | 89.842 | 1.659 | 99.379 | 90.349 | 94.336 | 75.175 | 12.961 | 1.381 | 397.000 | 396.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Car | 403591 | 99.576 | 0.292 | 99.725 | 99.850 | 99.966 | 96.936 | 49.288 | 0.017 | 519.000 | 70.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Natural | 1063854 | 94.782 | 0.296 | 97.820 | 96.827 | 99.627 | 97.220 | 23.796 | 0.498 | 8943 | 5113 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Ground | 8105518 | 99.403 | 0.123 | 99.611 | 99.791 | 99.982 | 98.856 | 42.944 | 0.067 | 8694 | 5427 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Building | 3674253 | 97.256 | -0.099 | 98.052 | 99.173 | 99.905 | 97.558 | 32.762 | 0.077 | 13451 | 2795 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Pole | 84353 | 93.897 | 0.620 | 96.601 | 97.105 | 98.909 | 92.329 | 9.874 | 0.793 | 196.000 | 653.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Bollard | 10603 | 73.745 | 2.007 | 96.948 | 75.498 | 82.071 | 51.691 | 1.170 | 3.822 | 27.000 | 317.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Trash_can | 31954 | 92.554 | 3.570 | 96.304 | 95.963 | 99.715 | 96.521 | 17.554 | 2.773 | 89.000 | 872.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Barrier | 432795 | 79.728 | -1.006 | 93.105 | 84.731 | 99.069 | 97.479 | 7.898 | 3.595 | 4509 | 13505 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Pedestrian | 31728 | 90.905 | 1.480 | 98.907 | 91.827 | 94.796 | 73.066 | 7.032 | 0.910 | 176.000 | 266.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Car | 403591 | 99.483 | 0.206 | 99.795 | 99.687 | 99.953 | 97.316 | 45.062 | 0.083 | 762.000 | 335.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 42 | 42 | Natural | 1063854 | 94.757 | -0.031 | 97.909 | 96.714 | 99.605 | 96.727 | 21.499 | 0.791 | 7344 | 8140 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Ground | 8105518 | 99.378 | 0.131 | 99.594 | 99.783 | 99.979 | 98.976 | 46.954 | 0.072 | 10458 | 5790 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Building | 3674253 | 97.717 | -0.063 | 98.565 | 99.127 | 99.764 | 95.109 | 22.049 | 0.139 | 7640 | 5063 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Pole | 84353 | 94.432 | 2.436 | 96.702 | 97.574 | 98.557 | 86.305 | 24.702 | 0.645 | 497.000 | 531.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Bollard | 10603 | 77.200 | 4.902 | 96.505 | 79.421 | 87.023 | 61.254 | 0.351 | 5.364 | 6.000 | 477.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Trash_can | 31954 | 90.062 | 2.003 | 96.038 | 93.538 | 99.061 | 94.982 | 9.705 | 2.261 | 148.000 | 688.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Barrier | 432795 | 83.430 | 0.085 | 93.752 | 88.342 | 99.498 | 98.016 | 11.183 | 2.725 | 5022 | 10568 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Pedestrian | 31728 | 92.109 | 2.629 | 99.086 | 92.899 | 96.366 | 57.233 | 4.270 | 1.465 | 81.000 | 437.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Car | 403591 | 99.092 | 0.340 | 99.561 | 99.527 | 99.985 | 99.309 | 46.070 | 0.278 | 674.000 | 1119 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 123 | 123 | Natural | 1063854 | 95.048 | 0.721 | 97.797 | 97.127 | 99.712 | 98.153 | 38.434 | 0.423 | 16386 | 4319 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Ground | 8105518 | 99.421 | 0.119 | 99.638 | 99.782 | 99.980 | 98.986 | 41.485 | 0.058 | 9244 | 4664 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Building | 3674253 | 97.421 | -0.108 | 98.236 | 99.156 | 99.865 | 97.409 | 29.130 | 0.142 | 10625 | 5168 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Pole | 84353 | 93.657 | 1.642 | 95.507 | 97.974 | 98.708 | 87.881 | 15.638 | 0.332 | 266.000 | 274.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Bollard | 10603 | 75.420 | 3.519 | 94.785 | 78.685 | 86.296 | 68.358 | 13.018 | 5.566 | 267.000 | 476.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Trash_can | 31954 | 93.015 | 2.388 | 95.586 | 97.190 | 99.308 | 95.154 | 17.342 | 1.238 | 107.000 | 388.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Barrier | 432795 | 79.650 | -1.015 | 91.838 | 85.718 | 99.388 | 98.189 | 10.030 | 3.230 | 5531 | 12199 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Pedestrian | 31728 | 90.592 | 2.408 | 98.847 | 91.560 | 94.336 | 75.175 | 22.527 | 1.064 | 690.000 | 305.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Car | 403591 | 99.541 | 0.258 | 99.704 | 99.836 | 99.966 | 96.936 | 45.109 | 0.020 | 475.000 | 82.000 |
| Paris-Lille-3D | validation | independent backbones | LG-CPAR Full | 2027 | 2027 | Natural | 1063854 | 94.754 | 0.269 | 98.068 | 96.557 | 99.627 | 97.220 | 23.330 | 0.761 | 8768 | 7814 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Ground | 8105518 | 99.280 | 0.000 | 99.528 | 99.750 | 99.982 | 98.856 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Building | 3674253 | 97.355 | 0.000 | 98.438 | 98.883 | 99.905 | 97.558 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Pole | 84353 | 93.277 | 0.000 | 95.422 | 97.647 | 98.909 | 92.329 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Bollard | 10603 | 71.737 | 0.000 | 89.627 | 78.233 | 82.071 | 51.691 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Trash_can | 31954 | 88.984 | 0.000 | 90.279 | 98.413 | 99.715 | 96.521 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Barrier | 432795 | 80.734 | 0.000 | 92.023 | 86.809 | 99.069 | 97.479 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Pedestrian | 31728 | 89.425 | 0.000 | 96.842 | 92.111 | 94.796 | 73.066 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Car | 403591 | 99.278 | 0.000 | 99.694 | 99.581 | 99.953 | 97.316 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Natural | 1063854 | 94.787 | 0.000 | 97.865 | 96.789 | 99.605 | 96.727 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Ground | 8105518 | 99.280 | 0.000 | 99.528 | 99.750 | 99.982 | 98.856 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Building | 3674253 | 97.355 | 0.000 | 98.438 | 98.883 | 99.905 | 97.558 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Pole | 84353 | 93.277 | 0.000 | 95.422 | 97.647 | 98.909 | 92.329 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Bollard | 10603 | 71.737 | 0.000 | 89.627 | 78.233 | 82.071 | 51.691 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Trash_can | 31954 | 88.984 | 0.000 | 90.279 | 98.413 | 99.715 | 96.521 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Barrier | 432795 | 80.734 | 0.000 | 92.023 | 86.809 | 99.069 | 97.479 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Pedestrian | 31728 | 89.425 | 0.000 | 96.842 | 92.111 | 94.796 | 73.066 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Car | 403591 | 99.278 | 0.000 | 99.694 | 99.581 | 99.953 | 97.316 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Natural | 1063854 | 94.787 | 0.000 | 97.865 | 96.789 | 99.605 | 96.727 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Ground | 8105518 | 99.280 | 0.000 | 99.528 | 99.750 | 99.982 | 98.856 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Building | 3674253 | 97.355 | 0.000 | 98.438 | 98.883 | 99.905 | 97.558 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Pole | 84353 | 93.277 | 0.000 | 95.422 | 97.647 | 98.909 | 92.329 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Bollard | 10603 | 71.737 | 0.000 | 89.627 | 78.233 | 82.071 | 51.691 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Trash_can | 31954 | 88.984 | 0.000 | 90.279 | 98.413 | 99.715 | 96.521 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Barrier | 432795 | 80.734 | 0.000 | 92.023 | 86.809 | 99.069 | 97.479 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Pedestrian | 31728 | 89.425 | 0.000 | 96.842 | 92.111 | 94.796 | 73.066 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Car | 403591 | 99.278 | 0.000 | 99.694 | 99.581 | 99.953 | 97.316 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Natural | 1063854 | 94.787 | 0.000 | 97.865 | 96.789 | 99.605 | 96.727 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Ground | 8105518 | 99.415 | 0.135 | 99.621 | 99.793 | 99.982 | 99.982 | 39.239 | 0.056 | 7944 | 4491 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Building | 3674253 | 97.277 | -0.078 | 98.022 | 99.225 | 99.905 | 99.905 | 37.730 | 0.080 | 15491 | 2908 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Pole | 84353 | 93.698 | 0.421 | 96.255 | 97.243 | 98.909 | 98.909 | 9.673 | 0.647 | 192.000 | 533.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Bollard | 10603 | 74.774 | 3.037 | 97.091 | 76.488 | 82.071 | 82.071 | 1.256 | 2.580 | 29.000 | 214.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Trash_can | 31954 | 91.798 | 2.814 | 96.005 | 95.443 | 99.715 | 99.715 | 8.876 | 3.161 | 45.000 | 994.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Barrier | 432795 | 79.548 | -1.187 | 93.075 | 84.552 | 99.069 | 99.069 | 7.614 | 3.757 | 4347 | 14116 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Pedestrian | 31728 | 91.020 | 1.595 | 98.250 | 92.521 | 94.796 | 94.796 | 11.506 | 0.541 | 288.000 | 158.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Car | 403591 | 99.489 | 0.212 | 99.790 | 99.698 | 99.953 | 99.953 | 48.669 | 0.088 | 823.000 | 352.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Natural | 1063854 | 94.833 | 0.045 | 98.075 | 96.631 | 99.605 | 99.605 | 19.807 | 0.820 | 6766 | 8443 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Ground | 8105518 | 99.393 | 0.113 | 99.584 | 99.808 | 99.982 | 99.982 | 44.292 | 0.053 | 8967 | 4296 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Building | 3674253 | 97.285 | -0.070 | 98.113 | 99.140 | 99.905 | 99.905 | 31.878 | 0.100 | 13088 | 3626 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Pole | 84353 | 93.708 | 0.431 | 96.627 | 96.877 | 98.909 | 98.909 | 7.809 | 0.976 | 155.000 | 804.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Bollard | 10603 | 74.264 | 2.526 | 94.992 | 77.289 | 82.071 | 82.071 | 2.816 | 1.989 | 65.000 | 165.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Trash_can | 31954 | 92.204 | 3.220 | 96.028 | 95.860 | 99.715 | 99.715 | 26.430 | 3.021 | 134.000 | 950.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Barrier | 432795 | 80.027 | -0.707 | 93.022 | 85.139 | 99.069 | 99.069 | 7.849 | 3.117 | 4481 | 11711 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Pedestrian | 31728 | 90.989 | 1.564 | 98.366 | 92.385 | 94.796 | 94.796 | 9.868 | 0.547 | 247.000 | 160.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Car | 403591 | 99.517 | 0.239 | 99.800 | 99.716 | 99.953 | 99.953 | 45.180 | 0.055 | 764.000 | 221.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Natural | 1063854 | 94.836 | 0.048 | 98.090 | 96.620 | 99.605 | 99.605 | 15.345 | 0.683 | 5242 | 7035 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Ground | 8105518 | 99.422 | 0.142 | 99.621 | 99.800 | 99.982 | 99.982 | 38.844 | 0.048 | 7864 | 3851 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Building | 3674253 | 97.268 | -0.087 | 98.076 | 99.160 | 99.905 | 99.905 | 30.925 | 0.069 | 12697 | 2509 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Pole | 84353 | 93.971 | 0.694 | 96.322 | 97.468 | 98.909 | 98.909 | 14.559 | 0.534 | 289.000 | 440.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Bollard | 10603 | 74.341 | 2.604 | 96.543 | 76.375 | 82.071 | 82.071 | 3.250 | 3.279 | 75.000 | 272.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Trash_can | 31954 | 92.511 | 3.527 | 96.343 | 95.878 | 99.715 | 99.715 | 13.018 | 2.786 | 66.000 | 876.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Barrier | 432795 | 79.106 | -1.628 | 92.076 | 84.885 | 99.069 | 99.069 | 7.499 | 3.356 | 4281 | 12608 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Pedestrian | 31728 | 90.886 | 1.461 | 98.406 | 92.243 | 94.796 | 94.796 | 7.311 | 0.482 | 183.000 | 141.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Car | 403591 | 99.520 | 0.243 | 99.787 | 99.732 | 99.953 | 99.953 | 48.374 | 0.052 | 818.000 | 208.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Natural | 1063854 | 94.688 | -0.099 | 98.099 | 96.458 | 99.605 | 99.605 | 15.454 | 0.854 | 5279 | 8798 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Ground | 8105518 | 99.416 | 0.135 | 99.605 | 99.809 | 99.982 | 98.856 | 41.961 | 0.046 | 8495 | 3750 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Building | 3674253 | 97.311 | -0.044 | 98.146 | 99.133 | 99.905 | 97.558 | 28.251 | 0.066 | 11599 | 2393 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Pole | 84353 | 93.669 | 0.393 | 96.016 | 97.457 | 98.909 | 92.329 | 11.083 | 0.461 | 220.000 | 380.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Bollard | 10603 | 73.743 | 2.006 | 96.651 | 75.677 | 82.071 | 51.691 | 3.206 | 4.159 | 74.000 | 345.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Trash_can | 31954 | 92.446 | 3.462 | 95.634 | 96.520 | 99.715 | 96.521 | 16.963 | 2.197 | 86.000 | 691.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Barrier | 432795 | 80.198 | -0.536 | 93.185 | 85.195 | 99.069 | 97.479 | 6.239 | 2.808 | 3562 | 10548 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Pedestrian | 31728 | 90.786 | 1.361 | 98.197 | 92.325 | 94.796 | 73.066 | 9.628 | 0.592 | 241.000 | 173.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Car | 403591 | 99.482 | 0.204 | 99.800 | 99.681 | 99.953 | 97.316 | 37.138 | 0.056 | 628.000 | 225.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Natural | 1063854 | 94.995 | 0.207 | 98.049 | 96.825 | 99.605 | 96.727 | 14.655 | 0.449 | 5006 | 4623 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Ground | 8105518 | 99.402 | 0.122 | 99.607 | 99.794 | 99.982 | 98.856 | 39.684 | 0.056 | 8034 | 4503 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Building | 3674253 | 97.342 | -0.013 | 98.130 | 99.182 | 99.905 | 97.558 | 33.544 | 0.076 | 13772 | 2764 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Pole | 84353 | 93.821 | 0.544 | 96.376 | 97.252 | 98.909 | 92.329 | 7.406 | 0.583 | 147.000 | 480.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Bollard | 10603 | 74.174 | 2.437 | 97.472 | 75.630 | 82.071 | 51.691 | 2.166 | 3.930 | 50.000 | 326.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Trash_can | 31954 | 92.111 | 3.127 | 95.871 | 95.916 | 99.715 | 96.521 | 14.398 | 2.770 | 73.000 | 871.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Barrier | 432795 | 80.328 | -0.406 | 93.171 | 85.354 | 99.069 | 97.479 | 8.918 | 3.031 | 5091 | 11388 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Pedestrian | 31728 | 90.405 | 0.980 | 98.388 | 91.764 | 94.796 | 73.066 | 5.034 | 0.808 | 126.000 | 236.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Car | 403591 | 99.457 | 0.179 | 99.783 | 99.672 | 99.953 | 97.316 | 42.519 | 0.087 | 719.000 | 350.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Natural | 1063854 | 94.763 | -0.024 | 97.967 | 96.664 | 99.605 | 96.727 | 16.672 | 0.682 | 5695 | 7025 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Ground | 8105518 | 99.411 | 0.130 | 99.593 | 99.816 | 99.982 | 98.856 | 41.205 | 0.037 | 8342 | 3026 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Building | 3674253 | 97.242 | -0.113 | 98.089 | 99.120 | 99.905 | 97.558 | 26.064 | 0.054 | 10701 | 1974 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Pole | 84353 | 93.934 | 0.657 | 96.513 | 97.233 | 98.909 | 92.329 | 12.645 | 0.728 | 251.000 | 600.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Bollard | 10603 | 74.879 | 3.141 | 96.279 | 77.110 | 82.071 | 51.691 | 3.596 | 2.435 | 83.000 | 202.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Trash_can | 31954 | 91.976 | 2.991 | 95.439 | 96.204 | 99.715 | 96.521 | 21.893 | 2.598 | 111.000 | 817.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Barrier | 432795 | 80.092 | -0.642 | 93.667 | 84.678 | 99.069 | 97.479 | 6.460 | 3.437 | 3688 | 12914 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Pedestrian | 31728 | 90.334 | 0.909 | 98.285 | 91.780 | 94.796 | 73.066 | 6.113 | 0.883 | 153.000 | 258.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Car | 403591 | 99.482 | 0.204 | 99.784 | 99.696 | 99.953 | 97.316 | 41.869 | 0.061 | 708.000 | 244.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Natural | 1063854 | 94.952 | 0.165 | 97.943 | 96.884 | 99.605 | 96.727 | 17.881 | 0.495 | 6108 | 5099 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Ground | 8105518 | 99.403 | 0.123 | 99.611 | 99.791 | 99.982 | 98.856 | 42.944 | 0.067 | 8694 | 5427 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Building | 3674253 | 97.256 | -0.099 | 98.052 | 99.173 | 99.905 | 97.558 | 32.762 | 0.077 | 13451 | 2795 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Pole | 84353 | 93.897 | 0.620 | 96.601 | 97.105 | 98.909 | 92.329 | 9.874 | 0.793 | 196.000 | 653.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Bollard | 10603 | 73.745 | 2.007 | 96.948 | 75.498 | 82.071 | 51.691 | 1.170 | 3.822 | 27.000 | 317.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Trash_can | 31954 | 92.554 | 3.570 | 96.304 | 95.963 | 99.715 | 96.521 | 17.554 | 2.773 | 89.000 | 872.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Barrier | 432795 | 79.728 | -1.006 | 93.105 | 84.731 | 99.069 | 97.479 | 7.898 | 3.595 | 4509 | 13505 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Pedestrian | 31728 | 90.905 | 1.480 | 98.907 | 91.827 | 94.796 | 73.066 | 7.032 | 0.910 | 176.000 | 266.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Car | 403591 | 99.483 | 0.206 | 99.795 | 99.687 | 99.953 | 97.316 | 45.062 | 0.083 | 762.000 | 335.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Natural | 1063854 | 94.757 | -0.031 | 97.909 | 96.714 | 99.605 | 96.727 | 21.499 | 0.791 | 7344 | 8140 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Ground | 8105518 | 99.396 | 0.116 | 99.597 | 99.798 | 99.982 | 98.856 | 44.554 | 0.064 | 9020 | 5186 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Building | 3674253 | 97.323 | -0.032 | 98.097 | 99.196 | 99.905 | 97.558 | 35.772 | 0.087 | 14687 | 3175 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Pole | 84353 | 93.863 | 0.587 | 96.533 | 97.138 | 98.909 | 92.329 | 14.610 | 0.873 | 290.000 | 719.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Bollard | 10603 | 73.642 | 1.904 | 98.201 | 74.649 | 82.071 | 51.691 | 1.083 | 4.882 | 25.000 | 405.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Trash_can | 31954 | 92.193 | 3.209 | 96.231 | 95.647 | 99.715 | 96.521 | 18.343 | 3.107 | 93.000 | 977.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Barrier | 432795 | 80.126 | -0.608 | 93.608 | 84.763 | 99.069 | 97.479 | 7.243 | 3.457 | 4135 | 12990 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Pedestrian | 31728 | 90.581 | 1.156 | 98.509 | 91.840 | 94.796 | 73.066 | 4.155 | 0.650 | 104.000 | 190.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Car | 403591 | 99.487 | 0.209 | 99.796 | 99.689 | 99.953 | 97.316 | 41.573 | 0.066 | 703.000 | 266.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Natural | 1063854 | 94.907 | 0.120 | 97.933 | 96.847 | 99.605 | 96.727 | 21.133 | 0.641 | 7219 | 6599 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Ground | 8105518 | 99.405 | 0.125 | 99.614 | 99.789 | 99.982 | 98.856 | 42.203 | 0.067 | 8544 | 5402 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Building | 3674253 | 97.260 | -0.095 | 98.006 | 99.224 | 99.905 | 97.558 | 37.816 | 0.083 | 15526 | 2998 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Pole | 84353 | 93.669 | 0.392 | 96.676 | 96.786 | 98.909 | 92.329 | 10.781 | 1.141 | 214.000 | 940.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Bollard | 10603 | 75.744 | 4.006 | 97.352 | 77.337 | 82.071 | 51.691 | 6.499 | 2.954 | 150.000 | 245.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Trash_can | 31954 | 92.860 | 3.876 | 96.625 | 95.972 | 99.715 | 96.521 | 11.637 | 2.668 | 59.000 | 839.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Barrier | 432795 | 79.699 | -1.036 | 93.354 | 84.493 | 99.069 | 97.479 | 7.264 | 3.772 | 4147 | 14173 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Pedestrian | 31728 | 90.773 | 1.348 | 98.839 | 91.752 | 94.796 | 73.066 | 7.471 | 1.030 | 187.000 | 301.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Car | 403591 | 99.525 | 0.248 | 99.795 | 99.729 | 99.953 | 97.316 | 49.438 | 0.059 | 836.000 | 237.000 |
| Paris-Lille-3D | validation | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Natural | 1063854 | 94.776 | -0.011 | 97.964 | 96.680 | 99.605 | 96.727 | 18.961 | 0.741 | 6477 | 7635 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Ground | 12042099 | 98.548 | 0.000 | 98.919 | 99.621 | 99.940 | 98.030 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Building | 7193259 | 98.269 | 0.000 | 99.347 | 98.908 | 99.838 | 96.056 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Pole | 109906 | 69.595 | 0.000 | 77.618 | 87.069 | 96.792 | 93.228 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Bollard | 7298 | 81.895 | 0.000 | 85.876 | 94.642 | 99.370 | 97.019 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Trash_can | 115885 | 77.104 | 0.000 | 80.470 | 94.855 | 97.294 | 81.792 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Barrier | 54818 | 32.138 | 0.000 | 34.759 | 80.997 | 98.054 | 96.269 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Pedestrian | 11233 | 87.058 | 0.000 | 89.054 | 97.490 | 99.893 | 98.967 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Car | 770451 | 97.393 | 0.000 | 99.581 | 97.794 | 98.329 | 82.346 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 42 | 42 | Natural | 917631 | 78.341 | 0.000 | 96.347 | 80.739 | 94.916 | 86.442 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Ground | 12042099 | 98.698 | 0.000 | 99.104 | 99.587 | 99.925 | 96.541 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Building | 7193259 | 98.515 | 0.000 | 99.368 | 99.136 | 99.769 | 93.574 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Pole | 109906 | 69.320 | 0.000 | 76.790 | 87.693 | 93.959 | 73.483 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Bollard | 7298 | 73.781 | 0.000 | 76.807 | 94.930 | 99.479 | 96.752 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Trash_can | 115885 | 80.855 | 0.000 | 87.591 | 91.315 | 96.090 | 85.360 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Barrier | 54818 | 34.350 | 0.000 | 38.180 | 77.394 | 93.232 | 87.764 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Pedestrian | 11233 | 85.348 | 0.000 | 86.856 | 98.006 | 99.964 | 99.529 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Car | 770451 | 97.450 | 0.000 | 99.401 | 98.026 | 98.767 | 87.084 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 123 | 123 | Natural | 917631 | 79.931 | 0.000 | 94.971 | 83.464 | 97.119 | 91.193 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Ground | 12042099 | 98.594 | 0.000 | 98.980 | 99.607 | 99.962 | 97.987 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Building | 7193259 | 98.481 | 0.000 | 99.358 | 99.112 | 99.933 | 97.989 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Pole | 109906 | 77.478 | 0.000 | 85.332 | 89.382 | 94.200 | 79.458 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Bollard | 7298 | 77.894 | 0.000 | 82.563 | 93.231 | 98.328 | 91.495 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Trash_can | 115885 | 77.027 | 0.000 | 80.580 | 94.585 | 97.617 | 85.185 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Barrier | 54818 | 33.005 | 0.000 | 35.841 | 80.663 | 97.559 | 95.487 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Pedestrian | 11233 | 89.450 | 0.000 | 92.620 | 96.314 | 99.644 | 97.400 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Car | 770451 | 97.259 | 0.000 | 99.538 | 97.700 | 98.532 | 84.467 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | E0 - Backbone | 2027 | 2027 | Natural | 917631 | 79.063 | 0.000 | 96.227 | 81.593 | 94.274 | 82.960 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Ground | 12042099 | 98.617 | 0.069 | 98.939 | 99.671 | 99.940 | 98.030 | 29.347 | 0.061 | 13403 | 7340 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Building | 7193259 | 98.448 | 0.179 | 99.234 | 99.202 | 99.838 | 96.056 | 34.478 | 0.083 | 27088 | 5889 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Pole | 109906 | 62.509 | -7.087 | 72.081 | 82.478 | 96.792 | 93.228 | 7.691 | 6.415 | 1093 | 6139 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Bollard | 7298 | 90.136 | 8.241 | 94.222 | 95.410 | 99.370 | 97.019 | 37.340 | 1.303 | 146.000 | 90.000 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Trash_can | 115885 | 83.150 | 6.046 | 90.281 | 91.325 | 97.294 | 81.792 | 4.965 | 3.991 | 296.000 | 4387 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Barrier | 54818 | 33.674 | 1.536 | 37.517 | 76.672 | 98.054 | 96.269 | 22.233 | 10.556 | 2316 | 4687 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Pedestrian | 11233 | 89.614 | 2.556 | 91.140 | 98.166 | 99.893 | 98.967 | 45.745 | 0.484 | 129.000 | 53.000 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Car | 770451 | 97.527 | 0.133 | 99.732 | 97.783 | 98.329 | 82.346 | 3.795 | 0.097 | 645.000 | 730.000 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 42 | 42 | Natural | 917631 | 77.847 | -0.494 | 95.906 | 80.523 | 94.916 | 86.442 | 7.324 | 2.015 | 12944 | 14926 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Ground | 12042099 | 98.819 | 0.121 | 99.226 | 99.586 | 99.925 | 96.541 | 32.374 | 0.135 | 16120 | 16149 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Building | 7193259 | 98.669 | 0.154 | 99.328 | 99.332 | 99.769 | 93.574 | 33.880 | 0.098 | 21063 | 6967 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Pole | 109906 | 68.917 | -0.402 | 78.773 | 84.635 | 93.959 | 73.483 | 4.037 | 4.054 | 546.000 | 3907 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Bollard | 7298 | 88.129 | 14.348 | 93.289 | 94.094 | 99.479 | 96.752 | 34.324 | 2.714 | 127.000 | 188.000 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Trash_can | 115885 | 83.828 | 2.973 | 94.967 | 87.726 | 96.090 | 85.360 | 3.616 | 4.274 | 364.000 | 4523 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Barrier | 54818 | 35.256 | 0.906 | 40.180 | 74.206 | 93.232 | 87.764 | 13.049 | 7.931 | 1617 | 3365 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Pedestrian | 11233 | 93.658 | 8.310 | 95.921 | 97.543 | 99.964 | 99.529 | 14.286 | 0.763 | 32.000 | 84.000 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Car | 770451 | 97.451 | 0.000 | 99.585 | 97.847 | 98.767 | 87.084 | 4.366 | 0.270 | 664.000 | 2038 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 123 | 123 | Natural | 917631 | 80.773 | 0.842 | 93.433 | 85.635 | 97.119 | 91.193 | 18.297 | 1.024 | 27763 | 7839 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Ground | 12042099 | 98.685 | 0.091 | 98.998 | 99.680 | 99.962 | 97.987 | 39.021 | 0.080 | 18489 | 9595 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Building | 7193259 | 98.662 | 0.182 | 99.289 | 99.364 | 99.933 | 97.989 | 40.618 | 0.109 | 25953 | 7782 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Pole | 109906 | 78.058 | 0.580 | 87.710 | 87.644 | 94.200 | 79.458 | 9.374 | 3.058 | 1094 | 3004 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Bollard | 7298 | 89.369 | 11.475 | 95.255 | 93.532 | 98.328 | 91.495 | 37.449 | 2.396 | 185.000 | 163.000 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Trash_can | 115885 | 82.374 | 5.347 | 88.242 | 92.531 | 97.617 | 85.185 | 5.801 | 2.504 | 364.000 | 2745 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Barrier | 54818 | 34.658 | 1.652 | 39.422 | 74.145 | 97.559 | 95.487 | 8.802 | 10.190 | 933.000 | 4506 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Pedestrian | 11233 | 92.408 | 2.958 | 95.884 | 96.225 | 99.644 | 97.400 | 24.879 | 1.044 | 103.000 | 113.000 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Car | 770451 | 97.290 | 0.031 | 99.652 | 97.622 | 98.532 | 84.467 | 4.222 | 0.180 | 748.000 | 1356 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR w/o LLM Prior | 2027 | 2027 | Natural | 917631 | 79.672 | 0.609 | 95.778 | 82.572 | 94.274 | 82.960 | 12.356 | 1.588 | 20870 | 11888 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Ground | 12042099 | 98.590 | 0.043 | 98.930 | 99.653 | 99.940 | 98.030 | 31.763 | 0.089 | 14506 | 10635 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Building | 7193259 | 98.369 | 0.100 | 99.190 | 99.165 | 99.838 | 96.056 | 34.441 | 0.120 | 27059 | 8537 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Pole | 109906 | 63.563 | -6.032 | 75.219 | 80.400 | 96.792 | 93.228 | 6.122 | 8.569 | 870.000 | 8200 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Bollard | 7298 | 89.444 | 7.549 | 93.891 | 94.971 | 99.370 | 97.019 | 35.294 | 1.650 | 138.000 | 114.000 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Trash_can | 115885 | 83.623 | 6.519 | 91.056 | 91.107 | 97.294 | 81.792 | 5.401 | 4.245 | 322.000 | 4666 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Barrier | 54818 | 33.707 | 1.569 | 37.193 | 78.244 | 98.054 | 96.269 | 25.516 | 9.385 | 2658 | 4167 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Pedestrian | 11233 | 91.053 | 3.995 | 94.434 | 96.217 | 99.893 | 98.967 | 17.730 | 1.762 | 50.000 | 193.000 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Car | 770451 | 97.520 | 0.127 | 99.691 | 97.816 | 98.329 | 82.346 | 6.977 | 0.135 | 1186 | 1014 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 42 | 42 | Natural | 917631 | 77.738 | -0.603 | 95.360 | 80.794 | 94.916 | 86.442 | 11.637 | 2.708 | 20568 | 20061 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Ground | 12042099 | 98.808 | 0.110 | 99.238 | 99.563 | 99.925 | 96.541 | 32.627 | 0.159 | 16246 | 19021 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Building | 7193259 | 98.665 | 0.151 | 99.320 | 99.337 | 99.769 | 93.574 | 36.336 | 0.114 | 22590 | 8139 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Pole | 109906 | 68.783 | -0.537 | 78.664 | 84.559 | 93.959 | 73.483 | 4.074 | 4.146 | 551.000 | 3996 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Bollard | 7298 | 88.232 | 14.452 | 92.990 | 94.519 | 99.479 | 96.752 | 41.081 | 2.627 | 152.000 | 182.000 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Trash_can | 115885 | 84.193 | 3.338 | 96.749 | 86.645 | 96.090 | 85.360 | 2.603 | 5.362 | 262.000 | 5674 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Barrier | 54818 | 35.103 | 0.753 | 40.253 | 73.288 | 93.232 | 87.764 | 14.784 | 9.624 | 1832 | 4083 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Pedestrian | 11233 | 94.644 | 9.296 | 96.964 | 97.534 | 99.964 | 99.529 | 31.250 | 1.117 | 70.000 | 123.000 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Car | 770451 | 97.456 | 0.005 | 99.599 | 97.839 | 98.767 | 87.084 | 5.871 | 0.308 | 893.000 | 2329 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 123 | 123 | Natural | 917631 | 80.744 | 0.813 | 92.945 | 86.016 | 97.119 | 91.193 | 21.641 | 1.230 | 32838 | 9422 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Ground | 12042099 | 98.724 | 0.130 | 99.040 | 99.678 | 99.962 | 97.987 | 35.883 | 0.070 | 17002 | 8392 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Building | 7193259 | 98.580 | 0.099 | 99.317 | 99.253 | 99.933 | 97.989 | 32.751 | 0.151 | 20926 | 10767 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Pole | 109906 | 77.330 | -0.148 | 86.438 | 88.008 | 94.200 | 79.458 | 12.862 | 3.065 | 1501 | 3011 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Bollard | 7298 | 88.320 | 10.426 | 93.114 | 94.492 | 98.328 | 91.495 | 50.202 | 2.293 | 248.000 | 156.000 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Trash_can | 115885 | 81.131 | 4.104 | 86.077 | 93.386 | 97.617 | 85.185 | 8.542 | 1.757 | 536.000 | 1926 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Barrier | 54818 | 33.538 | 0.532 | 37.340 | 76.710 | 97.559 | 95.487 | 15.000 | 8.497 | 1590 | 3757 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Pedestrian | 11233 | 92.355 | 2.905 | 94.858 | 97.222 | 99.644 | 97.400 | 45.894 | 0.813 | 190.000 | 88.000 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Car | 770451 | 97.389 | 0.130 | 99.685 | 97.690 | 98.532 | 84.467 | 12.643 | 0.309 | 2240 | 2323 |
| Paris-Lille-3D | held-out | independent backbones | LG-CPAR Full | 2027 | 2027 | Natural | 917631 | 79.899 | 0.835 | 95.995 | 82.654 | 94.274 | 82.960 | 11.576 | 1.312 | 19552 | 9822 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Ground | 12042099 | 98.548 | 0.000 | 98.919 | 99.621 | 99.940 | 98.030 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Building | 7193259 | 98.269 | 0.000 | 99.347 | 98.908 | 99.838 | 96.056 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Pole | 109906 | 69.595 | 0.000 | 77.618 | 87.069 | 96.792 | 93.228 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Bollard | 7298 | 81.895 | 0.000 | 85.876 | 94.642 | 99.370 | 97.019 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Trash_can | 115885 | 77.104 | 0.000 | 80.470 | 94.855 | 97.294 | 81.792 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Barrier | 54818 | 32.138 | 0.000 | 34.759 | 80.997 | 98.054 | 96.269 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Pedestrian | 11233 | 87.058 | 0.000 | 89.054 | 97.490 | 99.893 | 98.967 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Car | 770451 | 97.393 | 0.000 | 99.581 | 97.794 | 98.329 | 82.346 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 42 | Natural | 917631 | 78.341 | 0.000 | 96.347 | 80.739 | 94.916 | 86.442 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Ground | 12042099 | 98.548 | 0.000 | 98.919 | 99.621 | 99.940 | 98.030 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Building | 7193259 | 98.269 | 0.000 | 99.347 | 98.908 | 99.838 | 96.056 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Pole | 109906 | 69.595 | 0.000 | 77.618 | 87.069 | 96.792 | 93.228 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Bollard | 7298 | 81.895 | 0.000 | 85.876 | 94.642 | 99.370 | 97.019 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Trash_can | 115885 | 77.104 | 0.000 | 80.470 | 94.855 | 97.294 | 81.792 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Barrier | 54818 | 32.138 | 0.000 | 34.759 | 80.997 | 98.054 | 96.269 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Pedestrian | 11233 | 87.058 | 0.000 | 89.054 | 97.490 | 99.893 | 98.967 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Car | 770451 | 97.393 | 0.000 | 99.581 | 97.794 | 98.329 | 82.346 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 123 | Natural | 917631 | 78.341 | 0.000 | 96.347 | 80.739 | 94.916 | 86.442 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Ground | 12042099 | 98.548 | 0.000 | 98.919 | 99.621 | 99.940 | 98.030 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Building | 7193259 | 98.269 | 0.000 | 99.347 | 98.908 | 99.838 | 96.056 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Pole | 109906 | 69.595 | 0.000 | 77.618 | 87.069 | 96.792 | 93.228 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Bollard | 7298 | 81.895 | 0.000 | 85.876 | 94.642 | 99.370 | 97.019 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Trash_can | 115885 | 77.104 | 0.000 | 80.470 | 94.855 | 97.294 | 81.792 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Barrier | 54818 | 32.138 | 0.000 | 34.759 | 80.997 | 98.054 | 96.269 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Pedestrian | 11233 | 87.058 | 0.000 | 89.054 | 97.490 | 99.893 | 98.967 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Car | 770451 | 97.393 | 0.000 | 99.581 | 97.794 | 98.329 | 82.346 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E0 - Backbone | 42 | 2027 | Natural | 917631 | 78.341 | 0.000 | 96.347 | 80.739 | 94.916 | 86.442 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Ground | 12042099 | 98.597 | 0.049 | 98.934 | 99.656 | 99.940 | 99.940 | 28.137 | 0.072 | 12850 | 8614 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Building | 7193259 | 98.395 | 0.126 | 99.192 | 99.189 | 99.838 | 99.838 | 33.006 | 0.080 | 25932 | 5680 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Pole | 109906 | 61.869 | -7.726 | 71.690 | 81.872 | 96.792 | 96.792 | 6.403 | 6.920 | 910.000 | 6622 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Bollard | 7298 | 90.211 | 8.316 | 94.750 | 94.958 | 99.370 | 99.370 | 44.246 | 2.172 | 173.000 | 150.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Trash_can | 115885 | 82.529 | 5.425 | 91.154 | 89.714 | 97.294 | 97.294 | 3.271 | 5.598 | 195.000 | 6153 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Barrier | 54818 | 33.362 | 1.225 | 37.267 | 76.101 | 98.054 | 98.054 | 18.364 | 10.353 | 1913 | 4597 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Pedestrian | 11233 | 90.872 | 3.814 | 93.294 | 97.222 | 99.893 | 99.893 | 35.461 | 1.187 | 100.000 | 130.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Car | 770451 | 97.451 | 0.058 | 99.707 | 97.731 | 98.329 | 98.329 | 4.083 | 0.156 | 694.000 | 1177 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | Natural | 917631 | 77.299 | -1.042 | 95.297 | 80.365 | 94.916 | 94.916 | 7.974 | 2.366 | 14094 | 17530 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Ground | 12042099 | 98.598 | 0.051 | 98.926 | 99.665 | 99.940 | 99.940 | 31.290 | 0.075 | 14290 | 8945 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Building | 7193259 | 98.427 | 0.158 | 99.207 | 99.208 | 99.838 | 99.838 | 39.224 | 0.130 | 30817 | 9215 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Pole | 109906 | 62.234 | -7.361 | 72.880 | 80.991 | 96.792 | 96.792 | 7.339 | 8.071 | 1043 | 7723 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Bollard | 7298 | 87.834 | 5.939 | 90.335 | 96.944 | 99.370 | 99.370 | 60.358 | 0.985 | 236.000 | 68.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Trash_can | 115885 | 83.168 | 6.064 | 91.792 | 89.850 | 97.294 | 97.294 | 6.005 | 5.602 | 358.000 | 6158 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Barrier | 54818 | 34.685 | 2.547 | 38.596 | 77.387 | 98.054 | 98.054 | 17.683 | 8.606 | 1842 | 3821 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Pedestrian | 11233 | 89.012 | 1.955 | 90.961 | 97.650 | 99.893 | 99.893 | 36.525 | 0.776 | 103.000 | 85.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Car | 770451 | 97.522 | 0.128 | 99.711 | 97.798 | 98.329 | 98.329 | 4.171 | 0.090 | 709.000 | 677.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | Natural | 917631 | 77.847 | -0.494 | 95.526 | 80.793 | 94.916 | 94.916 | 9.336 | 2.161 | 16501 | 16009 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Ground | 12042099 | 98.658 | 0.111 | 98.989 | 99.663 | 99.940 | 99.940 | 27.394 | 0.062 | 12511 | 7478 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Building | 7193259 | 98.459 | 0.190 | 99.232 | 99.215 | 99.838 | 99.838 | 36.089 | 0.088 | 28354 | 6267 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Pole | 109906 | 64.084 | -5.511 | 74.208 | 82.448 | 96.792 | 96.792 | 6.586 | 6.286 | 936.000 | 6015 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Bollard | 7298 | 90.402 | 8.507 | 96.532 | 93.437 | 99.370 | 99.370 | 44.246 | 3.779 | 173.000 | 261.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Trash_can | 115885 | 81.997 | 4.893 | 90.979 | 89.254 | 97.294 | 97.294 | 4.176 | 6.132 | 249.000 | 6740 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Barrier | 54818 | 33.251 | 1.113 | 36.958 | 76.823 | 98.054 | 98.054 | 19.766 | 9.790 | 2059 | 4347 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Pedestrian | 11233 | 90.296 | 3.238 | 92.143 | 97.828 | 99.893 | 99.893 | 39.007 | 0.657 | 110.000 | 72.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Car | 770451 | 97.546 | 0.153 | 99.688 | 97.844 | 98.329 | 98.329 | 5.618 | 0.075 | 955.000 | 565.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | Natural | 917631 | 78.476 | 0.135 | 95.594 | 81.421 | 94.916 | 94.916 | 7.953 | 1.052 | 14056 | 7795 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Ground | 12042099 | 98.617 | 0.069 | 98.939 | 99.671 | 99.940 | 98.030 | 29.347 | 0.061 | 13403 | 7340 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Building | 7193259 | 98.448 | 0.179 | 99.234 | 99.202 | 99.838 | 96.056 | 34.478 | 0.083 | 27088 | 5889 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Pole | 109906 | 62.509 | -7.087 | 72.081 | 82.478 | 96.792 | 93.228 | 7.691 | 6.415 | 1093 | 6139 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Bollard | 7298 | 90.136 | 8.241 | 94.222 | 95.410 | 99.370 | 97.019 | 37.340 | 1.303 | 146.000 | 90.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Trash_can | 115885 | 83.150 | 6.046 | 90.281 | 91.325 | 97.294 | 81.792 | 4.965 | 3.991 | 296.000 | 4387 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Barrier | 54818 | 33.674 | 1.536 | 37.517 | 76.672 | 98.054 | 96.269 | 22.233 | 10.556 | 2316 | 4687 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Pedestrian | 11233 | 89.614 | 2.556 | 91.140 | 98.166 | 99.893 | 98.967 | 45.745 | 0.484 | 129.000 | 53.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Car | 770451 | 97.527 | 0.133 | 99.732 | 97.783 | 98.329 | 82.346 | 3.795 | 0.097 | 645.000 | 730.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | Natural | 917631 | 77.847 | -0.494 | 95.906 | 80.523 | 94.916 | 86.442 | 7.324 | 2.015 | 12944 | 14926 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Ground | 12042099 | 98.616 | 0.069 | 98.944 | 99.665 | 99.940 | 98.030 | 30.731 | 0.073 | 14035 | 8703 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Building | 7193259 | 98.453 | 0.184 | 99.207 | 99.234 | 99.838 | 96.056 | 36.669 | 0.075 | 28810 | 5349 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Pole | 109906 | 63.386 | -6.209 | 74.464 | 80.991 | 96.792 | 93.228 | 5.080 | 7.735 | 722.000 | 7402 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Bollard | 7298 | 90.136 | 8.242 | 94.586 | 95.040 | 99.370 | 97.019 | 34.783 | 1.549 | 136.000 | 107.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Trash_can | 115885 | 83.171 | 6.067 | 90.475 | 91.152 | 97.294 | 81.792 | 4.529 | 4.149 | 270.000 | 4561 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Barrier | 54818 | 34.037 | 1.899 | 38.100 | 76.147 | 98.054 | 96.269 | 16.540 | 9.869 | 1723 | 4382 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Pedestrian | 11233 | 91.448 | 4.390 | 93.752 | 97.383 | 99.893 | 98.967 | 27.305 | 0.813 | 77.000 | 89.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Car | 770451 | 97.430 | 0.037 | 99.661 | 97.754 | 98.329 | 82.346 | 3.671 | 0.124 | 624.000 | 934.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | Natural | 917631 | 78.084 | -0.257 | 95.629 | 80.974 | 94.916 | 86.442 | 8.720 | 1.789 | 15412 | 13254 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Ground | 12042099 | 98.616 | 0.068 | 98.933 | 99.676 | 99.940 | 98.030 | 27.515 | 0.049 | 12566 | 5875 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Building | 7193259 | 98.467 | 0.198 | 99.246 | 99.209 | 99.838 | 96.056 | 32.645 | 0.056 | 25648 | 3968 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Pole | 109906 | 64.787 | -4.808 | 75.397 | 82.155 | 96.792 | 93.228 | 6.544 | 6.616 | 930.000 | 6331 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Bollard | 7298 | 89.509 | 7.614 | 94.003 | 94.930 | 99.370 | 97.019 | 46.547 | 2.331 | 182.000 | 161.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Trash_can | 115885 | 83.293 | 6.188 | 90.150 | 91.632 | 97.294 | 81.792 | 8.101 | 3.837 | 483.000 | 4218 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Barrier | 54818 | 34.591 | 2.453 | 38.835 | 75.990 | 98.054 | 96.269 | 16.147 | 9.970 | 1682 | 4427 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Pedestrian | 11233 | 89.340 | 2.282 | 91.751 | 97.142 | 99.893 | 98.967 | 30.142 | 1.132 | 85.000 | 124.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Car | 770451 | 97.496 | 0.103 | 99.679 | 97.803 | 98.329 | 82.346 | 5.554 | 0.116 | 944.000 | 875.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | Natural | 917631 | 78.229 | -0.112 | 95.572 | 81.171 | 94.916 | 86.442 | 8.969 | 1.604 | 15852 | 11886 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Ground | 12042099 | 98.590 | 0.043 | 98.930 | 99.653 | 99.940 | 98.030 | 31.763 | 0.089 | 14506 | 10635 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Building | 7193259 | 98.369 | 0.100 | 99.190 | 99.165 | 99.838 | 96.056 | 34.441 | 0.120 | 27059 | 8537 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Pole | 109906 | 63.563 | -6.032 | 75.219 | 80.400 | 96.792 | 93.228 | 6.122 | 8.569 | 870.000 | 8200 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Bollard | 7298 | 89.444 | 7.549 | 93.891 | 94.971 | 99.370 | 97.019 | 35.294 | 1.650 | 138.000 | 114.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Trash_can | 115885 | 83.623 | 6.519 | 91.056 | 91.107 | 97.294 | 81.792 | 5.401 | 4.245 | 322.000 | 4666 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Barrier | 54818 | 33.707 | 1.569 | 37.193 | 78.244 | 98.054 | 96.269 | 25.516 | 9.385 | 2658 | 4167 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Pedestrian | 11233 | 91.053 | 3.995 | 94.434 | 96.217 | 99.893 | 98.967 | 17.730 | 1.762 | 50.000 | 193.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Car | 770451 | 97.520 | 0.127 | 99.691 | 97.816 | 98.329 | 82.346 | 6.977 | 0.135 | 1186 | 1014 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | Natural | 917631 | 77.738 | -0.603 | 95.360 | 80.794 | 94.916 | 86.442 | 11.637 | 2.708 | 20568 | 20061 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Ground | 12042099 | 98.598 | 0.050 | 98.938 | 99.653 | 99.940 | 98.030 | 31.351 | 0.087 | 14318 | 10491 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Building | 7193259 | 98.412 | 0.143 | 99.180 | 99.219 | 99.838 | 96.056 | 35.744 | 0.080 | 28083 | 5663 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Pole | 109906 | 63.880 | -5.715 | 75.690 | 80.369 | 96.792 | 93.228 | 6.016 | 8.589 | 855.000 | 8219 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Bollard | 7298 | 89.761 | 7.866 | 96.296 | 92.971 | 99.370 | 97.019 | 28.133 | 3.359 | 110.000 | 232.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Trash_can | 115885 | 83.918 | 6.814 | 91.904 | 90.617 | 97.294 | 81.792 | 4.294 | 4.701 | 256.000 | 5167 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Barrier | 54818 | 32.719 | 0.581 | 37.003 | 73.861 | 98.054 | 96.269 | 18.393 | 13.126 | 1916 | 5828 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Pedestrian | 11233 | 90.404 | 3.346 | 92.898 | 97.116 | 99.893 | 98.967 | 24.113 | 1.004 | 68.000 | 110.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Car | 770451 | 97.500 | 0.107 | 99.666 | 97.820 | 98.329 | 82.346 | 4.889 | 0.083 | 831.000 | 629.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | Natural | 917631 | 78.446 | 0.105 | 95.546 | 81.423 | 94.916 | 86.442 | 10.761 | 1.719 | 19019 | 12738 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Ground | 12042099 | 98.593 | 0.046 | 98.940 | 99.646 | 99.940 | 98.030 | 28.840 | 0.084 | 13171 | 10076 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Building | 7193259 | 98.411 | 0.142 | 99.170 | 99.228 | 99.838 | 96.056 | 35.232 | 0.065 | 27681 | 4644 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Pole | 109906 | 64.559 | -5.037 | 76.668 | 80.343 | 96.792 | 93.228 | 5.749 | 8.578 | 817.000 | 8209 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Bollard | 7298 | 90.406 | 8.511 | 95.020 | 94.903 | 99.370 | 97.019 | 36.829 | 1.810 | 144.000 | 125.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Trash_can | 115885 | 84.217 | 7.112 | 91.666 | 91.200 | 97.294 | 81.792 | 3.807 | 4.060 | 227.000 | 4463 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Barrier | 54818 | 33.277 | 1.139 | 37.267 | 75.656 | 98.054 | 96.269 | 17.001 | 10.583 | 1771 | 4699 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Pedestrian | 11233 | 90.528 | 3.470 | 93.700 | 96.395 | 99.893 | 98.967 | 28.369 | 1.854 | 80.000 | 203.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Car | 770451 | 97.548 | 0.155 | 99.673 | 97.861 | 98.329 | 82.346 | 7.271 | 0.096 | 1236 | 721.000 |
| Paris-Lille-3D | held-out | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | Natural | 917631 | 78.488 | 0.146 | 95.709 | 81.350 | 94.916 | 86.442 | 11.580 | 2.006 | 20467 | 14859 |
