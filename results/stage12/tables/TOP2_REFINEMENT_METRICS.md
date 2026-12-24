**Top-2 coverage, correction and regression rates**

| dataset | split | config | family | method | backbone seed | head seed | level | scope | units evaluated | Top-2 Coverage | Top-2 Coverage of initially wrong | Correction Rate | Regression Rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | validation | A0 | independent backbones | LG-CPAR Full | 42 | 42 | raw point | scene | 3986395 | 99.504 | 92.034 | 16.369 | 1.560 |
| Toronto-3D | validation | A0 | independent backbones | LG-CPAR Full | 42 | 42 | raw point | gate | 221305 | 97.701 | 93.903 | 48.724 | 42.285 |
| Toronto-3D | validation | A0 | independent backbones | LG-CPAR Full | 42 | 42 | voxel | scene | 1684978 | 99.025 | 84.067 | 16.380 | 0.936 |
| Toronto-3D | validation | A0 | independent backbones | LG-CPAR Full | 42 | 42 | voxel | gate | 76913 | 93.907 | 85.767 | 51.289 | 33.664 |
| Toronto-3D | validation | A0 | independent backbones | LG-CPAR Full | 123 | 123 | raw point | scene | 3986395 | 99.547 | 90.941 | 8.305 | 0.592 |
| Toronto-3D | validation | A0 | independent backbones | LG-CPAR Full | 123 | 123 | raw point | gate | 125440 | 95.116 | 82.858 | 46.299 | 24.981 |
| Toronto-3D | validation | A0 | independent backbones | LG-CPAR Full | 123 | 123 | voxel | scene | 1684978 | 99.121 | 83.326 | 11.531 | 0.635 |
| Toronto-3D | validation | A0 | independent backbones | LG-CPAR Full | 123 | 123 | voxel | gate | 69516 | 92.212 | 78.197 | 41.251 | 22.692 |
| Toronto-3D | validation | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | raw point | scene | 3986395 | 99.548 | 91.569 | 7.545 | 0.823 |
| Toronto-3D | validation | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | raw point | gate | 145959 | 96.288 | 87.628 | 36.835 | 30.408 |
| Toronto-3D | validation | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | voxel | scene | 1684978 | 99.138 | 85.103 | 10.542 | 0.928 |
| Toronto-3D | validation | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | voxel | gate | 75173 | 93.757 | 82.820 | 37.615 | 30.773 |
| Toronto-3D | validation | A1 | independent backbones | w/o LLM Prior | 42 | 42 | raw point | scene | 3986395 | 99.504 | 92.034 | 17.118 | 1.551 |
| Toronto-3D | validation | A1 | independent backbones | w/o LLM Prior | 42 | 42 | raw point | gate | 221305 | 97.701 | 93.903 | 50.955 | 42.038 |
| Toronto-3D | validation | A1 | independent backbones | w/o LLM Prior | 42 | 42 | voxel | scene | 1684978 | 99.025 | 84.067 | 16.621 | 0.944 |
| Toronto-3D | validation | A1 | independent backbones | w/o LLM Prior | 42 | 42 | voxel | gate | 76913 | 93.907 | 85.767 | 52.043 | 33.930 |
| Toronto-3D | validation | A1 | independent backbones | w/o LLM Prior | 123 | 123 | raw point | scene | 3986395 | 99.547 | 90.941 | 8.306 | 0.651 |
| Toronto-3D | validation | A1 | independent backbones | w/o LLM Prior | 123 | 123 | raw point | gate | 125440 | 95.116 | 82.858 | 46.305 | 27.470 |
| Toronto-3D | validation | A1 | independent backbones | w/o LLM Prior | 123 | 123 | voxel | scene | 1684978 | 99.121 | 83.326 | 11.880 | 0.695 |
| Toronto-3D | validation | A1 | independent backbones | w/o LLM Prior | 123 | 123 | voxel | gate | 69516 | 92.212 | 78.197 | 42.499 | 24.820 |
| Toronto-3D | validation | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | raw point | scene | 3986395 | 99.548 | 91.569 | 7.472 | 0.842 |
| Toronto-3D | validation | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | raw point | gate | 145959 | 96.288 | 87.628 | 36.478 | 31.098 |
| Toronto-3D | validation | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | voxel | scene | 1684978 | 99.138 | 85.103 | 10.748 | 0.950 |
| Toronto-3D | validation | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | voxel | gate | 75173 | 93.757 | 82.820 | 38.351 | 31.519 |
| Toronto-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | raw point | scene | 3986395 | 99.504 | 92.034 | 18.362 | 1.818 |
| Toronto-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | raw point | gate | 221305 | 97.701 | 93.903 | 54.658 | 49.283 |
| Toronto-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | voxel | scene | 1684978 | 99.025 | 84.067 | 17.348 | 1.067 |
| Toronto-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | voxel | gate | 76913 | 93.907 | 85.767 | 54.318 | 38.375 |
| Toronto-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | raw point | scene | 3986395 | 99.547 | 90.941 | 8.759 | 0.589 |
| Toronto-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | raw point | gate | 125440 | 95.116 | 82.858 | 48.832 | 24.864 |
| Toronto-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | voxel | scene | 1684978 | 99.121 | 83.326 | 12.127 | 0.667 |
| Toronto-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | voxel | gate | 69516 | 92.212 | 78.197 | 43.381 | 23.818 |
| Toronto-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | raw point | scene | 3986395 | 99.548 | 91.569 | 7.803 | 0.779 |
| Toronto-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | raw point | gate | 145959 | 96.288 | 87.628 | 38.093 | 28.765 |
| Toronto-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | voxel | scene | 1684978 | 99.138 | 85.103 | 11.243 | 0.874 |
| Toronto-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | voxel | gate | 75173 | 93.757 | 82.820 | 40.119 | 28.999 |
| Toronto-3D | validation | A3 | independent backbones | w/o Re-weighting | 42 | 42 | raw point | scene | 3986395 | 99.504 | 92.034 | 17.076 | 1.654 |
| Toronto-3D | validation | A3 | independent backbones | w/o Re-weighting | 42 | 42 | raw point | gate | 221305 | 97.701 | 93.903 | 50.829 | 44.836 |
| Toronto-3D | validation | A3 | independent backbones | w/o Re-weighting | 42 | 42 | voxel | scene | 1684978 | 99.025 | 84.067 | 16.792 | 1.005 |
| Toronto-3D | validation | A3 | independent backbones | w/o Re-weighting | 42 | 42 | voxel | gate | 76913 | 93.907 | 85.767 | 52.577 | 36.135 |
| Toronto-3D | validation | A3 | independent backbones | w/o Re-weighting | 123 | 123 | raw point | scene | 3986395 | 99.547 | 90.941 | 8.205 | 0.651 |
| Toronto-3D | validation | A3 | independent backbones | w/o Re-weighting | 123 | 123 | raw point | gate | 125440 | 95.116 | 82.858 | 45.743 | 27.494 |
| Toronto-3D | validation | A3 | independent backbones | w/o Re-weighting | 123 | 123 | voxel | scene | 1684978 | 99.121 | 83.326 | 11.465 | 0.685 |
| Toronto-3D | validation | A3 | independent backbones | w/o Re-weighting | 123 | 123 | voxel | gate | 69516 | 92.212 | 78.197 | 41.013 | 24.478 |
| Toronto-3D | validation | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | raw point | scene | 3986395 | 99.548 | 91.569 | 7.466 | 0.736 |
| Toronto-3D | validation | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | raw point | gate | 145959 | 96.288 | 87.628 | 36.451 | 27.174 |
| Toronto-3D | validation | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | voxel | scene | 1684978 | 99.138 | 85.103 | 10.658 | 0.856 |
| Toronto-3D | validation | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | voxel | gate | 75173 | 93.757 | 82.820 | 38.029 | 28.401 |
| Toronto-3D | validation | A4 | independent backbones | w/o Context Branch | 42 | 42 | raw point | scene | 3986395 | 99.504 | 92.034 | 14.702 | 1.647 |
| Toronto-3D | validation | A4 | independent backbones | w/o Context Branch | 42 | 42 | raw point | gate | 221305 | 97.701 | 93.903 | 43.762 | 44.658 |
| Toronto-3D | validation | A4 | independent backbones | w/o Context Branch | 42 | 42 | voxel | scene | 1684978 | 99.025 | 84.067 | 14.424 | 1.004 |
| Toronto-3D | validation | A4 | independent backbones | w/o Context Branch | 42 | 42 | voxel | gate | 76913 | 93.907 | 85.767 | 45.163 | 36.117 |
| Toronto-3D | validation | A4 | independent backbones | w/o Context Branch | 123 | 123 | raw point | scene | 3986395 | 99.547 | 90.941 | 5.844 | 0.700 |
| Toronto-3D | validation | A4 | independent backbones | w/o Context Branch | 123 | 123 | raw point | gate | 125440 | 95.116 | 82.858 | 32.580 | 29.552 |
| Toronto-3D | validation | A4 | independent backbones | w/o Context Branch | 123 | 123 | voxel | scene | 1684978 | 99.121 | 83.326 | 8.699 | 0.772 |
| Toronto-3D | validation | A4 | independent backbones | w/o Context Branch | 123 | 123 | voxel | gate | 69516 | 92.212 | 78.197 | 31.118 | 27.571 |
| Toronto-3D | validation | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | raw point | scene | 3986395 | 99.548 | 91.569 | 6.000 | 0.985 |
| Toronto-3D | validation | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | raw point | gate | 145959 | 96.288 | 87.628 | 29.292 | 36.355 |
| Toronto-3D | validation | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | voxel | scene | 1684978 | 99.138 | 85.103 | 8.235 | 1.120 |
| Toronto-3D | validation | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | voxel | gate | 75173 | 93.757 | 82.820 | 29.386 | 37.157 |
| Toronto-3D | validation | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | raw point | scene | 3986395 | 99.504 | 92.034 | 37.198 | 6.428 |
| Toronto-3D | validation | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | raw point | gate | 3986395 | 99.504 | 92.034 | 37.198 | 6.428 |
| Toronto-3D | validation | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | voxel | scene | 1684978 | 99.025 | 84.067 | 33.630 | 4.339 |
| Toronto-3D | validation | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | voxel | gate | 1684978 | 99.025 | 84.067 | 33.630 | 4.339 |
| Toronto-3D | validation | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | raw point | scene | 3986395 | 99.547 | 90.941 | 30.915 | 7.251 |
| Toronto-3D | validation | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | raw point | gate | 3986395 | 99.547 | 90.941 | 30.915 | 7.251 |
| Toronto-3D | validation | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | voxel | scene | 1684978 | 99.121 | 83.326 | 25.181 | 4.289 |
| Toronto-3D | validation | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | voxel | gate | 1684978 | 99.121 | 83.326 | 25.181 | 4.289 |
| Toronto-3D | validation | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | raw point | scene | 3986395 | 99.548 | 91.569 | 26.802 | 6.481 |
| Toronto-3D | validation | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | raw point | gate | 3986395 | 99.548 | 91.569 | 26.802 | 6.481 |
| Toronto-3D | validation | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | voxel | scene | 1684978 | 99.138 | 85.103 | 25.360 | 6.118 |
| Toronto-3D | validation | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | voxel | gate | 1684978 | 99.138 | 85.103 | 25.360 | 6.118 |
| Toronto-3D | validation | A6 | independent backbones | w/o Geometric Context | 42 | 42 | raw point | scene | 3986395 | 99.504 | 92.034 | 14.089 | 1.653 |
| Toronto-3D | validation | A6 | independent backbones | w/o Geometric Context | 42 | 42 | raw point | gate | 221305 | 97.701 | 93.903 | 41.937 | 44.820 |
| Toronto-3D | validation | A6 | independent backbones | w/o Geometric Context | 42 | 42 | voxel | scene | 1684978 | 99.025 | 84.067 | 13.948 | 0.914 |
| Toronto-3D | validation | A6 | independent backbones | w/o Geometric Context | 42 | 42 | voxel | gate | 76913 | 93.907 | 85.767 | 43.672 | 32.873 |
| Toronto-3D | validation | A6 | independent backbones | w/o Geometric Context | 123 | 123 | raw point | scene | 3986395 | 99.547 | 90.941 | 7.718 | 0.723 |
| Toronto-3D | validation | A6 | independent backbones | w/o Geometric Context | 123 | 123 | raw point | gate | 125440 | 95.116 | 82.858 | 43.025 | 30.523 |
| Toronto-3D | validation | A6 | independent backbones | w/o Geometric Context | 123 | 123 | voxel | scene | 1684978 | 99.121 | 83.326 | 10.942 | 0.761 |
| Toronto-3D | validation | A6 | independent backbones | w/o Geometric Context | 123 | 123 | voxel | gate | 69516 | 92.212 | 78.197 | 39.145 | 27.197 |
| Toronto-3D | validation | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | raw point | scene | 3986395 | 99.548 | 91.569 | 6.776 | 0.974 |
| Toronto-3D | validation | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | raw point | gate | 145959 | 96.288 | 87.628 | 33.078 | 35.949 |
| Toronto-3D | validation | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | voxel | scene | 1684978 | 99.138 | 85.103 | 9.163 | 1.089 |
| Toronto-3D | validation | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | voxel | gate | 75173 | 93.757 | 82.820 | 32.695 | 36.128 |
| Toronto-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | raw point | scene | 3986395 | 99.504 | 92.034 | 17.095 | 1.805 |
| Toronto-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | raw point | gate | 221305 | 97.701 | 93.903 | 50.888 | 48.927 |
| Toronto-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | voxel | scene | 1684978 | 99.025 | 84.067 | 16.597 | 1.073 |
| Toronto-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | voxel | gate | 76913 | 93.907 | 85.767 | 51.967 | 38.579 |
| Toronto-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | raw point | scene | 3986395 | 99.547 | 90.941 | 6.792 | 0.709 |
| Toronto-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | raw point | gate | 125440 | 95.116 | 82.858 | 37.863 | 29.950 |
| Toronto-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | voxel | scene | 1684978 | 99.121 | 83.326 | 9.835 | 0.715 |
| Toronto-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | voxel | gate | 69516 | 92.212 | 78.197 | 35.182 | 25.557 |
| Toronto-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | raw point | scene | 3986395 | 99.548 | 91.569 | 7.563 | 0.771 |
| Toronto-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | raw point | gate | 145959 | 96.288 | 87.628 | 36.924 | 28.471 |
| Toronto-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | voxel | scene | 1684978 | 99.138 | 85.103 | 10.652 | 0.887 |
| Toronto-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | voxel | gate | 75173 | 93.757 | 82.820 | 38.011 | 29.419 |
| Toronto-3D | validation | A8 | independent backbones | Shuffled Prior | 42 | 42 | raw point | scene | 3986395 | 99.504 | 92.034 | 17.991 | 1.787 |
| Toronto-3D | validation | A8 | independent backbones | Shuffled Prior | 42 | 42 | raw point | gate | 221305 | 97.701 | 93.903 | 53.553 | 48.453 |
| Toronto-3D | validation | A8 | independent backbones | Shuffled Prior | 42 | 42 | voxel | scene | 1684978 | 99.025 | 84.067 | 17.201 | 1.055 |
| Toronto-3D | validation | A8 | independent backbones | Shuffled Prior | 42 | 42 | voxel | gate | 76913 | 93.907 | 85.767 | 53.859 | 37.940 |
| Toronto-3D | validation | A8 | independent backbones | Shuffled Prior | 123 | 123 | raw point | scene | 3986395 | 99.547 | 90.941 | 8.716 | 0.622 |
| Toronto-3D | validation | A8 | independent backbones | Shuffled Prior | 123 | 123 | raw point | gate | 125440 | 95.116 | 82.858 | 48.588 | 26.274 |
| Toronto-3D | validation | A8 | independent backbones | Shuffled Prior | 123 | 123 | voxel | scene | 1684978 | 99.121 | 83.326 | 12.086 | 0.689 |
| Toronto-3D | validation | A8 | independent backbones | Shuffled Prior | 123 | 123 | voxel | gate | 69516 | 92.212 | 78.197 | 43.236 | 24.617 |
| Toronto-3D | validation | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | raw point | scene | 3986395 | 99.548 | 91.569 | 8.168 | 0.769 |
| Toronto-3D | validation | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | raw point | gate | 145959 | 96.288 | 87.628 | 39.874 | 28.380 |
| Toronto-3D | validation | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | voxel | scene | 1684978 | 99.138 | 85.103 | 11.771 | 0.909 |
| Toronto-3D | validation | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | voxel | gate | 75173 | 93.757 | 82.820 | 42.001 | 30.140 |
| Toronto-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | raw point | scene | 3986395 | 99.504 | 92.034 | 28.936 | 4.631 |
| Toronto-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | raw point | gate | 3986395 | 99.504 | 92.034 | 28.936 | 4.631 |
| Toronto-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | voxel | scene | 1684978 | 99.025 | 84.067 | 27.026 | 2.539 |
| Toronto-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | voxel | gate | 1684978 | 99.025 | 84.067 | 27.026 | 2.539 |
| Toronto-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | raw point | scene | 3986395 | 99.504 | 92.034 | 38.109 | 6.232 |
| Toronto-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | raw point | gate | 3986395 | 99.504 | 92.034 | 38.109 | 6.232 |
| Toronto-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | voxel | scene | 1684978 | 99.025 | 84.067 | 33.695 | 3.626 |
| Toronto-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | voxel | gate | 1684978 | 99.025 | 84.067 | 33.695 | 3.626 |
| Toronto-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | raw point | scene | 3986395 | 99.504 | 92.034 | 37.695 | 6.663 |
| Toronto-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | raw point | gate | 3986395 | 99.504 | 92.034 | 37.695 | 6.663 |
| Toronto-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | voxel | scene | 1684978 | 99.025 | 84.067 | 32.993 | 3.709 |
| Toronto-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | voxel | gate | 1684978 | 99.025 | 84.067 | 32.993 | 3.709 |
| Toronto-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | raw point | scene | 3986395 | 99.504 | 92.034 | 17.076 | 1.654 |
| Toronto-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | raw point | gate | 221305 | 97.701 | 93.903 | 50.829 | 44.836 |
| Toronto-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | voxel | scene | 1684978 | 99.025 | 84.067 | 16.792 | 1.005 |
| Toronto-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | voxel | gate | 76913 | 93.907 | 85.767 | 52.577 | 36.135 |
| Toronto-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | raw point | scene | 3986395 | 99.504 | 92.034 | 17.556 | 1.709 |
| Toronto-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | raw point | gate | 221305 | 97.701 | 93.903 | 52.259 | 46.338 |
| Toronto-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | voxel | scene | 1684978 | 99.025 | 84.067 | 16.709 | 1.001 |
| Toronto-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | voxel | gate | 76913 | 93.907 | 85.767 | 52.319 | 36.008 |
| Toronto-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | raw point | scene | 3986395 | 99.504 | 92.034 | 17.932 | 1.599 |
| Toronto-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | raw point | gate | 221305 | 97.701 | 93.903 | 53.377 | 43.365 |
| Toronto-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | voxel | scene | 1684978 | 99.025 | 84.067 | 17.188 | 0.975 |
| Toronto-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | voxel | gate | 76913 | 93.907 | 85.767 | 53.816 | 35.051 |
| Toronto-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | raw point | scene | 3986395 | 99.504 | 92.034 | 17.118 | 1.551 |
| Toronto-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | raw point | gate | 221305 | 97.701 | 93.903 | 50.955 | 42.038 |
| Toronto-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | voxel | scene | 1684978 | 99.025 | 84.067 | 16.621 | 0.944 |
| Toronto-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | voxel | gate | 76913 | 93.907 | 85.767 | 52.043 | 33.930 |
| Toronto-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | raw point | scene | 3986395 | 99.504 | 92.034 | 15.720 | 1.851 |
| Toronto-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | raw point | gate | 221305 | 97.701 | 93.903 | 46.792 | 50.177 |
| Toronto-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | voxel | scene | 1684978 | 99.025 | 84.067 | 15.603 | 1.035 |
| Toronto-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | voxel | gate | 76913 | 93.907 | 85.767 | 48.856 | 37.224 |
| Toronto-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | raw point | scene | 3986395 | 99.504 | 92.034 | 16.801 | 1.597 |
| Toronto-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | raw point | gate | 221305 | 97.701 | 93.903 | 50.013 | 43.289 |
| Toronto-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | voxel | scene | 1684978 | 99.025 | 84.067 | 16.420 | 0.968 |
| Toronto-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | voxel | gate | 76913 | 93.907 | 85.767 | 51.414 | 34.810 |
| Toronto-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | raw point | scene | 3986395 | 99.504 | 92.034 | 16.369 | 1.560 |
| Toronto-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | raw point | gate | 221305 | 97.701 | 93.903 | 48.724 | 42.285 |
| Toronto-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | voxel | scene | 1684978 | 99.025 | 84.067 | 16.380 | 0.936 |
| Toronto-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | voxel | gate | 76913 | 93.907 | 85.767 | 51.289 | 33.664 |
| Toronto-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | raw point | scene | 3986395 | 99.504 | 92.034 | 16.724 | 1.875 |
| Toronto-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | raw point | gate | 221305 | 97.701 | 93.903 | 49.781 | 50.828 |
| Toronto-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | voxel | scene | 1684978 | 99.025 | 84.067 | 16.198 | 1.065 |
| Toronto-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | voxel | gate | 76913 | 93.907 | 85.767 | 50.718 | 38.297 |
| Toronto-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | raw point | scene | 3986395 | 99.504 | 92.034 | 16.907 | 1.522 |
| Toronto-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | raw point | gate | 221305 | 97.701 | 93.903 | 50.325 | 41.270 |
| Toronto-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | voxel | scene | 1684978 | 99.025 | 84.067 | 16.327 | 0.932 |
| Toronto-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | voxel | gate | 76913 | 93.907 | 85.767 | 51.122 | 33.533 |
| Toronto-3D | held-out | A0 | independent backbones | LG-CPAR Full | 42 | 42 | raw point | scene | 9987518 | 99.263 | 87.073 | 13.704 | 1.398 |
| Toronto-3D | held-out | A0 | independent backbones | LG-CPAR Full | 42 | 42 | raw point | gate | 490011 | 96.080 | 89.208 | 43.852 | 42.192 |
| Toronto-3D | held-out | A0 | independent backbones | LG-CPAR Full | 42 | 42 | voxel | scene | 4073525 | 98.823 | 79.134 | 15.613 | 0.848 |
| Toronto-3D | held-out | A0 | independent backbones | LG-CPAR Full | 42 | 42 | voxel | gate | 185176 | 91.301 | 78.601 | 47.661 | 29.663 |
| Toronto-3D | held-out | A0 | independent backbones | LG-CPAR Full | 123 | 123 | raw point | scene | 9987518 | 99.384 | 87.368 | 8.263 | 0.562 |
| Toronto-3D | held-out | A0 | independent backbones | LG-CPAR Full | 123 | 123 | raw point | gate | 278254 | 93.674 | 80.939 | 43.570 | 28.698 |
| Toronto-3D | held-out | A0 | independent backbones | LG-CPAR Full | 123 | 123 | voxel | scene | 4073525 | 99.037 | 79.446 | 12.831 | 0.624 |
| Toronto-3D | held-out | A0 | independent backbones | LG-CPAR Full | 123 | 123 | voxel | gate | 172137 | 91.690 | 77.044 | 39.297 | 22.075 |
| Toronto-3D | held-out | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | raw point | scene | 9987518 | 99.527 | 90.437 | 8.628 | 0.635 |
| Toronto-3D | held-out | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | raw point | gate | 313421 | 94.410 | 83.367 | 40.472 | 28.967 |
| Toronto-3D | held-out | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | voxel | scene | 4073525 | 99.152 | 82.147 | 13.334 | 0.707 |
| Toronto-3D | held-out | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | voxel | gate | 172033 | 91.434 | 77.067 | 40.135 | 25.443 |
| Toronto-3D | held-out | A1 | independent backbones | w/o LLM Prior | 42 | 42 | raw point | scene | 9987518 | 99.263 | 87.073 | 14.094 | 1.409 |
| Toronto-3D | held-out | A1 | independent backbones | w/o LLM Prior | 42 | 42 | raw point | gate | 490011 | 96.080 | 89.208 | 45.099 | 42.514 |
| Toronto-3D | held-out | A1 | independent backbones | w/o LLM Prior | 42 | 42 | voxel | scene | 4073525 | 98.823 | 79.134 | 15.853 | 0.878 |
| Toronto-3D | held-out | A1 | independent backbones | w/o LLM Prior | 42 | 42 | voxel | gate | 185176 | 91.301 | 78.601 | 48.396 | 30.702 |
| Toronto-3D | held-out | A1 | independent backbones | w/o LLM Prior | 123 | 123 | raw point | scene | 9987518 | 99.384 | 87.368 | 8.574 | 0.618 |
| Toronto-3D | held-out | A1 | independent backbones | w/o LLM Prior | 123 | 123 | raw point | gate | 278254 | 93.674 | 80.939 | 45.210 | 31.600 |
| Toronto-3D | held-out | A1 | independent backbones | w/o LLM Prior | 123 | 123 | voxel | scene | 4073525 | 99.037 | 79.446 | 13.536 | 0.660 |
| Toronto-3D | held-out | A1 | independent backbones | w/o LLM Prior | 123 | 123 | voxel | gate | 172137 | 91.690 | 77.044 | 41.457 | 23.344 |
| Toronto-3D | held-out | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | raw point | scene | 9987518 | 99.527 | 90.437 | 8.393 | 0.622 |
| Toronto-3D | held-out | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | raw point | gate | 313421 | 94.410 | 83.367 | 39.366 | 28.391 |
| Toronto-3D | held-out | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | voxel | scene | 4073525 | 99.152 | 82.147 | 13.376 | 0.741 |
| Toronto-3D | held-out | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | voxel | gate | 172033 | 91.434 | 77.067 | 40.261 | 26.688 |
| Toronto-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | raw point | scene | 9987518 | 99.263 | 87.073 | 14.732 | 1.702 |
| Toronto-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | raw point | gate | 490011 | 96.080 | 89.208 | 47.141 | 51.358 |
| Toronto-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | voxel | scene | 4073525 | 98.823 | 79.134 | 16.478 | 1.055 |
| Toronto-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | voxel | gate | 185176 | 91.301 | 78.601 | 50.305 | 36.884 |
| Toronto-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | raw point | scene | 9987518 | 99.384 | 87.368 | 8.573 | 0.547 |
| Toronto-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | raw point | gate | 278254 | 93.674 | 80.939 | 45.205 | 27.936 |
| Toronto-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | voxel | scene | 4073525 | 99.037 | 79.446 | 13.561 | 0.632 |
| Toronto-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | voxel | gate | 172137 | 91.690 | 77.044 | 41.533 | 22.354 |
| Toronto-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | raw point | scene | 9987518 | 99.527 | 90.437 | 7.892 | 0.500 |
| Toronto-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | raw point | gate | 313421 | 94.410 | 83.367 | 37.018 | 22.808 |
| Toronto-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | voxel | scene | 4073525 | 99.152 | 82.147 | 12.874 | 0.659 |
| Toronto-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | voxel | gate | 172033 | 91.434 | 77.067 | 38.750 | 23.708 |
| Toronto-3D | held-out | A3 | independent backbones | w/o Re-weighting | 42 | 42 | raw point | scene | 9987518 | 99.263 | 87.073 | 14.428 | 1.511 |
| Toronto-3D | held-out | A3 | independent backbones | w/o Re-weighting | 42 | 42 | raw point | gate | 490011 | 96.080 | 89.208 | 46.170 | 45.610 |
| Toronto-3D | held-out | A3 | independent backbones | w/o Re-weighting | 42 | 42 | voxel | scene | 4073525 | 98.823 | 79.134 | 16.257 | 0.999 |
| Toronto-3D | held-out | A3 | independent backbones | w/o Re-weighting | 42 | 42 | voxel | gate | 185176 | 91.301 | 78.601 | 49.630 | 34.934 |
| Toronto-3D | held-out | A3 | independent backbones | w/o Re-weighting | 123 | 123 | raw point | scene | 9987518 | 99.384 | 87.368 | 8.623 | 0.596 |
| Toronto-3D | held-out | A3 | independent backbones | w/o Re-weighting | 123 | 123 | raw point | gate | 278254 | 93.674 | 80.939 | 45.465 | 30.475 |
| Toronto-3D | held-out | A3 | independent backbones | w/o Re-weighting | 123 | 123 | voxel | scene | 4073525 | 99.037 | 79.446 | 13.373 | 0.666 |
| Toronto-3D | held-out | A3 | independent backbones | w/o Re-weighting | 123 | 123 | voxel | gate | 172137 | 91.690 | 77.044 | 40.960 | 23.546 |
| Toronto-3D | held-out | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | raw point | scene | 9987518 | 99.527 | 90.437 | 8.341 | 0.487 |
| Toronto-3D | held-out | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | raw point | gate | 313421 | 94.410 | 83.367 | 39.123 | 22.206 |
| Toronto-3D | held-out | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | voxel | scene | 4073525 | 99.152 | 82.147 | 12.778 | 0.646 |
| Toronto-3D | held-out | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | voxel | gate | 172033 | 91.434 | 77.067 | 38.462 | 23.270 |
| Toronto-3D | held-out | A4 | independent backbones | w/o Context Branch | 42 | 42 | raw point | scene | 9987518 | 99.263 | 87.073 | 12.825 | 1.544 |
| Toronto-3D | held-out | A4 | independent backbones | w/o Context Branch | 42 | 42 | raw point | gate | 490011 | 96.080 | 89.208 | 41.038 | 46.585 |
| Toronto-3D | held-out | A4 | independent backbones | w/o Context Branch | 42 | 42 | voxel | scene | 4073525 | 98.823 | 79.134 | 14.072 | 0.965 |
| Toronto-3D | held-out | A4 | independent backbones | w/o Context Branch | 42 | 42 | voxel | gate | 185176 | 91.301 | 78.601 | 42.958 | 33.736 |
| Toronto-3D | held-out | A4 | independent backbones | w/o Context Branch | 123 | 123 | raw point | scene | 9987518 | 99.384 | 87.368 | 7.392 | 0.574 |
| Toronto-3D | held-out | A4 | independent backbones | w/o Context Branch | 123 | 123 | raw point | gate | 278254 | 93.674 | 80.939 | 38.976 | 29.355 |
| Toronto-3D | held-out | A4 | independent backbones | w/o Context Branch | 123 | 123 | voxel | scene | 4073525 | 99.037 | 79.446 | 11.061 | 0.712 |
| Toronto-3D | held-out | A4 | independent backbones | w/o Context Branch | 123 | 123 | voxel | gate | 172137 | 91.690 | 77.044 | 33.876 | 25.160 |
| Toronto-3D | held-out | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | raw point | scene | 9987518 | 99.527 | 90.437 | 7.517 | 0.819 |
| Toronto-3D | held-out | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | raw point | gate | 313421 | 94.410 | 83.367 | 35.259 | 37.345 |
| Toronto-3D | held-out | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | voxel | scene | 4073525 | 99.152 | 82.147 | 10.551 | 0.855 |
| Toronto-3D | held-out | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | voxel | gate | 172033 | 91.434 | 77.067 | 31.757 | 30.792 |
| Toronto-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | raw point | scene | 9987518 | 99.263 | 87.073 | 29.211 | 5.228 |
| Toronto-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | raw point | gate | 9987518 | 99.263 | 87.073 | 29.211 | 5.228 |
| Toronto-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | voxel | scene | 4073525 | 98.823 | 79.134 | 31.713 | 3.718 |
| Toronto-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | voxel | gate | 4073525 | 98.823 | 79.134 | 31.713 | 3.718 |
| Toronto-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | raw point | scene | 9987518 | 99.384 | 87.368 | 30.608 | 7.055 |
| Toronto-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | raw point | gate | 9987518 | 99.384 | 87.368 | 30.608 | 7.055 |
| Toronto-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | voxel | scene | 4073525 | 99.037 | 79.446 | 24.538 | 3.949 |
| Toronto-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | voxel | gate | 4073525 | 99.037 | 79.446 | 24.538 | 3.949 |
| Toronto-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | raw point | scene | 9987518 | 99.527 | 90.437 | 22.112 | 5.040 |
| Toronto-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | raw point | gate | 9987518 | 99.527 | 90.437 | 22.112 | 5.040 |
| Toronto-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | voxel | scene | 4073525 | 99.152 | 82.147 | 24.186 | 5.336 |
| Toronto-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | voxel | gate | 4073525 | 99.152 | 82.147 | 24.186 | 5.336 |
| Toronto-3D | held-out | A6 | independent backbones | w/o Geometric Context | 42 | 42 | raw point | scene | 9987518 | 99.263 | 87.073 | 12.610 | 1.726 |
| Toronto-3D | held-out | A6 | independent backbones | w/o Geometric Context | 42 | 42 | raw point | gate | 490011 | 96.080 | 89.208 | 40.351 | 52.103 |
| Toronto-3D | held-out | A6 | independent backbones | w/o Geometric Context | 42 | 42 | voxel | scene | 4073525 | 98.823 | 79.134 | 13.212 | 0.959 |
| Toronto-3D | held-out | A6 | independent backbones | w/o Geometric Context | 42 | 42 | voxel | gate | 185176 | 91.301 | 78.601 | 40.333 | 33.549 |
| Toronto-3D | held-out | A6 | independent backbones | w/o Geometric Context | 123 | 123 | raw point | scene | 9987518 | 99.384 | 87.368 | 7.750 | 0.557 |
| Toronto-3D | held-out | A6 | independent backbones | w/o Geometric Context | 123 | 123 | raw point | gate | 278254 | 93.674 | 80.939 | 40.862 | 28.452 |
| Toronto-3D | held-out | A6 | independent backbones | w/o Geometric Context | 123 | 123 | voxel | scene | 4073525 | 99.037 | 79.446 | 12.175 | 0.672 |
| Toronto-3D | held-out | A6 | independent backbones | w/o Geometric Context | 123 | 123 | voxel | gate | 172137 | 91.690 | 77.044 | 37.289 | 23.761 |
| Toronto-3D | held-out | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | raw point | scene | 9987518 | 99.527 | 90.437 | 8.430 | 0.813 |
| Toronto-3D | held-out | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | raw point | gate | 313421 | 94.410 | 83.367 | 39.540 | 37.092 |
| Toronto-3D | held-out | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | voxel | scene | 4073525 | 99.152 | 82.147 | 12.793 | 0.822 |
| Toronto-3D | held-out | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | voxel | gate | 172033 | 91.434 | 77.067 | 38.507 | 29.607 |
| Toronto-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | raw point | scene | 9987518 | 99.263 | 87.073 | 13.754 | 1.681 |
| Toronto-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | raw point | gate | 490011 | 96.080 | 89.208 | 44.011 | 50.741 |
| Toronto-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | voxel | scene | 4073525 | 98.823 | 79.134 | 15.557 | 1.045 |
| Toronto-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | voxel | gate | 185176 | 91.301 | 78.601 | 47.491 | 36.551 |
| Toronto-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | raw point | scene | 9987518 | 99.384 | 87.368 | 8.107 | 0.615 |
| Toronto-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | raw point | gate | 278254 | 93.674 | 80.939 | 42.746 | 31.405 |
| Toronto-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | voxel | scene | 4073525 | 99.037 | 79.446 | 12.332 | 0.657 |
| Toronto-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | voxel | gate | 172137 | 91.690 | 77.044 | 37.771 | 23.243 |
| Toronto-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | raw point | scene | 9987518 | 99.527 | 90.437 | 7.461 | 0.513 |
| Toronto-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | raw point | gate | 313421 | 94.410 | 83.367 | 34.997 | 23.381 |
| Toronto-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | voxel | scene | 4073525 | 99.152 | 82.147 | 12.655 | 0.680 |
| Toronto-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | voxel | gate | 172033 | 91.434 | 77.067 | 38.091 | 24.490 |
| Toronto-3D | held-out | A8 | independent backbones | Shuffled Prior | 42 | 42 | raw point | scene | 9987518 | 99.263 | 87.073 | 14.996 | 1.690 |
| Toronto-3D | held-out | A8 | independent backbones | Shuffled Prior | 42 | 42 | raw point | gate | 490011 | 96.080 | 89.208 | 47.985 | 51.016 |
| Toronto-3D | held-out | A8 | independent backbones | Shuffled Prior | 42 | 42 | voxel | scene | 4073525 | 98.823 | 79.134 | 16.673 | 1.048 |
| Toronto-3D | held-out | A8 | independent backbones | Shuffled Prior | 42 | 42 | voxel | gate | 185176 | 91.301 | 78.601 | 50.897 | 36.640 |
| Toronto-3D | held-out | A8 | independent backbones | Shuffled Prior | 123 | 123 | raw point | scene | 9987518 | 99.384 | 87.368 | 8.366 | 0.680 |
| Toronto-3D | held-out | A8 | independent backbones | Shuffled Prior | 123 | 123 | raw point | gate | 278254 | 93.674 | 80.939 | 44.110 | 34.758 |
| Toronto-3D | held-out | A8 | independent backbones | Shuffled Prior | 123 | 123 | voxel | scene | 4073525 | 99.037 | 79.446 | 13.081 | 0.714 |
| Toronto-3D | held-out | A8 | independent backbones | Shuffled Prior | 123 | 123 | voxel | gate | 172137 | 91.690 | 77.044 | 40.064 | 25.230 |
| Toronto-3D | held-out | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | raw point | scene | 9987518 | 99.527 | 90.437 | 8.604 | 0.520 |
| Toronto-3D | held-out | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | raw point | gate | 313421 | 94.410 | 83.367 | 40.359 | 23.742 |
| Toronto-3D | held-out | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | voxel | scene | 4073525 | 99.152 | 82.147 | 13.923 | 0.710 |
| Toronto-3D | held-out | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | voxel | gate | 172033 | 91.434 | 77.067 | 41.909 | 25.563 |
| Toronto-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | raw point | scene | 9987518 | 99.263 | 87.073 | 26.556 | 4.899 |
| Toronto-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | raw point | gate | 9987518 | 99.263 | 87.073 | 26.556 | 4.899 |
| Toronto-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | voxel | scene | 4073525 | 98.823 | 79.134 | 27.046 | 2.725 |
| Toronto-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | voxel | gate | 4073525 | 98.823 | 79.134 | 27.046 | 2.725 |
| Toronto-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | raw point | scene | 9987518 | 99.263 | 87.073 | 31.271 | 5.230 |
| Toronto-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | raw point | gate | 9987518 | 99.263 | 87.073 | 31.271 | 5.230 |
| Toronto-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | voxel | scene | 4073525 | 98.823 | 79.134 | 30.206 | 3.219 |
| Toronto-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | voxel | gate | 4073525 | 98.823 | 79.134 | 30.206 | 3.219 |
| Toronto-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | raw point | scene | 9987518 | 99.263 | 87.073 | 30.560 | 5.260 |
| Toronto-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | raw point | gate | 9987518 | 99.263 | 87.073 | 30.560 | 5.260 |
| Toronto-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | voxel | scene | 4073525 | 98.823 | 79.134 | 29.142 | 2.992 |
| Toronto-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | voxel | gate | 4073525 | 98.823 | 79.134 | 29.142 | 2.992 |
| Toronto-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | raw point | scene | 9987518 | 99.263 | 87.073 | 14.428 | 1.511 |
| Toronto-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | raw point | gate | 490011 | 96.080 | 89.208 | 46.170 | 45.610 |
| Toronto-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | voxel | scene | 4073525 | 98.823 | 79.134 | 16.257 | 0.999 |
| Toronto-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | voxel | gate | 185176 | 91.301 | 78.601 | 49.630 | 34.934 |
| Toronto-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | raw point | scene | 9987518 | 99.263 | 87.073 | 14.574 | 1.623 |
| Toronto-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | raw point | gate | 490011 | 96.080 | 89.208 | 46.637 | 48.974 |
| Toronto-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | voxel | scene | 4073525 | 98.823 | 79.134 | 15.728 | 0.976 |
| Toronto-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | voxel | gate | 185176 | 91.301 | 78.601 | 48.015 | 34.146 |
| Toronto-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | raw point | scene | 9987518 | 99.263 | 87.073 | 14.287 | 1.455 |
| Toronto-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | raw point | gate | 490011 | 96.080 | 89.208 | 45.718 | 43.908 |
| Toronto-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | voxel | scene | 4073525 | 98.823 | 79.134 | 16.301 | 0.937 |
| Toronto-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | voxel | gate | 185176 | 91.301 | 78.601 | 49.763 | 32.775 |
| Toronto-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | raw point | scene | 9987518 | 99.263 | 87.073 | 14.094 | 1.409 |
| Toronto-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | raw point | gate | 490011 | 96.080 | 89.208 | 45.099 | 42.514 |
| Toronto-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | voxel | scene | 4073525 | 98.823 | 79.134 | 15.853 | 0.878 |
| Toronto-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | voxel | gate | 185176 | 91.301 | 78.601 | 48.396 | 30.702 |
| Toronto-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | raw point | scene | 9987518 | 99.263 | 87.073 | 13.430 | 1.655 |
| Toronto-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | raw point | gate | 490011 | 96.080 | 89.208 | 42.974 | 49.962 |
| Toronto-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | voxel | scene | 4073525 | 98.823 | 79.134 | 14.650 | 0.960 |
| Toronto-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | voxel | gate | 185176 | 91.301 | 78.601 | 44.723 | 33.578 |
| Toronto-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | raw point | scene | 9987518 | 99.263 | 87.073 | 13.890 | 1.516 |
| Toronto-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | raw point | gate | 490011 | 96.080 | 89.208 | 44.445 | 45.762 |
| Toronto-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | voxel | scene | 4073525 | 98.823 | 79.134 | 15.852 | 0.940 |
| Toronto-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | voxel | gate | 185176 | 91.301 | 78.601 | 48.393 | 32.870 |
| Toronto-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | raw point | scene | 9987518 | 99.263 | 87.073 | 13.704 | 1.398 |
| Toronto-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | raw point | gate | 490011 | 96.080 | 89.208 | 43.852 | 42.192 |
| Toronto-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | voxel | scene | 4073525 | 98.823 | 79.134 | 15.613 | 0.848 |
| Toronto-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | voxel | gate | 185176 | 91.301 | 78.601 | 47.661 | 29.663 |
| Toronto-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | raw point | scene | 9987518 | 99.263 | 87.073 | 14.072 | 1.719 |
| Toronto-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | raw point | gate | 490011 | 96.080 | 89.208 | 45.029 | 51.871 |
| Toronto-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | voxel | scene | 4073525 | 98.823 | 79.134 | 15.377 | 1.018 |
| Toronto-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | voxel | gate | 185176 | 91.301 | 78.601 | 46.943 | 35.619 |
| Toronto-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | raw point | scene | 9987518 | 99.263 | 87.073 | 14.189 | 1.442 |
| Toronto-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | raw point | gate | 490011 | 96.080 | 89.208 | 45.402 | 43.530 |
| Toronto-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | voxel | scene | 4073525 | 98.823 | 79.134 | 16.111 | 0.885 |
| Toronto-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | voxel | gate | 185176 | 91.301 | 78.601 | 49.184 | 30.955 |
| Paris-Lille-3D | validation | A0 | independent backbones | LG-CPAR Full | 42 | 42 | raw point | scene | 13838649 | 99.871 | 88.907 | 21.819 | 0.236 |
| Paris-Lille-3D | validation | A0 | independent backbones | LG-CPAR Full | 42 | 42 | raw point | gate | 393467 | 96.897 | 88.777 | 32.402 | 11.349 |
| Paris-Lille-3D | validation | A0 | independent backbones | LG-CPAR Full | 42 | 42 | voxel | scene | 4503503 | 99.796 | 88.499 | 22.801 | 0.360 |
| Paris-Lille-3D | validation | A0 | independent backbones | LG-CPAR Full | 42 | 42 | voxel | gate | 191224 | 96.617 | 88.154 | 33.292 | 11.646 |
| Paris-Lille-3D | validation | A0 | independent backbones | LG-CPAR Full | 123 | 123 | raw point | scene | 13838649 | 99.858 | 87.140 | 26.727 | 0.212 |
| Paris-Lille-3D | validation | A0 | independent backbones | LG-CPAR Full | 123 | 123 | raw point | gate | 387437 | 97.017 | 88.828 | 39.548 | 10.209 |
| Paris-Lille-3D | validation | A0 | independent backbones | LG-CPAR Full | 123 | 123 | voxel | scene | 4503503 | 99.743 | 85.286 | 26.991 | 0.331 |
| Paris-Lille-3D | validation | A0 | independent backbones | LG-CPAR Full | 123 | 123 | voxel | gate | 193221 | 96.552 | 87.614 | 39.527 | 10.512 |
| Paris-Lille-3D | validation | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | raw point | scene | 13838649 | 99.871 | 88.813 | 22.488 | 0.229 |
| Paris-Lille-3D | validation | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | raw point | gate | 396469 | 97.158 | 89.253 | 34.316 | 10.756 |
| Paris-Lille-3D | validation | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | voxel | scene | 4503503 | 99.777 | 87.332 | 23.318 | 0.340 |
| Paris-Lille-3D | validation | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | voxel | gate | 193531 | 96.894 | 88.612 | 35.071 | 10.680 |
| Paris-Lille-3D | validation | A1 | independent backbones | w/o LLM Prior | 42 | 42 | raw point | scene | 13838649 | 99.871 | 88.907 | 18.516 | 0.169 |
| Paris-Lille-3D | validation | A1 | independent backbones | w/o LLM Prior | 42 | 42 | raw point | gate | 393467 | 96.897 | 88.777 | 27.496 | 8.124 |
| Paris-Lille-3D | validation | A1 | independent backbones | w/o LLM Prior | 42 | 42 | voxel | scene | 4503503 | 99.796 | 88.499 | 18.976 | 0.240 |
| Paris-Lille-3D | validation | A1 | independent backbones | w/o LLM Prior | 42 | 42 | voxel | gate | 191224 | 96.617 | 88.154 | 27.707 | 7.774 |
| Paris-Lille-3D | validation | A1 | independent backbones | w/o LLM Prior | 123 | 123 | raw point | scene | 13838649 | 99.858 | 87.140 | 25.558 | 0.194 |
| Paris-Lille-3D | validation | A1 | independent backbones | w/o LLM Prior | 123 | 123 | raw point | gate | 387437 | 97.017 | 88.828 | 37.818 | 9.333 |
| Paris-Lille-3D | validation | A1 | independent backbones | w/o LLM Prior | 123 | 123 | voxel | scene | 4503503 | 99.743 | 85.286 | 25.676 | 0.296 |
| Paris-Lille-3D | validation | A1 | independent backbones | w/o LLM Prior | 123 | 123 | voxel | gate | 193221 | 96.552 | 87.614 | 37.601 | 9.391 |
| Paris-Lille-3D | validation | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | raw point | scene | 13838649 | 99.871 | 88.813 | 21.813 | 0.245 |
| Paris-Lille-3D | validation | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | raw point | gate | 396469 | 97.158 | 89.253 | 33.286 | 11.496 |
| Paris-Lille-3D | validation | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | voxel | scene | 4503503 | 99.777 | 87.332 | 22.673 | 0.362 |
| Paris-Lille-3D | validation | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | voxel | gate | 193531 | 96.894 | 88.612 | 34.101 | 11.366 |
| Paris-Lille-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | raw point | scene | 13838649 | 99.871 | 88.907 | 18.062 | 0.176 |
| Paris-Lille-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | raw point | gate | 393467 | 96.897 | 88.777 | 26.823 | 8.457 |
| Paris-Lille-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | voxel | scene | 4503503 | 99.796 | 88.499 | 18.554 | 0.248 |
| Paris-Lille-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | voxel | gate | 191224 | 96.617 | 88.154 | 27.090 | 8.040 |
| Paris-Lille-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | raw point | scene | 13838649 | 99.858 | 87.140 | 25.450 | 0.196 |
| Paris-Lille-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | raw point | gate | 387437 | 97.017 | 88.828 | 37.659 | 9.467 |
| Paris-Lille-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | voxel | scene | 4503503 | 99.743 | 85.286 | 25.672 | 0.307 |
| Paris-Lille-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | voxel | gate | 193221 | 96.552 | 87.614 | 37.596 | 9.756 |
| Paris-Lille-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | raw point | scene | 13838649 | 99.871 | 88.813 | 21.783 | 0.252 |
| Paris-Lille-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | raw point | gate | 396469 | 97.158 | 89.253 | 33.241 | 11.803 |
| Paris-Lille-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | voxel | scene | 4503503 | 99.777 | 87.332 | 23.190 | 0.371 |
| Paris-Lille-3D | validation | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | voxel | gate | 193531 | 96.894 | 88.612 | 34.877 | 11.673 |
| Paris-Lille-3D | validation | A3 | independent backbones | w/o Re-weighting | 42 | 42 | raw point | scene | 13838649 | 99.871 | 88.907 | 21.955 | 0.230 |
| Paris-Lille-3D | validation | A3 | independent backbones | w/o Re-weighting | 42 | 42 | raw point | gate | 393467 | 96.897 | 88.777 | 32.603 | 11.056 |
| Paris-Lille-3D | validation | A3 | independent backbones | w/o Re-weighting | 42 | 42 | voxel | scene | 4503503 | 99.796 | 88.499 | 22.871 | 0.352 |
| Paris-Lille-3D | validation | A3 | independent backbones | w/o Re-weighting | 42 | 42 | voxel | gate | 191224 | 96.617 | 88.154 | 33.394 | 11.411 |
| Paris-Lille-3D | validation | A3 | independent backbones | w/o Re-weighting | 123 | 123 | raw point | scene | 13838649 | 99.858 | 87.140 | 25.022 | 0.193 |
| Paris-Lille-3D | validation | A3 | independent backbones | w/o Re-weighting | 123 | 123 | raw point | gate | 387437 | 97.017 | 88.828 | 37.025 | 9.321 |
| Paris-Lille-3D | validation | A3 | independent backbones | w/o Re-weighting | 123 | 123 | voxel | scene | 4503503 | 99.743 | 85.286 | 25.323 | 0.295 |
| Paris-Lille-3D | validation | A3 | independent backbones | w/o Re-weighting | 123 | 123 | voxel | gate | 193221 | 96.552 | 87.614 | 37.085 | 9.352 |
| Paris-Lille-3D | validation | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | raw point | scene | 13838649 | 99.871 | 88.813 | 21.985 | 0.223 |
| Paris-Lille-3D | validation | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | raw point | gate | 396469 | 97.158 | 89.253 | 33.549 | 10.462 |
| Paris-Lille-3D | validation | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | voxel | scene | 4503503 | 99.777 | 87.332 | 22.972 | 0.326 |
| Paris-Lille-3D | validation | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | voxel | gate | 193531 | 96.894 | 88.612 | 34.550 | 10.236 |
| Paris-Lille-3D | validation | A4 | independent backbones | w/o Context Branch | 42 | 42 | raw point | scene | 13838649 | 99.871 | 88.907 | 14.306 | 0.228 |
| Paris-Lille-3D | validation | A4 | independent backbones | w/o Context Branch | 42 | 42 | raw point | gate | 393467 | 96.897 | 88.777 | 21.245 | 10.946 |
| Paris-Lille-3D | validation | A4 | independent backbones | w/o Context Branch | 42 | 42 | voxel | scene | 4503503 | 99.796 | 88.499 | 15.731 | 0.331 |
| Paris-Lille-3D | validation | A4 | independent backbones | w/o Context Branch | 42 | 42 | voxel | gate | 191224 | 96.617 | 88.154 | 22.969 | 10.715 |
| Paris-Lille-3D | validation | A4 | independent backbones | w/o Context Branch | 123 | 123 | raw point | scene | 13838649 | 99.858 | 87.140 | 18.348 | 0.177 |
| Paris-Lille-3D | validation | A4 | independent backbones | w/o Context Branch | 123 | 123 | raw point | gate | 387437 | 97.017 | 88.828 | 27.150 | 8.546 |
| Paris-Lille-3D | validation | A4 | independent backbones | w/o Context Branch | 123 | 123 | voxel | scene | 4503503 | 99.743 | 85.286 | 18.350 | 0.266 |
| Paris-Lille-3D | validation | A4 | independent backbones | w/o Context Branch | 123 | 123 | voxel | gate | 193221 | 96.552 | 87.614 | 26.874 | 8.447 |
| Paris-Lille-3D | validation | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | raw point | scene | 13838649 | 99.871 | 88.813 | 8.392 | 0.173 |
| Paris-Lille-3D | validation | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | raw point | gate | 396469 | 97.158 | 89.253 | 12.807 | 8.122 |
| Paris-Lille-3D | validation | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | voxel | scene | 4503503 | 99.777 | 87.332 | 9.462 | 0.239 |
| Paris-Lille-3D | validation | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | voxel | gate | 193531 | 96.894 | 88.612 | 14.230 | 7.515 |
| Paris-Lille-3D | validation | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | raw point | scene | 13838649 | 99.871 | 88.907 | 22.540 | 0.251 |
| Paris-Lille-3D | validation | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | raw point | gate | 13838649 | 99.871 | 88.907 | 22.540 | 0.251 |
| Paris-Lille-3D | validation | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | voxel | scene | 4503503 | 99.796 | 88.499 | 23.712 | 0.386 |
| Paris-Lille-3D | validation | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | voxel | gate | 4503503 | 99.796 | 88.499 | 23.712 | 0.386 |
| Paris-Lille-3D | validation | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | raw point | scene | 13838649 | 99.858 | 87.140 | 27.458 | 0.249 |
| Paris-Lille-3D | validation | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | raw point | gate | 13838649 | 99.858 | 87.140 | 27.458 | 0.249 |
| Paris-Lille-3D | validation | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | voxel | scene | 4503503 | 99.743 | 85.286 | 27.804 | 0.377 |
| Paris-Lille-3D | validation | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | voxel | gate | 4503503 | 99.743 | 85.286 | 27.804 | 0.377 |
| Paris-Lille-3D | validation | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | raw point | scene | 13838649 | 99.871 | 88.813 | 22.876 | 0.243 |
| Paris-Lille-3D | validation | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | raw point | gate | 13838649 | 99.871 | 88.813 | 22.876 | 0.243 |
| Paris-Lille-3D | validation | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | voxel | scene | 4503503 | 99.777 | 87.332 | 23.805 | 0.360 |
| Paris-Lille-3D | validation | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | voxel | gate | 4503503 | 99.777 | 87.332 | 23.805 | 0.360 |
| Paris-Lille-3D | validation | A6 | independent backbones | w/o Geometric Context | 42 | 42 | raw point | scene | 13838649 | 99.871 | 88.907 | 18.134 | 0.236 |
| Paris-Lille-3D | validation | A6 | independent backbones | w/o Geometric Context | 42 | 42 | raw point | gate | 393467 | 96.897 | 88.777 | 26.929 | 11.329 |
| Paris-Lille-3D | validation | A6 | independent backbones | w/o Geometric Context | 42 | 42 | voxel | scene | 4503503 | 99.796 | 88.499 | 19.645 | 0.347 |
| Paris-Lille-3D | validation | A6 | independent backbones | w/o Geometric Context | 42 | 42 | voxel | gate | 191224 | 96.617 | 88.154 | 28.683 | 11.221 |
| Paris-Lille-3D | validation | A6 | independent backbones | w/o Geometric Context | 123 | 123 | raw point | scene | 13838649 | 99.858 | 87.140 | 23.854 | 0.203 |
| Paris-Lille-3D | validation | A6 | independent backbones | w/o Geometric Context | 123 | 123 | raw point | gate | 387437 | 97.017 | 88.828 | 35.298 | 9.772 |
| Paris-Lille-3D | validation | A6 | independent backbones | w/o Geometric Context | 123 | 123 | voxel | scene | 4503503 | 99.743 | 85.286 | 23.807 | 0.310 |
| Paris-Lille-3D | validation | A6 | independent backbones | w/o Geometric Context | 123 | 123 | voxel | gate | 193221 | 96.552 | 87.614 | 34.865 | 9.836 |
| Paris-Lille-3D | validation | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | raw point | scene | 13838649 | 99.871 | 88.813 | 17.467 | 0.237 |
| Paris-Lille-3D | validation | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | raw point | gate | 396469 | 97.158 | 89.253 | 26.654 | 11.131 |
| Paris-Lille-3D | validation | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | voxel | scene | 4503503 | 99.777 | 87.332 | 19.107 | 0.344 |
| Paris-Lille-3D | validation | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | voxel | gate | 193531 | 96.894 | 88.612 | 28.737 | 10.811 |
| Paris-Lille-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | raw point | scene | 13838649 | 99.871 | 88.907 | 18.496 | 0.201 |
| Paris-Lille-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | raw point | gate | 393467 | 96.897 | 88.777 | 27.467 | 9.664 |
| Paris-Lille-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | voxel | scene | 4503503 | 99.796 | 88.499 | 19.019 | 0.308 |
| Paris-Lille-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | voxel | gate | 191224 | 96.617 | 88.154 | 27.770 | 9.967 |
| Paris-Lille-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | raw point | scene | 13838649 | 99.858 | 87.140 | 22.278 | 0.206 |
| Paris-Lille-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | raw point | gate | 387437 | 97.017 | 88.828 | 32.965 | 9.928 |
| Paris-Lille-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | voxel | scene | 4503503 | 99.743 | 85.286 | 22.586 | 0.307 |
| Paris-Lille-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | voxel | gate | 193221 | 96.552 | 87.614 | 33.077 | 9.746 |
| Paris-Lille-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | raw point | scene | 13838649 | 99.871 | 88.813 | 18.982 | 0.268 |
| Paris-Lille-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | raw point | gate | 396469 | 97.158 | 89.253 | 28.965 | 12.562 |
| Paris-Lille-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | voxel | scene | 4503503 | 99.777 | 87.332 | 19.984 | 0.396 |
| Paris-Lille-3D | validation | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | voxel | gate | 193531 | 96.894 | 88.612 | 30.056 | 12.433 |
| Paris-Lille-3D | validation | A8 | independent backbones | Shuffled Prior | 42 | 42 | raw point | scene | 13838649 | 99.871 | 88.907 | 19.104 | 0.193 |
| Paris-Lille-3D | validation | A8 | independent backbones | Shuffled Prior | 42 | 42 | raw point | gate | 393467 | 96.897 | 88.777 | 28.370 | 9.279 |
| Paris-Lille-3D | validation | A8 | independent backbones | Shuffled Prior | 42 | 42 | voxel | scene | 4503503 | 99.796 | 88.499 | 19.714 | 0.276 |
| Paris-Lille-3D | validation | A8 | independent backbones | Shuffled Prior | 42 | 42 | voxel | gate | 191224 | 96.617 | 88.154 | 28.784 | 8.929 |
| Paris-Lille-3D | validation | A8 | independent backbones | Shuffled Prior | 123 | 123 | raw point | scene | 13838649 | 99.858 | 87.140 | 24.319 | 0.194 |
| Paris-Lille-3D | validation | A8 | independent backbones | Shuffled Prior | 123 | 123 | raw point | gate | 387437 | 97.017 | 88.828 | 35.985 | 9.343 |
| Paris-Lille-3D | validation | A8 | independent backbones | Shuffled Prior | 123 | 123 | voxel | scene | 4503503 | 99.743 | 85.286 | 24.389 | 0.300 |
| Paris-Lille-3D | validation | A8 | independent backbones | Shuffled Prior | 123 | 123 | voxel | gate | 193221 | 96.552 | 87.614 | 35.716 | 9.521 |
| Paris-Lille-3D | validation | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | raw point | scene | 13838649 | 99.871 | 88.813 | 22.449 | 0.239 |
| Paris-Lille-3D | validation | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | raw point | gate | 396469 | 97.158 | 89.253 | 34.257 | 11.232 |
| Paris-Lille-3D | validation | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | voxel | scene | 4503503 | 99.777 | 87.332 | 23.585 | 0.361 |
| Paris-Lille-3D | validation | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | voxel | gate | 193531 | 96.894 | 88.612 | 35.472 | 11.349 |
| Paris-Lille-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | raw point | scene | 13838649 | 99.871 | 88.907 | 22.238 | 0.235 |
| Paris-Lille-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | raw point | gate | 13838649 | 99.871 | 88.907 | 22.238 | 0.235 |
| Paris-Lille-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | voxel | scene | 4503503 | 99.796 | 88.499 | 23.178 | 0.357 |
| Paris-Lille-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | voxel | gate | 4503503 | 99.796 | 88.499 | 23.178 | 0.357 |
| Paris-Lille-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | raw point | scene | 13838649 | 99.871 | 88.907 | 20.516 | 0.212 |
| Paris-Lille-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | raw point | gate | 13838649 | 99.871 | 88.907 | 20.516 | 0.212 |
| Paris-Lille-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | voxel | scene | 4503503 | 99.796 | 88.499 | 20.874 | 0.318 |
| Paris-Lille-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | voxel | gate | 4503503 | 99.796 | 88.499 | 20.874 | 0.318 |
| Paris-Lille-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | raw point | scene | 13838649 | 99.871 | 88.907 | 19.531 | 0.217 |
| Paris-Lille-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | raw point | gate | 13838649 | 99.871 | 88.907 | 19.531 | 0.217 |
| Paris-Lille-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | voxel | scene | 4503503 | 99.796 | 88.499 | 19.902 | 0.303 |
| Paris-Lille-3D | validation | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | voxel | gate | 4503503 | 99.796 | 88.499 | 19.902 | 0.303 |
| Paris-Lille-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | raw point | scene | 13838649 | 99.871 | 88.907 | 21.955 | 0.230 |
| Paris-Lille-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | raw point | gate | 393467 | 96.897 | 88.777 | 32.603 | 11.056 |
| Paris-Lille-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | voxel | scene | 4503503 | 99.796 | 88.499 | 22.871 | 0.352 |
| Paris-Lille-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | voxel | gate | 191224 | 96.617 | 88.154 | 33.394 | 11.411 |
| Paris-Lille-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | raw point | scene | 13838649 | 99.871 | 88.907 | 20.152 | 0.206 |
| Paris-Lille-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | raw point | gate | 393467 | 96.897 | 88.777 | 29.926 | 9.879 |
| Paris-Lille-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | voxel | scene | 4503503 | 99.796 | 88.499 | 20.624 | 0.307 |
| Paris-Lille-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | voxel | gate | 191224 | 96.617 | 88.154 | 30.113 | 9.932 |
| Paris-Lille-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | raw point | scene | 13838649 | 99.871 | 88.907 | 21.776 | 0.224 |
| Paris-Lille-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | raw point | gate | 393467 | 96.897 | 88.777 | 32.337 | 10.778 |
| Paris-Lille-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | voxel | scene | 4503503 | 99.796 | 88.499 | 22.675 | 0.344 |
| Paris-Lille-3D | validation | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | voxel | gate | 191224 | 96.617 | 88.154 | 33.109 | 11.127 |
| Paris-Lille-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | raw point | scene | 13838649 | 99.871 | 88.907 | 18.516 | 0.169 |
| Paris-Lille-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | raw point | gate | 393467 | 96.897 | 88.777 | 27.496 | 8.124 |
| Paris-Lille-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | voxel | scene | 4503503 | 99.796 | 88.499 | 18.976 | 0.240 |
| Paris-Lille-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | voxel | gate | 191224 | 96.617 | 88.154 | 27.707 | 7.774 |
| Paris-Lille-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | raw point | scene | 13838649 | 99.871 | 88.907 | 20.865 | 0.204 |
| Paris-Lille-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | raw point | gate | 393467 | 96.897 | 88.777 | 30.985 | 9.815 |
| Paris-Lille-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | voxel | scene | 4503503 | 99.796 | 88.499 | 21.230 | 0.306 |
| Paris-Lille-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | voxel | gate | 191224 | 96.617 | 88.154 | 30.998 | 9.907 |
| Paris-Lille-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | raw point | scene | 13838649 | 99.871 | 88.907 | 18.660 | 0.184 |
| Paris-Lille-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | raw point | gate | 393467 | 96.897 | 88.777 | 27.711 | 8.829 |
| Paris-Lille-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | voxel | scene | 4503503 | 99.796 | 88.499 | 18.614 | 0.253 |
| Paris-Lille-3D | validation | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | voxel | gate | 191224 | 96.617 | 88.154 | 27.178 | 8.198 |
| Paris-Lille-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | raw point | scene | 13838649 | 99.871 | 88.907 | 21.819 | 0.236 |
| Paris-Lille-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | raw point | gate | 393467 | 96.897 | 88.777 | 32.402 | 11.349 |
| Paris-Lille-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | voxel | scene | 4503503 | 99.796 | 88.499 | 22.801 | 0.360 |
| Paris-Lille-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | voxel | gate | 191224 | 96.617 | 88.154 | 33.292 | 11.646 |
| Paris-Lille-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | raw point | scene | 13838649 | 99.871 | 88.907 | 22.456 | 0.223 |
| Paris-Lille-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | raw point | gate | 393467 | 96.897 | 88.777 | 33.347 | 10.716 |
| Paris-Lille-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | voxel | scene | 4503503 | 99.796 | 88.499 | 23.225 | 0.335 |
| Paris-Lille-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | voxel | gate | 191224 | 96.617 | 88.154 | 33.911 | 10.844 |
| Paris-Lille-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | raw point | scene | 13838649 | 99.871 | 88.907 | 22.371 | 0.240 |
| Paris-Lille-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | raw point | gate | 393467 | 96.897 | 88.777 | 33.222 | 11.511 |
| Paris-Lille-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | voxel | scene | 4503503 | 99.796 | 88.499 | 23.213 | 0.352 |
| Paris-Lille-3D | validation | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | voxel | gate | 191224 | 96.617 | 88.154 | 33.894 | 11.405 |
| Paris-Lille-3D | held-out | A0 | independent backbones | LG-CPAR Full | 42 | 42 | raw point | scene | 21222580 | 99.594 | 75.305 | 19.287 | 0.276 |
| Paris-Lille-3D | held-out | A0 | independent backbones | LG-CPAR Full | 42 | 42 | raw point | gate | 669995 | 92.984 | 79.957 | 28.719 | 13.224 |
| Paris-Lille-3D | held-out | A0 | independent backbones | LG-CPAR Full | 42 | 42 | voxel | scene | 5500872 | 99.443 | 74.704 | 20.667 | 0.386 |
| Paris-Lille-3D | held-out | A0 | independent backbones | LG-CPAR Full | 42 | 42 | voxel | gate | 253434 | 92.140 | 77.549 | 28.222 | 12.601 |
| Paris-Lille-3D | held-out | A0 | independent backbones | LG-CPAR Full | 123 | 123 | raw point | scene | 21222580 | 99.639 | 75.744 | 23.910 | 0.253 |
| Paris-Lille-3D | held-out | A0 | independent backbones | LG-CPAR Full | 123 | 123 | raw point | gate | 680499 | 92.449 | 77.599 | 32.886 | 11.742 |
| Paris-Lille-3D | held-out | A0 | independent backbones | LG-CPAR Full | 123 | 123 | voxel | scene | 5500872 | 99.427 | 72.477 | 25.323 | 0.375 |
| Paris-Lille-3D | held-out | A0 | independent backbones | LG-CPAR Full | 123 | 123 | voxel | gate | 254363 | 91.132 | 74.136 | 33.260 | 12.090 |
| Paris-Lille-3D | held-out | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | raw point | scene | 21222580 | 99.605 | 74.369 | 19.485 | 0.193 |
| Paris-Lille-3D | held-out | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | raw point | gate | 686133 | 92.191 | 77.728 | 26.515 | 9.032 |
| Paris-Lille-3D | held-out | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | voxel | scene | 5500872 | 99.451 | 74.257 | 20.929 | 0.299 |
| Paris-Lille-3D | held-out | A0 | independent backbones | LG-CPAR Full | 2027 | 2027 | voxel | gate | 254549 | 91.595 | 76.246 | 27.286 | 9.786 |
| Paris-Lille-3D | held-out | A1 | independent backbones | w/o LLM Prior | 42 | 42 | raw point | scene | 21222580 | 99.594 | 75.305 | 16.624 | 0.212 |
| Paris-Lille-3D | held-out | A1 | independent backbones | w/o LLM Prior | 42 | 42 | raw point | gate | 669995 | 92.984 | 79.957 | 24.755 | 10.160 |
| Paris-Lille-3D | held-out | A1 | independent backbones | w/o LLM Prior | 42 | 42 | voxel | scene | 5500872 | 99.443 | 74.704 | 18.262 | 0.289 |
| Paris-Lille-3D | held-out | A1 | independent backbones | w/o LLM Prior | 42 | 42 | voxel | gate | 253434 | 92.140 | 77.549 | 24.939 | 9.428 |
| Paris-Lille-3D | held-out | A1 | independent backbones | w/o LLM Prior | 123 | 123 | raw point | scene | 21222580 | 99.639 | 75.744 | 21.648 | 0.216 |
| Paris-Lille-3D | held-out | A1 | independent backbones | w/o LLM Prior | 123 | 123 | raw point | gate | 680499 | 92.449 | 77.599 | 29.774 | 9.988 |
| Paris-Lille-3D | held-out | A1 | independent backbones | w/o LLM Prior | 123 | 123 | voxel | scene | 5500872 | 99.427 | 72.477 | 22.949 | 0.320 |
| Paris-Lille-3D | held-out | A1 | independent backbones | w/o LLM Prior | 123 | 123 | voxel | gate | 254363 | 91.132 | 74.136 | 30.141 | 10.319 |
| Paris-Lille-3D | held-out | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | raw point | scene | 21222580 | 99.605 | 74.369 | 20.998 | 0.197 |
| Paris-Lille-3D | held-out | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | raw point | gate | 686133 | 92.191 | 77.728 | 28.574 | 9.236 |
| Paris-Lille-3D | held-out | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | voxel | scene | 5500872 | 99.451 | 74.257 | 22.869 | 0.300 |
| Paris-Lille-3D | held-out | A1 | independent backbones | w/o LLM Prior | 2027 | 2027 | voxel | gate | 254549 | 91.595 | 76.246 | 29.815 | 9.805 |
| Paris-Lille-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | raw point | scene | 21222580 | 99.594 | 75.305 | 17.312 | 0.195 |
| Paris-Lille-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | raw point | gate | 669995 | 92.984 | 79.957 | 25.780 | 9.347 |
| Paris-Lille-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | voxel | scene | 5500872 | 99.443 | 74.704 | 18.914 | 0.256 |
| Paris-Lille-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 42 | 42 | voxel | gate | 253434 | 92.140 | 77.549 | 25.828 | 8.349 |
| Paris-Lille-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | raw point | scene | 21222580 | 99.639 | 75.744 | 24.160 | 0.238 |
| Paris-Lille-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | raw point | gate | 680499 | 92.449 | 77.599 | 33.230 | 11.047 |
| Paris-Lille-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | voxel | scene | 5500872 | 99.427 | 72.477 | 25.520 | 0.364 |
| Paris-Lille-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 123 | 123 | voxel | gate | 254363 | 91.132 | 74.136 | 33.518 | 11.731 |
| Paris-Lille-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | raw point | scene | 21222580 | 99.605 | 74.369 | 20.902 | 0.171 |
| Paris-Lille-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | raw point | gate | 686133 | 92.191 | 77.728 | 28.443 | 8.016 |
| Paris-Lille-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | voxel | scene | 5500872 | 99.451 | 74.257 | 22.996 | 0.273 |
| Paris-Lille-3D | held-out | A2 | independent backbones | w/o Adaptive Modulation | 2027 | 2027 | voxel | gate | 254549 | 91.595 | 76.246 | 29.981 | 8.922 |
| Paris-Lille-3D | held-out | A3 | independent backbones | w/o Re-weighting | 42 | 42 | raw point | scene | 21222580 | 99.594 | 75.305 | 20.443 | 0.272 |
| Paris-Lille-3D | held-out | A3 | independent backbones | w/o Re-weighting | 42 | 42 | raw point | gate | 669995 | 92.984 | 79.957 | 30.441 | 13.058 |
| Paris-Lille-3D | held-out | A3 | independent backbones | w/o Re-weighting | 42 | 42 | voxel | scene | 5500872 | 99.443 | 74.704 | 22.563 | 0.385 |
| Paris-Lille-3D | held-out | A3 | independent backbones | w/o Re-weighting | 42 | 42 | voxel | gate | 253434 | 92.140 | 77.549 | 30.812 | 12.579 |
| Paris-Lille-3D | held-out | A3 | independent backbones | w/o Re-weighting | 123 | 123 | raw point | scene | 21222580 | 99.639 | 75.744 | 22.565 | 0.250 |
| Paris-Lille-3D | held-out | A3 | independent backbones | w/o Re-weighting | 123 | 123 | raw point | gate | 680499 | 92.449 | 77.599 | 31.036 | 11.587 |
| Paris-Lille-3D | held-out | A3 | independent backbones | w/o Re-weighting | 123 | 123 | voxel | scene | 5500872 | 99.427 | 72.477 | 24.008 | 0.365 |
| Paris-Lille-3D | held-out | A3 | independent backbones | w/o Re-weighting | 123 | 123 | voxel | gate | 254363 | 91.132 | 74.136 | 31.532 | 11.758 |
| Paris-Lille-3D | held-out | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | raw point | scene | 21222580 | 99.605 | 74.369 | 20.906 | 0.178 |
| Paris-Lille-3D | held-out | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | raw point | gate | 686133 | 92.191 | 77.728 | 28.447 | 8.350 |
| Paris-Lille-3D | held-out | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | voxel | scene | 5500872 | 99.451 | 74.257 | 22.530 | 0.274 |
| Paris-Lille-3D | held-out | A3 | independent backbones | w/o Re-weighting | 2027 | 2027 | voxel | gate | 254549 | 91.595 | 76.246 | 29.373 | 8.972 |
| Paris-Lille-3D | held-out | A4 | independent backbones | w/o Context Branch | 42 | 42 | raw point | scene | 21222580 | 99.594 | 75.305 | 11.182 | 0.243 |
| Paris-Lille-3D | held-out | A4 | independent backbones | w/o Context Branch | 42 | 42 | raw point | gate | 669995 | 92.984 | 79.957 | 16.652 | 11.650 |
| Paris-Lille-3D | held-out | A4 | independent backbones | w/o Context Branch | 42 | 42 | voxel | scene | 5500872 | 99.443 | 74.704 | 13.736 | 0.360 |
| Paris-Lille-3D | held-out | A4 | independent backbones | w/o Context Branch | 42 | 42 | voxel | gate | 253434 | 92.140 | 77.549 | 18.757 | 11.766 |
| Paris-Lille-3D | held-out | A4 | independent backbones | w/o Context Branch | 123 | 123 | raw point | scene | 21222580 | 99.639 | 75.744 | 16.355 | 0.285 |
| Paris-Lille-3D | held-out | A4 | independent backbones | w/o Context Branch | 123 | 123 | raw point | gate | 680499 | 92.449 | 77.599 | 22.494 | 13.188 |
| Paris-Lille-3D | held-out | A4 | independent backbones | w/o Context Branch | 123 | 123 | voxel | scene | 5500872 | 99.427 | 72.477 | 17.422 | 0.394 |
| Paris-Lille-3D | held-out | A4 | independent backbones | w/o Context Branch | 123 | 123 | voxel | gate | 254363 | 91.132 | 74.136 | 22.882 | 12.712 |
| Paris-Lille-3D | held-out | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | raw point | scene | 21222580 | 99.605 | 74.369 | 7.578 | 0.120 |
| Paris-Lille-3D | held-out | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | raw point | gate | 686133 | 92.191 | 77.728 | 10.312 | 5.646 |
| Paris-Lille-3D | held-out | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | voxel | scene | 5500872 | 99.451 | 74.257 | 9.043 | 0.184 |
| Paris-Lille-3D | held-out | A4 | independent backbones | w/o Context Branch | 2027 | 2027 | voxel | gate | 254549 | 91.595 | 76.246 | 11.789 | 6.015 |
| Paris-Lille-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | raw point | scene | 21222580 | 99.594 | 75.305 | 19.866 | 0.303 |
| Paris-Lille-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | raw point | gate | 21222580 | 99.594 | 75.305 | 19.866 | 0.303 |
| Paris-Lille-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | voxel | scene | 5500872 | 99.443 | 74.704 | 21.279 | 0.418 |
| Paris-Lille-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 42 | 42 | voxel | gate | 5500872 | 99.443 | 74.704 | 21.279 | 0.418 |
| Paris-Lille-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | raw point | scene | 21222580 | 99.639 | 75.744 | 24.382 | 0.276 |
| Paris-Lille-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | raw point | gate | 21222580 | 99.639 | 75.744 | 24.382 | 0.276 |
| Paris-Lille-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | voxel | scene | 5500872 | 99.427 | 72.477 | 25.851 | 0.410 |
| Paris-Lille-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 123 | 123 | voxel | gate | 5500872 | 99.427 | 72.477 | 25.851 | 0.410 |
| Paris-Lille-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | raw point | scene | 21222580 | 99.605 | 74.369 | 19.849 | 0.203 |
| Paris-Lille-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | raw point | gate | 21222580 | 99.605 | 74.369 | 19.849 | 0.203 |
| Paris-Lille-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | voxel | scene | 5500872 | 99.451 | 74.257 | 21.396 | 0.314 |
| Paris-Lille-3D | held-out | A5 | independent backbones | w/o Selective Refinement | 2027 | 2027 | voxel | gate | 5500872 | 99.451 | 74.257 | 21.396 | 0.314 |
| Paris-Lille-3D | held-out | A6 | independent backbones | w/o Geometric Context | 42 | 42 | raw point | scene | 21222580 | 99.594 | 75.305 | 17.275 | 0.230 |
| Paris-Lille-3D | held-out | A6 | independent backbones | w/o Geometric Context | 42 | 42 | raw point | gate | 669995 | 92.984 | 79.957 | 25.724 | 11.035 |
| Paris-Lille-3D | held-out | A6 | independent backbones | w/o Geometric Context | 42 | 42 | voxel | scene | 5500872 | 99.443 | 74.704 | 19.062 | 0.340 |
| Paris-Lille-3D | held-out | A6 | independent backbones | w/o Geometric Context | 42 | 42 | voxel | gate | 253434 | 92.140 | 77.549 | 26.031 | 11.117 |
| Paris-Lille-3D | held-out | A6 | independent backbones | w/o Geometric Context | 123 | 123 | raw point | scene | 21222580 | 99.639 | 75.744 | 22.363 | 0.307 |
| Paris-Lille-3D | held-out | A6 | independent backbones | w/o Geometric Context | 123 | 123 | raw point | gate | 680499 | 92.449 | 77.599 | 30.758 | 14.241 |
| Paris-Lille-3D | held-out | A6 | independent backbones | w/o Geometric Context | 123 | 123 | voxel | scene | 5500872 | 99.427 | 72.477 | 22.784 | 0.414 |
| Paris-Lille-3D | held-out | A6 | independent backbones | w/o Geometric Context | 123 | 123 | voxel | gate | 254363 | 91.132 | 74.136 | 29.925 | 13.347 |
| Paris-Lille-3D | held-out | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | raw point | scene | 21222580 | 99.605 | 74.369 | 17.961 | 0.213 |
| Paris-Lille-3D | held-out | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | raw point | gate | 686133 | 92.191 | 77.728 | 24.441 | 9.998 |
| Paris-Lille-3D | held-out | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | voxel | scene | 5500872 | 99.451 | 74.257 | 20.046 | 0.305 |
| Paris-Lille-3D | held-out | A6 | independent backbones | w/o Geometric Context | 2027 | 2027 | voxel | gate | 254549 | 91.595 | 76.246 | 26.134 | 9.968 |
| Paris-Lille-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | raw point | scene | 21222580 | 99.594 | 75.305 | 14.688 | 0.196 |
| Paris-Lille-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | raw point | gate | 669995 | 92.984 | 79.957 | 21.871 | 9.371 |
| Paris-Lille-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | voxel | scene | 5500872 | 99.443 | 74.704 | 16.384 | 0.317 |
| Paris-Lille-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 42 | 42 | voxel | gate | 253434 | 92.140 | 77.549 | 22.374 | 10.346 |
| Paris-Lille-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | raw point | scene | 21222580 | 99.639 | 75.744 | 18.902 | 0.205 |
| Paris-Lille-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | raw point | gate | 680499 | 92.449 | 77.599 | 25.997 | 9.517 |
| Paris-Lille-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | voxel | scene | 5500872 | 99.427 | 72.477 | 20.152 | 0.319 |
| Paris-Lille-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 123 | 123 | voxel | gate | 254363 | 91.132 | 74.136 | 26.468 | 10.280 |
| Paris-Lille-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | raw point | scene | 21222580 | 99.605 | 74.369 | 19.778 | 0.202 |
| Paris-Lille-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | raw point | gate | 686133 | 92.191 | 77.728 | 26.914 | 9.465 |
| Paris-Lille-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | voxel | scene | 5500872 | 99.451 | 74.257 | 21.277 | 0.326 |
| Paris-Lille-3D | held-out | A7 | independent backbones | w/o Neighborhood Semantic Context | 2027 | 2027 | voxel | gate | 254549 | 91.595 | 76.246 | 27.739 | 10.669 |
| Paris-Lille-3D | held-out | A8 | independent backbones | Shuffled Prior | 42 | 42 | raw point | scene | 21222580 | 99.594 | 75.305 | 18.103 | 0.195 |
| Paris-Lille-3D | held-out | A8 | independent backbones | Shuffled Prior | 42 | 42 | raw point | gate | 669995 | 92.984 | 79.957 | 26.957 | 9.354 |
| Paris-Lille-3D | held-out | A8 | independent backbones | Shuffled Prior | 42 | 42 | voxel | scene | 5500872 | 99.443 | 74.704 | 19.494 | 0.281 |
| Paris-Lille-3D | held-out | A8 | independent backbones | Shuffled Prior | 42 | 42 | voxel | gate | 253434 | 92.140 | 77.549 | 26.621 | 9.177 |
| Paris-Lille-3D | held-out | A8 | independent backbones | Shuffled Prior | 123 | 123 | raw point | scene | 21222580 | 99.639 | 75.744 | 22.109 | 0.221 |
| Paris-Lille-3D | held-out | A8 | independent backbones | Shuffled Prior | 123 | 123 | raw point | gate | 680499 | 92.449 | 77.599 | 30.409 | 10.249 |
| Paris-Lille-3D | held-out | A8 | independent backbones | Shuffled Prior | 123 | 123 | voxel | scene | 5500872 | 99.427 | 72.477 | 23.399 | 0.335 |
| Paris-Lille-3D | held-out | A8 | independent backbones | Shuffled Prior | 123 | 123 | voxel | gate | 254363 | 91.132 | 74.136 | 30.732 | 10.802 |
| Paris-Lille-3D | held-out | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | raw point | scene | 21222580 | 99.605 | 74.369 | 19.365 | 0.202 |
| Paris-Lille-3D | held-out | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | raw point | gate | 686133 | 92.191 | 77.728 | 26.351 | 9.486 |
| Paris-Lille-3D | held-out | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | voxel | scene | 5500872 | 99.451 | 74.257 | 21.210 | 0.318 |
| Paris-Lille-3D | held-out | A8 | independent backbones | Shuffled Prior | 2027 | 2027 | voxel | gate | 254549 | 91.595 | 76.246 | 27.652 | 10.403 |
| Paris-Lille-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | raw point | scene | 21222580 | 99.594 | 75.305 | 16.281 | 0.243 |
| Paris-Lille-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | raw point | gate | 21222580 | 99.594 | 75.305 | 16.281 | 0.243 |
| Paris-Lille-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | voxel | scene | 5500872 | 99.443 | 74.704 | 18.445 | 0.341 |
| Paris-Lille-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 42 | voxel | gate | 5500872 | 99.443 | 74.704 | 18.445 | 0.341 |
| Paris-Lille-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | raw point | scene | 21222580 | 99.594 | 75.305 | 18.869 | 0.252 |
| Paris-Lille-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | raw point | gate | 21222580 | 99.594 | 75.305 | 18.869 | 0.252 |
| Paris-Lille-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | voxel | scene | 5500872 | 99.443 | 74.704 | 20.812 | 0.345 |
| Paris-Lille-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 123 | voxel | gate | 5500872 | 99.443 | 74.704 | 20.812 | 0.345 |
| Paris-Lille-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | raw point | scene | 21222580 | 99.594 | 75.305 | 17.009 | 0.189 |
| Paris-Lille-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | raw point | gate | 21222580 | 99.594 | 75.305 | 17.009 | 0.189 |
| Paris-Lille-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | voxel | scene | 5500872 | 99.443 | 74.704 | 18.356 | 0.248 |
| Paris-Lille-3D | held-out | E1 | fixed backbone (seed 42) | E1 - Context Refinement (Without LLM) | 42 | 2027 | voxel | gate | 5500872 | 99.443 | 74.704 | 18.356 | 0.248 |
| Paris-Lille-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | raw point | scene | 21222580 | 99.594 | 75.305 | 20.443 | 0.272 |
| Paris-Lille-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | raw point | gate | 669995 | 92.984 | 79.957 | 30.441 | 13.058 |
| Paris-Lille-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | voxel | scene | 5500872 | 99.443 | 74.704 | 22.563 | 0.385 |
| Paris-Lille-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 42 | voxel | gate | 253434 | 92.140 | 77.549 | 30.812 | 12.579 |
| Paris-Lille-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | raw point | scene | 21222580 | 99.594 | 75.305 | 18.035 | 0.268 |
| Paris-Lille-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | raw point | gate | 669995 | 92.984 | 79.957 | 26.856 | 12.826 |
| Paris-Lille-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | voxel | scene | 5500872 | 99.443 | 74.704 | 19.861 | 0.366 |
| Paris-Lille-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 123 | voxel | gate | 253434 | 92.140 | 77.549 | 27.122 | 11.948 |
| Paris-Lille-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | raw point | scene | 21222580 | 99.594 | 75.305 | 18.580 | 0.233 |
| Paris-Lille-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | raw point | gate | 669995 | 92.984 | 79.957 | 27.667 | 11.152 |
| Paris-Lille-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | voxel | scene | 5500872 | 99.443 | 74.704 | 20.804 | 0.365 |
| Paris-Lille-3D | held-out | E2 | fixed backbone (seed 42) | E2 - Uncertainty-Guided | 42 | 2027 | voxel | gate | 253434 | 92.140 | 77.549 | 28.409 | 11.906 |
| Paris-Lille-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | raw point | scene | 21222580 | 99.594 | 75.305 | 16.624 | 0.212 |
| Paris-Lille-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | raw point | gate | 669995 | 92.984 | 79.957 | 24.755 | 10.160 |
| Paris-Lille-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | voxel | scene | 5500872 | 99.443 | 74.704 | 18.262 | 0.289 |
| Paris-Lille-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 42 | voxel | gate | 253434 | 92.140 | 77.549 | 24.939 | 9.428 |
| Paris-Lille-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | raw point | scene | 21222580 | 99.594 | 75.305 | 17.698 | 0.215 |
| Paris-Lille-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | raw point | gate | 669995 | 92.984 | 79.957 | 26.354 | 10.284 |
| Paris-Lille-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | voxel | scene | 5500872 | 99.443 | 74.704 | 19.590 | 0.300 |
| Paris-Lille-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 123 | voxel | gate | 253434 | 92.140 | 77.549 | 26.753 | 9.806 |
| Paris-Lille-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | raw point | scene | 21222580 | 99.594 | 75.305 | 16.714 | 0.181 |
| Paris-Lille-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | raw point | gate | 669995 | 92.984 | 79.957 | 24.888 | 8.695 |
| Paris-Lille-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | voxel | scene | 5500872 | 99.443 | 74.704 | 18.023 | 0.244 |
| Paris-Lille-3D | held-out | E3_CPAR | fixed backbone (seed 42) | LG-CPAR w/o LLM Prior | 42 | 2027 | voxel | gate | 253434 | 92.140 | 77.549 | 24.612 | 7.954 |
| Paris-Lille-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | raw point | scene | 21222580 | 99.594 | 75.305 | 19.287 | 0.276 |
| Paris-Lille-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | raw point | gate | 669995 | 92.984 | 79.957 | 28.719 | 13.224 |
| Paris-Lille-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | voxel | scene | 5500872 | 99.443 | 74.704 | 20.667 | 0.386 |
| Paris-Lille-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 42 | voxel | gate | 253434 | 92.140 | 77.549 | 28.222 | 12.601 |
| Paris-Lille-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | raw point | scene | 21222580 | 99.594 | 75.305 | 18.742 | 0.235 |
| Paris-Lille-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | raw point | gate | 669995 | 92.984 | 79.957 | 27.909 | 11.270 |
| Paris-Lille-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | voxel | scene | 5500872 | 99.443 | 74.704 | 20.698 | 0.345 |
| Paris-Lille-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 123 | voxel | gate | 253434 | 92.140 | 77.549 | 28.265 | 11.262 |
| Paris-Lille-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | raw point | scene | 21222580 | 99.594 | 75.305 | 18.782 | 0.230 |
| Paris-Lille-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | raw point | gate | 669995 | 92.984 | 79.957 | 27.968 | 11.023 |
| Paris-Lille-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | voxel | scene | 5500872 | 99.443 | 74.704 | 20.505 | 0.353 |
| Paris-Lille-3D | held-out | LG | fixed backbone (seed 42) | LG-CPAR Full | 42 | 2027 | voxel | gate | 253434 | 92.140 | 77.549 | 28.001 | 11.539 |
