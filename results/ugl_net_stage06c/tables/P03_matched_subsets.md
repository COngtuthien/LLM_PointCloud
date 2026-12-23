**P03_matched_subsets**

| dataset | role | population | n | cells | mean_margin | E0_acc | E2_acc_mean | E2_acc_min | E2_acc_max | E2_gated_acc_mean | GPT_acc | GPT_acc_note | GPT_minus_E2_pp | CI95_low_pp | CI95_high_pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ParisLille3D | pilot_label_balanced | all samples | 50 | 50 | 0.232 | 0.500 | 0.933 | 0.900 | 0.980 | 0.933 | 0.680 | historical policy (abstain -> Top-1) | – | – | – |
| ParisLille3D | pilot_label_balanced | GPT non-abstained | 26 | 26 | 0.352 | 0.500 | 0.936 | 0.923 | 0.962 | 0.936 | 0.846 | answered only | -8.974 | -26.923 | 5.128 |
| ParisLille3D | pilot_label_balanced | GPT abstained | 24 | 24 | 0.102 | 0.500 | 0.931 | 0.875 | 1.000 | 0.931 | – | N/A (no decision) | – | – | – |
| ParisLille3D | pilot_label_balanced | GPT high strength (>= 0.8) | 24 | 24 | 0.367 | 0.500 | 0.944 | 0.917 | 1.000 | 0.944 | 0.833 | answered only | -11.111 | -29.167 | 4.167 |
| ParisLille3D | pilot_label_balanced | GPT low strength (< 0.8) | 2 | 2 | 0.165 | 0.500 | 0.833 | 0.500 | 1.000 | 0.833 | 1.000 | answered only | 16.667 | 0.000 | 33.333 |
| ParisLille3D | pilot_label_balanced | ground truth within Top-2 | 50 | 50 | 0.232 | 0.500 | 0.933 | 0.900 | 0.980 | 0.933 | 0.680 | historical policy (abstain -> Top-1) | – | – | – |
| ParisLille3D | pilot_label_balanced | GPT non-abstained & GT in Top-2 | 26 | 26 | 0.352 | 0.500 | 0.936 | 0.923 | 0.962 | 0.936 | 0.846 | answered only | -8.974 | -26.923 | 5.128 |
| ParisLille3D | pilot_natural | all samples | 167 | 167 | 0.476 | 0.737 | 0.878 | 0.856 | 0.892 | 0.878 | 0.784 | historical policy (abstain -> Top-1) | – | – | – |
| ParisLille3D | pilot_natural | GPT non-abstained | 113 | 113 | 0.616 | 0.823 | 0.923 | 0.912 | 0.929 | 0.923 | 0.894 | answered only | -2.950 | -7.382 | 0.885 |
| ParisLille3D | pilot_natural | GPT abstained | 54 | 54 | 0.182 | 0.556 | 0.784 | 0.741 | 0.815 | 0.784 | – | N/A (no decision) | – | – | – |
| ParisLille3D | pilot_natural | GPT high strength (>= 0.8) | 100 | 100 | 0.668 | 0.860 | 0.940 | 0.930 | 0.950 | 0.940 | 0.920 | answered only | -2.000 | -6.000 | 1.333 |
| ParisLille3D | pilot_natural | GPT low strength (< 0.8) | 13 | 13 | 0.214 | 0.538 | 0.795 | 0.769 | 0.846 | 0.795 | 0.692 | answered only | -10.256 | -33.333 | 10.256 |
| ParisLille3D | pilot_natural | ground truth within Top-2 | 152 | 152 | 0.510 | 0.809 | 0.965 | 0.941 | 0.980 | 0.965 | 0.862 | historical policy (abstain -> Top-1) | – | – | – |
| ParisLille3D | pilot_natural | GPT non-abstained & GT in Top-2 | 106 | 106 | 0.642 | 0.877 | 0.984 | 0.972 | 0.991 | 0.984 | 0.953 | answered only | -3.145 | -7.862 | 0.943 |
| ParisLille3D | prompt_development | all samples | 30 | 30 | 0.386 | 0.733 | 0.867 | 0.867 | 0.867 | 0.867 | 0.667 | historical policy (abstain -> Top-1) | – | – | – |
| ParisLille3D | prompt_development | GPT non-abstained | 16 | 16 | 0.591 | 0.812 | 0.875 | 0.875 | 0.875 | 0.875 | 0.688 | answered only | -18.750 | -37.500 | 0.000 |
| ParisLille3D | prompt_development | GPT abstained | 14 | 14 | 0.151 | 0.643 | 0.857 | 0.857 | 0.857 | 0.857 | – | N/A (no decision) | – | – | – |
| ParisLille3D | prompt_development | GPT high strength (>= 0.8) | 15 | 15 | 0.624 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0.733 | answered only | -13.333 | -33.333 | 0.000 |
| ParisLille3D | prompt_development | GPT low strength (< 0.8) | 1 | 1 | 0.096 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | answered only | -100.000 | -100.000 | -100.000 |
| ParisLille3D | prompt_development | ground truth within Top-2 | 27 | 27 | 0.404 | 0.815 | 0.963 | 0.963 | 0.963 | 0.963 | 0.741 | historical policy (abstain -> Top-1) | – | – | – |
| ParisLille3D | prompt_development | GPT non-abstained & GT in Top-2 | 14 | 14 | 0.652 | 0.929 | 1.000 | 1.000 | 1.000 | 1.000 | 0.786 | answered only | -21.429 | -42.857 | 0.000 |
| Toronto3D | pilot_label_balanced | all samples | 50 | 50 | 0.080 | 0.500 | 0.940 | 0.900 | 1.000 | 0.947 | 0.700 | historical policy (abstain -> Top-1) | – | – | – |
| Toronto3D | pilot_label_balanced | GPT non-abstained | 27 | 27 | 0.102 | 0.444 | 0.975 | 0.926 | 1.000 | 0.988 | 0.815 | answered only | -16.049 | -32.099 | -1.235 |
| Toronto3D | pilot_label_balanced | GPT abstained | 23 | 23 | 0.054 | 0.565 | 0.899 | 0.783 | 1.000 | 0.899 | – | N/A (no decision) | – | – | – |
| Toronto3D | pilot_label_balanced | GPT high strength (>= 0.8) | 22 | 22 | 0.086 | 0.455 | 0.985 | 0.955 | 1.000 | 0.985 | 0.818 | answered only | -16.667 | -34.848 | -1.515 |
| Toronto3D | pilot_label_balanced | GPT low strength (< 0.8) | 5 | 5 | 0.175 | 0.400 | 0.933 | 0.800 | 1.000 | 1.000 | 0.800 | answered only | -13.333 | -60.000 | 20.000 |
| Toronto3D | pilot_label_balanced | ground truth within Top-2 | 50 | 50 | 0.080 | 0.500 | 0.940 | 0.900 | 1.000 | 0.947 | 0.700 | historical policy (abstain -> Top-1) | – | – | – |
| Toronto3D | pilot_label_balanced | GPT non-abstained & GT in Top-2 | 27 | 27 | 0.102 | 0.444 | 0.975 | 0.926 | 1.000 | 0.988 | 0.815 | answered only | -16.049 | -32.099 | -1.235 |
| Toronto3D | pilot_natural | all samples | 170 | 170 | 0.102 | 0.471 | 0.743 | 0.729 | 0.759 | 0.725 | 0.559 | historical policy (abstain -> Top-1) | – | – | – |
| Toronto3D | pilot_natural | GPT non-abstained | 78 | 78 | 0.145 | 0.526 | 0.838 | 0.821 | 0.859 | 0.825 | 0.718 | answered only | -11.966 | -20.513 | -4.274 |
| Toronto3D | pilot_natural | GPT abstained | 92 | 92 | 0.066 | 0.424 | 0.663 | 0.641 | 0.674 | 0.641 | – | N/A (no decision) | – | – | – |
| Toronto3D | pilot_natural | GPT high strength (>= 0.8) | 69 | 69 | 0.155 | 0.580 | 0.845 | 0.826 | 0.870 | 0.845 | 0.739 | answered only | -10.628 | -18.853 | -2.899 |
| Toronto3D | pilot_natural | GPT low strength (< 0.8) | 9 | 9 | 0.069 | 0.111 | 0.778 | 0.778 | 0.778 | 0.667 | 0.556 | answered only | -22.222 | -55.556 | 0.000 |
| Toronto3D | pilot_natural | ground truth within Top-2 | 133 | 133 | 0.112 | 0.602 | 0.950 | 0.932 | 0.970 | 0.927 | 0.714 | historical policy (abstain -> Top-1) | – | – | – |
| Toronto3D | pilot_natural | GPT non-abstained & GT in Top-2 | 67 | 67 | 0.156 | 0.612 | 0.975 | 0.955 | 1.000 | 0.960 | 0.836 | answered only | -13.930 | -23.881 | -4.975 |
| Toronto3D | prompt_development | all samples | 30 | 30 | 0.074 | 0.500 | 0.789 | 0.733 | 0.833 | 0.789 | 0.533 | historical policy (abstain -> Top-1) | – | – | – |
| Toronto3D | prompt_development | GPT non-abstained | 17 | 17 | 0.094 | 0.529 | 0.784 | 0.706 | 0.882 | 0.784 | 0.588 | answered only | -19.608 | -39.216 | -1.961 |
| Toronto3D | prompt_development | GPT abstained | 13 | 13 | 0.049 | 0.462 | 0.795 | 0.769 | 0.846 | 0.795 | – | N/A (no decision) | – | – | – |
| Toronto3D | prompt_development | GPT high strength (>= 0.8) | 16 | 16 | 0.095 | 0.562 | 0.833 | 0.750 | 0.938 | 0.833 | 0.625 | answered only | -20.833 | -41.667 | -2.083 |
| Toronto3D | prompt_development | GPT low strength (< 0.8) | 1 | 1 | 0.082 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | answered only | 0.000 | 0.000 | 0.000 |
| Toronto3D | prompt_development | ground truth within Top-2 | 26 | 26 | 0.080 | 0.577 | 0.910 | 0.846 | 0.962 | 0.910 | 0.615 | historical policy (abstain -> Top-1) | – | – | – |
| Toronto3D | prompt_development | GPT non-abstained & GT in Top-2 | 15 | 15 | 0.101 | 0.600 | 0.889 | 0.800 | 1.000 | 0.889 | 0.667 | answered only | -22.222 | -44.444 | -2.222 |
