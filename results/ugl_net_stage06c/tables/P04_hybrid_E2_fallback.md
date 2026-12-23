**P04_hybrid_E2_fallback**

| dataset | role | policy | threshold | band | n | teacher_usage_rate | overrides_of_E2 | accuracy | beneficial_overrides | harmful_overrides | net_vs_E2 | I2C_vs_E0 | C2I_vs_E0 | net_corrected_vs_E0 | accuracy_min | accuracy_max | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ParisLille3D | pilot_label_balanced | E0 (Top-1) | – | – | 50.000 | – | – | 0.500 | – | – | – | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 | - |
| ParisLille3D | pilot_label_balanced | historical teacher (abstain -> Top-1) | – | – | 50.000 | – | – | 0.680 | – | – | – | 10.000 | 1.000 | 9.000 | 0.680 | 0.680 | - |
| ParisLille3D | pilot_label_balanced | probability-only, matched count | – | – | 50.000 | – | – | 0.600 | – | – | – | 8.000 | 3.000 | 5.000 | 0.600 | 0.600 | - |
| ParisLille3D | pilot_label_balanced | E2 conditional | – | – | 50.000 | 0.000 | 0.000 | 0.933 | 0.000 | 0.000 | 0.000 | 23.333 | 1.667 | 21.667 | 0.900 | 0.980 | 42,123,2027 |
| ParisLille3D | pilot_label_balanced | Hybrid-0: E2 fallback | – | – | 50.000 | 0.520 | 5.667 | 0.887 | 1.667 | 4.000 | -2.333 | 21.000 | 1.667 | 19.333 | 0.860 | 0.920 | 42,123,2027 |
| ParisLille3D | pilot_label_balanced | E2 5 % gate (deployment convention) | – | – | 50.000 | – | – | 0.933 | – | – | – | 23.333 | 1.667 | 21.667 | 0.900 | 0.980 | 42,123,2027 |
| ParisLille3D | pilot_natural | E0 (Top-1) | – | – | 167.000 | – | – | 0.737 | – | – | – | 0.000 | 0.000 | 0.000 | 0.737 | 0.737 | - |
| ParisLille3D | pilot_natural | historical teacher (abstain -> Top-1) | – | – | 167.000 | – | – | 0.784 | – | – | – | 11.000 | 3.000 | 8.000 | 0.784 | 0.784 | - |
| ParisLille3D | pilot_natural | probability-only, matched count | – | – | 167.000 | – | – | 0.719 | – | – | – | 7.000 | 10.000 | -3.000 | 0.719 | 0.719 | - |
| ParisLille3D | pilot_natural | E2 conditional | – | – | 167.000 | 0.000 | 0.000 | 0.878 | 0.000 | 0.000 | 0.000 | 27.000 | 3.333 | 23.667 | 0.856 | 0.892 | 42,123,2027 |
| ParisLille3D | pilot_natural | Hybrid-0: E2 fallback | – | – | 167.000 | 0.677 | 8.333 | 0.858 | 1.667 | 5.000 | -3.333 | 25.667 | 5.333 | 20.333 | 0.844 | 0.868 | 42,123,2027 |
| ParisLille3D | pilot_natural | E2 5 % gate (deployment convention) | – | – | 167.000 | – | – | 0.878 | – | – | – | 27.000 | 3.333 | 23.667 | 0.856 | 0.892 | 42,123,2027 |
| ParisLille3D | prompt_development | E0 (Top-1) | – | – | 30.000 | – | – | 0.733 | – | – | – | 0.000 | 0.000 | 0.000 | 0.733 | 0.733 | - |
| ParisLille3D | prompt_development | historical teacher (abstain -> Top-1) | – | – | 30.000 | – | – | 0.667 | – | – | – | 0.000 | 2.000 | -2.000 | 0.667 | 0.667 | - |
| ParisLille3D | prompt_development | probability-only, matched count | – | – | 30.000 | – | – | 0.667 | – | – | – | 0.000 | 2.000 | -2.000 | 0.667 | 0.667 | - |
| ParisLille3D | prompt_development | E2 conditional | – | – | 30.000 | 0.000 | 0.000 | 0.867 | 0.000 | 0.000 | 0.000 | 4.667 | 0.667 | 4.000 | 0.867 | 0.867 | 42,123,2027 |
| ParisLille3D | prompt_development | Hybrid-0: E2 fallback | – | – | 30.000 | 0.533 | 3.000 | 0.767 | 0.000 | 3.000 | -3.000 | 3.667 | 2.667 | 1.000 | 0.767 | 0.767 | 42,123,2027 |
| ParisLille3D | prompt_development | E2 5 % gate (deployment convention) | – | – | 30.000 | – | – | 0.867 | – | – | – | 4.667 | 0.667 | 4.000 | 0.867 | 0.867 | 42,123,2027 |
| Toronto3D | pilot_label_balanced | E0 (Top-1) | – | – | 50.000 | – | – | 0.500 | – | – | – | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 | - |
| Toronto3D | pilot_label_balanced | historical teacher (abstain -> Top-1) | – | – | 50.000 | – | – | 0.700 | – | – | – | 10.000 | 0.000 | 10.000 | 0.700 | 0.700 | - |
| Toronto3D | pilot_label_balanced | probability-only, matched count | – | – | 50.000 | – | – | 0.500 | – | – | – | 5.000 | 5.000 | 0.000 | 0.500 | 0.500 | - |
| Toronto3D | pilot_label_balanced | E2 conditional | – | – | 50.000 | 0.000 | 0.000 | 0.940 | 0.000 | 0.000 | 0.000 | 24.333 | 2.333 | 22.000 | 0.900 | 1.000 | 42,123,2027 |
| Toronto3D | pilot_label_balanced | Hybrid-0: E2 fallback | – | – | 50.000 | 0.540 | 5.667 | 0.853 | 0.667 | 5.000 | -4.333 | 19.667 | 2.000 | 17.667 | 0.800 | 0.900 | 42,123,2027 |
| Toronto3D | pilot_label_balanced | E2 5 % gate (deployment convention) | – | – | 50.000 | – | – | 0.947 | – | – | – | 24.333 | 2.000 | 22.333 | 0.900 | 1.000 | 42,123,2027 |
| Toronto3D | pilot_natural | E0 (Top-1) | – | – | 170.000 | – | – | 0.471 | – | – | – | 0.000 | 0.000 | 0.000 | 0.471 | 0.471 | - |
| Toronto3D | pilot_natural | historical teacher (abstain -> Top-1) | – | – | 170.000 | – | – | 0.559 | – | – | – | 19.000 | 4.000 | 15.000 | 0.559 | 0.559 | - |
| Toronto3D | pilot_natural | probability-only, matched count | – | – | 170.000 | – | – | 0.476 | – | – | – | 14.000 | 13.000 | 1.000 | 0.476 | 0.476 | - |
| Toronto3D | pilot_natural | E2 conditional | – | – | 170.000 | 0.000 | 0.000 | 0.743 | 0.000 | 0.000 | 0.000 | 51.000 | 4.667 | 46.333 | 0.729 | 0.759 | 42,123,2027 |
| Toronto3D | pilot_natural | Hybrid-0: E2 fallback | – | – | 170.000 | 0.459 | 14.667 | 0.688 | 1.333 | 10.667 | -9.333 | 44.333 | 7.333 | 37.000 | 0.676 | 0.694 | 42,123,2027 |
| Toronto3D | pilot_natural | E2 5 % gate (deployment convention) | – | – | 170.000 | – | – | 0.725 | – | – | – | 48.000 | 4.667 | 43.333 | 0.712 | 0.741 | 42,123,2027 |
| Toronto3D | prompt_development | E0 (Top-1) | – | – | 30.000 | – | – | 0.500 | – | – | – | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 | - |
| Toronto3D | prompt_development | historical teacher (abstain -> Top-1) | – | – | 30.000 | – | – | 0.533 | – | – | – | 5.000 | 4.000 | 1.000 | 0.533 | 0.533 | - |
| Toronto3D | prompt_development | probability-only, matched count | – | – | 30.000 | – | – | 0.500 | – | – | – | 5.000 | 5.000 | 0.000 | 0.500 | 0.500 | - |
| Toronto3D | prompt_development | E2 conditional | – | – | 30.000 | 0.000 | 0.000 | 0.789 | 0.000 | 0.000 | 0.000 | 11.000 | 2.333 | 8.667 | 0.733 | 0.833 | 42,123,2027 |
| Toronto3D | prompt_development | Hybrid-0: E2 fallback | – | – | 30.000 | 0.567 | 5.000 | 0.678 | 0.333 | 3.667 | -3.333 | 10.000 | 4.667 | 5.333 | 0.667 | 0.700 | 42,123,2027 |
| Toronto3D | prompt_development | E2 5 % gate (deployment convention) | – | – | 30.000 | – | – | 0.789 | – | – | – | 11.000 | 2.333 | 8.667 | 0.733 | 0.833 | 42,123,2027 |
