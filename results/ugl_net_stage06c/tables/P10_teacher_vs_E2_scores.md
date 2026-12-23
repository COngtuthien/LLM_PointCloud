**P10_teacher_vs_E2_scores**

| dataset | role | n | n_switch | AUROC_teacher | AUROC_E2_mean | AUROC_p_top2 | AUROC_no_fit_average(teacher,E2) | AUROC_E2_seed42 | AUROC_E2_seed123 | AUROC_E2_seed2027 | spearman_teacher_vs_E2_mean | spearman_teacher_vs_p_top2 | spearman_teacher_vs_margin | Brier_teacher | Brier_E2_mean | ECE5_teacher | ECE5_E2_mean | n_E2_uncertain(|p-0.5|<0.3) | AUROC_teacher_E2_uncertain | AUROC_E2_E2_uncertain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ParisLille3D | pilot_label_balanced | 26 | 13 | 0.917 | 1.000 | 0.917 | 1.000 | 0.970 | 0.953 | 1.000 | 0.705 | 0.780 | -0.731 | 0.131 | 0.040 | 0.114 | 0.056 | 6 | 0.875 | 1.000 |
| ParisLille3D | pilot_natural | 106 | 13 | 0.976 | 1.000 | 0.905 | 0.999 | 0.995 | 0.993 | 1.000 | 0.577 | 0.693 | -0.688 | 0.042 | 0.010 | 0.056 | 0.023 | 8 | 0.833 | 1.000 |
| ParisLille3D | prompt_development | 14 | 1 | 0.846 | 1.000 | 0.846 | 1.000 | 1.000 | 1.000 | 1.000 | 0.567 | 0.652 | -0.711 | 0.164 | 0.002 | 0.230 | 0.023 | 0 | – | – |
| Toronto3D | pilot_label_balanced | 27 | 15 | 0.869 | 1.000 | 0.767 | 1.000 | 1.000 | 0.994 | 1.000 | 0.509 | 0.236 | -0.213 | 0.153 | 0.018 | 0.155 | 0.059 | 3 | 1.000 | 1.000 |
| Toronto3D | pilot_natural | 67 | 26 | 0.872 | 0.999 | 0.850 | 0.990 | 0.997 | 0.996 | 1.000 | 0.647 | 0.630 | -0.562 | 0.135 | 0.016 | 0.086 | 0.032 | 5 | 0.333 | 0.833 |
| Toronto3D | prompt_development | 15 | 6 | 0.667 | 1.000 | 0.537 | 0.963 | 1.000 | 1.000 | 1.000 | 0.244 | 0.452 | -0.652 | 0.282 | 0.064 | 0.238 | 0.143 | 4 | – | – |
