# Teacher soft-score quality (Stage 06C)

> **EXPLORATORY, POST-HOC ANALYSIS** of the 497 real Stage 06 GPT-6.1 Terra responses. The historical Stage 06 decision (teacher REJECTED on both datasets, criterion 4) is unchanged. No API call, no training, no held-out data; additional API cost USD 0.00.

`switch_score` is a **self-reported number, not a model logit**. Nothing is fitted on the pilot (no calibration model);
Brier/ECE are descriptive. The "no-fit average" simply averages the teacher score and the E2 probability.

## Distribution
| dataset | group | n | min | q25 | median | q75 | max | sd | distinct_values | most_common_share | saturated_share(<=0.05|>=0.95) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | all answered | 155 | 0.001 | 0.020 | 0.080 | 0.215 | 0.970 | 0.319 | 39 | 0.123 | 0.465 |
| Paris-Lille-3D | target=SWITCH (GT=Top-2) | 27 | 0.030 | 0.745 | 0.820 | 0.930 | 0.970 | 0.309 | 21 | 0.111 | 0.185 |
| Paris-Lille-3D | target=KEEP (GT=Top-1) | 119 | 0.001 | 0.015 | 0.050 | 0.120 | 0.940 | 0.185 | 27 | 0.160 | 0.555 |
| Paris-Lille-3D | teacher correct | 134 | 0.001 | 0.020 | 0.060 | 0.177 | 0.970 | 0.301 | 37 | 0.142 | 0.522 |
| Paris-Lille-3D | teacher wrong | 21 | 0.030 | 0.160 | 0.220 | 0.840 | 0.940 | 0.355 | 17 | 0.095 | 0.095 |
| Toronto-3D | all answered | 122 | 0.001 | 0.120 | 0.200 | 0.850 | 0.990 | 0.371 | 41 | 0.090 | 0.197 |
| Toronto-3D | target=SWITCH (GT=Top-2) | 47 | 0.030 | 0.265 | 0.830 | 0.900 | 0.990 | 0.326 | 29 | 0.085 | 0.106 |
| Toronto-3D | target=KEEP (GT=Top-1) | 62 | 0.001 | 0.080 | 0.130 | 0.180 | 0.960 | 0.274 | 24 | 0.129 | 0.274 |
| Toronto-3D | teacher correct | 88 | 0.001 | 0.080 | 0.180 | 0.830 | 0.990 | 0.375 | 38 | 0.091 | 0.216 |
| Toronto-3D | teacher wrong | 34 | 0.030 | 0.160 | 0.220 | 0.877 | 0.980 | 0.365 | 19 | 0.176 | 0.147 |

## Within-group variation (what E2-Smooth cannot reproduce)
Groups = (dataset, directed pair, binary ground-truth target) among answered, GT-in-Top-2 anchors (all roles; the
training-target population). η² = share of score variance explained by group means = the part a group-mean (E2-Smooth
style) target would already provide.
| dataset | n | groups | groups_n>=3 | total_var | within_group_sd | eta2_group_means | within_group_sd_groups_n>=3 | share_zero_deviation |
|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | 146 | 60 | 23 | 0.100 | 0.141 | 0.802 | 0.155 | 0.185 |
| Toronto-3D | 109 | 51 | 14 | 0.139 | 0.205 | 0.697 | 0.241 | 0.220 |

Spearman correlation between the target-oriented within-group deviation and other quantities (positive = teacher more
confident in the true answer than its group mean):
| dataset | variable | spearman | p | n |
|---|---|---|---|---|
| Toronto-3D | |y - p_E2| (E2 error magnitude) | -0.065 | 0.502 | 109 |
| Toronto-3D | p_Top2 (backbone) | -0.036 | 0.711 | 109 |
| Toronto-3D | margin (backbone) | 0.068 | 0.483 | 109 |
| Toronto-3D | p_E2 mean | 0.081 | 0.403 | 109 |
| Paris-Lille-3D | |y - p_E2| (E2 error magnitude) | -0.164 | 0.048 | 146 |
| Paris-Lille-3D | p_Top2 (backbone) | -0.335 | 0.000 | 146 |
| Paris-Lille-3D | margin (backbone) | 0.328 | 0.000 | 146 |
| Paris-Lille-3D | p_E2 mean | -0.147 | 0.076 | 146 |

## Teacher score vs E2 / backbone on the same anchors (answered, GT in Top-2)
| dataset | role | n | n_switch | AUROC_teacher | AUROC_E2_mean | AUROC_p_top2 | AUROC_no_fit_average(teacher,E2) | spearman_teacher_vs_E2_mean | spearman_teacher_vs_p_top2 | Brier_teacher | Brier_E2_mean | ECE5_teacher | ECE5_E2_mean | n_E2_uncertain(|p-0.5|<0.3) | AUROC_teacher_E2_uncertain | AUROC_E2_E2_uncertain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | pilot_label_balanced | 26 | 13 | 0.917 | 1.000 | 0.917 | 1.000 | 0.705 | 0.780 | 0.131 | 0.040 | 0.114 | 0.056 | 6 | 0.875 | 1.000 |
| Paris-Lille-3D | pilot_natural | 106 | 13 | 0.976 | 1.000 | 0.905 | 0.999 | 0.577 | 0.693 | 0.042 | 0.010 | 0.056 | 0.023 | 8 | 0.833 | 1.000 |
| Paris-Lille-3D | prompt_development | 14 | 1 | 0.846 | 1.000 | 0.846 | 1.000 | 0.567 | 0.652 | 0.164 | 0.002 | 0.230 | 0.023 | 0 | – | – |
| Toronto-3D | pilot_label_balanced | 27 | 15 | 0.869 | 1.000 | 0.767 | 1.000 | 0.509 | 0.236 | 0.153 | 0.018 | 0.155 | 0.059 | 3 | 1.000 | 1.000 |
| Toronto-3D | pilot_natural | 67 | 26 | 0.872 | 0.999 | 0.850 | 0.990 | 0.647 | 0.630 | 0.135 | 0.016 | 0.086 | 0.032 | 5 | 0.333 | 0.833 |
| Toronto-3D | prompt_development | 15 | 6 | 0.667 | 1.000 | 0.537 | 0.963 | 0.244 | 0.452 | 0.282 | 0.064 | 0.238 | 0.143 | 4 | – | – |

## Reading
* Scores are diverse (41 / 39 distinct values) and
  only partly saturated, so they are not a hard label in disguise.
* Group means explain η² = 0.70 (Toronto-3D) / 0.80 (Paris-Lille-3D) of the score variance;
  the remaining within-group SD is 0.205 / 0.141.
* That residual is **not** related to where E2 errs: Spearman vs |y − p_E2| = -0.065 (Toronto-3D,
  p = 0.50) and -0.164 (Paris-Lille-3D,
  p = 0.048); on Paris-Lille-3D it mostly tracks the backbone's own margin
  (ρ = 0.33), i.e. information the student already has.
* Teacher scores correlate with E2 (ρ ≈ 0.65 /
  0.58) and with p_Top2; in-sample E2 separates the targets almost perfectly,
  so the AUROC comparison is uninformative about out-of-sample value.
* Conclusion: beyond a pair/target-level smoothing, the scores carry no measurable sample-specific signal **about E2's
  errors** on this pilot (exploratory; the pilot is small and E2 is in-sample).

Figures: `figures/F07_teacher_score_distribution`, `figures/F08_teacher_vs_E2_score`.
