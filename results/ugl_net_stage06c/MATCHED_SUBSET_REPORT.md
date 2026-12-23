# Matched-subset comparison (Stage 06C)

> **EXPLORATORY, POST-HOC ANALYSIS** of the 497 real Stage 06 GPT-6.1 Terra responses. The historical Stage 06 decision (teacher REJECTED on both datasets, criterion 4) is unchanged. No API call, no training, no held-out data; additional API cost USD 0.00.

Every row compares methods on **the same anchors**. GPT accuracy on "all samples" is the historical policy (abstain →
Top-1); on answered subsets it is the conditional accuracy and must **not** be read as overall pilot accuracy. Paired
GPT−E2 differences use a spatial-cell bootstrap (2,000 reps, 5 m cells; the pilot has exactly one anchor per cell, so the
cell bootstrap equals an anchor bootstrap). Populations are reported separately and never pooled.

## Natural population (primary)
| dataset | role | population | n | mean_margin | E0_acc | E2_acc_mean | E2_acc_min | E2_acc_max | GPT_acc | GPT_acc_note | GPT_minus_E2_pp | CI95_low_pp | CI95_high_pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | pilot_natural | all samples | 167 | 0.476 | 0.737 | 0.878 | 0.856 | 0.892 | 0.784 | historical policy (abstain -> Top-1) | – | – | – |
| Paris-Lille-3D | pilot_natural | GPT non-abstained | 113 | 0.616 | 0.823 | 0.923 | 0.912 | 0.929 | 0.894 | answered only | -2.950 | -7.382 | 0.885 |
| Paris-Lille-3D | pilot_natural | GPT abstained | 54 | 0.182 | 0.556 | 0.784 | 0.741 | 0.815 | – | N/A (no decision) | – | – | – |
| Paris-Lille-3D | pilot_natural | GPT high strength (>= 0.8) | 100 | 0.668 | 0.860 | 0.940 | 0.930 | 0.950 | 0.920 | answered only | -2.000 | -6.000 | 1.333 |
| Paris-Lille-3D | pilot_natural | GPT low strength (< 0.8) | 13 | 0.214 | 0.538 | 0.795 | 0.769 | 0.846 | 0.692 | answered only | -10.256 | -33.333 | 10.256 |
| Paris-Lille-3D | pilot_natural | ground truth within Top-2 | 152 | 0.510 | 0.809 | 0.965 | 0.941 | 0.980 | 0.862 | historical policy (abstain -> Top-1) | – | – | – |
| Paris-Lille-3D | pilot_natural | GPT non-abstained & GT in Top-2 | 106 | 0.642 | 0.877 | 0.984 | 0.972 | 0.991 | 0.953 | answered only | -3.145 | -7.862 | 0.943 |
| Toronto-3D | pilot_natural | all samples | 170 | 0.102 | 0.471 | 0.743 | 0.729 | 0.759 | 0.559 | historical policy (abstain -> Top-1) | – | – | – |
| Toronto-3D | pilot_natural | GPT non-abstained | 78 | 0.145 | 0.526 | 0.838 | 0.821 | 0.859 | 0.718 | answered only | -11.966 | -20.513 | -4.274 |
| Toronto-3D | pilot_natural | GPT abstained | 92 | 0.066 | 0.424 | 0.663 | 0.641 | 0.674 | – | N/A (no decision) | – | – | – |
| Toronto-3D | pilot_natural | GPT high strength (>= 0.8) | 69 | 0.155 | 0.580 | 0.845 | 0.826 | 0.870 | 0.739 | answered only | -10.628 | -18.853 | -2.899 |
| Toronto-3D | pilot_natural | GPT low strength (< 0.8) | 9 | 0.069 | 0.111 | 0.778 | 0.778 | 0.778 | 0.556 | answered only | -22.222 | -55.556 | 0.000 |
| Toronto-3D | pilot_natural | ground truth within Top-2 | 133 | 0.112 | 0.602 | 0.950 | 0.932 | 0.970 | 0.714 | historical policy (abstain -> Top-1) | – | – | – |
| Toronto-3D | pilot_natural | GPT non-abstained & GT in Top-2 | 67 | 0.156 | 0.612 | 0.975 | 0.955 | 1.000 | 0.836 | answered only | -13.930 | -23.881 | -4.975 |

## Balanced and prompt-development populations (not representative)
| dataset | role | population | n | mean_margin | E0_acc | E2_acc_mean | E2_acc_min | E2_acc_max | GPT_acc | GPT_acc_note | GPT_minus_E2_pp | CI95_low_pp | CI95_high_pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | pilot_label_balanced | all samples | 50 | 0.232 | 0.500 | 0.933 | 0.900 | 0.980 | 0.680 | historical policy (abstain -> Top-1) | – | – | – |
| Paris-Lille-3D | pilot_label_balanced | GPT non-abstained | 26 | 0.352 | 0.500 | 0.936 | 0.923 | 0.962 | 0.846 | answered only | -8.974 | -26.923 | 5.128 |
| Paris-Lille-3D | pilot_label_balanced | GPT abstained | 24 | 0.102 | 0.500 | 0.931 | 0.875 | 1.000 | – | N/A (no decision) | – | – | – |
| Paris-Lille-3D | pilot_label_balanced | GPT high strength (>= 0.8) | 24 | 0.367 | 0.500 | 0.944 | 0.917 | 1.000 | 0.833 | answered only | -11.111 | -29.167 | 4.167 |
| Paris-Lille-3D | pilot_label_balanced | GPT low strength (< 0.8) | 2 | 0.165 | 0.500 | 0.833 | 0.500 | 1.000 | 1.000 | answered only | 16.667 | 0.000 | 33.333 |
| Paris-Lille-3D | pilot_label_balanced | ground truth within Top-2 | 50 | 0.232 | 0.500 | 0.933 | 0.900 | 0.980 | 0.680 | historical policy (abstain -> Top-1) | – | – | – |
| Paris-Lille-3D | pilot_label_balanced | GPT non-abstained & GT in Top-2 | 26 | 0.352 | 0.500 | 0.936 | 0.923 | 0.962 | 0.846 | answered only | -8.974 | -26.923 | 5.128 |
| Paris-Lille-3D | prompt_development | all samples | 30 | 0.386 | 0.733 | 0.867 | 0.867 | 0.867 | 0.667 | historical policy (abstain -> Top-1) | – | – | – |
| Paris-Lille-3D | prompt_development | GPT non-abstained | 16 | 0.591 | 0.812 | 0.875 | 0.875 | 0.875 | 0.688 | answered only | -18.750 | -37.500 | 0.000 |
| Paris-Lille-3D | prompt_development | GPT abstained | 14 | 0.151 | 0.643 | 0.857 | 0.857 | 0.857 | – | N/A (no decision) | – | – | – |
| Paris-Lille-3D | prompt_development | GPT high strength (>= 0.8) | 15 | 0.624 | 0.867 | 0.867 | 0.867 | 0.867 | 0.733 | answered only | -13.333 | -33.333 | 0.000 |
| Paris-Lille-3D | prompt_development | GPT low strength (< 0.8) | 1 | 0.096 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | answered only | -100.000 | -100.000 | -100.000 |
| Paris-Lille-3D | prompt_development | ground truth within Top-2 | 27 | 0.404 | 0.815 | 0.963 | 0.963 | 0.963 | 0.741 | historical policy (abstain -> Top-1) | – | – | – |
| Paris-Lille-3D | prompt_development | GPT non-abstained & GT in Top-2 | 14 | 0.652 | 0.929 | 1.000 | 1.000 | 1.000 | 0.786 | answered only | -21.429 | -42.857 | 0.000 |
| Toronto-3D | pilot_label_balanced | all samples | 50 | 0.080 | 0.500 | 0.940 | 0.900 | 1.000 | 0.700 | historical policy (abstain -> Top-1) | – | – | – |
| Toronto-3D | pilot_label_balanced | GPT non-abstained | 27 | 0.102 | 0.444 | 0.975 | 0.926 | 1.000 | 0.815 | answered only | -16.049 | -32.099 | -1.235 |
| Toronto-3D | pilot_label_balanced | GPT abstained | 23 | 0.054 | 0.565 | 0.899 | 0.783 | 1.000 | – | N/A (no decision) | – | – | – |
| Toronto-3D | pilot_label_balanced | GPT high strength (>= 0.8) | 22 | 0.086 | 0.455 | 0.985 | 0.955 | 1.000 | 0.818 | answered only | -16.667 | -34.848 | -1.515 |
| Toronto-3D | pilot_label_balanced | GPT low strength (< 0.8) | 5 | 0.175 | 0.400 | 0.933 | 0.800 | 1.000 | 0.800 | answered only | -13.333 | -60.000 | 20.000 |
| Toronto-3D | pilot_label_balanced | ground truth within Top-2 | 50 | 0.080 | 0.500 | 0.940 | 0.900 | 1.000 | 0.700 | historical policy (abstain -> Top-1) | – | – | – |
| Toronto-3D | pilot_label_balanced | GPT non-abstained & GT in Top-2 | 27 | 0.102 | 0.444 | 0.975 | 0.926 | 1.000 | 0.815 | answered only | -16.049 | -32.099 | -1.235 |
| Toronto-3D | prompt_development | all samples | 30 | 0.074 | 0.500 | 0.789 | 0.733 | 0.833 | 0.533 | historical policy (abstain -> Top-1) | – | – | – |
| Toronto-3D | prompt_development | GPT non-abstained | 17 | 0.094 | 0.529 | 0.784 | 0.706 | 0.882 | 0.588 | answered only | -19.608 | -39.216 | -1.961 |
| Toronto-3D | prompt_development | GPT abstained | 13 | 0.049 | 0.462 | 0.795 | 0.769 | 0.846 | – | N/A (no decision) | – | – | – |
| Toronto-3D | prompt_development | GPT high strength (>= 0.8) | 16 | 0.095 | 0.562 | 0.833 | 0.750 | 0.938 | 0.625 | answered only | -20.833 | -41.667 | -2.083 |
| Toronto-3D | prompt_development | GPT low strength (< 0.8) | 1 | 0.082 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | answered only | 0.000 | 0.000 | 0.000 |
| Toronto-3D | prompt_development | ground truth within Top-2 | 26 | 0.080 | 0.577 | 0.910 | 0.846 | 0.962 | 0.615 | historical policy (abstain -> Top-1) | – | – | – |
| Toronto-3D | prompt_development | GPT non-abstained & GT in Top-2 | 15 | 0.101 | 0.600 | 0.889 | 0.800 | 1.000 | 0.667 | answered only | -22.222 | -44.444 | -2.222 |

## Does GPT answer easier anchors?
Yes. On the natural pilot GPT answered anchors have mean Top-1/Top-2 margin 0.145
vs 0.066 for abstained ones (Toronto-3D) and 0.616 vs
0.182 (Paris-Lille-3D); E0 is correct on 52.6 % / 82.3 % of answered anchors vs
42.4 % / 55.6 % of abstained ones. Conditional GPT accuracy therefore comes from an
easier sub-population and is compared here only with E2/E0 on the *same* anchors.

## Matched answered subset
GPT 71.8 % vs E2 83.8 % (Toronto-3D, n = 78; GPT−E2 =
-12.0 pp, 95 % CI [-20.5, -4.3]) and GPT 89.4 % vs E2
92.3 % (Paris-Lille-3D, n = 113; -2.9 pp, CI [-7.4,
0.9]). GPT does **not** outperform in-sample E2 on the matched answered subset; on Paris-Lille-3D the
interval includes 0.

## In-sample vs out-of-sample E2 reference (descriptive)
E2/E0 accuracy on **validation** voxels of the scene-wise 10 % gate, re-weighted to the pilot's (directed pair × margin
quartile) distribution, against the in-sample pilot values. Different voxel populations: this quantifies the
measurement bias; it is **not** a GPT-vs-E2 comparison and supports no superiority claim.
| dataset | subset | n_pilot | GPT_acc_pilot (abstain -> Top-1) | E0_acc_pilot_in_sample | E0_acc_validation_reweighted | E2_acc_pilot_in_sample_mean | E2_acc_validation_reweighted_mean | GT_in_top2_pilot | GT_in_top2_validation_reweighted | natural_pilot_mass_covered |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | natural: all | 170 | 0.559 | 0.471 | 0.437 | 0.743 | 0.524 | 0.782 | 0.763 | 0.988 |
| Toronto-3D | natural: GPT answered | 78 | 0.718 | 0.526 | 0.440 | 0.838 | 0.516 | 0.859 | 0.715 | 0.987 |
| Toronto-3D | natural: GPT abstained | 92 | 0.424 | 0.424 | 0.435 | 0.663 | 0.531 | 0.717 | 0.803 | 0.989 |
| Paris-Lille-3D | natural: all | 167 | 0.784 | 0.737 | 0.697 | 0.878 | 0.783 | 0.910 | 0.941 | 0.982 |
| Paris-Lille-3D | natural: GPT answered | 113 | 0.894 | 0.823 | 0.777 | 0.923 | 0.825 | 0.938 | 0.958 | 0.991 |
| Paris-Lille-3D | natural: GPT abstained | 54 | 0.556 | 0.556 | 0.524 | 0.784 | 0.691 | 0.852 | 0.903 | 0.963 |

E2's advantage over E0 shrinks from 27.3 pp (pilot, in-sample) to
8.7 pp (validation re-weighted) on Toronto-3D and from
14.2 pp to 8.6 pp on Paris-Lille-3D.
The answered-subset re-weighting matches pair × margin only: GPT also selects on properties that this matching does not
capture (e.g. the Top-2 coverage differs), so those rows are weaker references.

Figure: `figures/F03_matched_subset_accuracy`.
