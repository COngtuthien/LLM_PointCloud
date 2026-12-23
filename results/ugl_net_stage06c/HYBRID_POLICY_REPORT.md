# Exploratory hybrid policies (Stage 06C)

> **EXPLORATORY, POST-HOC ANALYSIS** of the 497 real Stage 06 GPT-6.1 Terra responses. The historical Stage 06 decision (teacher REJECTED on both datasets, criterion 4) is unchanged. No API call, no training, no held-out data; additional API cost USD 0.00.

**None of these policies is validated.** Thresholds were fixed in `configs/ugl_net/stage06c.yaml` before computing, are
evaluated on the same historical anchors, and the best historical threshold must not be presented as a policy. Hybrid-0
is a diagnostic, not an E3 architecture (it needs a GPT call per anchor at inference). E2 is in-sample on these anchors
(see `MATCHED_SUBSET_REPORT.md`), which biases every comparison in E2's favour. Values: 3-seed mean (range over seeds in
`accuracy_min/max`; per-seed rows in `tables/P04_P05_policies_per_seed.csv`).

* Hybrid-0: GPT decision if GPT answered, else E2.
* Hybrid-1: GPT if strength = max(s, 1−s) ≥ t, else E2.
* Hybrid-2: Hybrid-1 restricted to anchors where GPT disagrees with E2 (accuracy identical to Hybrid-1 by construction;
  only the usage rate differs).
* Hybrid-3: Hybrid-2 and |p_E2 − 0.5| < band.

## Reference and E2-fallback policies — natural population
| dataset | policy | threshold | band | teacher_usage_rate | overrides_of_E2 | accuracy | accuracy_min | accuracy_max | beneficial_overrides | harmful_overrides | net_vs_E2 | net_corrected_vs_E0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | E0 (Top-1) | – | – | – | – | 0.737 | 0.737 | 0.737 | – | – | – | 0.000 |
| Paris-Lille-3D | historical teacher (abstain -> Top-1) | – | – | – | – | 0.784 | 0.784 | 0.784 | – | – | – | 8.000 |
| Paris-Lille-3D | probability-only, matched count | – | – | – | – | 0.719 | 0.719 | 0.719 | – | – | – | -3.000 |
| Paris-Lille-3D | E2 conditional | – | – | 0.000 | 0.000 | 0.878 | 0.856 | 0.892 | 0.000 | 0.000 | 0.000 | 23.667 |
| Paris-Lille-3D | Hybrid-0: E2 fallback | – | – | 0.677 | 8.333 | 0.858 | 0.844 | 0.868 | 1.667 | 5.000 | -3.333 | 20.333 |
| Paris-Lille-3D | E2 5 % gate (deployment convention) | – | – | – | – | 0.878 | 0.856 | 0.892 | – | – | – | 23.667 |
| Toronto-3D | E0 (Top-1) | – | – | – | – | 0.471 | 0.471 | 0.471 | – | – | – | 0.000 |
| Toronto-3D | historical teacher (abstain -> Top-1) | – | – | – | – | 0.559 | 0.559 | 0.559 | – | – | – | 15.000 |
| Toronto-3D | probability-only, matched count | – | – | – | – | 0.476 | 0.476 | 0.476 | – | – | – | 1.000 |
| Toronto-3D | E2 conditional | – | – | 0.000 | 0.000 | 0.743 | 0.729 | 0.759 | 0.000 | 0.000 | 0.000 | 46.333 |
| Toronto-3D | Hybrid-0: E2 fallback | – | – | 0.459 | 14.667 | 0.688 | 0.676 | 0.694 | 1.333 | 10.667 | -9.333 | 37.000 |
| Toronto-3D | E2 5 % gate (deployment convention) | – | – | – | – | 0.725 | 0.712 | 0.741 | – | – | – | 43.333 |

## Strength / disagreement / E2-margin policies — natural population
| dataset | policy | threshold | band | teacher_usage_rate | overrides_of_E2 | accuracy | accuracy_min | accuracy_max | beneficial_overrides | harmful_overrides | net_vs_E2 | net_corrected_vs_E0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | Hybrid-1: strength >= t | 0.600 | – | 0.677 | 8.333 | 0.858 | 0.844 | 0.868 | 1.667 | 5.000 | -3.333 | 20.333 |
| Paris-Lille-3D | Hybrid-2: disagree & strength >= t | 0.600 | – | 0.050 | 8.333 | 0.858 | 0.844 | 0.868 | 1.667 | 5.000 | -3.333 | 20.333 |
| Paris-Lille-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.600 | 0.100 | 0.008 | 1.333 | 0.878 | 0.856 | 0.898 | 0.667 | 0.667 | 0.000 | 23.667 |
| Paris-Lille-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.600 | 0.200 | 0.010 | 1.667 | 0.880 | 0.862 | 0.898 | 1.000 | 0.667 | 0.333 | 24.000 |
| Paris-Lille-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.600 | 0.300 | 0.014 | 2.333 | 0.880 | 0.868 | 0.898 | 1.333 | 1.000 | 0.333 | 24.000 |
| Paris-Lille-3D | Hybrid-1: strength >= t | 0.700 | – | 0.677 | 8.333 | 0.858 | 0.844 | 0.868 | 1.667 | 5.000 | -3.333 | 20.333 |
| Paris-Lille-3D | Hybrid-2: disagree & strength >= t | 0.700 | – | 0.050 | 8.333 | 0.858 | 0.844 | 0.868 | 1.667 | 5.000 | -3.333 | 20.333 |
| Paris-Lille-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.700 | 0.100 | 0.008 | 1.333 | 0.878 | 0.856 | 0.898 | 0.667 | 0.667 | 0.000 | 23.667 |
| Paris-Lille-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.700 | 0.200 | 0.010 | 1.667 | 0.880 | 0.862 | 0.898 | 1.000 | 0.667 | 0.333 | 24.000 |
| Paris-Lille-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.700 | 0.300 | 0.014 | 2.333 | 0.880 | 0.868 | 0.898 | 1.333 | 1.000 | 0.333 | 24.000 |
| Paris-Lille-3D | Hybrid-1: strength >= t | 0.800 | – | 0.599 | 5.000 | 0.866 | 0.850 | 0.874 | 1.000 | 3.000 | -2.000 | 21.667 |
| Paris-Lille-3D | Hybrid-2: disagree & strength >= t | 0.800 | – | 0.030 | 5.000 | 0.866 | 0.850 | 0.874 | 1.000 | 3.000 | -2.000 | 21.667 |
| Paris-Lille-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.800 | 0.100 | 0.004 | 0.667 | 0.878 | 0.856 | 0.892 | 0.333 | 0.333 | 0.000 | 23.667 |
| Paris-Lille-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.800 | 0.200 | 0.004 | 0.667 | 0.878 | 0.856 | 0.892 | 0.333 | 0.333 | 0.000 | 23.667 |
| Paris-Lille-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.800 | 0.300 | 0.008 | 1.333 | 0.878 | 0.862 | 0.892 | 0.667 | 0.667 | 0.000 | 23.667 |
| Paris-Lille-3D | Hybrid-1: strength >= t | 0.900 | – | 0.407 | 1.000 | 0.872 | 0.850 | 0.886 | 0.000 | 1.000 | -1.000 | 22.667 |
| Paris-Lille-3D | Hybrid-2: disagree & strength >= t | 0.900 | – | 0.006 | 1.000 | 0.872 | 0.850 | 0.886 | 0.000 | 1.000 | -1.000 | 22.667 |
| Paris-Lille-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.900 | 0.100 | 0.000 | 0.000 | 0.878 | 0.856 | 0.892 | 0.000 | 0.000 | 0.000 | 23.667 |
| Paris-Lille-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.900 | 0.200 | 0.000 | 0.000 | 0.878 | 0.856 | 0.892 | 0.000 | 0.000 | 0.000 | 23.667 |
| Paris-Lille-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.900 | 0.300 | 0.000 | 0.000 | 0.878 | 0.856 | 0.892 | 0.000 | 0.000 | 0.000 | 23.667 |
| Paris-Lille-3D | Hybrid-1: strength >= t | 0.950 | – | 0.335 | 0.000 | 0.878 | 0.856 | 0.892 | 0.000 | 0.000 | 0.000 | 23.667 |
| Paris-Lille-3D | Hybrid-2: disagree & strength >= t | 0.950 | – | 0.000 | 0.000 | 0.878 | 0.856 | 0.892 | 0.000 | 0.000 | 0.000 | 23.667 |
| Paris-Lille-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.950 | 0.100 | 0.000 | 0.000 | 0.878 | 0.856 | 0.892 | 0.000 | 0.000 | 0.000 | 23.667 |
| Paris-Lille-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.950 | 0.200 | 0.000 | 0.000 | 0.878 | 0.856 | 0.892 | 0.000 | 0.000 | 0.000 | 23.667 |
| Paris-Lille-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.950 | 0.300 | 0.000 | 0.000 | 0.878 | 0.856 | 0.892 | 0.000 | 0.000 | 0.000 | 23.667 |
| Toronto-3D | Hybrid-1: strength >= t | 0.600 | – | 0.459 | 14.667 | 0.688 | 0.676 | 0.694 | 1.333 | 10.667 | -9.333 | 37.000 |
| Toronto-3D | Hybrid-2: disagree & strength >= t | 0.600 | – | 0.086 | 14.667 | 0.688 | 0.676 | 0.694 | 1.333 | 10.667 | -9.333 | 37.000 |
| Toronto-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.600 | 0.100 | 0.006 | 1.000 | 0.741 | 0.729 | 0.753 | 0.333 | 0.667 | -0.333 | 46.000 |
| Toronto-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.600 | 0.200 | 0.010 | 1.667 | 0.741 | 0.724 | 0.753 | 0.667 | 1.000 | -0.333 | 46.000 |
| Toronto-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.600 | 0.300 | 0.014 | 2.333 | 0.741 | 0.729 | 0.753 | 1.000 | 1.333 | -0.333 | 46.000 |
| Toronto-3D | Hybrid-1: strength >= t | 0.700 | – | 0.459 | 14.667 | 0.688 | 0.676 | 0.694 | 1.333 | 10.667 | -9.333 | 37.000 |
| Toronto-3D | Hybrid-2: disagree & strength >= t | 0.700 | – | 0.086 | 14.667 | 0.688 | 0.676 | 0.694 | 1.333 | 10.667 | -9.333 | 37.000 |
| Toronto-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.700 | 0.100 | 0.006 | 1.000 | 0.741 | 0.729 | 0.753 | 0.333 | 0.667 | -0.333 | 46.000 |
| Toronto-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.700 | 0.200 | 0.010 | 1.667 | 0.741 | 0.724 | 0.753 | 0.667 | 1.000 | -0.333 | 46.000 |
| Toronto-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.700 | 0.300 | 0.014 | 2.333 | 0.741 | 0.729 | 0.753 | 1.000 | 1.333 | -0.333 | 46.000 |
| Toronto-3D | Hybrid-1: strength >= t | 0.800 | – | 0.406 | 11.667 | 0.700 | 0.688 | 0.706 | 1.333 | 8.667 | -7.333 | 39.000 |
| Toronto-3D | Hybrid-2: disagree & strength >= t | 0.800 | – | 0.069 | 11.667 | 0.700 | 0.688 | 0.706 | 1.333 | 8.667 | -7.333 | 39.000 |
| Toronto-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.800 | 0.100 | 0.006 | 1.000 | 0.741 | 0.729 | 0.753 | 0.333 | 0.667 | -0.333 | 46.000 |
| Toronto-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.800 | 0.200 | 0.010 | 1.667 | 0.741 | 0.724 | 0.753 | 0.667 | 1.000 | -0.333 | 46.000 |
| Toronto-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.800 | 0.300 | 0.014 | 2.333 | 0.741 | 0.729 | 0.753 | 1.000 | 1.333 | -0.333 | 46.000 |
| Toronto-3D | Hybrid-1: strength >= t | 0.900 | – | 0.182 | 2.667 | 0.727 | 0.718 | 0.741 | 0.000 | 2.667 | -2.667 | 43.667 |
| Toronto-3D | Hybrid-2: disagree & strength >= t | 0.900 | – | 0.016 | 2.667 | 0.727 | 0.718 | 0.741 | 0.000 | 2.667 | -2.667 | 43.667 |
| Toronto-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.900 | 0.100 | 0.004 | 0.667 | 0.739 | 0.729 | 0.753 | 0.000 | 0.667 | -0.667 | 45.667 |
| Toronto-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.900 | 0.200 | 0.004 | 0.667 | 0.739 | 0.729 | 0.753 | 0.000 | 0.667 | -0.667 | 45.667 |
| Toronto-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.900 | 0.300 | 0.004 | 0.667 | 0.739 | 0.729 | 0.753 | 0.000 | 0.667 | -0.667 | 45.667 |
| Toronto-3D | Hybrid-1: strength >= t | 0.950 | – | 0.088 | 1.000 | 0.737 | 0.724 | 0.753 | 0.000 | 1.000 | -1.000 | 45.333 |
| Toronto-3D | Hybrid-2: disagree & strength >= t | 0.950 | – | 0.006 | 1.000 | 0.737 | 0.724 | 0.753 | 0.000 | 1.000 | -1.000 | 45.333 |
| Toronto-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.950 | 0.100 | 0.000 | 0.000 | 0.743 | 0.729 | 0.759 | 0.000 | 0.000 | 0.000 | 46.333 |
| Toronto-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.950 | 0.200 | 0.000 | 0.000 | 0.743 | 0.729 | 0.759 | 0.000 | 0.000 | 0.000 | 46.333 |
| Toronto-3D | Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band | 0.950 | 0.300 | 0.000 | 0.000 | 0.743 | 0.729 | 0.759 | 0.000 | 0.000 | 0.000 | 46.333 |

## Reading
* Replacing the historical abstention fallback (E0) by E2 raises the GPT policy from 55.9 % to
  68.8 % (Toronto-3D) and from 78.4 % to 85.8 % (Paris-Lille-3D), but Hybrid-0 stays **below**
  E2 alone (74.3 % / 87.8 %): beneficial vs harmful overrides 1.33 vs
  10.67 and 1.67 vs 5.00.
* Raising the strength threshold reduces harm only by reducing usage; it never produces a clearly positive net. The
  largest net over all 5 × policy variants is 0.00 anchors (Toronto-3D) and
  0.33 (Paris-Lille-3D) — fractions of one anchor, i.e. noise, and selected post hoc.
* High-strength GPT decisions are not more complementary: they mostly agree with E2.

Figure: `figures/F04_hybrid_coverage_accuracy`.
