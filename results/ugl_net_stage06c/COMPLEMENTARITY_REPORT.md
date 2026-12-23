# Teacher / E2 complementarity (Stage 06C)

> **EXPLORATORY, POST-HOC ANALYSIS** of the 497 real Stage 06 GPT-6.1 Terra responses. The historical Stage 06 decision (teacher REJECTED on both datasets, criterion 4) is unchanged. No API call, no training, no held-out data; additional API cost USD 0.00.

## Definitions
Binary anchor task KEEP (Top-1) vs SWITCH (Top-2); correct = predicted class equals the voxel ground truth. E2 = Stage 05
E2 conditional decision (p > 0.5), per seed 42 / 123 / 2027; counts below are **3-seed means of integer counts (not
independent samples)**; per-seed and the diagnostic majority vote are in `tables/P02_complementarity_matrix.csv`.
Records are joined by `sample_id` (never by file order); 497/497 real responses joined (provenance: real provider ids,
real output tree; synthetic mock responses excluded by construction).

| category | definition |
|---|---|
| A | GPT answered & correct, E2 correct |
| B | GPT answered & correct, E2 wrong (**complementary correction**) |
| C | GPT answered & wrong, E2 correct (**harmful override**) |
| D | both wrong |
| E / F | GPT abstained; E2 correct / wrong |

Denominators: `B/answered`, `C/answered` use GPT-answered anchors; `B/all E2 errors` uses all E2 errors of the role
(answered or not); "already solved by E2" uses GPT SWITCH decisions that were correct.

## Results (3-seed mean counts)
| dataset | role | n | answered | A both right | B GPT right/E2 wrong | C GPT wrong/E2 right | D both wrong | E abstain/E2 right | F abstain/E2 wrong | B-C | B/answered | C/answered | B/all E2 errors | GPT switch-corrections already solved by E2 | answered with same decision as E2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | pilot_natural | 170 | 78 | 54.667 | 1.333 | 10.667 | 11.333 | 61.000 | 31.000 | -9.333 | 0.017 | 0.137 | 0.030 | 0.982 | 0.812 |
| Toronto-3D | pilot_label_balanced | 50 | 27 | 21.333 | 0.667 | 5.000 | 0.000 | 20.667 | 2.333 | -4.333 | 0.025 | 0.185 | 0.250 | 0.967 | 0.790 |
| Toronto-3D | prompt_development | 30 | 17 | 9.667 | 0.333 | 3.667 | 3.333 | 10.333 | 2.667 | -3.333 | 0.020 | 0.216 | 0.042 | 1.000 | 0.706 |
| Paris-Lille-3D | pilot_natural | 167 | 113 | 99.333 | 1.667 | 5.000 | 7.000 | 42.333 | 11.667 | -3.333 | 0.015 | 0.044 | 0.078 | 0.939 | 0.926 |
| Paris-Lille-3D | pilot_label_balanced | 50 | 26 | 20.333 | 1.667 | 4.000 | 0.000 | 22.333 | 1.667 | -2.333 | 0.064 | 0.154 | 0.633 | 0.933 | 0.782 |
| Paris-Lille-3D | prompt_development | 30 | 16 | 11.000 | 0.000 | 3.000 | 2.000 | 12.000 | 2.000 | -3.000 | 0.000 | 0.188 | 0.000 | – | 0.812 |

## Reading
* Natural population: GPT resolves **1.33** (Toronto-3D, seed range 0–3) and
  **1.67** (Paris-Lille-3D, range 1–3) E2 errors, and corrupts
  **10.67** / **5.00** E2 successes → net B−C = -9.33 / -3.33.
  C exceeds B in every dataset × role cell.
* Most E2 errors are not resolvable by any Top-1/Top-2 decision: on the natural pilot 37 of
  43.7 (Toronto-3D) and 15 of 20.3 (Paris-Lille-3D)
  E2 errors have the ground truth outside the Top-2.
* On answered anchors GPT makes the same KEEP/SWITCH decision as E2 in 81.2 % / 92.6 % of cases.

## Critical caveat — E2 is evaluated in-sample
All 497 anchors are training-split voxels **inside E2's own 10 % training pool** (verified voxel by voxel), so E2 was
trained on exactly these labels. E2's switch AUROC on the answered natural anchors is 0.999 /
1.000 (near-perfect memorisation). On validation gate voxels re-weighted to the same (pair × margin
quartile) mix, E2 reaches 52.4 % / 78.3 % instead of 74.3 % / 87.8 %; after
removing the population difference that E0 also shows, the in-sample inflation of E2's gain is **≈ 18.5 pp**
(Toronto-3D) and **≈ 5.6 pp** (Paris-Lille-3D). Category C (E2 right) is therefore inflated and B
deflated relative to a deployment setting. This is a property of the historical pilot design (and of the historical
criterion-4 comparison), not of GPT; the historical rejection is nevertheless kept as recorded. See
`MATCHED_SUBSET_REPORT.md` and `tables/P03b_E2_in_sample_vs_out_of_sample.csv`.

Figures: `figures/F01_teacher_E2_agreement`, `figures/F02_complementary_vs_harmful`.
