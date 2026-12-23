# Teacher-target eligibility and supervision density (Stage 06C)

> **EXPLORATORY, POST-HOC ANALYSIS** of the 497 real Stage 06 GPT-6.1 Terra responses. The historical Stage 06 decision (teacher REJECTED on both datasets, criterion 4) is unchanged. No API call, no training, no held-out data; additional API cost USD 0.00.

## Eligibility simulation (historical responses; NO cache is written)
Policy A = valid, answered, GT in Top-2, teacher correct (the E3-B0 acceptance filter; = correct responses).
Policy B = A and E2 (majority vote) wrong. Policy C = all B plus up to 2× A-with-E2-correct (random, label-free draw).
**All three use local ground truth (training-only filtering); B and C also use existing E2 decisions. None is a
deployable uncertainty selection.**
| dataset | role | policy | requests | eligible | yield_per_request | SWITCH_targets | KEEP_targets | pairs | cells | scenes | score_sd | score_distinct | top_pair_share | cost_per_eligible_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | pilot_label_balanced | A: valid, answered, GT in Top-2, teacher correct | 50 | 22 | 0.440 | 10 | 12 | 13 | 22 | 3 | 0.424 | 16 | 0.136 | 0.002 |
| Paris-Lille-3D | pilot_label_balanced | B: A and E2 (majority) wrong | 50 | 1 | 0.020 | 0 | 1 | 1 | 1 | 1 | – | 1 | 1.000 | 0.043 |
| Paris-Lille-3D | pilot_label_balanced | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 50 | 3 | 0.060 | 1 | 2 | 3 | 3 | 1 | 0.404 | 3 | 0.333 | 0.014 |
| Paris-Lille-3D | pilot_natural | A: valid, answered, GT in Top-2, teacher correct | 167 | 101 | 0.605 | 11 | 90 | 45 | 101 | 3 | 0.259 | 31 | 0.059 | 0.001 |
| Paris-Lille-3D | pilot_natural | B: A and E2 (majority) wrong | 167 | 1 | 0.006 | 1 | 0 | 1 | 1 | 1 | – | 1 | 1.000 | 0.142 |
| Paris-Lille-3D | pilot_natural | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 167 | 3 | 0.018 | 1 | 2 | 3 | 3 | 2 | 0.408 | 3 | 0.333 | 0.047 |
| Paris-Lille-3D | prompt_development | A: valid, answered, GT in Top-2, teacher correct | 30 | 11 | 0.367 | 0 | 11 | 11 | 11 | 3 | 0.041 | 7 | 0.091 | 0.002 |
| Paris-Lille-3D | prompt_development | B: A and E2 (majority) wrong | 30 | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 | – | 0 | – | – |
| Paris-Lille-3D | prompt_development | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 30 | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 | – | 0 | – | – |
| Toronto-3D | pilot_label_balanced | A: valid, answered, GT in Top-2, teacher correct | 50 | 22 | 0.440 | 10 | 12 | 14 | 22 | 3 | 0.374 | 16 | 0.136 | 0.002 |
| Toronto-3D | pilot_label_balanced | B: A and E2 (majority) wrong | 50 | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 | – | 0 | – | – |
| Toronto-3D | pilot_label_balanced | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 50 | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 | – | 0 | – | – |
| Toronto-3D | pilot_natural | A: valid, answered, GT in Top-2, teacher correct | 170 | 56 | 0.329 | 19 | 37 | 31 | 56 | 3 | 0.368 | 31 | 0.071 | 0.003 |
| Toronto-3D | pilot_natural | B: A and E2 (majority) wrong | 170 | 1 | 0.006 | 0 | 1 | 1 | 1 | 1 | – | 1 | 1.000 | 0.145 |
| Toronto-3D | pilot_natural | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 170 | 3 | 0.018 | 1 | 2 | 3 | 3 | 2 | 0.476 | 3 | 0.333 | 0.048 |
| Toronto-3D | prompt_development | A: valid, answered, GT in Top-2, teacher correct | 30 | 10 | 0.333 | 5 | 5 | 10 | 10 | 3 | 0.429 | 8 | 0.100 | 0.003 |
| Toronto-3D | prompt_development | B: A and E2 (majority) wrong | 30 | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 | – | 0 | – | – |
| Toronto-3D | prompt_development | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 30 | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 | – | 0 | – | – |
| Paris-Lille-3D | all roles | A: valid, answered, GT in Top-2, teacher correct | 247 | 134 | 0.543 | 21 | 113 | 47 | 134 | 3 | 0.301 | 37 | 0.075 | 0.002 |
| Paris-Lille-3D | all roles | B: A and E2 (majority) wrong | 247 | 2 | 0.008 | 1 | 1 | 2 | 2 | 1 | 0.516 | 2 | 0.500 | 0.105 |
| Paris-Lille-3D | all roles | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 247 | 6 | 0.024 | 1 | 5 | 6 | 6 | 3 | 0.274 | 5 | 0.167 | 0.035 |
| Toronto-3D | all roles | A: valid, answered, GT in Top-2, teacher correct | 250 | 88 | 0.352 | 34 | 54 | 33 | 88 | 3 | 0.375 | 38 | 0.091 | 0.002 |
| Toronto-3D | all roles | B: A and E2 (majority) wrong | 250 | 1 | 0.004 | 0 | 1 | 1 | 1 | 1 | – | 1 | 1.000 | 0.213 |
| Toronto-3D | all roles | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 250 | 3 | 0.012 | 1 | 2 | 3 | 3 | 2 | 0.446 | 3 | 0.333 | 0.071 |

Selection bias: Policy A keeps only anchors GPT answered correctly — easier, higher-margin anchors (see
`MATCHED_SUBSET_REPORT.md`) and on Paris-Lille-3D mostly KEEP targets (90 KEEP vs
11 SWITCH on the natural pilot). Policy B yields 1 / 1 targets per
170 / 167 natural requests.

## Supervision density
Measured with the real E2 sampler (`src/ugl_net/dataset.epoch_indices`, seed 42, epoch 1, 500 steps × 65,536 voxels)
over the actual E2 training pools; the hypothetical caches are the first N anchors of the frozen label-free generation
order. Analytic λ = N × 65,536 / pool.
| dataset | accepted_targets | E2_training_pool | fraction_of_pool | hits_per_step_analytic | hits_per_step_measured_mean | hits_per_step_measured_min | empty_KD_steps_measured | empty_KD_prob_analytic | unique_targets_seen_epoch1 | unique_share_epoch1 | SWITCH_hits_per_step_expected | exposures_per_target_50_epochs | KD_share_of_batch_samples | per_target_weight_vs_supervised_sample |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | 250 | 913244 | 0.000 | 17.940 | 18.004 | 8 | 0 | 0.000 | 250 | 1.000 | 6.087 | 1794.044 | 0.000 | 1092.024 |
| Toronto-3D | 500 | 913244 | 0.001 | 35.881 | 35.840 | 20 | 0 | 0.000 | 500 | 1.000 | 12.174 | 1794.044 | 0.001 | 548.571 |
| Toronto-3D | 1000 | 913244 | 0.001 | 71.762 | 71.516 | 46 | 0 | 0.000 | 1000 | 1.000 | 24.348 | 1794.044 | 0.001 | 274.915 |
| Toronto-3D | 1500 | 913244 | 0.002 | 107.643 | 107.844 | 81 | 0 | 0.000 | 1500 | 1.000 | 36.522 | 1794.044 | 0.002 | 182.308 |
| Toronto-3D | 3000 | 913244 | 0.003 | 215.285 | 215.390 | 176 | 0 | 0.000 | 3000 | 1.000 | 73.043 | 1794.044 | 0.003 | 91.280 |
| Paris-Lille-3D | 250 | 2286866 | 0.000 | 7.164 | 7.070 | 0 | 1 | 0.001 | 250 | 1.000 | 0.780 | 716.439 | 0.000 | 2780.877 |
| Paris-Lille-3D | 500 | 2286866 | 0.000 | 14.329 | 14.206 | 3 | 0 | 0.000 | 500 | 1.000 | 1.561 | 716.439 | 0.000 | 1383.979 |
| Paris-Lille-3D | 1000 | 2286866 | 0.000 | 28.658 | 28.594 | 13 | 0 | 0.000 | 1000 | 1.000 | 3.121 | 716.439 | 0.000 | 687.585 |
| Paris-Lille-3D | 1500 | 2286866 | 0.001 | 42.986 | 42.898 | 25 | 0 | 0.000 | 1500 | 1.000 | 4.682 | 716.439 | 0.001 | 458.315 |
| Paris-Lille-3D | 3000 | 2286866 | 0.001 | 85.973 | 85.724 | 66 | 0 | 0.000 | 3000 | 1.000 | 9.363 | 716.439 | 0.001 | 229.350 |

* The previous estimate is confirmed: N = 1,500 gives 107.8 (Toronto-3D) and
  42.9 (Paris-Lille-3D) KD hits per step (analytic 107.6 /
  43.0), i.e. 0.16 % / 0.07 % of the batch.
* Each target is revisited ~1794 (Toronto-3D) / ~716 (Paris-Lille-3D) times
  over 50 epochs; with w = 0.30 and a mean over hits, each KD target carries ~182× /
  ~458× the gradient weight of one supervised sample — a strong re-weighting of very few voxels.
* With the usable budget (scenario S2), Policy A would give ≈ 1299 targets but Policy B only
  ≈ 17 complementary targets in total (at historical, in-sample yields): far too few to
  change E3 in a measurable, attributable way. KD weighting is **not** increased to compensate.

Figures: `figures/F10_supervision_density`, `figures/F11_cost_per_useful_target`.
