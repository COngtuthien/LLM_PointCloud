# E3 design recommendation (Stage 06C)

> **EXPLORATORY, POST-HOC ANALYSIS** of the 497 real Stage 06 GPT-6.1 Terra responses. The historical Stage 06 decision (teacher REJECTED on both datasets, criterion 4) is unchanged. No API call, no training, no held-out data; additional API cost USD 0.00.

**Primary recommendation: `RECOMMEND_ADDITIONAL_EVIDENCE_REQUIRED`** (mechanical output of the pre-declared rule:
`RECOMMEND_STOP_LLM_DIRECTION`; see below).

## Decision matrix
| strategy | observed_complementarity | evidence_quality | expected_cache_yield | interpretability | new_architecture | matched_controls | extra_api_cost | extra_training_runs | confound_risk | conference_suitability |
|---|---|---|---|---|---|---|---|---|---|---|
| E3-B0 (original soft KD) | Toronto-3D B-C=-9.3, Paris-Lille-3D B-C=-3.3 | GT-filtered targets repeat the training label; only the self-reported score magnitude is new | ~1/3 of requests (policy A) | clear with E2-Smooth control | no | E2-Smooth (exists) | ≤ usable budget | 12 | sparse targets get ~100-400x per-sample weight | negative/null result likely |
| E3-B+ (complementary selective KD) | Toronto-3D B-C=-9.3, Paris-Lille-3D B-C=-3.3 | B cases ~1-2 per 170 requests; C exceeds B on every dataset/role | <1 % of requests | selection confounded with hard-example re-weighting | no (weights) | same selection + weights with GT/smoothed targets | high per useful target | 12+ | high | not supported by data |
| E3-C (semantic attribute KD) | Toronto-3D B-C=-9.3, Paris-Lille-3D B-C=-3.3 | existing codes: see P11b (restatement / low specificity) | unknown; needs new prompt + pilot | needs rule-derived and generic-auxiliary controls | auxiliary head (removable) | rule-derived attributes; random-target auxiliary; no-aux | ≈2x per request | ≥18 | high | novel but unsupported by current evidence |
| No additional LLM experiment | Toronto-3D B-C=-9.3, Paris-Lille-3D B-C=-3.3 | - | - | - | no | - | 0 | 0 | - | report the negative teacher result + in-sample-bias finding |

## Rule application (configs/ugl_net/stage06c.yaml, written before any 06C number)
| dataset | net_B_minus_C | hybrid0_acc | E2_acc | hybrid0_minus_E2_pp | evidence_codes_with_signal | score_within_group_spearman_vs_E2_error | score_n | E2_in_sample_gap_raw_pp | E2_in_sample_inflation_pp | E2_advantage_over_hybrid0_pp | comparison_dominated_by_in_sample_bias |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | -9.333 | 0.688 | 0.743 | -5.490 | 1 | -0.065 | 109 | 21.886 | 18.549 | 5.490 | True |
| Paris-Lille-3D | -3.333 | 0.858 | 0.878 | -1.996 | 0 | -0.164 | 146 | 9.549 | 5.586 | 1.996 | True |

Flags: {"stop": true, "b_plus": false, "c": false, "original_b": false, "stop_inputs_dominated_by_in_sample_bias": true}.

The STOP branch is met literally (B−C ≤ 0 and Hybrid-0 ≤ E2 on both datasets). However, its inputs compare GPT with an
E2 that is evaluated **in-sample** on its own training voxels, and the estimated in-sample inflation of E2's gain exceeds
E2's advantage over Hybrid-0 on both datasets. The configuration explicitly routes cases "dominated by measurement bias"
to ADDITIONAL_EVIDENCE_REQUIRED. Numerical operationalisation of that clause: E2 in-sample inflation = (E2 - E0 on the pilot, in-sample) - (E2 - E0 on validation gate voxels re-weighted to the pilot pair x margin-quartile mix) > E2 advantage over Hybrid-0, on both datasets; fixed after the first exploratory pass (reported transparently, not pre-declared).

## What this means for each design
* **E3-B0 (original soft KD)** — not recommended now: the teacher scores' within-group residual is unrelated to E2's
  errors, and a GT-filtered cache mostly repeats training labels with a per-target re-weighting of
  ~182–458× (1,500-target cache).
* **E3-B+ (complementary selective KD)** — not supported: 1 / 1 complementary targets (policy B)
  per ~170 natural requests; C > B everywhere; ≈ 17 complementary targets for the whole usable budget at current
  yields. It would only become
  defensible if a fresh **out-of-sample** pilot shows B − C ≥ 3 and a Hybrid-0 gain over E2 and over a matched non-LLM
  override control (criteria in `FRESH_PILOT_PROTOCOL.md`). Its training control would have to use the same selection,
  weights, density and optimiser budget with non-LLM targets.
* **E3-C (semantic attributes)** — not justified: existing codes are generic or restate payload features; codes with
  signal per dataset Toronto-3D 1, Paris-Lille-3D 0 (≥ 2 required).
* **Stop vs defer** — the LLM-distillation direction is **deferred, not proven useless**: the only unresolved question
  is whether GPT complements E2 where E2 has *not* memorised the labels. No E3 / E2-Smooth training is warranted until
  that is answered.
