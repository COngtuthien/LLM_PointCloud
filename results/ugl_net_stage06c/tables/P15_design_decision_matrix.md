**P15_design_decision_matrix**

| strategy | observed_complementarity | evidence_quality | expected_cache_yield | interpretability | new_architecture | matched_controls | extra_api_cost | extra_training_runs | confound_risk | conference_suitability |
|---|---|---|---|---|---|---|---|---|---|---|
| E3-B0 (original soft KD) | Toronto-3D B-C=-9.3, Paris-Lille-3D B-C=-3.3 | GT-filtered targets repeat the training label; only the self-reported score magnitude is new | ~1/3 of requests (policy A) | clear with E2-Smooth control | no | E2-Smooth (exists) | ≤ usable budget | 12 | sparse targets get ~100-400x per-sample weight | negative/null result likely |
| E3-B+ (complementary selective KD) | Toronto-3D B-C=-9.3, Paris-Lille-3D B-C=-3.3 | B cases ~1-2 per 170 requests; C exceeds B on every dataset/role | <1 % of requests | selection confounded with hard-example re-weighting | no (weights) | same selection + weights with GT/smoothed targets | high per useful target | 12+ | high | not supported by data |
| E3-C (semantic attribute KD) | Toronto-3D B-C=-9.3, Paris-Lille-3D B-C=-3.3 | existing codes: see P11b (restatement / low specificity) | unknown; needs new prompt + pilot | needs rule-derived and generic-auxiliary controls | auxiliary head (removable) | rule-derived attributes; random-target auxiliary; no-aux | ≈2x per request | ≥18 | high | novel but unsupported by current evidence |
| No additional LLM experiment | Toronto-3D B-C=-9.3, Paris-Lille-3D B-C=-3.3 | - | - | - | no | - | 0 | 0 | - | report the negative teacher result + in-sample-bias finding |
