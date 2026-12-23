# Semantic evidence-code analysis (Stage 06C)

> **EXPLORATORY, POST-HOC ANALYSIS** of the 497 real Stage 06 GPT-6.1 Terra responses. The historical Stage 06 decision (teacher REJECTED on both datasets, criterion 4) is unchanged. No API call, no training, no held-out data; additional API cost USD 0.00.

Evidence codes are tags chosen by GPT from a fixed 11-code vocabulary. They are **not verified object attributes**, and an
unmentioned code is never treated as a negative label. No new attributes were requested.

## Frequency by outcome (share of responses mentioning the code)
| dataset | group | n | LOCAL_GEOMETRY | RELATIVE_HEIGHT | VERTICAL_STRUCTURE | PLANAR_SURFACE | ELONGATED_STRUCTURE | NEIGHBOR_SUPPORT | LOCAL_DENSITY | SPATIAL_CONTEXT | MODEL_CONFIDENCE | CONFLICTING_EVIDENCE | INSUFFICIENT_GEOMETRY |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | all responses | 247 | 0.405 | 0.749 | 0.166 | 0.372 | 0.032 | 0.741 | 0.024 | 0.182 | 0.243 | 0.377 | 0.061 |
| Paris-Lille-3D | answered | 155 | 0.400 | 0.735 | 0.213 | 0.426 | 0.045 | 0.910 | 0.039 | 0.200 | 0.355 | 0.045 | 0.000 |
| Paris-Lille-3D | abstained | 92 | 0.413 | 0.772 | 0.087 | 0.283 | 0.011 | 0.457 | 0.000 | 0.152 | 0.054 | 0.935 | 0.163 |
| Paris-Lille-3D | teacher correct | 134 | 0.381 | 0.739 | 0.224 | 0.396 | 0.052 | 0.948 | 0.045 | 0.194 | 0.410 | 0.030 | 0.000 |
| Paris-Lille-3D | teacher wrong | 21 | 0.524 | 0.714 | 0.143 | 0.619 | 0.000 | 0.667 | 0.000 | 0.238 | 0.000 | 0.143 | 0.000 |
| Paris-Lille-3D | B: teacher right, E2 wrong | 2 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | C: teacher wrong, E2 right | 12 | 0.583 | 0.833 | 0.000 | 0.583 | 0.000 | 0.500 | 0.000 | 0.250 | 0.000 | 0.167 | 0.000 |
| Toronto-3D | all responses | 250 | 0.360 | 0.692 | 0.224 | 0.368 | 0.160 | 0.616 | 0.056 | 0.072 | 0.020 | 0.464 | 0.160 |
| Toronto-3D | answered | 122 | 0.443 | 0.762 | 0.361 | 0.336 | 0.172 | 0.787 | 0.057 | 0.107 | 0.025 | 0.074 | 0.000 |
| Toronto-3D | abstained | 128 | 0.281 | 0.625 | 0.094 | 0.398 | 0.148 | 0.453 | 0.055 | 0.039 | 0.016 | 0.836 | 0.312 |
| Toronto-3D | teacher correct | 88 | 0.443 | 0.750 | 0.364 | 0.330 | 0.114 | 0.909 | 0.045 | 0.102 | 0.034 | 0.011 | 0.000 |
| Toronto-3D | teacher wrong | 34 | 0.441 | 0.794 | 0.353 | 0.353 | 0.324 | 0.471 | 0.088 | 0.118 | 0.000 | 0.235 | 0.000 |
| Toronto-3D | B: teacher right, E2 wrong | 1 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | C: teacher wrong, E2 right | 19 | 0.579 | 0.842 | 0.158 | 0.316 | 0.368 | 0.263 | 0.158 | 0.105 | 0.000 | 0.368 | 0.000 |

## Informativeness and restatement probes
AUROC of code presence for (i) teacher correctness among answered, (ii) complementary case B (E2 majority wrong), (iii)
abstention; `AUROC_feature->code` = how well the single payload feature the code would describe predicts whether the code
is mentioned (≥ 0.75 or ≤ 0.25 → restatement).
| dataset | code | mentions | share | n_correct | n_wrong | AUROC_code->teacher_correct | n_B | AUROC_code->B_complementary | AUROC_code->abstain | restatement_feature | AUROC_feature->code | restates_feature | varies_within_pair_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | LOCAL_GEOMETRY | 100 | 0.405 | 134 | 21 | 0.428 | 2 | 0.297 | 0.507 | – | – | – | 1.000 |
| Paris-Lille-3D | RELATIVE_HEIGHT | 185 | 0.749 | 134 | 21 | 0.512 | 2 | 0.634 | 0.518 | relative_height_m.above_local_min_k32 | 0.346 | False | 0.333 |
| Paris-Lille-3D | VERTICAL_STRUCTURE | 41 | 0.166 | 134 | 21 | 0.541 | 2 | 0.392 | 0.437 | k32.verticality | 0.750 | True | 0.667 |
| Paris-Lille-3D | PLANAR_SURFACE | 92 | 0.372 | 134 | 21 | 0.388 | 2 | 0.791 | 0.428 | k32.planarity | 0.840 | True | 1.000 |
| Paris-Lille-3D | ELONGATED_STRUCTURE | 8 | 0.032 | 134 | 21 | 0.526 | 2 | 0.477 | 0.483 | k32.linearity | 0.926 | True | 0.000 |
| Paris-Lille-3D | NEIGHBOR_SUPPORT | 183 | 0.741 | 134 | 21 | 0.641 | 2 | 0.546 | 0.273 | neighbour_candidate_support.agree_top1_k16 | 0.713 | False | 1.000 |
| Paris-Lille-3D | LOCAL_DENSITY | 6 | 0.024 | 134 | 21 | 0.522 | 2 | 0.480 | 0.481 | voxels_in_2m_column | 0.571 | False | 0.000 |
| Paris-Lille-3D | SPATIAL_CONTEXT | 45 | 0.182 | 134 | 21 | 0.478 | 2 | 0.399 | 0.476 | – | – | – | 0.667 |
| Paris-Lille-3D | MODEL_CONFIDENCE | 60 | 0.243 | 134 | 21 | 0.705 | 2 | 0.320 | 0.350 | margin_top1_minus_top2 | 0.921 | True | 1.000 |
| Paris-Lille-3D | CONFLICTING_EVIDENCE | 93 | 0.377 | 134 | 21 | 0.443 | 2 | 0.477 | 0.945 | – | – | – | 1.000 |
| Paris-Lille-3D | INSUFFICIENT_GEOMETRY | 15 | 0.061 | 134 | 21 | – | 2 | 0.500 | 0.582 | normalised_entropy | 0.692 | False | 0.667 |
| Toronto-3D | LOCAL_GEOMETRY | 90 | 0.360 | 88 | 34 | 0.501 | 1 | 0.781 | 0.419 | – | – | – | 1.000 |
| Toronto-3D | RELATIVE_HEIGHT | 173 | 0.692 | 88 | 34 | 0.478 | 1 | 0.116 | 0.431 | relative_height_m.above_local_min_k32 | 0.361 | False | 0.800 |
| Toronto-3D | VERTICAL_STRUCTURE | 56 | 0.224 | 88 | 34 | 0.505 | 1 | 0.822 | 0.367 | k32.verticality | 0.806 | True | 1.000 |
| Toronto-3D | PLANAR_SURFACE | 92 | 0.368 | 88 | 34 | 0.488 | 1 | 0.331 | 0.531 | k32.planarity | 0.902 | True | 1.000 |
| Toronto-3D | ELONGATED_STRUCTURE | 40 | 0.160 | 88 | 34 | 0.395 | 1 | 0.413 | 0.488 | k32.linearity | 0.914 | True | 0.800 |
| Toronto-3D | NEIGHBOR_SUPPORT | 154 | 0.616 | 88 | 34 | 0.719 | 1 | 0.103 | 0.333 | neighbour_candidate_support.agree_top1_k16 | 0.562 | False | 1.000 |
| Toronto-3D | LOCAL_DENSITY | 14 | 0.056 | 88 | 34 | 0.479 | 1 | 0.975 | 0.499 | voxels_in_2m_column | 0.251 | False | 0.400 |
| Toronto-3D | SPATIAL_CONTEXT | 18 | 0.072 | 88 | 34 | 0.492 | 1 | 0.446 | 0.466 | – | – | – | 0.800 |
| Toronto-3D | MODEL_CONFIDENCE | 5 | 0.020 | 88 | 34 | 0.517 | 1 | 0.488 | 0.496 | margin_top1_minus_top2 | 0.449 | False | 0.000 |
| Toronto-3D | CONFLICTING_EVIDENCE | 116 | 0.464 | 88 | 34 | 0.388 | 1 | 0.463 | 0.881 | – | – | – | 1.000 |
| Toronto-3D | INSUFFICIENT_GEOMETRY | 40 | 0.160 | 88 | 34 | – | 1 | 0.500 | 0.656 | normalised_entropy | 0.520 | False | 0.600 |

## Most frequent combinations
| dataset | codes | n | share | abstain_share | teacher_acc_answered |
|---|---|---|---|---|---|
| Paris-Lille-3D | NEIGHBOR_SUPPORT + PLANAR_SURFACE + RELATIVE_HEIGHT | 30 | 0.121 | 0.000 | 0.900 |
| Paris-Lille-3D | LOCAL_GEOMETRY + MODEL_CONFIDENCE + NEIGHBOR_SUPPORT + RELATIVE_HEIGHT | 19 | 0.077 | 0.000 | 1.000 |
| Paris-Lille-3D | CONFLICTING_EVIDENCE + LOCAL_GEOMETRY + RELATIVE_HEIGHT | 16 | 0.065 | 1.000 | – |
| Paris-Lille-3D | CONFLICTING_EVIDENCE + PLANAR_SURFACE + RELATIVE_HEIGHT | 13 | 0.053 | 0.846 | 0.500 |
| Paris-Lille-3D | LOCAL_GEOMETRY + NEIGHBOR_SUPPORT + RELATIVE_HEIGHT | 13 | 0.053 | 0.000 | 0.769 |
| Paris-Lille-3D | CONFLICTING_EVIDENCE + NEIGHBOR_SUPPORT + PLANAR_SURFACE + RELATIVE_HEIGHT | 10 | 0.040 | 1.000 | – |
| Paris-Lille-3D | MODEL_CONFIDENCE + NEIGHBOR_SUPPORT + PLANAR_SURFACE + RELATIVE_HEIGHT | 10 | 0.040 | 0.000 | 1.000 |
| Paris-Lille-3D | CONFLICTING_EVIDENCE + LOCAL_GEOMETRY + NEIGHBOR_SUPPORT + RELATIVE_HEIGHT | 9 | 0.036 | 1.000 | – |
| Paris-Lille-3D | (distinct combinations) | 65 | – | – | – |
| Toronto-3D | CONFLICTING_EVIDENCE + PLANAR_SURFACE + RELATIVE_HEIGHT | 23 | 0.092 | 0.739 | 0.167 |
| Toronto-3D | LOCAL_GEOMETRY + NEIGHBOR_SUPPORT + RELATIVE_HEIGHT | 22 | 0.088 | 0.000 | 0.909 |
| Toronto-3D | NEIGHBOR_SUPPORT + PLANAR_SURFACE + RELATIVE_HEIGHT | 19 | 0.076 | 0.000 | 0.895 |
| Toronto-3D | NEIGHBOR_SUPPORT + RELATIVE_HEIGHT + VERTICAL_STRUCTURE | 15 | 0.060 | 0.000 | 0.867 |
| Toronto-3D | CONFLICTING_EVIDENCE + LOCAL_GEOMETRY + RELATIVE_HEIGHT | 14 | 0.056 | 1.000 | – |
| Toronto-3D | INSUFFICIENT_GEOMETRY + PLANAR_SURFACE | 11 | 0.044 | 1.000 | – |
| Toronto-3D | CONFLICTING_EVIDENCE + NEIGHBOR_SUPPORT + PLANAR_SURFACE + RELATIVE_HEIGHT | 11 | 0.044 | 1.000 | – |
| Toronto-3D | CONFLICTING_EVIDENCE + LOCAL_GEOMETRY + NEIGHBOR_SUPPORT + RELATIVE_HEIGHT | 8 | 0.032 | 1.000 | – |
| Toronto-3D | (distinct combinations) | 75 | – | – | – |

## Diversity within ground-truth class
| dataset | ground_truth | n | distinct_code_sets | normalised_entropy | most_common_set | most_common_share |
|---|---|---|---|---|---|---|
| Paris-Lille-3D | Barrier | 21 | 17 | 0.905 | CONFLICTING_EVIDENCE + PLANAR_SURFACE + RELATIVE_HEIGHT | 0.143 |
| Paris-Lille-3D | Building | 64 | 35 | 0.800 | NEIGHBOR_SUPPORT + PLANAR_SURFACE + RELATIVE_HEIGHT | 0.094 |
| Paris-Lille-3D | Car | 23 | 16 | 0.839 | LOCAL_GEOMETRY + MODEL_CONFIDENCE + NEIGHBOR_SUPPORT + RELATIVE_HEIGHT | 0.174 |
| Paris-Lille-3D | Ground | 72 | 20 | 0.581 | NEIGHBOR_SUPPORT + PLANAR_SURFACE + RELATIVE_HEIGHT | 0.292 |
| Paris-Lille-3D | Natural | 38 | 20 | 0.727 | LOCAL_GEOMETRY + MODEL_CONFIDENCE + NEIGHBOR_SUPPORT + RELATIVE_HEIGHT | 0.211 |
| Paris-Lille-3D | Pole | 17 | 15 | 0.932 | ELONGATED_STRUCTURE + NEIGHBOR_SUPPORT + VERTICAL_STRUCTURE | 0.176 |
| Toronto-3D | Building | 86 | 45 | 0.796 | NEIGHBOR_SUPPORT + RELATIVE_HEIGHT + VERTICAL_STRUCTURE | 0.140 |
| Toronto-3D | Car | 13 | 9 | 0.818 | LOCAL_GEOMETRY + NEIGHBOR_SUPPORT + RELATIVE_HEIGHT | 0.231 |
| Toronto-3D | Natural | 60 | 32 | 0.753 | LOCAL_GEOMETRY + NEIGHBOR_SUPPORT + RELATIVE_HEIGHT | 0.183 |
| Toronto-3D | Pole | 14 | 11 | 0.873 | ELONGATED_STRUCTURE + NEIGHBOR_SUPPORT + VERTICAL_STRUCTURE | 0.214 |
| Toronto-3D | Road | 63 | 23 | 0.652 | NEIGHBOR_SUPPORT + PLANAR_SURFACE + RELATIVE_HEIGHT | 0.175 |
| Toronto-3D | Utility_line | 10 | 9 | 0.940 | ELONGATED_STRUCTURE + LOCAL_DENSITY + NEIGHBOR_SUPPORT + RELATIVE_HEIGHT | 0.200 |

## Classification of the existing codes
1. **Generic reasoning tags**: RELATIVE_HEIGHT and NEIGHBOR_SUPPORT appear in ~60–75 % of all responses; LOCAL_GEOMETRY
   is a catch-all.
2. **Restatements of numerical input features**: PLANAR_SURFACE, VERTICAL_STRUCTURE, ELONGATED_STRUCTURE (the k32
   eigen-features in the payload) and MODEL_CONFIDENCE (the margin) are predicted by their own payload feature with
   AUROC ≥ 0.75 on at least one dataset.
3. **Process / uncertainty tags**: CONFLICTING_EVIDENCE and INSUFFICIENT_GEOMETRY essentially encode the abstention
   decision (AUROC for abstention up to 0.94).
4. **Sample-specific signal**: codes with |AUROC−0.5| ≥ 0.15 for correctness with ≥ 10 wrong answers:
   Paris-Lille-3D MODEL_CONFIDENCE (0.71), Toronto-3D NEIGHBOR_SUPPORT (0.72). Complementary cases are far
   too rare (n_B = 2, 1) to estimate any association with B.
5. **Potentially useful auxiliary supervision**: none demonstrated. Codes per dataset passing the pre-declared C criterion:
   Toronto-3D 1, Paris-Lille-3D 0 (≥ 2 required).

The existing response semantics are too generic, partly restate the input, and are too sparse for complementary cases
to justify semantic-attribute distillation (E3-C) on current evidence.

Figure: `figures/F09_evidence_codes_by_outcome`.
