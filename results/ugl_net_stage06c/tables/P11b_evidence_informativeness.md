**P11b_evidence_informativeness**

| dataset | code | mentions | share | n_correct | n_wrong | AUROC_code->teacher_correct | n_B | AUROC_code->B_complementary | AUROC_code->abstain | varies_within_pair_share | restatement_feature | AUROC_feature->code | restates_feature |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ParisLille3D | LOCAL_GEOMETRY | 100 | 0.405 | 134 | 21 | 0.428 | 2 | 0.297 | 0.507 | 1.000 | – | – | – |
| ParisLille3D | RELATIVE_HEIGHT | 185 | 0.749 | 134 | 21 | 0.512 | 2 | 0.634 | 0.518 | 0.333 | relative_height_m.above_local_min_k32 | 0.346 | False |
| ParisLille3D | VERTICAL_STRUCTURE | 41 | 0.166 | 134 | 21 | 0.541 | 2 | 0.392 | 0.437 | 0.667 | k32.verticality | 0.750 | True |
| ParisLille3D | PLANAR_SURFACE | 92 | 0.372 | 134 | 21 | 0.388 | 2 | 0.791 | 0.428 | 1.000 | k32.planarity | 0.840 | True |
| ParisLille3D | ELONGATED_STRUCTURE | 8 | 0.032 | 134 | 21 | 0.526 | 2 | 0.477 | 0.483 | 0.000 | k32.linearity | 0.926 | True |
| ParisLille3D | NEIGHBOR_SUPPORT | 183 | 0.741 | 134 | 21 | 0.641 | 2 | 0.546 | 0.273 | 1.000 | neighbour_candidate_support.agree_top1_k16 | 0.713 | False |
| ParisLille3D | LOCAL_DENSITY | 6 | 0.024 | 134 | 21 | 0.522 | 2 | 0.480 | 0.481 | 0.000 | voxels_in_2m_column | 0.571 | False |
| ParisLille3D | SPATIAL_CONTEXT | 45 | 0.182 | 134 | 21 | 0.478 | 2 | 0.399 | 0.476 | 0.667 | – | – | – |
| ParisLille3D | MODEL_CONFIDENCE | 60 | 0.243 | 134 | 21 | 0.705 | 2 | 0.320 | 0.350 | 1.000 | margin_top1_minus_top2 | 0.921 | True |
| ParisLille3D | CONFLICTING_EVIDENCE | 93 | 0.377 | 134 | 21 | 0.443 | 2 | 0.477 | 0.945 | 1.000 | – | – | – |
| ParisLille3D | INSUFFICIENT_GEOMETRY | 15 | 0.061 | 134 | 21 | – | 2 | 0.500 | 0.582 | 0.667 | normalised_entropy | 0.692 | False |
| Toronto3D | LOCAL_GEOMETRY | 90 | 0.360 | 88 | 34 | 0.501 | 1 | 0.781 | 0.419 | 1.000 | – | – | – |
| Toronto3D | RELATIVE_HEIGHT | 173 | 0.692 | 88 | 34 | 0.478 | 1 | 0.116 | 0.431 | 0.800 | relative_height_m.above_local_min_k32 | 0.361 | False |
| Toronto3D | VERTICAL_STRUCTURE | 56 | 0.224 | 88 | 34 | 0.505 | 1 | 0.822 | 0.367 | 1.000 | k32.verticality | 0.806 | True |
| Toronto3D | PLANAR_SURFACE | 92 | 0.368 | 88 | 34 | 0.488 | 1 | 0.331 | 0.531 | 1.000 | k32.planarity | 0.902 | True |
| Toronto3D | ELONGATED_STRUCTURE | 40 | 0.160 | 88 | 34 | 0.395 | 1 | 0.413 | 0.488 | 0.800 | k32.linearity | 0.914 | True |
| Toronto3D | NEIGHBOR_SUPPORT | 154 | 0.616 | 88 | 34 | 0.719 | 1 | 0.103 | 0.333 | 1.000 | neighbour_candidate_support.agree_top1_k16 | 0.562 | False |
| Toronto3D | LOCAL_DENSITY | 14 | 0.056 | 88 | 34 | 0.479 | 1 | 0.975 | 0.499 | 0.400 | voxels_in_2m_column | 0.251 | False |
| Toronto3D | SPATIAL_CONTEXT | 18 | 0.072 | 88 | 34 | 0.492 | 1 | 0.446 | 0.466 | 0.800 | – | – | – |
| Toronto3D | MODEL_CONFIDENCE | 5 | 0.020 | 88 | 34 | 0.517 | 1 | 0.488 | 0.496 | 0.000 | margin_top1_minus_top2 | 0.449 | False |
| Toronto3D | CONFLICTING_EVIDENCE | 116 | 0.464 | 88 | 34 | 0.388 | 1 | 0.463 | 0.881 | 1.000 | – | – | – |
| Toronto3D | INSUFFICIENT_GEOMETRY | 40 | 0.160 | 88 | 34 | – | 1 | 0.500 | 0.656 | 0.600 | normalised_entropy | 0.520 | False |
