**P12_eligibility_simulation**

| dataset | role | policy | requests | eligible | yield_per_request | SWITCH_targets | KEEP_targets | pairs | cells | scenes | score_sd | score_distinct | top_pair_share | cost_per_eligible_usd | uses_ground_truth | uses_E2_decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ParisLille3D | pilot_label_balanced | A: valid, answered, GT in Top-2, teacher correct | 50 | 22 | 0.440 | 10 | 12 | 13 | 22 | 3 | 0.424 | 16 | 0.136 | 0.002 | True | False |
| ParisLille3D | pilot_label_balanced | B: A and E2 (majority) wrong | 50 | 1 | 0.020 | 0 | 1 | 1 | 1 | 1 | – | 1 | 1.000 | 0.043 | True | True |
| ParisLille3D | pilot_label_balanced | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 50 | 3 | 0.060 | 1 | 2 | 3 | 3 | 1 | 0.404 | 3 | 0.333 | 0.014 | True | True |
| ParisLille3D | pilot_natural | A: valid, answered, GT in Top-2, teacher correct | 167 | 101 | 0.605 | 11 | 90 | 45 | 101 | 3 | 0.259 | 31 | 0.059 | 0.001 | True | False |
| ParisLille3D | pilot_natural | B: A and E2 (majority) wrong | 167 | 1 | 0.006 | 1 | 0 | 1 | 1 | 1 | – | 1 | 1.000 | 0.142 | True | True |
| ParisLille3D | pilot_natural | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 167 | 3 | 0.018 | 1 | 2 | 3 | 3 | 2 | 0.408 | 3 | 0.333 | 0.047 | True | True |
| ParisLille3D | prompt_development | A: valid, answered, GT in Top-2, teacher correct | 30 | 11 | 0.367 | 0 | 11 | 11 | 11 | 3 | 0.041 | 7 | 0.091 | 0.002 | True | False |
| ParisLille3D | prompt_development | B: A and E2 (majority) wrong | 30 | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 | – | 0 | – | – | True | True |
| ParisLille3D | prompt_development | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 30 | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 | – | 0 | – | – | True | True |
| Toronto3D | pilot_label_balanced | A: valid, answered, GT in Top-2, teacher correct | 50 | 22 | 0.440 | 10 | 12 | 14 | 22 | 3 | 0.374 | 16 | 0.136 | 0.002 | True | False |
| Toronto3D | pilot_label_balanced | B: A and E2 (majority) wrong | 50 | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 | – | 0 | – | – | True | True |
| Toronto3D | pilot_label_balanced | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 50 | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 | – | 0 | – | – | True | True |
| Toronto3D | pilot_natural | A: valid, answered, GT in Top-2, teacher correct | 170 | 56 | 0.329 | 19 | 37 | 31 | 56 | 3 | 0.368 | 31 | 0.071 | 0.003 | True | False |
| Toronto3D | pilot_natural | B: A and E2 (majority) wrong | 170 | 1 | 0.006 | 0 | 1 | 1 | 1 | 1 | – | 1 | 1.000 | 0.145 | True | True |
| Toronto3D | pilot_natural | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 170 | 3 | 0.018 | 1 | 2 | 3 | 3 | 2 | 0.476 | 3 | 0.333 | 0.048 | True | True |
| Toronto3D | prompt_development | A: valid, answered, GT in Top-2, teacher correct | 30 | 10 | 0.333 | 5 | 5 | 10 | 10 | 3 | 0.429 | 8 | 0.100 | 0.003 | True | False |
| Toronto3D | prompt_development | B: A and E2 (majority) wrong | 30 | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 | – | 0 | – | – | True | True |
| Toronto3D | prompt_development | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 30 | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 | – | 0 | – | – | True | True |
| ParisLille3D | all roles | A: valid, answered, GT in Top-2, teacher correct | 247 | 134 | 0.543 | 21 | 113 | 47 | 134 | 3 | 0.301 | 37 | 0.075 | 0.002 | True | False |
| ParisLille3D | all roles | B: A and E2 (majority) wrong | 247 | 2 | 0.008 | 1 | 1 | 2 | 2 | 1 | 0.516 | 2 | 0.500 | 0.105 | True | True |
| ParisLille3D | all roles | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 247 | 6 | 0.024 | 1 | 5 | 6 | 6 | 3 | 0.274 | 5 | 0.167 | 0.035 | True | True |
| Toronto3D | all roles | A: valid, answered, GT in Top-2, teacher correct | 250 | 88 | 0.352 | 34 | 54 | 33 | 88 | 3 | 0.375 | 38 | 0.091 | 0.002 | True | False |
| Toronto3D | all roles | B: A and E2 (majority) wrong | 250 | 1 | 0.004 | 0 | 1 | 1 | 1 | 1 | – | 1 | 1.000 | 0.213 | True | True |
| Toronto3D | all roles | C: all B + up to 2x A-with-E2-correct (random, label-free draw) | 250 | 3 | 0.012 | 1 | 2 | 3 | 3 | 2 | 0.446 | 3 | 0.333 | 0.071 | True | True |
