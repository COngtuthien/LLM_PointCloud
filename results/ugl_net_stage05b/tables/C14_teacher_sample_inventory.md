**C14_teacher_sample_inventory** — Proposed local pilot inventory (training split only; label composition shown for planning only and never placed in a payload)

| dataset | role | subset_type | samples | distinct_pairs | selection_used_labels | margin_median | top1_correct_share | top2_correct_share | outside_top2_share | scenes |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | pilot_assessment | pilot_label_balanced | 50 | 21 | True | 0.040 | 0.500 | 0.500 | 0.000 | 3 |
| Toronto-3D | pilot_assessment | pilot_natural | 170 | 41 | False | 0.047 | 0.471 | 0.312 | 0.218 | 3 |
| Toronto-3D | prompt_development | prompt_development | 30 | 28 | False | 0.019 | 0.500 | 0.367 | 0.133 | 3 |
| Paris-Lille-3D | pilot_assessment | pilot_label_balanced | 50 | 20 | True | 0.043 | 0.500 | 0.500 | 0.000 | 3 |
| Paris-Lille-3D | pilot_assessment | pilot_natural | 167 | 58 | False | 0.426 | 0.737 | 0.174 | 0.090 | 3 |
| Paris-Lille-3D | prompt_development | prompt_development | 30 | 30 | False | 0.217 | 0.733 | 0.167 | 0.100 | 3 |
