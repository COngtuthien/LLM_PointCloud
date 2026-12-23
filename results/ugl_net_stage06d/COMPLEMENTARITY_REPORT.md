# Stage 06D — complementarity

Generated 2026-12-13T03:12:15+07:00 from saved artifacts. REFINEMENT-HEAD-OUT-OF-SAMPLE evaluation: the frozen PointNet++ backbone was trained on the whole original training split (pilot tiles included); not a fully out-of-sample evaluation of the segmentation system.

A = GPT right & E2-CrossFit right; B = GPT right & E2-CrossFit wrong; C = GPT wrong & E2-CrossFit right; D = both wrong (answered anchors). B / request uses all primary anchors. Exact integer counts (one E2-CrossFit seed).

| dataset | A | B | C | D | abstain_E2CF_correct | abstain_E2CF_wrong | not_well_formed | B_minus_C | B_per_request | C_over_B |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | 46 | 3 | 2 | 2 | 42 | 25 | 0 | 1 | 0.0250 | 0.6667 |
| Paris-Lille-3D | 97 | 2 | 2 | 4 | 14 | 1 | 0 | 0 | 0.0167 | 1.0000 |


| dataset | policy | overrides | beneficial | harmful | net |
|---|---|---|---|---|---|
| Toronto-3D | Hybrid-0 (GPT overrides) | 5 | 3 | 2 | 1 |
| Toronto-3D | Non-LLM control | 5 | 3 | 2 | 1 |
| Paris-Lille-3D | Hybrid-0 (GPT overrides) | 4 | 2 | 2 | 0 |
| Paris-Lille-3D | Non-LLM control | 4 | 2 | 2 | 0 |


| dataset | k_overrides | net_Hybrid0 | net_control | advantage | control_accuracy | random_mean_net | random_share_ge_hybrid |
|---|---|---|---|---|---|---|---|
| Toronto-3D | 5 | 1 | 1 | 0 | 0.7583 | -2.6450 | 0.0750 |
| Paris-Lille-3D | 4 | 0 | 0 | 0 | 0.9417 | -3.5960 | 0.0030 |


| dataset | pair | B | C |
|---|---|---|---|
| Toronto-3D | Building->Natural | 0 | 1 |
| Toronto-3D | Natural->Pole | 1 | 0 |
| Toronto-3D | Road->Car | 1 | 0 |
| Toronto-3D | Road->Natural | 1 | 1 |
| Paris-Lille-3D | Building->Ground | 1 | 1 |
| Paris-Lille-3D | Building->Trash_can | 1 | 0 |
| Paris-Lille-3D | Ground->Natural | 0 | 1 |

