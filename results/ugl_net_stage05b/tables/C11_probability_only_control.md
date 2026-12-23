**C11_probability_only_control** — Raw-weighted AUROC / AUPRC on the assessment subset (heads: mean of 3 seeds); MD shows the beneficial-switch target, CSV all targets, domains and subsets

| dataset | domain | target | signal | AUROC | AUPRC | prevalence |
|---|---|---|---|---|---|---|
| Toronto-3D | all | beneficial | p_top2 (Stage 05 probability-only) | 0.842 | 0.318 | 0.069 |
| Toronto-3D | all | beneficial | negative_margin | 0.846 | 0.325 | 0.069 |
| Toronto-3D | all | beneficial | top2_conditional p2/(p1+p2) | 0.845 | 0.325 | 0.069 |
| Toronto-3D | all | beneficial | negative_max_softmax | 0.845 | 0.301 | 0.069 |
| Toronto-3D | all | beneficial | normalised_entropy | 0.840 | 0.255 | 0.069 |
| Toronto-3D | all | beneficial | E1 head | 0.847 | 0.348 | 0.069 |
| Toronto-3D | all | beneficial | E2 head | 0.781 | 0.309 | 0.069 |
| Toronto-3D | all | beneficial | E2 head [ctx_neutral probe] | 0.532 | 0.097 | 0.069 |
| Toronto-3D | all | beneficial | E2 head [struct_neutral probe] | 0.770 | 0.281 | 0.069 |
| Toronto-3D | 0.05 | beneficial | p_top2 (Stage 05 probability-only) | 0.586 | 0.461 | 0.388 |
| Toronto-3D | 0.05 | beneficial | negative_margin | 0.597 | 0.464 | 0.388 |
| Toronto-3D | 0.05 | beneficial | top2_conditional p2/(p1+p2) | 0.601 | 0.467 | 0.388 |
| Toronto-3D | 0.05 | beneficial | negative_max_softmax | 0.574 | 0.424 | 0.388 |
| Toronto-3D | 0.05 | beneficial | normalised_entropy | 0.564 | 0.413 | 0.388 |
| Toronto-3D | 0.05 | beneficial | E1 head | 0.594 | 0.534 | 0.388 |
| Toronto-3D | 0.05 | beneficial | E2 head | 0.636 | 0.571 | 0.388 |
| Toronto-3D | 0.05 | beneficial | E2 head [ctx_neutral probe] | 0.607 | 0.504 | 0.388 |
| Toronto-3D | 0.05 | beneficial | E2 head [struct_neutral probe] | 0.670 | 0.571 | 0.388 |
| Paris-Lille-3D | all | beneficial | p_top2 (Stage 05 probability-only) | 0.974 | 0.320 | 0.010 |
| Paris-Lille-3D | all | beneficial | negative_margin | 0.974 | 0.318 | 0.010 |
| Paris-Lille-3D | all | beneficial | top2_conditional p2/(p1+p2) | 0.974 | 0.320 | 0.010 |
| Paris-Lille-3D | all | beneficial | negative_max_softmax | 0.974 | 0.311 | 0.010 |
| Paris-Lille-3D | all | beneficial | normalised_entropy | 0.973 | 0.283 | 0.010 |
| Paris-Lille-3D | all | beneficial | E1 head | 0.917 | 0.400 | 0.010 |
| Paris-Lille-3D | all | beneficial | E2 head | 0.804 | 0.370 | 0.010 |
| Paris-Lille-3D | all | beneficial | E2 head [ctx_neutral probe] | 0.753 | 0.078 | 0.010 |
| Paris-Lille-3D | all | beneficial | E2 head [struct_neutral probe] | 0.759 | 0.315 | 0.010 |
| Paris-Lille-3D | 0.05 | beneficial | p_top2 (Stage 05 probability-only) | 0.671 | 0.397 | 0.265 |
| Paris-Lille-3D | 0.05 | beneficial | negative_margin | 0.669 | 0.396 | 0.265 |
| Paris-Lille-3D | 0.05 | beneficial | top2_conditional p2/(p1+p2) | 0.672 | 0.397 | 0.265 |
| Paris-Lille-3D | 0.05 | beneficial | negative_max_softmax | 0.663 | 0.386 | 0.265 |
| Paris-Lille-3D | 0.05 | beneficial | normalised_entropy | 0.634 | 0.347 | 0.265 |
| Paris-Lille-3D | 0.05 | beneficial | E1 head | 0.754 | 0.546 | 0.265 |
| Paris-Lille-3D | 0.05 | beneficial | E2 head | 0.748 | 0.541 | 0.265 |
| Paris-Lille-3D | 0.05 | beneficial | E2 head [ctx_neutral probe] | 0.578 | 0.303 | 0.265 |
| Paris-Lille-3D | 0.05 | beneficial | E2 head [struct_neutral probe] | 0.725 | 0.515 | 0.265 |
