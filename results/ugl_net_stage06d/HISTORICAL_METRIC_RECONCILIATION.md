# Stage 06D — historical metric reconciliation

Generated 2026-12-13T03:12:15+07:00 from saved artifacts. REFINEMENT-HEAD-OUT-OF-SAMPLE evaluation: the frozen PointNet++ backbone was trained on the whole original training split (pilot tiles included); not a fully out-of-sample evaluation of the segmentation system.

## Toronto-3D

* Discrepancy A: Stage 06 'candidate disambiguation accuracy' = 83.6 % (n = 67: answered natural-pilot anchors whose ground truth is Top-1 or Top-2; stored 83.6 %, reproduced: True). Stage 06C 'matched non-abstained' = 71.8 % (n = 78: all answered anchors, the 11 with ground truth outside the Top-2 counted wrong).
* Discrepancy B: raw gap E2_in-sample - E2_validation = 74.3 - 52.4 = 21.9 pp (stored 21.89); inflation = raw gap - (E0_in-sample - E0_validation) = 21.9 - 3.3 = 18.5 pp (stored 18.55; reproduced: True).

## Paris-Lille-3D

* Discrepancy A: Stage 06 'candidate disambiguation accuracy' = 95.3 % (n = 106: answered natural-pilot anchors whose ground truth is Top-1 or Top-2; stored 95.3 %, reproduced: True). Stage 06C 'matched non-abstained' = 89.4 % (n = 113: all answered anchors, the 7 with ground truth outside the Top-2 counted wrong).
* Discrepancy B: raw gap E2_in-sample - E2_validation = 87.8 - 78.3 = 9.5 pp (stored 9.55); inflation = raw gap - (E0_in-sample - E0_validation) = 9.5 - 4.0 = 5.6 pp (stored 5.59; reproduced: True).

## Conclusion

Different denominators: Stage 06 'candidate disambiguation accuracy' excludes answered anchors whose ground truth lies outside the Top-2 (where any KEEP/SWITCH is wrong); Stage 06C counts them as wrong. Abstentions are excluded in both; sample role identical (natural pilot). No implementation error.

Two different quantities: the raw gap compares E2 accuracy on the in-sample pilot with re-weighted validation voxels; the inflation estimate subtracts the population difficulty shift visible in E0 (E0_pilot - E0_val), i.e. a difference-in-differences. Both are computed correctly; the 06C reports should label which one is used. Neither is evidence that GPT outperforms E2 outside the refinement-head training population.

Errata required: **False**. Historical reports were not modified.

| dataset | quantity | definition | n | value_pct | stored_pct |
|---|---|---|---|---|---|
| Toronto-3D | GPT accuracy, Stage 06 'candidate accuracy' | answered (VALID, non-abstained) natural-pilot anchors whose GT is Top-1 or Top-2 | 67 | 83.5821 | 83.5821 |
| Toronto-3D | GPT accuracy, Stage 06C 'matched non-abstained' | all answered natural-pilot anchors; GT outside Top-2 counted wrong | 78 | 71.7949 | – |
| Toronto-3D | E2 raw in-sample gap | E2 acc (pilot, in-sample, 3-seed mean) - E2 acc (validation voxels re-weighted to pilot mix) | 170 | 21.8856 | 21.8856 |
| Toronto-3D | E2 in-sample inflation (difference-in-differences) | (E2 - E0) on pilot - (E2 - E0) on re-weighted validation; removes the population difficulty shift E0_pilot - E0_val | 170 | 18.5492 | 18.5492 |
| Paris-Lille-3D | GPT accuracy, Stage 06 'candidate accuracy' | answered (VALID, non-abstained) natural-pilot anchors whose GT is Top-1 or Top-2 | 106 | 95.2830 | 95.2830 |
| Paris-Lille-3D | GPT accuracy, Stage 06C 'matched non-abstained' | all answered natural-pilot anchors; GT outside Top-2 counted wrong | 113 | 89.3805 | – |
| Paris-Lille-3D | E2 raw in-sample gap | E2 acc (pilot, in-sample, 3-seed mean) - E2 acc (validation voxels re-weighted to pilot mix) | 167 | 9.5488 | 9.5488 |
| Paris-Lille-3D | E2 in-sample inflation (difference-in-differences) | (E2 - E0) on pilot - (E2 - E0) on re-weighted validation; removes the population difficulty shift E0_pilot - E0_val | 167 | 5.5855 | 5.5855 |

