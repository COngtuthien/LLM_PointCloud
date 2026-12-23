**T01_historical_metric_reconciliation** — Stage 06 / 06C figures reproduced from per-anchor records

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
