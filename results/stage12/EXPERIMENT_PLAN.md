# Stage 12 - experiment plan

Frozen 2026-12-24T11:44:20+07:00, sha256 `ae4f3e27556822095f35461e883bab64d714998c722bd8d6abe2d23c5c7ced47`. No official Stage 12 result existed at that time.

## Design

- Frozen PointNet++ MSG backbones (seeds 42, 123, 2027); head seed = backbone seed; multipass_r2 caches everywhere.
- Selection: validation mIoU at the 5 % gate, threshold 0.5. Held-out is evaluated for every listed configuration and never used for a choice.
- E1 exists only on backbone seed 42 (three head seeds). Comparisons with E1 use that fixed-backbone family and are labelled so.
- R0 repeats A0 on seed 42 to measure retraining noise. It is not part of any result.
- The Shuffled Prior uses one fixed permutation (seed 20261213, declared in Stage 07).

## Configurations

| id | description | alpha | gamma | context | prior | how | phase |
|---|---|---|---|---|---|---|---|
| A0 | LG-CPAR Full | 0.350 | 0.300 | full | llm | reuse | 1 |
| A1 | w/o LLM Prior | 0.350 | 0.000 | full | neutral | reuse | 1 |
| A2 | w/o Adaptive Modulation | 0.000 | 0.300 | full | llm | train | 2 |
| A3 | w/o Re-weighting | 0.000 | 0.000 | full | llm | train | 2 |
| A4 | w/o Context Branch | 0.000 | 0.000 | none | llm | train | 2 |
| A5 | w/o Selective Refinement | 0.350 | 0.300 | full | llm | inference | 1 |
| A6 | w/o Geometric Context | 0.350 | 0.300 | no_geometry | llm | train | 3 |
| A7 | w/o Neighborhood Semantic Context | 0.350 | 0.300 | no_semantic | llm | train | 3 |
| A8 | Shuffled Prior | 0.350 | 0.300 | full | llm_shuffled | train | 3 |
| AL015 | alpha = 0.15 | 0.150 | 0.300 | full | llm | train | 3 |
| AL055 | alpha = 0.55 | 0.550 | 0.300 | full | llm | train | 3 |
| AL075 | alpha = 0.75 | 0.750 | 0.300 | full | llm | train | 3 |
| GA015 | gamma = 0.15 | 0.350 | 0.150 | full | llm | train | 3 |
| GA045 | gamma = 0.45 | 0.350 | 0.450 | full | llm | train | 3 |
| GA060 | gamma = 0.60 | 0.350 | 0.600 | full | llm | train | 3 |
| R0 | Reproduction of A0 (verification only) | 0.350 | 0.300 | full | llm | verify | 2 |

## Grids

- alpha [0.0, 0.15, 0.35, 0.55, 0.75]
- gamma [0.0, 0.15, 0.3, 0.45, 0.6]
- beta [0.0, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2]

## Decision rules (fixed before the runs)

- **primary_metric**: raw-point mIoU; paired difference on the same backbone checkpoint and head seed; three seeds
- **intervals**: 95 % t interval over the 3 paired seed differences (df = 2); in addition a spatial cluster bootstrap over 25 m tiles (2,000 resamples, same tiles for all seeds) that is conditional on the three trained models
- **smallest_effect_of_interest_pp**: 0.1
- **SUPPORTED**: mean paired difference > 0, all three seeds > 0, and the t interval excludes 0
- **UNSUPPORTED**: mean paired difference <= 0, or the upper t limit is below 0.10 pp
- **INCONCLUSIVE**: everything else
- **H1**: context refinement improves the backbone: A3 - E0
- **H2**: class-pair modulation adds to context refinement: A1 - A3
- **H3**: LLM prior adds to the same architecture without it: A0 - A1
- **H4**: correct prior beats a shuffled prior: A0 - A8
- **H5**: gating reduces harmful transitions: A5 - A0 in introduced raw-point errors (percent of evaluated raw points)
- **H6**: robustness: SUPPORTED if the range of the 3-seed mean mIoU over the alpha grid and over the gamma grid is <= 0.50 pp, UNSUPPORTED if either range exceeds 1.00 pp, else INCONCLUSIVE (validation; held-out reported)
- **endpoints**: each dataset is judged separately on held-out; validation is reported next to it (checkpoints were selected there)
- **multiplicity**: no correction; all comparisons are listed
- **selection**: no configuration is selected from these results

## Workload

- Units: {'reused': 13, 'newly_trained': 71, 'inference_only': 42}
- Jobs: 109 {'AUDIT': 1, 'EVAL': 18, 'DESC': 6, 'CACHE': 6, 'TRAIN': 73, 'REPORT_INTERIM': 1, 'QUAL': 2, 'REPORT': 1, 'VERIFY': 1}
- Estimated time: 9.5 h

## Jobs

| job | phase | VRAM GiB | min | depends on |
|---|---|---|---|---|
| AUDIT | P1 | 0.000 | 2 | 0 |
| EVAL\|Toronto3D\|42\|REUSED | P1 | 9.000 | 6 | 1 |
| EVAL\|Toronto3D\|123\|REUSED | P1 | 9.000 | 6 | 1 |
| EVAL\|Toronto3D\|2027\|REUSED | P1 | 9.000 | 6 | 1 |
| EVAL\|ParisLille3D\|42\|REUSED | P1 | 9.000 | 6 | 1 |
| EVAL\|ParisLille3D\|123\|REUSED | P1 | 9.000 | 6 | 1 |
| EVAL\|ParisLille3D\|2027\|REUSED | P1 | 9.000 | 6 | 1 |
| DESC\|Toronto3D\|42 | P1 | 9.000 | 2 | 1 |
| DESC\|Toronto3D\|123 | P1 | 9.000 | 2 | 1 |
| DESC\|Toronto3D\|2027 | P1 | 9.000 | 2 | 1 |
| DESC\|ParisLille3D\|42 | P1 | 9.000 | 2 | 1 |
| DESC\|ParisLille3D\|123 | P1 | 9.000 | 2 | 1 |
| DESC\|ParisLille3D\|2027 | P1 | 9.000 | 2 | 1 |
| CACHE\|Toronto3D\|42 | P2 | 3.000 | 3 | 1 |
| CACHE\|Toronto3D\|123 | P2 | 3.000 | 3 | 1 |
| CACHE\|Toronto3D\|2027 | P2 | 3.000 | 3 | 1 |
| CACHE\|ParisLille3D\|42 | P2 | 3.000 | 8 | 1 |
| CACHE\|ParisLille3D\|123 | P2 | 3.000 | 8 | 1 |
| CACHE\|ParisLille3D\|2027 | P2 | 3.000 | 8 | 1 |
| TRAIN\|A1\|ParisLille3D\|123 | P2 | 8.500 | 5.500 | 1 |
| TRAIN\|A2\|Toronto3D\|42 | P2 | 6.500 | 5.500 | 1 |
| TRAIN\|A2\|Toronto3D\|123 | P2 | 6.500 | 5.500 | 1 |
| TRAIN\|A2\|Toronto3D\|2027 | P2 | 6.500 | 5.500 | 1 |
| TRAIN\|A2\|ParisLille3D\|42 | P2 | 8.500 | 5.500 | 1 |
| TRAIN\|A2\|ParisLille3D\|123 | P2 | 8.500 | 5.500 | 1 |
| TRAIN\|A2\|ParisLille3D\|2027 | P2 | 8.500 | 5.500 | 1 |
| TRAIN\|A3\|Toronto3D\|123 | P2 | 6.500 | 5.500 | 1 |
| TRAIN\|A3\|Toronto3D\|2027 | P2 | 6.500 | 5.500 | 1 |
| TRAIN\|A3\|ParisLille3D\|123 | P2 | 8.500 | 5.500 | 1 |
| TRAIN\|A3\|ParisLille3D\|2027 | P2 | 8.500 | 5.500 | 1 |
| TRAIN\|A4\|Toronto3D\|42 | P2 | 6.500 | 5.500 | 1 |
| TRAIN\|A4\|Toronto3D\|123 | P2 | 6.500 | 5.500 | 1 |
| TRAIN\|A4\|Toronto3D\|2027 | P2 | 6.500 | 5.500 | 1 |
| TRAIN\|A4\|ParisLille3D\|42 | P2 | 8.500 | 5.500 | 1 |
| TRAIN\|A4\|ParisLille3D\|123 | P2 | 8.500 | 5.500 | 1 |
| TRAIN\|A4\|ParisLille3D\|2027 | P2 | 8.500 | 5.500 | 1 |
| TRAIN\|R0\|Toronto3D\|42 | P2 | 6.500 | 5.500 | 1 |
| TRAIN\|R0\|ParisLille3D\|42 | P2 | 8.500 | 5.500 | 1 |
| EVAL\|Toronto3D\|42\|CORE | P2 | 9.000 | 5 | 4 |
| EVAL\|Toronto3D\|123\|CORE | P2 | 9.000 | 5 | 4 |
| EVAL\|Toronto3D\|2027\|CORE | P2 | 9.000 | 5 | 4 |
| EVAL\|ParisLille3D\|42\|CORE | P2 | 9.000 | 5 | 4 |
| EVAL\|ParisLille3D\|123\|CORE | P2 | 9.000 | 5 | 5 |
| EVAL\|ParisLille3D\|2027\|CORE | P2 | 9.000 | 5 | 4 |
| REPORT_INTERIM | P2 | 0.000 | 3 | 6 |
| TRAIN\|A8\|Toronto3D\|42 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|A8\|Toronto3D\|123 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|A8\|Toronto3D\|2027 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|A8\|ParisLille3D\|42 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|A8\|ParisLille3D\|123 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|A8\|ParisLille3D\|2027 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|A6\|Toronto3D\|42 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|A6\|Toronto3D\|123 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|A6\|Toronto3D\|2027 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|A6\|ParisLille3D\|42 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|A6\|ParisLille3D\|123 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|A6\|ParisLille3D\|2027 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|A7\|Toronto3D\|42 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|A7\|Toronto3D\|123 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|A7\|Toronto3D\|2027 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|A7\|ParisLille3D\|42 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|A7\|ParisLille3D\|123 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|A7\|ParisLille3D\|2027 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|AL015\|Toronto3D\|42 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|AL015\|Toronto3D\|123 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|AL015\|Toronto3D\|2027 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|AL015\|ParisLille3D\|42 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|AL015\|ParisLille3D\|123 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|AL015\|ParisLille3D\|2027 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|AL055\|Toronto3D\|42 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|AL055\|Toronto3D\|123 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|AL055\|Toronto3D\|2027 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|AL055\|ParisLille3D\|42 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|AL055\|ParisLille3D\|123 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|AL055\|ParisLille3D\|2027 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|AL075\|Toronto3D\|42 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|AL075\|Toronto3D\|123 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|AL075\|Toronto3D\|2027 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|AL075\|ParisLille3D\|42 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|AL075\|ParisLille3D\|123 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|AL075\|ParisLille3D\|2027 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|GA015\|Toronto3D\|42 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|GA015\|Toronto3D\|123 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|GA015\|Toronto3D\|2027 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|GA015\|ParisLille3D\|42 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|GA015\|ParisLille3D\|123 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|GA015\|ParisLille3D\|2027 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|GA045\|Toronto3D\|42 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|GA045\|Toronto3D\|123 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|GA045\|Toronto3D\|2027 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|GA045\|ParisLille3D\|42 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|GA045\|ParisLille3D\|123 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|GA045\|ParisLille3D\|2027 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|GA060\|Toronto3D\|42 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|GA060\|Toronto3D\|123 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|GA060\|Toronto3D\|2027 | P3 | 6.500 | 5.500 | 1 |
| TRAIN\|GA060\|ParisLille3D\|42 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|GA060\|ParisLille3D\|123 | P3 | 8.500 | 5.500 | 1 |
| TRAIN\|GA060\|ParisLille3D\|2027 | P3 | 8.500 | 5.500 | 1 |
| EVAL\|Toronto3D\|42\|SENS | P3 | 9.000 | 5 | 10 |
| EVAL\|Toronto3D\|123\|SENS | P3 | 9.000 | 5 | 10 |
| EVAL\|Toronto3D\|2027\|SENS | P3 | 9.000 | 5 | 10 |
| EVAL\|ParisLille3D\|42\|SENS | P3 | 9.000 | 5 | 10 |
| EVAL\|ParisLille3D\|123\|SENS | P3 | 9.000 | 5 | 10 |
| EVAL\|ParisLille3D\|2027\|SENS | P3 | 9.000 | 5 | 10 |
| QUAL\|Toronto3D | P4 | 0.000 | 5 | 1 |
| QUAL\|ParisLille3D | P4 | 0.000 | 5 | 1 |
| REPORT | P4 | 0.000 | 6 | 0 |
| VERIFY | P4 | 0.000 | 5 | 1 |
