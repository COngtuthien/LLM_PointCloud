# Stage 11F final verification

Generated 2026-12-24T10:56:34+07:00. Result: **ALL PASS** (16/16).

| Check | Status | Detail |
|---|---|---|
| 152 jobs completed | PASS | {'COMPLETED': 152} |
| 116 timing units present | PASS | {'HEAD': 2, 'COLD': 34, 'FIX': 34, 'FWD': 12, 'WARM': 34} |
| every unit has all sub-measurements | PASS | 442 |
| no foreign GPU activity in any accepted measurement | PASS | 0 contended |
| no contention-monitor errors | PASS | 0 |
| every invalid measurement was repeated validly | PASS | 8 discarded, 0 not repeated |
| repeated timed runs agree in mIoU (<= 0.01 pp) | PASS | {'methods with identical predictions in all 8 runs': 34, 'methods': 34, 'max mIoU spread (pp)': 0.0, 'not bit-identical': []} |
| Full and Selective timed runs give identical voxel predictions | PASS | 4/4 dataset x protocol |
| timed-run mIoU equals an accuracy-job mIoU exactly (PointNet++ family) | PASS | 24 methods |
| 40/40 LG-CPAR equivalence checks exact | PASS | 40/40 |
| all gated-head equivalence checks exact | PASS | 104/104 |
| descriptors and neighbours bit-identical | PASS | 24 scene x seed x protocol cases |
| multipass mIoU reproduces the historical values exactly | PASS | 76 rows |
| single-pass caches vs stored BASE top-1 (<= 5 voxels) | PASS | 2 mismatching voxels in total over 12 caches |
| F05b equals the raw measurements | PASS | 442 rows |
| F16 runtime/latency recomputed from raw | PASS | 68 cells, 0 different |

## Discarded measurements (another process used the GPU) and their repetition

| Part | Dataset | Method | Key | Foreign SM (%) | Valid repetition measured at |
|---|---|---|---|---|---|
| COLD | Toronto3D | SP:LG_SEL | 0 | 7.0 | 2026-12-24T10:10:51+07:00 |
| COLD | ParisLille3D | MP:LG_FULL | 0 | 6.0 | 2026-12-24T10:12:31+07:00 |
| FIX | Toronto3D | SP:LG_FULL | 16384 | 3.0 | 2026-12-24T09:59:26+07:00 |
| FIX | ParisLille3D | MP:LG_SEL | 65536 | 80.0 | 2026-12-24T10:10:24+07:00 |
| FIX | ParisLille3D | KPConv | 65536 | 2.0 | 2026-12-24T10:03:47+07:00 |
| FIX | ParisLille3D | MP:E1 | 65536 | 24.0 | 2026-12-24T10:08:16+07:00 |
| WARM | Toronto3D | SP:E1 | 2 | 7.0 | 2026-12-24T09:54:18+07:00 |
| WARM | ParisLille3D | MP:E3_CPAR | 1 | 7.0 | 2026-12-24T09:57:19+07:00 |

## Notes

- The code comment in `src/stage11f/bench.py` that calls Stage 11A "shared-GPU" is inaccurate: Stage 11A recorded zero foreign compute processes. The measurement code is left unchanged after the run. Stage 11A numbers are not mixed in.
- `src/stage11f/final.py`, `verify_final.py` and the report changes were added after the measurements; they only read them.
