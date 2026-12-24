**Measurements discarded because another process used the GPU (repeated later)**

| part | dataset | method | key | measured | foreign_max_sm_percent | foreign_active_pids | status |
|---|---|---|---|---|---|---|---|
| FIX | Toronto3D | SP:LG_FULL | 16384 | 2026-12-24T05:46:01+07:00 | 3.0 | [3604044] | INVALID_CONTENDED |
| FIX | ParisLille3D | MP:LG_SEL | 65536 | 2026-12-24T08:25:28+07:00 | 80.0 | [403937] | INVALID_CONTENDED |
| FIX | ParisLille3D | KPConv | 65536 | 2026-12-24T06:49:01+07:00 | 2.0 | [3977847] | INVALID_CONTENDED |
| FIX | ParisLille3D | MP:E1 | 65536 | 2026-12-24T07:47:42+07:00 | 24.0 | [150885] | INVALID_CONTENDED |
| WARM | Toronto3D | SP:E1 | 2 | 2026-12-24T02:45:23+07:00 | 7.0 | [2706205] | INVALID_CONTENDED |
| WARM | ParisLille3D | MP:E3_CPAR | 1 | 2026-12-24T04:46:33+07:00 | 7.0 | [3266055] | INVALID_CONTENDED |
| COLD | Toronto3D | SP:LG_SEL | 0 | 2026-12-24T08:45:26+07:00 | 7.0 | [497633] | INVALID_CONTENDED |
| COLD | ParisLille3D | MP:LG_FULL | 0 | 2026-12-24T09:45:28+07:00 | 6.0 | [830658] | INVALID_CONTENDED |
