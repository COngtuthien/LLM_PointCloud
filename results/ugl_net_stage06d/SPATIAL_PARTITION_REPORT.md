# Stage 06D — spatial partition

Generated 2026-12-13T03:12:15+07:00 from saved artifacts. REFINEMENT-HEAD-OUT-OF-SAMPLE evaluation: the frozen PointNet++ backbone was trained on the whole original training split (pilot tiles included); not a fully out-of-sample evaluation of the segmentation system.

Inside the ORIGINAL TRAINING split only (validation and held-out L002 / Lille2 untouched). Blocks are 20 m (bootstrap and diversity unit); pilot regions are 40 m tiles (2 x 2 blocks) chosen by a seeded permutation of tiles that hold >= 200 voxels of the original 10 % uncertainty pool and no historical teacher-pilot anchor, until >= 15 % of the original pool is reserved. Buffer: 5 m (L-infinity) around pilot tiles, >= the 99.9 % quantile of the k = 32 neighbour radius; the 2 m / 5 m context columns align with the tiles. Pilot sampling is label-free: seeded uniform order over original-pool voxels in pilot tiles, first voxel per 5 m cell, historical anchors and their 5 m cells excluded.

| dataset | tile_m | buffer_m | pilot_tiles | pilot_blocks_20m | buffer_blocks_touched | training_blocks | pilot_voxels | buffer_voxels | original_pool | crossfit_pool | excluded_pool | crossfit_share | k32_radius_q999_m | max_class_weight_change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | 40.0000 | 5.0000 | 34 | 104 | 116 | 292 | 1552835 | 319439 | 913244 | 734789 | 178455 | 0.8046 | 3.1366 | 0.6350 |
| Paris-Lille-3D | 40.0000 | 5.0000 | 13 | 30 | 64 | 197 | 3366772 | 2026831 | 2286866 | 1747644 | 539222 | 0.7642 | 1.1240 | 1.1310 |


| dataset | pair | pool_share | primary_share |
|---|---|---|---|
| Toronto-3D | Road->Road_marking | 0.3450 | 0.2080 |
| Toronto-3D | Natural->Building | 0.2090 | 0.2920 |
| Toronto-3D | Building->Natural | 0.0920 | 0.1250 |
| Toronto-3D | Building->Fence | 0.0750 | 0.0920 |
| Toronto-3D | Fence->Building | 0.0530 | 0.0670 |
| Toronto-3D | Road_marking->Road | 0.0480 | 0.0330 |
| Toronto-3D | Road->Natural | 0.0210 | 0.0330 |
| Toronto-3D | Natural->Road | 0.0180 | 0.0170 |
| Toronto-3D | margin quartiles (pool | primary) | [0.0846, 0.1692, 0.2556] | [0.1073, 0.1756, 0.2679] |
| Toronto-3D | primary / secondary / blocks / scenes / pairs |  | 120 / 90 / 48 / 3 / 18 |
| Paris-Lille-3D | Natural->Barrier | 0.1920 | 0.0830 |
| Paris-Lille-3D | Ground->Natural | 0.0930 | 0.1330 |
| Paris-Lille-3D | Barrier->Natural | 0.0890 | 0.0420 |
| Paris-Lille-3D | Building->Barrier | 0.0880 | 0.1080 |
| Paris-Lille-3D | Natural->Ground | 0.0770 | 0.0420 |
| Paris-Lille-3D | Ground->Barrier | 0.0580 | 0.0500 |
| Paris-Lille-3D | Ground->Building | 0.0460 | 0.0750 |
| Paris-Lille-3D | Barrier->Ground | 0.0450 | 0.0500 |
| Paris-Lille-3D | margin quartiles (pool | primary) | [0.8035, 0.9572, 0.9858] | [0.8214, 0.9666, 0.9881] |
| Paris-Lille-3D | primary / secondary / blocks / scenes / pairs |  | 120 / 90 / 24 / 3 / 22 |


No geometry figure is published (Paris-Lille-3D CC BY-NC-ND); F01 is an aggregate bar chart.
