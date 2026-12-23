**C02_subset_inventory** — Spatial calibration / diagnostic-assessment subsets of the validation split (buffer = neither); per-class shares in the CSV

| dataset | subset | voxels | voxel_share_% | valid_raw_points | E0_raw_errors | E0_mIoU | E0_OA | poorly_represented_(<0.1%) | missing | min_calib_assess_distance_m |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | calibration | 711705 | 37.9065 | 1492511 | 93935 | 0.7431 | 0.9371 | – | – | 2.0011 |
| Toronto-3D | assessment | 664800 | 35.4082 | 1314083 | 97781 | 0.7569 | 0.9256 | – | – | 2.0011 |
| Toronto-3D | buffer | 501025 | 26.6853 | 1179801 | 56625 | – | – | – | Fence | 2.0011 |
| Paris-Lille-3D | calibration | 2010007 | 43.9221 | 6148141 | 65009 | 0.9245 | 0.9894 | Bollard | – | 2.0009 |
| Paris-Lille-3D | assessment | 2014653 | 44.0237 | 6000239 | 67560 | 0.8605 | 0.9887 | Bollard | – | 2.0009 |
| Paris-Lille-3D | buffer | 551637 | 12.0542 | 1690269 | 28976 | – | – | – | – | 2.0009 |
