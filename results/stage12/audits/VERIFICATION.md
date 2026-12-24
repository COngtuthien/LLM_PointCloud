# Stage 12 verification

| check | result | detail |
|---|---|---|
| all manifest jobs completed | PASS | [] |
| frozen protocol unchanged | PASS |  |
| training / evaluation code equals the frozen code | PASS | [] |
| 228 historical input files unchanged | PASS | [] |
| every configuration evaluated on both splits | PASS | [] |
| checkpoint hashes of 116 evaluated heads | PASS | [] |
| one backbone checkpoint per comparison group | PASS | [] |
| stopping rule satisfied by all new heads | PASS | [] |
| metrics recomputed from predictions (268 operating points) | PASS | max difference 0.0e+00 |
| ΔOA equals net / total | PASS | max difference 1.0e-16 |
| transitions add up and metrics are finite | PASS | [] |
| reused heads reproduce the Stage 11 numbers | PASS | max difference 0.0e+00 |
| per-seed table complete without duplicates | PASS | 120 |
| mean and sample SD recomputed from the per-seed table | PASS | max difference 0.0e+00 |
| figure data equals the tables | PASS | max difference 0.0e+00, 96 points |
| sensitivity grids complete, no NaN | PASS | {'alpha': 60, 'gamma': 60, 'beta': 84} |
| class order follows the dataset definition | PASS | ['Road', 'Road_marking', 'Natural', 'Building', 'Utility_line', 'Pole', 'Car', 'Fence'] |
| mandatory output files present | PASS | [] |
| combined HTML: anchors resolve, ids unique, all earlier sections kept | PASS | ([], [], []) |
