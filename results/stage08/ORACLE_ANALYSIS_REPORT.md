# Stage 08 — held-out Oracle diagnostics

Ground-truth-informed DIAGNOSTICS on the frozen E0 candidates; never used by any model; not strict upper bounds of mIoU and not claimed achievable from XYZ inputs. Voxel Oracle = Stage 05B definition; raw-point Oracle cannot be implemented by one prediction per voxel.

**T25_oracle_potential** — Held-out Top-2 Oracle diagnostics (not achievable bounds; not real models)

| dataset | restriction | E0_mIoU | E0_top2_coverage | voxel_oracle_mIoU | voxel_oracle_OA | rawpoint_oracle_mIoU | voxel_oracle_gain_pp | validation_voxel_oracle_gain_pp | label |
|---|---|---|---|---|---|---|---|---|---|
| Toronto3D | budget_0.05 | 0.6805 | 0.9926 | 0.7290 | 0.9583 | 0.7308 | 4.8530 | 4.8884 | DIAGNOSTIC (ground-truth informed) |
| Toronto3D | budget_0.02 | 0.6805 | 0.9926 | 0.6988 | 0.9499 | 0.6994 | 1.8362 | 1.8033 | DIAGNOSTIC (ground-truth informed) |
| Toronto3D | budget_0.10 | 0.6805 | 0.9926 | 0.7753 | 0.9684 | 0.7800 | 9.4817 | 9.6008 | DIAGNOSTIC (ground-truth informed) |
| Toronto3D | unrestricted | 0.6805 | 0.9926 | 0.8951 | 0.9896 | 0.9082 | 21.4661 | 18.8013 | DIAGNOSTIC (ground-truth informed) |
| ParisLille3D | budget_0.05 | 0.8004 | 0.9959 | 0.8874 | 0.9918 | 0.8961 | 8.7029 | 4.1301 | DIAGNOSTIC (ground-truth informed) |
| ParisLille3D | budget_0.02 | 0.8004 | 0.9959 | 0.8469 | 0.9879 | 0.8510 | 4.6520 | 2.5831 | DIAGNOSTIC (ground-truth informed) |
| ParisLille3D | budget_0.10 | 0.8004 | 0.9959 | 0.9110 | 0.9942 | 0.9213 | 11.0617 | 4.9524 | DIAGNOSTIC (ground-truth informed) |
| ParisLille3D | unrestricted | 0.8004 | 0.9959 | 0.9175 | 0.9951 | 0.9282 | 11.7170 | 5.4176 | DIAGNOSTIC (ground-truth informed) |


**T26_oracle_gap** — Remaining Oracle gap and exploited fraction (seed mean, canonical op)

| dataset | method | oracle | method_mIoU | E0_mIoU | oracle_mIoU | oracle_improvement_pp | remaining_gap_pp | exploited_fraction |
|---|---|---|---|---|---|---|---|---|
| Toronto3D | E1 | unrestricted | 0.6911 | 0.6805 | 0.8951 | 21.4661 | 20.4071 | 0.0493 |
| Toronto3D | E2 | budget_0.05 | 0.6917 | 0.6805 | 0.7290 | 4.8530 | 3.7332 | 0.2307 |
| Toronto3D | E3_CPAR | budget_0.05 | 0.6923 | 0.6805 | 0.7290 | 4.8530 | 3.6701 | 0.2437 |
| Toronto3D | E4_Rule | budget_0.05 | 0.6926 | 0.6805 | 0.7290 | 4.8530 | 3.6409 | 0.2498 |
| Toronto3D | E4_LG_CPAR | budget_0.05 | 0.6925 | 0.6805 | 0.7290 | 4.8530 | 3.6499 | 0.2479 |
| Toronto3D | E5_Dynamic | budget_0.05 | 0.6926 | 0.6805 | 0.7290 | 4.8530 | 3.6431 | 0.2493 |
| Toronto3D | E6_Dynamic_Rule | budget_0.05 | 0.6919 | 0.6805 | 0.7290 | 4.8530 | 3.7116 | 0.2352 |
| Toronto3D | E6_Dynamic_LG | budget_0.05 | 0.6924 | 0.6805 | 0.7290 | 4.8530 | 3.6608 | 0.2457 |
| Toronto3D | E1_gated | budget_0.05 | 0.6921 | 0.6805 | 0.7290 | 4.8530 | 3.6917 | 0.2393 |
| ParisLille3D | E1 | unrestricted | 0.8123 | 0.8004 | 0.9175 | 11.7170 | 10.5296 | 0.1013 |
| ParisLille3D | E2 | budget_0.05 | 0.8139 | 0.8004 | 0.8874 | 8.7029 | 7.3491 | 0.1556 |
| ParisLille3D | E3_CPAR | budget_0.05 | 0.8150 | 0.8004 | 0.8874 | 8.7029 | 7.2367 | 0.1685 |
| ParisLille3D | E4_Rule | budget_0.05 | 0.8150 | 0.8004 | 0.8874 | 8.7029 | 7.2437 | 0.1677 |
| ParisLille3D | E4_LG_CPAR | budget_0.05 | 0.8160 | 0.8004 | 0.8874 | 8.7029 | 7.1382 | 0.1798 |
| ParisLille3D | E5_Dynamic | budget_0.05 | 0.8135 | 0.8004 | 0.8874 | 8.7029 | 7.3878 | 0.1511 |
| ParisLille3D | E6_Dynamic_Rule | budget_0.05 | 0.8156 | 0.8004 | 0.8874 | 8.7029 | 7.1814 | 0.1748 |
| ParisLille3D | E6_Dynamic_LG | budget_0.05 | 0.8142 | 0.8004 | 0.8874 | 8.7029 | 7.3255 | 0.1583 |
| ParisLille3D | E1_gated | budget_0.05 | 0.8146 | 0.8004 | 0.8874 | 8.7029 | 7.2839 | 0.1631 |

