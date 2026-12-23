# Stage 05B — Calibration report (post-hoc, development data)

**Nature of the evidence.** The 12 Stage 05 checkpoints were selected on the complete original validation split. The calibration and diagnostic-assessment subsets below are spatial parts of that same split, so the assessment is a *post-hoc development-data assessment*, not an independent test. Held-out scenes (L002, Lille2) and the official test set were not read. No model was trained or modified.

## Partition (fixed before any threshold result)
- Method: equal_count_stripes_principal_axis, 6 equal-count stripes per validation scene perpendicular to the principal horizontal axis; even stripes → calibration, odd → assessment; voxels within 1.0 m of an internal stripe boundary belong to neither (buffer). Deterministic, no random seed.
- Inventory, class shares, minimum calibration–assessment distance: `tables/C02_subset_inventory`.
- Toronto-3D: the validation regions are short and dense, so the 2 m buffer removes about a quarter of the voxels, and the class mix differs between subsets (Road_marking assessment 4.22 %, buffer 3.05 %, calibration 1.70 %). The partition was not redesigned after seeing results.

## Decision rule (pre-declared in configs/ugl_net/stage05b.yaml)
- Candidates: E2 × budgets {2, 5, 10} % × 15 thresholds (switch iff score ≥ t), one common setting for the 3 seeds; E0 computed on the same subset.
- Primary: mean mIoU > E0 and mean OA ≥ E0; maximise mean mIoU; ties within 0.05 pp → higher OA, fewer corrupted points, smaller budget, higher threshold. Secondary (trade-off): ΔmIoU > 0, ΔOA ≥ −0.10 pp, HCR ≤ 0.8 × original. Otherwise retain the original E2.

## Reproduction
- All 12 checkpoints re-applied to the cached validation features: max |ΔmIoU| = 0.0e+00, max |ΔOA| = 0.0e+00, identical corrected / corrupted / switched counts (C01). The SWITCH score is sigmoid(head logit) of a class-weighted BCE head: a *decision score*, not a calibrated probability.

## Toronto-3D

The pre-declared rule selected **budget 2 %, threshold 0.30** (PRIMARY; 1/45 configurations primary-feasible on calibration). Calibration: ΔmIoU +0.003 ± 0.031 pp, ΔOA +0.008 pp; diagnostic assessment: ΔmIoU +1.02 ± 0.05 pp, ΔOA -0.002 pp; full validation (descriptive): ΔmIoU +0.53 pp, ΔOA -0.022 pp. **Caveat:** the calibration gain is below the pre-declared 0.05 pp tolerance — practically no evidence of improvement; the setting was selected only because it was the sole formally feasible one. **On the diagnostic assessment subset the setting does not satisfy both conditions (mIoU > E0 and OA ≥ E0).**

### Calibration subset (selection data)

| Method | mIoU (mean ± SD) | OA (mean ± SD) | ΔmIoU (pp) | ΔOA (pp) | Corrected | Corrupted | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.7431 | 0.9371 | +0.00 | +0.000 | 0 | 0 | +0 |
| E1 | 0.7091 ± 0.0015 | 0.8964 ± 0.0099 | -3.39 | -4.062 | 26,890 | 87,522 | -60,632 |
| E1 + gate 5 % | 0.7364 ± 0.0018 | 0.9276 ± 0.0004 | -0.67 | -0.948 | 12,409 | 26,559 | -14,151 |
| E2 original (5 %, 0.50) | 0.7396 ± 0.0008 | 0.9322 ± 0.0010 | -0.34 | -0.483 | 15,956 | 23,169 | -7,212 |
| E2 calibrated (2 %, 0.30) | 0.7431 ± 0.0003 | 0.9371 ± 0.0001 | +0.00 | +0.008 | 10,244 | 10,124 | +120 |

### Diagnostic assessment subset (not used for selection)

| Method | mIoU (mean ± SD) | OA (mean ± SD) | ΔmIoU (pp) | ΔOA (pp) | Corrected | Corrupted | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.7569 | 0.9256 | +0.00 | +0.000 | 0 | 0 | +0 |
| E1 | 0.7889 ± 0.0034 | 0.8965 ± 0.0106 | +3.20 | -2.907 | 35,619 | 73,818 | -38,199 |
| E1 + gate 5 % | 0.7817 ± 0.0014 | 0.9211 ± 0.0002 | +2.48 | -0.454 | 18,557 | 24,520 | -5,964 |
| E2 original (5 %, 0.50) | 0.7830 ± 0.0007 | 0.9226 ± 0.0007 | +2.61 | -0.303 | 18,814 | 22,798 | -3,984 |
| E2 calibrated (2 %, 0.30) | 0.7671 ± 0.0005 | 0.9256 ± 0.0003 | +1.02 | -0.002 | 8,535 | 8,565 | -30 |

### Full validation (descriptive only — includes the calibration data)

| Method | mIoU (mean ± SD) | OA (mean ± SD) | ΔmIoU (pp) | ΔOA (pp) | Corrected | Corrupted | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.7666 | 0.9377 | +0.00 | +0.000 | 0 | 0 | +0 |
| E1 | 0.7728 ± 0.0014 | 0.9047 ± 0.0070 | +0.62 | -3.303 | 86,704 | 218,384 | -131,679 |
| E1 + gate 5 % | 0.7774 ± 0.0010 | 0.9300 ± 0.0006 | +1.08 | -0.767 | 39,820 | 70,379 | -30,558 |
| E2 original (5 %, 0.50) | 0.7788 ± 0.0003 | 0.9331 ± 0.0007 | +1.22 | -0.460 | 43,512 | 61,832 | -18,320 |
| E2 calibrated (2 %, 0.30) | 0.7719 ± 0.0001 | 0.9375 ± 0.0001 | +0.53 | -0.022 | 23,032 | 23,898 | -866 |

Replace the original E2 protocol? **no** — the calibrated setting is kept as a second, OA-conservative reference (see E3_MATCHED_COMPARISON_PROTOCOL.md).

## Paris-Lille-3D

The pre-declared rule selected **budget 2 %, threshold 0.75** (PRIMARY; 10/45 configurations primary-feasible on calibration). Calibration: ΔmIoU +0.632 ± 0.040 pp, ΔOA +0.009 pp; diagnostic assessment: ΔmIoU +0.68 ± 0.09 pp, ΔOA +0.072 pp; full validation (descriptive): ΔmIoU +0.70 pp, ΔOA +0.042 pp.

### Calibration subset (selection data)

| Method | mIoU (mean ± SD) | OA (mean ± SD) | ΔmIoU (pp) | ΔOA (pp) | Corrected | Corrupted | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.9245 | 0.9894 | +0.00 | +0.000 | 0 | 0 | +0 |
| E1 | 0.9303 ± 0.0007 | 0.9887 ± 0.0002 | +0.58 | -0.070 | 14,490 | 18,800 | -4,310 |
| E1 + gate 5 % | 0.9307 ± 0.0006 | 0.9888 ± 0.0001 | +0.62 | -0.064 | 14,133 | 18,073 | -3,940 |
| E2 original (5 %, 0.50) | 0.9297 ± 0.0012 | 0.9889 ± 0.0000 | +0.52 | -0.056 | 14,988 | 18,419 | -3,430 |
| E2 calibrated (2 %, 0.75) | 0.9308 ± 0.0004 | 0.9895 ± 0.0000 | +0.63 | +0.009 | 8,851 | 8,281 | +570 |

### Diagnostic assessment subset (not used for selection)

| Method | mIoU (mean ± SD) | OA (mean ± SD) | ΔmIoU (pp) | ΔOA (pp) | Corrected | Corrupted | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.8605 | 0.9887 | +0.00 | +0.000 | 0 | 0 | +0 |
| E1 | 0.8674 ± 0.0007 | 0.9899 ± 0.0003 | +0.69 | +0.116 | 15,413 | 8,475 | +6,938 |
| E1 + gate 5 % | 0.8685 ± 0.0004 | 0.9899 ± 0.0003 | +0.80 | +0.116 | 15,059 | 8,096 | +6,963 |
| E2 original (5 %, 0.50) | 0.8669 ± 0.0017 | 0.9899 ± 0.0000 | +0.65 | +0.115 | 15,658 | 8,736 | +6,923 |
| E2 calibrated (2 %, 0.75) | 0.8673 ± 0.0009 | 0.9895 ± 0.0001 | +0.68 | +0.072 | 8,093 | 3,783 | +4,310 |

### Full validation (descriptive only — includes the calibration data)

| Method | mIoU (mean ± SD) | OA (mean ± SD) | ΔmIoU (pp) | ΔOA (pp) | Corrected | Corrupted | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.9054 | 0.9883 | +0.00 | +0.000 | 0 | 0 | +0 |
| E1 | 0.9133 ± 0.0003 | 0.9886 ± 0.0001 | +0.79 | +0.023 | 33,540 | 30,293 | +3,247 |
| E1 + gate 5 % | 0.9137 ± 0.0002 | 0.9886 ± 0.0001 | +0.83 | +0.026 | 32,736 | 29,102 | +3,634 |
| E2 original (5 %, 0.50) | 0.9129 ± 0.0012 | 0.9886 ± 0.0000 | +0.75 | +0.031 | 34,400 | 30,094 | +4,306 |
| E2 calibrated (2 %, 0.75) | 0.9124 ± 0.0006 | 0.9887 ± 0.0000 | +0.70 | +0.042 | 19,046 | 13,259 | +5,787 |

Replace the original E2 protocol? **no** — the calibrated setting is kept as a second, OA-conservative reference (see E3_MATCHED_COMPARISON_PROTOCOL.md).

## Threshold / budget behaviour
- Figures BF01–BF05, BF14; full grid in `tables/C03_threshold_budget_grid.csv` (every E1/E2 setting × subset).
- Toronto-3D: at the 5 % gate, raising the threshold trades mIoU for OA monotonically on the full split (t = 0.50: +1.22 pp mIoU / -0.460 pp OA; t = 0.90: +0.81 / +0.065 pp), but the calibration subset — with fewer Road_marking points — shows a mIoU loss at every 5 % and 10 % setting (5 %, t = 0.50: -0.34 pp). The two subsets disagree, so no Toronto-3D setting is robustly supported by the calibration data. Settings that look attractive on the full split (e.g. 5 %, t ≥ 0.90) were NOT selected: choosing them would use the assessment data for selection.
- Paris-Lille-3D: results are smooth in the threshold; the 2 % gate dominates on calibration and the chosen setting transfers to the assessment subset.

