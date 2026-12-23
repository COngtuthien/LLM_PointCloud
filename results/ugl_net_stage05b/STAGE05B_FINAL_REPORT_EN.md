# Stage 05B final report — refinement calibration, error diagnostics and LLM-teacher readiness

Status: **STAGE05B_COMPLETED_WITH_LIMITATIONS**  ·  generated 2026-12-12T21:26:07+07:00

Post-hoc analysis of the 12 existing Stage 05 checkpoints on cached validation features. No training, no checkpoint modification, no held-out inference, no E3, no LLM/API call. Calibration and assessment subsets are spatial parts of the validation split that was already used for checkpoint selection, so results are development-data evidence, not an independent test.

## Execution summary
- Checkpoints analysed: 12 refinement + 2 frozen backbones (hashes identical before and after: manifests/checkpoint_hashes.json).
- Reproduction of Stage 05: max |ΔmIoU| 0.0e+00, max |ΔOA| 0.0e+00.
- Configurations per dataset (E1: 4 budgets × 15 thresholds; E2: 3 × 15; E0) evaluated on calibration, assessment and full splits for each seed: 2022 evaluations in total.

## Toronto-3D

The pre-declared rule selected **budget 2 %, threshold 0.30** (PRIMARY; 1/45 configurations primary-feasible on calibration). Calibration: ΔmIoU +0.003 ± 0.031 pp, ΔOA +0.008 pp; diagnostic assessment: ΔmIoU +1.02 ± 0.05 pp, ΔOA -0.002 pp; full validation (descriptive): ΔmIoU +0.53 pp, ΔOA -0.022 pp. **Caveat:** the calibration gain is below the pre-declared 0.05 pp tolerance — practically no evidence of improvement; the setting was selected only because it was the sole formally feasible one. **On the diagnostic assessment subset the setting does not satisfy both conditions (mIoU > E0 and OA ≥ E0).**

**Diagnostic assessment subset:**

| Method | mIoU (mean ± SD) | OA (mean ± SD) | ΔmIoU (pp) | ΔOA (pp) | Corrected | Corrupted | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.7569 | 0.9256 | +0.00 | +0.000 | 0 | 0 | +0 |
| E1 | 0.7889 ± 0.0034 | 0.8965 ± 0.0106 | +3.20 | -2.907 | 35,619 | 73,818 | -38,199 |
| E1 + gate 5 % | 0.7817 ± 0.0014 | 0.9211 ± 0.0002 | +2.48 | -0.454 | 18,557 | 24,520 | -5,964 |
| E2 original (5 %, 0.50) | 0.7830 ± 0.0007 | 0.9226 ± 0.0007 | +2.61 | -0.303 | 18,814 | 22,798 | -3,984 |
| E2 calibrated (2 %, 0.30) | 0.7671 ± 0.0005 | 0.9256 ± 0.0003 | +1.02 | -0.002 | 8,535 | 8,565 | -30 |

**Full validation (descriptive):**

| Method | mIoU (mean ± SD) | OA (mean ± SD) | ΔmIoU (pp) | ΔOA (pp) | Corrected | Corrupted | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.7666 | 0.9377 | +0.00 | +0.000 | 0 | 0 | +0 |
| E1 | 0.7728 ± 0.0014 | 0.9047 ± 0.0070 | +0.62 | -3.303 | 86,704 | 218,384 | -131,679 |
| E1 + gate 5 % | 0.7774 ± 0.0010 | 0.9300 ± 0.0006 | +1.08 | -0.767 | 39,820 | 70,379 | -30,558 |
| E2 original (5 %, 0.50) | 0.7788 ± 0.0003 | 0.9331 ± 0.0007 | +1.22 | -0.460 | 43,512 | 61,832 | -18,320 |
| E2 calibrated (2 %, 0.30) | 0.7719 ± 0.0001 | 0.9375 ± 0.0001 | +0.53 | -0.022 | 23,032 | 23,898 | -866 |

Most improved classes (E2 original, full): Road_marking +6.86, Fence +1.42, Building +0.89; most degraded: Car -0.92, Road -0.91.

## Paris-Lille-3D

The pre-declared rule selected **budget 2 %, threshold 0.75** (PRIMARY; 10/45 configurations primary-feasible on calibration). Calibration: ΔmIoU +0.632 ± 0.040 pp, ΔOA +0.009 pp; diagnostic assessment: ΔmIoU +0.68 ± 0.09 pp, ΔOA +0.072 pp; full validation (descriptive): ΔmIoU +0.70 pp, ΔOA +0.042 pp.

**Diagnostic assessment subset:**

| Method | mIoU (mean ± SD) | OA (mean ± SD) | ΔmIoU (pp) | ΔOA (pp) | Corrected | Corrupted | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.8605 | 0.9887 | +0.00 | +0.000 | 0 | 0 | +0 |
| E1 | 0.8674 ± 0.0007 | 0.9899 ± 0.0003 | +0.69 | +0.116 | 15,413 | 8,475 | +6,938 |
| E1 + gate 5 % | 0.8685 ± 0.0004 | 0.9899 ± 0.0003 | +0.80 | +0.116 | 15,059 | 8,096 | +6,963 |
| E2 original (5 %, 0.50) | 0.8669 ± 0.0017 | 0.9899 ± 0.0000 | +0.65 | +0.115 | 15,658 | 8,736 | +6,923 |
| E2 calibrated (2 %, 0.75) | 0.8673 ± 0.0009 | 0.9895 ± 0.0001 | +0.68 | +0.072 | 8,093 | 3,783 | +4,310 |

**Full validation (descriptive):**

| Method | mIoU (mean ± SD) | OA (mean ± SD) | ΔmIoU (pp) | ΔOA (pp) | Corrected | Corrupted | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.9054 | 0.9883 | +0.00 | +0.000 | 0 | 0 | +0 |
| E1 | 0.9133 ± 0.0003 | 0.9886 ± 0.0001 | +0.79 | +0.023 | 33,540 | 30,293 | +3,247 |
| E1 + gate 5 % | 0.9137 ± 0.0002 | 0.9886 ± 0.0001 | +0.83 | +0.026 | 32,736 | 29,102 | +3,634 |
| E2 original (5 %, 0.50) | 0.9129 ± 0.0012 | 0.9886 ± 0.0000 | +0.75 | +0.031 | 34,400 | 30,094 | +4,306 |
| E2 calibrated (2 %, 0.75) | 0.9124 ± 0.0006 | 0.9887 ± 0.0000 | +0.70 | +0.042 | 19,046 | 13,259 | +5,787 |

Most improved classes (E2 original, full): Trash_can +3.38, Bollard +2.18, Pedestrian +0.99; most degraded: Barrier -0.83, Building -0.07.

## Answers to the Stage 05B questions

1. **Can a more conservative SWITCH threshold improve Toronto-3D OA?** Yes, but only by giving up mIoU. At the 5 % gate, full-split ΔOA goes from -0.610 pp (t = 0.30) to +0.184 pp (t = 0.99) and first reaches ≥ 0 at t = 0.90, while ΔmIoU falls from +1.21 to +0.56 pp. On the calibration subset every 5 % setting loses mIoU (best -0.34 pp). Picking a point from full-split results would be post-hoc selection and was not done.
2. **Can E2 improve mIoU while maintaining E0 OA?** Paris-Lille-3D: yes — the calibrated setting gives +0.68 pp mIoU and +0.072 pp OA on the assessment subset (the original E2 also keeps OA ≥ E0 there). Toronto-3D: the only setting meeting both conditions on calibration is 2 %/0.30 with a negligible +0.003 pp gain; on assessment it gives +1.02 pp mIoU with -0.002 pp OA (≈ E0, formally slightly below).
3. **Optimal justified operating point per dataset (pre-declared rule)?** Toronto-3D: 2 % gate, threshold 0.30 (PRIMARY); Paris-Lille-3D: 2 % gate, threshold 0.75 (PRIMARY).
4. **Does it remain effective on the diagnostic assessment subset?** Paris-Lille-3D: yes (mIoU and OA both above E0). Toronto-3D: mIoU yes (+1.02 pp), OA -0.002 pp — reported as a (marginal) failure of the OA condition. The calibration and assessment subsets disagree strongly on Toronto-3D.
5. **Improvement after excluding Road_marking (diagnostic 7-class mean)?** Full validation: E2 original +1.22 pp (8-class) vs +0.42 pp (7-class); E2 calibrated +0.53 vs +0.33 pp. Road_marking accounts for 70 % of the original E2 mIoU gain (assessment: 52 %). The official 8-class mIoU remains the reported metric.
6. **Does E2 outperform probability-only decision rules?** Inside the gate, yes: higher AUROC/AUPRC on all three targets and, at the same number of switches, a larger mIoU gain than the probability-only rules (details and the Toronto-3D net-correction caveat in PROBABILITY_ONLY_CONTROL_REPORT.md; C11, C11b, BF10). Over all voxels the probability margin is the better error detector, which is why it is used as the gate.
7. **Class pairs with the largest remaining recoverable errors?** Toronto-3D: Road_marking->Road (18,746), Road->Road_marking (7,316), Car->Road (3,564); Paris-Lille-3D: Building->Barrier (18,723), Barrier->Natural (8,110), Ground->Building (5,948) (raw points inside the 5 % gate left unswitched by E2).
8. **Class pairs producing the most harmful corrections?** Toronto-3D: Road->Road_marking (51,310), Road->Car (3,475), Fence->Building (1,936); Paris-Lille-3D: Barrier->Building (10,625), Natural->Barrier (4,948), Ground->Building (2,966).
9. **Theoretical improvement remaining for E3?** Toronto-3D: 5 % voxel oracle +4.89 pp vs E0, +3.67 pp vs original E2, +4.36 pp vs calibrated E2; Paris-Lille-3D: 5 % voxel oracle +4.13 pp vs E0, +3.38 pp vs original E2, +3.43 pp vs calibrated E2 (full validation). THEORETICAL UPPER BOUND — NOT ACTUAL LLM PERFORMANCE.
10. **Is the training cache representative of validation errors?** No — predictions are in-sample: voxel error rate train vs validation 4.5 % vs 6.1 % (Toronto-3D) and 0.65 % vs 1.77 % (Paris-Lille-3D), with much larger gaps for rare classes. Geometry descriptors shift little.
11. **Which examples should Gemini receive in the pilot?** The label-free natural sample from pilot-assessment tiles (stratified by directed pair, one anchor per 5 m cell), emphasising pairs with large recoverable error and geometric separability, plus the separate label-balanced diagnostic subset; prompt-development anchors only for prompt design.
12. **Which examples should be deprioritised?** Road ↔ Road_marking (paint is invisible to XYZ), points whose label lies outside the top-2 (unrecoverable by a Top-2 decision), and very rare pairs (Bollard, Trash_can, Pedestrian) whose few examples cannot support conclusions.
13. **Is E2 strong enough to be a fair E3 control?** Yes as a control: it is reproducible (exact reproduction; seed SD of mIoU at its operating point 0.03 pp on Toronto-3D and 0.12 pp on Paris-Lille-3D), it beats probability-only rules at equal switch counts, and it is matched to E3 in every element except supervision. Its Toronto-3D gain is narrow (Road_marking-driven, OA cost), which E3 must be judged against honestly.
14. **Unresolved blockers before using the Gemini API?** Yes: dataset permission for external processing (both datasets: EXTERNAL_API_PERMISSION_NOT_YET_VERIFIED), provider terms/price/model availability, explicit authorisation of Stage 06, and the in-sample training cache.

## Recommendation
- Keep the original E2 (5 %, 0.50) as the matched-policy control for E3 and the calibrated E2 as the second, OA-conservative reference; do not replace the original protocol.
- Smallest next step: resolve the dataset/API permission questions and decide whether to run the small out-of-sample backbone experiment (DISTRIBUTION_SHIFT_REPORT.md) before Stage 06. Stage 06 was not started.

Detailed reports: CALIBRATION_REPORT.md, PROBABILITY_ONLY_CONTROL_REPORT.md, CLASS_PAIR_DIAGNOSTICS.md, ORACLE_HEADROOM_REPORT.md, DISTRIBUTION_SHIFT_REPORT.md, GEMINI_TEACHER_READINESS.md, E3_MATCHED_COMPARISON_PROTOCOL.md. Tables C01–C15 in tables/, figures BF01–BF14 in figures/.
