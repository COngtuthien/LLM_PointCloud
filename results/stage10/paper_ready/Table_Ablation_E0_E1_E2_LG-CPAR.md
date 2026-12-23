**Table_Ablation_E0_E1_E2_LG-CPAR** — Progressive ablation (held-out mIoU %, validation-selected; E0 single backbone, E1/E2/LG-CPAR mean ± SD over 3 refinement seeds)

| dataset | stage | method | seeds | mIoU | mIoU_sd | OA | delta_vs_previous_pp | delta_vs_E0_pp |
|---|---|---|---|---|---|---|---|---|
| Toronto3D | E0 | E0 Structural Baseline | 1 | 68.05 | N/A | 94.30 | N/A | 0.00 |
| Toronto3D | E1 | E1 Context-Aware Feature Fusion | 3 | 69.11 | 0.30 | 91.14 | 1.06 | 1.06 |
| Toronto3D | E2 | E2 Uncertainty-Guided Selective Refinement | 3 | 69.17 | 0.08 | 93.68 | 0.06 | 1.12 |
| Toronto3D | LG-CPAR | LG-CPAR (Proposed) | 3 | 69.25 | 0.09 | 93.66 | 0.08 | 1.20 |
| ParisLille3D | E0 | E0 Structural Baseline | 1 | 80.04 | N/A | 98.35 | N/A | 0.00 |
| ParisLille3D | E1 | E1 Context-Aware Feature Fusion | 3 | 81.23 | 0.22 | 98.42 | 1.19 | 1.19 |
| ParisLille3D | E2 | E2 Uncertainty-Guided Selective Refinement | 3 | 81.39 | 0.42 | 98.41 | 0.17 | 1.35 |
| ParisLille3D | LG-CPAR | LG-CPAR (Proposed) | 3 | 81.60 | 0.15 | 98.42 | 0.21 | 1.56 |
