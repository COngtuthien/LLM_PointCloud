# Stage 07 Revised — LG-CPAR final report (English)

Generated 2026-12-13T08:48:28+07:00 from saved artifacts. Final status: **STAGE07_REVISED_COMPLETED_NO_IMPROVEMENT**.

## Scientific answers

1. E3-CPAR − E2: Toronto-3D -0.03 pp (W/T/L 0/2/1); Paris-Lille-3D +0.05 pp (W/T/L 2/0/1)
2. E4-Rule − E3-CPAR: Toronto-3D -0.01 pp (W/T/L 0/3/0); Paris-Lille-3D -0.02 pp (W/T/L 0/3/0)
3. E4-LG-CPAR − E3-CPAR: Toronto-3D +0.03 pp (W/T/L 1/2/0); Paris-Lille-3D +0.03 pp (W/T/L 1/2/0)
4. E4-LG-CPAR − E4-Rule (primary language-prior comparison): Toronto-3D +0.03 pp (W/T/L 1/2/0); Paris-Lille-3D +0.05 pp (W/T/L 1/2/0)
5. Toronto-3D E3_minus_E2: per-seed +0.01, -0.06, -0.04; Toronto-3D Rule_minus_E3: per-seed -0.00, +0.00, -0.01; Toronto-3D LG_minus_E3: per-seed +0.05, +0.04, -0.02; Toronto-3D LG_minus_Rule: per-seed +0.06, +0.04, -0.00; Paris-Lille-3D E3_minus_E2: per-seed +0.18, -0.08, +0.05; Paris-Lille-3D Rule_minus_E3: per-seed -0.02, +0.01, -0.04; Paris-Lille-3D LG_minus_E3: per-seed -0.04, -0.03, +0.16; Paris-Lille-3D LG_minus_Rule: per-seed -0.02, -0.04, +0.20
6. Toronto OA vs E2: E3-CPAR -0.07 pp, E4-Rule -0.16 pp, E4-LG-CPAR -0.05 pp
7. Toronto 7-class mean (excl. Road_marking) differences: E3_minus_E2 -0.05 pp; Rule_minus_E3 -0.04 pp; LG_minus_E3 +0.04 pp; LG_minus_Rule +0.08 pp
8. Toronto-3D E3-CPAR: Road–Building (+32 pts vs E2); Toronto-3D E4-Rule: Natural–Building (+91 pts vs E2); Toronto-3D E4-LG-CPAR: Natural–Building (+88 pts vs E2); Paris-Lille-3D E3-CPAR: Building–Barrier (+485 pts vs E2); Paris-Lille-3D E4-Rule: Ground–Barrier (+232 pts vs E2); Paris-Lille-3D E4-LG-CPAR: Building–Natural (+79 pts vs E2)
9. Toronto-3D E3-CPAR: Road–Road_marking (-2418 pts vs E2); Toronto-3D E4-Rule: Road–Road_marking (-5515 pts vs E2); Toronto-3D E4-LG-CPAR: Road–Road_marking (-2075 pts vs E2); Paris-Lille-3D E3-CPAR: Ground–Trash_can (-54 pts vs E2); Paris-Lille-3D E4-Rule: Ground–Building (-326 pts vs E2); Paris-Lille-3D E4-LG-CPAR: Ground–Natural (-329 pts vs E2)
10. Toronto-3D E4-Rule: |learned| 0.171 vs |prior| 0.112, corr(learned, prior) +0.05; Toronto-3D E4-LG-CPAR: |learned| 0.188 vs |prior| 0.119, corr(learned, prior) +0.03; Paris-Lille-3D E4-Rule: |learned| 0.203 vs |prior| 0.100, corr(learned, prior) -0.01; Paris-Lille-3D E4-LG-CPAR: |learned| 0.222 vs |prior| 0.108, corr(learned, prior) -0.18 (corr > 0: learned part reinforces the prior; < 0: compensates; ≈ 0: independent)
11. Inference-only prior swaps in trained E4-LG-CPAR: Toronto-3D: neutral +0.050 pp, rule +0.076 pp, shuffled_llm -0.026 pp; Paris-Lille-3D: neutral -0.150 pp, rule -0.052 pp, shuffled_llm -0.200 pp
12. Capacity control: all three variants have identical trainable parameters and differ only in the frozen prior. Gains common to E3/Rule/LG are attributable to the modulation architecture; only LG − Rule and LG − E3 isolate the GPT prior (see Q3/Q4).
13. Offline inference check passed=True: openai imported=False, API key env present=False, network attempts=0
14. Toronto: +1386 trainable parameters, head latency 0.081s → 0.089s on 1.9 M voxels; prior buffer 2560 bytes
15. Stage 07 Revised 0.2488 USD; cumulative 0.9196 USD; remaining safe 3.3804 USD
16. Suitable as a small-conference contribution only to the extent supported by outcome E (no meaningful improvement); report as validation evidence with three refinement seeds, a single frozen backbone and no held-out confirmation yet.
17. Frozen rule selects E2; Stage 08 readiness: NOT_RECOMMENDED_WITHOUT_FURTHER_EVIDENCE (decision for the research owner; Stage 08 is not launched).

## Main results

| dataset | method | mIoU | OA | mAcc | macro_F1 | seeds |
|---|---|---|---|---|---|---|
| Toronto-3D | E0 | 76.66 | 93.77 | 83.21 | 82.18 | - |
| Toronto-3D | E2 | 77.88 ± 0.03 | 93.31 ± 0.07 | 84.35 ± 0.07 | 83.89 ± 0.04 | 3 |
| Toronto-3D | E3-CPAR | 77.85 ± 0.01 | 93.24 ± 0.20 | 84.41 ± 0.17 | 83.89 ± 0.04 | 3 |
| Toronto-3D | E4-Rule | 77.85 ± 0.01 | 93.15 ± 0.17 | 84.52 ± 0.24 | 83.92 ± 0.09 | 3 |
| Toronto-3D | E4-LG-CPAR | 77.88 ± 0.04 | 93.26 ± 0.18 | 84.41 ± 0.22 | 83.89 ± 0.09 | 3 |
| Paris-Lille-3D | E0 | 90.54 | 98.83 | 94.25 | 94.81 | - |
| Paris-Lille-3D | E2 | 91.29 ± 0.12 | 98.86 ± 0.00 | 93.42 ± 0.10 | 95.24 ± 0.07 | 3 |
| Paris-Lille-3D | E3-CPAR | 91.34 ± 0.03 | 98.87 ± 0.01 | 93.57 ± 0.09 | 95.27 ± 0.02 | 3 |
| Paris-Lille-3D | E4-Rule | 91.32 ± 0.00 | 98.86 ± 0.01 | 93.46 ± 0.08 | 95.27 ± 0.01 | 3 |
| Paris-Lille-3D | E4-LG-CPAR | 91.37 ± 0.13 | 98.86 ± 0.01 | 93.40 ± 0.12 | 95.29 ± 0.09 | 3 |


## Paired comparisons

| dataset | comparison | per_seed_dmIoU_pp | mean_dmIoU_pp | sd_pp | W/T/L | mean_dOA_pp | block_bootstrap_95CI_pp |
|---|---|---|---|---|---|---|---|
| Toronto-3D | A_E3_minus_E2 | +0.01 / -0.06 / -0.04 | -0.0295 | 0.0354 | 0/2/1 | -0.0719 | [-0.10, +0.03] |
| Toronto-3D | B_Rule_minus_E3 | -0.00 / +0.00 / -0.01 | -0.0056 | 0.0077 | 0/3/0 | -0.0846 | [-0.07, +0.05] |
| Toronto-3D | C_LG_minus_E3 | +0.05 / +0.04 / -0.02 | 0.0261 | 0.0377 | 1/2/0 | 0.0204 | [-0.05, +0.09] |
| Toronto-3D | D_LG_minus_Rule | +0.06 / +0.04 / -0.00 | 0.0317 | 0.0310 | 1/2/0 | 0.1050 | [-0.04, +0.10] |
| Paris-Lille-3D | A_E3_minus_E2 | +0.18 / -0.08 / +0.05 | 0.0517 | 0.1302 | 2/0/1 | 0.0112 | [-0.22, +0.19] |
| Paris-Lille-3D | B_Rule_minus_E3 | -0.02 / +0.01 / -0.04 | -0.0184 | 0.0255 | 0/3/0 | -0.0134 | [-0.24, +0.20] |
| Paris-Lille-3D | C_LG_minus_E3 | -0.04 / -0.03 / +0.16 | 0.0298 | 0.1099 | 1/2/0 | -0.0132 | [-0.09, +0.32] |
| Paris-Lille-3D | D_LG_minus_Rule | -0.02 / -0.04 / +0.20 | 0.0483 | 0.1327 | 1/2/0 | 0.0002 | [-0.13, +0.39] |


## Decision

| dataset | E3−E2 (pp) | Rule−E3 (pp) | LG−E3 (pp) | LG−Rule (pp) | LG strong evidence |
|---|---|---|---|---|---|
| Toronto-3D | -0.03 | -0.01 | 0.03 | 0.03 | False |
| Paris-Lille-3D | 0.05 | -0.02 | 0.03 | 0.05 | False |
| decision | outcome E | no meaningful improvement | selected E2 | NOT_RECOMMENDED_WITHOUT_FURTHER_EVIDENCE | acceptable improvement: {'E3_CPAR': False, 'E4_Rule': False, 'E4_LG_CPAR': False} |


## Limitations

- Validation-only evidence; the held-out L002 / Lille2 splits and the official test set were not evaluated.
- One frozen PointNet++ backbone; three refinement seeds capture refinement-head variability only.
- The spatial block bootstrap captures spatial evaluation uncertainty only (not training variability).
- The rule prior was written by the AI agent (deterministic rule-based control with no dedicated LLM-generated pair-prior responses); it is not an independent human expert prior.
- The GPT prior is generic class-pair knowledge produced from class names and definitions only; no sample data, labels or statistics were sent. Its usefulness is judged only by the matched E4-LG vs E4-Rule / E3 comparison.
- The remote Linux account is shared; provider data handling follows the OpenAI terms (store=false requested; zero data retention is not claimed).

## Figures

- figures/F01_lgcpar_architecture.png / .pdf
- figures/F02_modulation_mechanism.png / .pdf
- figures/F03_prior_bank_comparison.png / .pdf
- figures/F04_pair_prior_heatmaps.png / .pdf
- figures/F05_rule_gpt_agreement.png / .pdf
- figures/F06_effective_modulation.png / .pdf
- figures/F07_training_curves.png / .pdf
- figures/F08_multiseed_miou.png / .pdf
- figures/F09_oa_miou_tradeoff.png / .pdf
- figures/F10_per_class_iou_delta.png / .pdf
- figures/F11_beneficial_harmful.png / .pdf
- figures/F12_candidate_pair_performance.png / .pdf
- figures/F13_prior_intervention.png / .pdf
- figures/F14_parameters_latency.png / .pdf
- figures/F15_api_expenditure.png / .pdf
