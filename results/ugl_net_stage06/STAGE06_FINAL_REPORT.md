# Stage 06 final report — GPT-6.1 Terra offline teacher

Status: **STAGE06_07_COMPLETED_TEACHER_REJECTED** · 2026-12-12T23:02:36+07:00

## Teacher configuration (frozen before the pilot responses were read)
- Model and versions: model `gpt-6.1-terra`, prompt `teacher_prompt_v1`, schema `teacher_output_v1`, payload `teacher_payload_v1`.
- Request settings: reasoning effort `low`, max_output_tokens 600, store=false.
- Frozen-config sha256: e40ee667cf7bebc0…, frozen at 2026-12-12T22:56:33.
- Acceptance rule: pre-declared in configs/ugl_net/teacher_openai.yaml (frozen copy in the config).

## Prompt development (30 samples per dataset; not used for assessment or training)
- Toronto-3D: 30 requests {'VALID': 17, 'ABSTAIN': 13}; max output tokens observed 146 (reasoning 88).
- Paris-Lille-3D: 30 requests {'ABSTAIN': 14, 'VALID': 16}; max output tokens observed 189 (reasoning 132).

## Frozen pilot — response quality

| dataset | population | n | valid_rate | non_abstention_coverage | abstentions | invalid | gt_in_top2 | teacher_candidate_accuracy | teacher_AUROC | teacher_minus_E2_acc_pp | CI95_low | CI95_high | teacher_vs_E2_disagree | cost_usd | cost_per_beneficial_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | natural | 170 | 1.000 | 0.459 | 92 | 0 | 0.782 | 0.836 | 0.872 | -18.431 | -25.294 | -12.157 | 57.333 | 0.144 | 0.008 |
| Toronto-3D | label_balanced | 50 | 1.000 | 0.540 | 23 | 0 | 1.000 | 0.815 | 0.869 | -24.000 | -38.667 | -10.000 | 17.333 | 0.042 | 0.004 |
| Paris-Lille-3D | natural | 167 | 1.000 | 0.677 | 54 | 0 | 0.910 | 0.953 | 0.976 | -9.381 | -14.770 | -4.192 | 28.000 | 0.142 | 0.013 |
| Paris-Lille-3D | label_balanced | 50 | 1.000 | 0.520 | 24 | 0 | 1.000 | 0.846 | 0.917 | -25.333 | -39.333 | -12.650 | 17.333 | 0.043 | 0.004 |

## Frozen pilot — teacher vs E0 / E2 / probability-only (same samples)

| dataset | population | rule | n | accuracy | switched | beneficial | harmful | net | HCR |
|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | natural | teacher (GPT-6.1 Terra) | 170 | 0.559 | 27.000 | 19.000 | 4.000 | 15.000 | 0.050 |
| Toronto-3D | natural | E0 (keep Top-1) | 170 | 0.471 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | natural | E2 conditional (3-seed mean) | 170 | 0.743 | 74.333 | 51.000 | 4.667 | 46.333 | 0.058 |
| Toronto-3D | natural | E2 5 % gate (3-seed mean) | 170 | 0.725 | 69.333 | 48.000 | 4.667 | 43.333 | 0.058 |
| Toronto-3D | natural | probability-only, matched count | 170 | 0.476 | 27.000 | 14.000 | 13.000 | 1.000 | 0.163 |
| Toronto-3D | label_balanced | teacher (GPT-6.1 Terra) | 50 | 0.700 | 10.000 | 10.000 | 0.000 | 10.000 | 0.000 |
| Toronto-3D | label_balanced | E0 (keep Top-1) | 50 | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | label_balanced | E2 conditional (3-seed mean) | 50 | 0.940 | 26.667 | 24.333 | 2.333 | 22.000 | 0.093 |
| Toronto-3D | label_balanced | E2 5 % gate (3-seed mean) | 50 | 0.947 | 26.333 | 24.333 | 2.000 | 22.333 | 0.080 |
| Toronto-3D | label_balanced | probability-only, matched count | 50 | 0.500 | 10.000 | 5.000 | 5.000 | 0.000 | 0.200 |
| Paris-Lille-3D | natural | teacher (GPT-6.1 Terra) | 167 | 0.784 | 17.000 | 11.000 | 3.000 | 8.000 | 0.024 |
| Paris-Lille-3D | natural | E0 (keep Top-1) | 167 | 0.737 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | natural | E2 conditional (3-seed mean) | 167 | 0.878 | 35.667 | 27.000 | 3.333 | 23.667 | 0.027 |
| Paris-Lille-3D | natural | E2 5 % gate (3-seed mean) | 167 | 0.878 | 35.667 | 27.000 | 3.333 | 23.667 | 0.027 |
| Paris-Lille-3D | natural | probability-only, matched count | 167 | 0.719 | 17.000 | 7.000 | 10.000 | -3.000 | 0.081 |
| Paris-Lille-3D | label_balanced | teacher (GPT-6.1 Terra) | 50 | 0.680 | 11.000 | 10.000 | 1.000 | 9.000 | 0.040 |
| Paris-Lille-3D | label_balanced | E0 (keep Top-1) | 50 | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | label_balanced | E2 conditional (3-seed mean) | 50 | 0.933 | 25.000 | 23.333 | 1.667 | 21.667 | 0.067 |
| Paris-Lille-3D | label_balanced | E2 5 % gate (3-seed mean) | 50 | 0.933 | 25.000 | 23.333 | 1.667 | 21.667 | 0.067 |
| Paris-Lille-3D | label_balanced | probability-only, matched count | 50 | 0.600 | 11.000 | 8.000 | 3.000 | 5.000 | 0.120 |

## Pre-declared acceptance decision (natural pilot)

| dataset | decision | 1_valid_rate | 2_coverage | 3_beneficial | 4_acc_gain_vs_E2 | 5_net_positive | 6_hcr_vs_E2 | 7_generation_candidates | teacher_minus_E2_acc_pp | teacher_minus_E2_HCR_pp | recoverable_anchors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | FAIL | True | True | True | False | True | True | True | -18.43 | -0.83 | 53 |
| Paris-Lille-3D | FAIL | True | True | True | False | True | True | True | -9.38 | -0.27 | 29 |

## API expenditure (application ledger, reconciled from usage reported by the API)

| phase | ledger_entries | requests | input_tokens | output_tokens | reasoning_tokens | reconciled_usd | unresolved |
|---|---|---|---|---|---|---|---|
| preflight | 2.0000 | 2.0000 | 2414.0000 | 298.0000 | 185.0000 | 0.0028 | 0.0000 |
| prompt_development | 60.0000 | 60.0000 | 73479.0000 | 5575.0000 | 2135.0000 | 0.1014 | 0.0000 |
| pilot | 2.0000 | 437.0000 | 536,528 | 41311.0000 | 16167.0000 | 0.3715 | 0.0000 |
| TOTAL | 64.0000 | 499.0000 | 612,421 | 47184.0000 | 18487.0000 | 0.4757 | 0.0000 |

- Reconciled: 0.4757 USD.
- Unresolved reservations: 0.0000 USD.
- Remaining safe application budget: 3.8243 USD (authorised 4.50 USD, including a 0.20 USD reserve).
- These are application-side estimates. They are not the provider balance and not a billing hard stop.

## Notes
- Pilot responses were never used as training targets; prompt-development samples were never assessed.
- Validation and held-out data were never transmitted.
- The pilot is small (natural n ≈ 170 per dataset); paired confidence intervals are descriptive.
- SYNTHETIC mock runs exercised the code only and are not reported as teacher results.
