# Future budget and sample efficiency (Stage 06C)

> **EXPLORATORY, POST-HOC ANALYSIS** of the 497 real Stage 06 GPT-6.1 Terra responses. The historical Stage 06 decision (teacher REJECTED on both datasets, criterion 4) is unchanged. No API call, no training, no held-out data; additional API cost USD 0.00.

Source: the reconciled Stage 06 ledger (`research_logs/ugl_net_stage06_07/BUDGET_LEDGER.json`). Historical total USD
0.4757 for 499 requests; remaining safe application budget USD 3.8243 (not the provider
balance). **Stage 06C spent USD 0.00.**

## Historical usage by phase
| phase | requests | usd | input_tokens_mean | output_tokens_mean | reasoning_tokens_mean | usd_per_request |
|---|---|---|---|---|---|---|
| preflight | 2 | 0.00281 | 1207.00000 | 149.00000 | 92.50000 | 0.00141 |
| prompt_development | 60 | 0.10135 | 1224.65000 | 92.91667 | 35.58333 | 0.00169 |
| pilot | 437 | 0.37154 | 1227.75286 | 94.53318 | 36.99542 | 0.00085 |

## Unit costs (natural pilot)
Cost per correct response = cost per Policy-A target (teacher correct ⇔ eligible under A).
| dataset | usd_per_batch_response | usd_per_standard_response | usd_per_valid_response | usd_per_answered_response | usd_per_eligible_target_policyA | usd_per_complementary_target_policyB | requests_per_complementary_target_policyB |
|---|---|---|---|---|---|---|---|
| Toronto-3D | 0.00085 | 0.00169 | 0.00085 | 0.00185 | 0.00258 | 0.14454 | 170.00000 |
| Paris-Lille-3D | 0.00085 | 0.00169 | 0.00085 | 0.00126 | 0.00141 | 0.14198 | 167.00000 |

## Scenarios (estimates only; batch pricing 0.50 / 2.50 USD per 1M input / output tokens)
Reserve kept untouched: USD 1.00. Semantic responses assume 450
output tokens (historical decisions: ~95) and +350 input tokens.
| scenario | requests | usd | eligible_targets | note | eligible_targets_policyA | eligible_targets_policyB | usd_per_request |
|---|---|---|---|---|---|---|---|
| historical (actual) | 499 | 0.4757 | – | Stage 06 preflight + prompt development + pilot | – | – | – |
| S1 fresh complementary pilot (2 datasets) | 480 | 0.4584 | – | assessment only; no training targets | – | – | – |
| S2 = S1 + B+ generation with the usable budget (Batch) | 2782 | 2.8243 | – | usable = remaining 3.82 - reserve 1.00 USD; yields from the natural pilot | 1299.4752 | 16.5117 | – |
| S3 semantic pilot + C generation (Batch, conservative) | 1236 | 2.8243 | – | assumes 450 output tokens, +350 input tokens per request | 577.3369 | – | 0.0019 |

* S1 (fresh out-of-sample complementarity pilot, assessment only): ≈ USD 0.46.
* S2/S3 are listed for completeness; at current yields neither produces enough complementary targets to justify E3
  training (see `SUPERVISION_DENSITY_REPORT.md`). Generation spend must wait for a passing fresh pilot and new
  authorisation.

## Proposed conservative allocation of the remaining ≈ USD 3.82
| item | USD | condition |
|---|---|---|
| Fresh complementarity pilot (S1) | ≈ 0.46 | only after explicit user authorisation |
| Contingency for the pilot (retries, prompt revision) | 0.25 | same authorisation |
| Teacher generation (B+ or C) | 0 now; ≤ 2.12 later | only if the fresh pilot passes its pre-declared criteria + new authorisation |
| Untouched reserve | 1.00 | never spent by a proposal |
