# Proposed fresh pilot protocol (Stage 06C) — NOT AUTHORISED, NOTHING SENT

> **EXPLORATORY, POST-HOC ANALYSIS** of the 497 real Stage 06 GPT-6.1 Terra responses. The historical Stage 06 decision (teacher REJECTED on both datasets, criterion 4) is unchanged. No API call, no training, no held-out data; additional API cost USD 0.00.

## Revised hypothesis (new, not a re-test of the historical one)
H-C1: *On training anchors that E2 has not been trained on, GPT's answered KEEP/SWITCH decisions correct more E2 errors
than they corrupt (B − C > 0), and an E2-fallback hybrid improves over E2 and over a matched non-LLM override control.*
The historical pilot cannot test this because all its anchors were inside E2's training pool. Historical results are not
used as confirmation.

## Populations per dataset (inventory frozen locally, private, label-free)
| population | n | purpose |
|---|---|---|
| prompt development (in-pool) | 30 | only if the prompt changes; never scored |
| near-pool out-of-sample (**primary**) | 120 | training voxels with scene-wise margin rank in [0.10, 0.15) — outside E2's 10 % pool, uniform label-free draw, one per 5 m cell |
| natural in-pool | 90 | cache-yield estimation only (E2 in-sample; not used for complementarity decisions) |

Exclusions: all 497 historical anchors and their 5 m cells, validation and held-out data. No population consists of
known E2 failures. Inventory check:
| dataset | fresh_prompt_development | fresh_natural_in_pool | fresh_near_pool_out_of_sample | overlap_with_historical_ids | overlap_with_historical_cells | duplicate_cells_within_inventory | near_pool_band_voxels_available | distinct_pairs | scenes |
|---|---|---|---|---|---|---|---|---|---|
| Toronto3D | 30 | 90 | 120 | 0 | 0 | 0 | 476538 | 38 | 3 |
| ParisLille3D | 30 | 90 | 120 | 0 | 0 | 0 | 1242378 | 45 | 3 |

Limitation: near-pool anchors have slightly larger margins than the training pool; the backbone (E0) did see their labels.
A fully out-of-sample alternative (cross-fitted E2 trained with the pilot cells removed) needs extra E2 training runs and
is listed as an option, not proposed now.

## Assessment protocol
Same frozen prompt / schema / model as Stage 06 unless prompt development is re-authorised; Batch API; seeds 42/123/2027
E2 conditional decisions; one anchor per cell; cell bootstrap; populations reported separately; acceptance evaluated on
the primary population only, per dataset; only a passing dataset may proceed.

## Proposed acceptance criteria (for the FUTURE pilot; not applied to the historical pilot)
| criterion | threshold | why |
|---|---|---|
| valid-response rate | ≥ 0.98 | historical 1.00; protects against schema regressions |
| net complementarity B − C (seed mean) | ≥ 3 | must add information, not just duplicate E2 |
| complementary corrections B | ≥ 6 | ≥ 5 % of 120 anchors; enough to estimate yield |
| harmful overrides C / B | ≤ 0.5 | limits correction bias |
| Hybrid-0 − E2 accuracy | ≥ +2.0 pp, cell-bootstrap lower bound ≥ -1.0 pp | complementary role; parity overall not required |
| Hybrid-0 net vs E2 minus probability-only override control (same override count) | ≥ 2 anchors | signal beyond a matched non-LLM control |
| matched answered teacher − E2 | ≥ -2.0 pp | GPT need not beat E2, but must not be clearly worse where it answers |
| complementary yield per request | ≥ 0.05 | ≥ ~150 B targets possible within the usable budget |
| pair / spatial diversity | B from ≥ 3 directed pairs, no pair > 50 % | avoid a single-pair artefact |
| pilot cost | ≤ USD 0.60 | estimate ≈ USD 0.46 |

A ground-truth oracle gain alone never approves expansion. Passing allows only a *proposal* for B+ generation with a
matched non-LLM control (same selection, weights, density, optimiser budget); 12 E3 + 12 control runs would follow only
after new authorisation.

## Inventory location (private, remote only)
`outputs/ugl_net/stage06c/fresh_pilot_inventory_PRIVATE.jsonl` (sha256 `4d08e4c50c9c584f…`). No payloads
were built and nothing was sent.
