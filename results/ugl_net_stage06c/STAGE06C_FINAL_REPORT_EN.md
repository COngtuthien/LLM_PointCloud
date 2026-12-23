# Stage 06C — Selective teacher complementarity and distillation feasibility (final report, EN)

> **EXPLORATORY, POST-HOC ANALYSIS** of the 497 real Stage 06 GPT-6.1 Terra responses. The historical Stage 06 decision (teacher REJECTED on both datasets, criterion 4) is unchanged. No API call, no training, no held-out data; additional API cost USD 0.00.

**Recommendation: `RECOMMEND_ADDITIONAL_EVIDENCE_REQUIRED`** · **Status: `STAGE06C_COMPLETED_WITH_LIMITATIONS`**

## A. Execution
* Responses analysed: 497 real — Toronto-3D: natural 170, label_balanced 50, prompt_development 30; Paris-Lille-3D: natural 167, label_balanced 50, prompt_development 30.
  Joined by sample_id; provenance verified (real provider ids; mock excluded); E2 anchor scores recomputed on CPU
  (max |Δ| = 0.0 / 0.0).
* Integrity: 14 checkpoints unchanged = True; teacher response files
  unchanged = True; openai module imported = False.
  Runtime 25.1 s (CPU). Additional API cost **USD 0.00**; no training; no held-out data.

## B. Main complementarity results
| Metric (natural pilot) | Toronto-3D | Paris-Lille-3D |
|---|---|---|
| GPT correct / E2 wrong (B, 3-seed mean) | 1.33 | 1.67 |
| GPT wrong / E2 correct (C) | 10.67 | 5.00 |
| Matched E2 accuracy (GPT-answered anchors, in-sample E2) | 83.8 % | 92.3 % |
| Matched GPT accuracy (same anchors) | 71.8 % | 89.4 % |
| GPT − E2 matched (95 % cell CI) | -12.0 pp [-20.5, -4.3] | -2.9 pp [-7.4, 0.9] |
| E2 accuracy (all natural anchors) | 74.3 % | 87.8 % |
| E2-fallback hybrid (Hybrid-0) accuracy | 68.8 % | 85.8 % |
| Net complementary benefit B − C | -9.33 | -3.33 |
| Complementarity oracle (NOT deployable) | 75.1 % (+0.78 pp) | 88.8 % (+1.00 pp) |
| E2 in-sample inflation (difference-in-differences) | ≈ 18.5 pp | ≈ 5.6 pp |

All 497 anchors lie inside E2's own training pool: E2 is evaluated on labels it was trained on (switch AUROC
0.999 / 1.000). Every GPT-vs-E2 number above is biased in E2's favour.

## Answers to the required questions
1. **GPT solves / E2 fails**: 1.33 (Toronto-3D) and 1.67 (Paris-Lille-3D) natural anchors (seed range
   0–3 / 1–3).
2. **GPT corrupts / E2 solves**: 10.67 / 5.00.
3. **Matched answered subset**: no — GPT 71.8 % vs in-sample E2 83.8 %; 89.4 % vs
   92.3 % (Paris CI includes 0).
4. **E0 → E2 fallback**: improves the GPT policy (55.9 % → 68.8 %; 78.4 % → 85.8 %) but
   stays below E2 alone.
5. **High-strength decisions**: not more complementary; higher thresholds only reduce usage and harm.
6. **Identifying complementary cases without ground truth**: not possible with these signals (disagreement + strength
   + E2 margin give at most 1.33 beneficial overrides per dataset, never a clearly positive net).
7. **Promising pairs**: none (too few B cases for any pair-level claim).
8. **Pairs to avoid** (net < 0, n ≥ 10): Paris-Lille-3D Ground->Natural, Toronto-3D Natural->Building, Toronto-3D Fence->Building; Road↔Road_marking (always abstained; XYZ-only cannot separate
   them).
9. **Soft scores beyond smoothing**: no measurable sample-specific signal about E2 errors (within-group Spearman
   -0.06 / -0.16).
10. **Evidence codes**: generic or restating payload features; codes with a correctness/complementarity signal per
    dataset: Toronto-3D 1, Paris-Lille-3D 0 (≥ 2 needed for E3-C).
11. **Feasible cache size**: no — the whole usable budget would give ≈ 17 complementary
    targets at current yields; a 1,500-target B0 cache is ~0.1 % of the batch.
12. **E3-B+**: not on current evidence; only after a passing out-of-sample pilot.
13. **E3-C**: no.
14. **Smallest defensible next experiment**: a fresh out-of-sample complementarity pilot (no training), protocol in
    `FRESH_PILOT_PROTOCOL.md`.
15. **Cost**: ≈ USD 0.46 (+0.25 contingency), requiring new authorisation.

## C–J
Score quality: `SOFT_SCORE_QUALITY_REPORT.md`; evidence: `SEMANTIC_EVIDENCE_REPORT.md`; pairs: `CLASS_PAIR_REPORT.md`;
design: `E3_DESIGN_RECOMMENDATION.md`; fresh pilot: `FRESH_PILOT_PROTOCOL.md`; budget: `FUTURE_BUDGET_REPORT.md`;
density: `SUPERVISION_DENSITY_REPORT.md`.

## Limitations
* Historical confirmatory result (unchanged): teacher REJECTED on both datasets (criterion 4).
* Everything in Stage 06C is exploratory reuse of the same 497 responses; thresholds/hybrids are not validated.
* E2 is in-sample on every pilot anchor; the validation reference uses different voxels and is only a bias estimate.
* Oracle numbers are ground-truth upper bounds, not deployable performance, and are unrelated to the Top-2 voxel oracle.
* Anchor-level accuracy does not translate into scene-level mIoU.
* Independent confirmation requires a fresh pilot with new authorisation.
