# Final method recommendation

Validation split only (the held-out scenes were never evaluated). No API request was made in Stage 07B (USD 0.00). Practical screening thresholds, not significance tests; the spatial-block bootstrap captures spatial evaluation uncertainty only, not seed variability.

| dataset | E5-Dynamic vs E2 | E6-Dyn-Rule vs E2 | E6-Dyn-LG vs E2 | LG promising | LG CI excl. 0 |
|---|---|---|---|---|---|
| Toronto-3D | -0.04 pp, OA -0.08, 0/3 +, worst class -0.15 → not meaningful | +0.02 pp, OA +0.10, 1/3 +, worst class -0.12 → not meaningful | -0.03 pp, OA -0.05, 1/3 +, worst class -0.12 → not meaningful | False | False |
| Paris-Lille-3D | -0.01 pp, OA -0.01, 2/3 +, worst class -0.18 → not meaningful | +0.01 pp, OA +0.00, 2/3 +, worst class -0.33 → not meaningful | +0.01 pp, OA -0.00, 1/3 +, worst class -0.28 → not meaningful | False | False |
| decision | outcome D — no meaningful improvement | selected E2 | NOT_RECOMMENDED_WITHOUT_FURTHER_EVIDENCE | STAGE07B_COMPLETED_NO_IMPROVEMENT | LG strong: False |

Outcome **D** (no meaningful improvement); selected method **E2**; final-evaluation readiness: NOT_RECOMMENDED_WITHOUT_FURTHER_EVIDENCE.

Stage 08 is not executed automatically; any further step is a decision for the research owner.
