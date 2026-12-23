# Final model recommendation (validation only)

Outcome **E — no meaningful improvement**; selected: **E2**; Stage 08 readiness: NOT_RECOMMENDED_WITHOUT_FURTHER_EVIDENCE.

| dataset | E3−E2 (pp) | Rule−E3 (pp) | LG−E3 (pp) | LG−Rule (pp) | LG strong evidence |
|---|---|---|---|---|---|
| Toronto-3D | -0.03 | -0.01 | 0.03 | 0.03 | False |
| Paris-Lille-3D | 0.05 | -0.02 | 0.03 | 0.05 | False |
| decision | outcome E | no meaningful improvement | selected E2 | NOT_RECOMMENDED_WITHOUT_FURTHER_EVIDENCE | acceptable improvement: {'E3_CPAR': False, 'E4_Rule': False, 'E4_LG_CPAR': False} |


Rules (frozen in FROZEN_STAGE07_REVISED_PROTOCOL.json before the first main run):

- units: percentage points of full-resolution validation mIoU / OA; seed-paired differences (same seed)
- tie: |delta| <= tie_tolerance_pp (0.05) counts as a tie
- win: delta > tie_tolerance_pp
- acceptable_improvement(variant): mean dmIoU vs E2 >= meaningful_gain_pp (0.10) on at least one dataset AND on no dataset mean dmIoU < -0.10 pp or mean OA < E2 mean OA - oa_tolerance_pp (0.10)
- LG_strong(dataset): mean(LG - E3) >= 0.10 and mean(LG - Rule) >= 0.10, LG wins >= 2/3 seeds in both comparisons, and mean OA(LG) >= mean OA(E2) - 0.10
- order: ['E: no variant has an acceptable improvement', 'A: LG_strong on both datasets', 'B: LG_strong on exactly one dataset', 'D: on both datasets mean(E3) >= max(mean Rule, mean LG) - 0.10 (learned modulation sufficient)', 'C: otherwise (the rule prior performs similarly to or better than the GPT prior)']
- selection: {'A': 'E4_LG_CPAR', 'B': 'highest dataset-averaged mean mIoU among variants with an acceptable improvement (ties <= 0.05 pp -> simpler: E3 < Rule < LG)', 'C': 'E4_Rule if mean(Rule - E3) >= 0.10 on both datasets else E3_CPAR', 'D': 'E3_CPAR', 'E': 'E2'}
- stage08_readiness: selected != E2 and mean dmIoU vs E2 >= 0.10 on BOTH datasets with acceptable OA; otherwise not recommended without further evidence (decision for the research owner)

Held-out evaluation (Stage 08) is not launched; it requires the research owner's decision.
