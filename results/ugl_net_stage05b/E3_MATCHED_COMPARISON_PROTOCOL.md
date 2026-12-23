# Proposed matched E2 vs E3 comparison protocol (proposal only — E3 is NOT implemented)

The only intended difference between E2 and E3 is the LLM-derived supervision. Everything else is matched:

| Element | E2 control | E3 | Matched |
|---|---|---|---|
| backbone | frozen PointNet++ MSG seed 42 (sha256 recorded) | same checkpoint | yes |
| cached inputs | multipass_r2 feature + context caches | same caches | yes |
| student | UGL-Net refiner (Context Branch 64-D + Top-2 head) | identical architecture | yes |
| seeds / initial states | 42, 123, 2027 (initial_state_sha256 recorded) | same seeds, same initial states | yes |
| training population | scene-wise 10 % lowest-margin labelled training voxels | same voxels | yes |
| supervision | ground-truth KEEP/SWITCH (masked weighted BCE) | same + LLM-derived soft targets on the same voxels (only intended difference) | intended difference |
| class weighting | 1/sqrt(freq) of training labels | same weights | yes |
| optimizer / schedule | AdamW 1e-3, wd 1e-4, cosine 200, bf16, clip 1.0 | same | yes |
| update budget | 500 steps x 65,536 voxels / epoch, min 50 epochs | same number of optimizer updates | yes |
| checkpoint selection | validation mIoU at the 5 % budget | same rule | yes |
| operating point A | original E2 (5 %, 0.50) | same (5 %, 0.50) | matched decision policy |
| operating point B | calibrated E2 (Stage 05B rule) | re-calibrated with the SAME pre-declared rule and the same calibration subset, once | matched calibration opportunity |
| inference cost | frozen backbone + context + head; no LLM at inference | same (teacher used only in training) | yes |
| auxiliary attributes (if any) | none | if E3 adds attribute heads, a non-LLM auxiliary control (same heads, rule/geometry-derived targets) is required | control required |
| final reporting | held-out L002 / Lille2 untouched | one final held-out evaluation after E3 is frozen | yes |

## Two comparisons
1. **Matched operating point** — E3 evaluated at the original E2 decision policy (5 % gate, threshold 0.50). Controls the decision policy; isolates the effect of the supervision.
2. **Separately calibrated operating points** — E3 calibrated ONCE with exactly the Stage 05B rule (configs/ugl_net/stage05b.yaml: same thresholds, budgets, partition, tie rules) and compared with the calibrated E2. E3 receives no additional calibration or model-selection opportunity.

## References preserved
- Original E2: Toronto-3D 5 %, 0.50; Paris-Lille-3D 5 %, 0.50.
- Calibrated E2: Toronto-3D 2 %, 0.30 (PRIMARY); Paris-Lille-3D 2 %, 0.75 (PRIMARY).
- Both are reported side by side; the held-out scenes are evaluated once, after E3 is frozen.

## If E3 adds auxiliary semantic-attribute heads
A matched non-LLM auxiliary control is required: the same heads trained on rule/geometry-derived attribute targets (e.g. height-above-ground bins, planarity/verticality classes) with the same loss weights, so that a gain can be attributed to LLM knowledge rather than to multi-task regularisation.

## Pre-registration items for Stage 06
- Teacher prompt frozen on prompt-development anchors only; pilot-assessment anchors frozen before any call.
- Budget cap 5 USD enforced in code; all requests logged; no ground truth in payloads (tested).
- Decision whether to proceed to E3 based on pilot teacher accuracy vs the E2 head on the SAME anchors.
