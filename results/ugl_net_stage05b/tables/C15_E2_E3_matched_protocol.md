**C15_E2_E3_matched_protocol** — Proposed matched E2 / E3 comparison protocol (proposal only; E3 not implemented)

| element | E2 control (existing) | future E3 | matched |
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
