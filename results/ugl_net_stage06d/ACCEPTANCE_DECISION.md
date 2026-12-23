# Stage 06D — acceptance decision

Generated 2026-12-13T03:12:15+07:00 from saved artifacts. REFINEMENT-HEAD-OUT-OF-SAMPLE evaluation: the frozen PointNet++ backbone was trained on the whole original training split (pilot tiles included); not a fully out-of-sample evaluation of the segmentation system.

Criteria pre-declared in configs/ugl_net/stage06d.yaml and frozen in FROZEN_STAGE06D_PROTOCOL.json before any Stage 06D teacher response; evaluated per dataset, never pooled.

| dataset | criterion | value | threshold | result |
|---|---|---|---|---|
| Toronto-3D | C01_valid_rate | 1.0000 | >= 0.98 | PASS |
| Toronto-3D | C02_B | 3 | >= 6 | FAIL |
| Toronto-3D | C03_B_minus_C | 1 | >= 3 | FAIL |
| Toronto-3D | C04_C_over_B | 0.6667 | <= 0.5 | FAIL |
| Toronto-3D | C05_hybrid_gain_pp | 0.8333 | >= 2.0 | FAIL |
| Toronto-3D | C06_ci_low_pp | -1.9419 | >= -1.0 | FAIL |
| Toronto-3D | C07_net_vs_control | 0 | >= 2 | FAIL |
| Toronto-3D | C08_matched_answered_gap_pp | 1.8868 | >= -2.0 | PASS |
| Toronto-3D | C09_B_per_request | 0.0250 | >= 0.05 | FAIL |
| Toronto-3D | C10_B_pairs | 3 | >= 3 | PASS |
| Toronto-3D | C11_comparator_quality | True | frozen sanity checks pass | PASS |
| Toronto-3D | C12_stage_cost | 0.1951 | <= 0.6 | PASS |
| Toronto-3D | VERDICT |  |  | FAIL |
| Paris-Lille-3D | C01_valid_rate | 1.0000 | >= 0.98 | PASS |
| Paris-Lille-3D | C02_B | 2 | >= 6 | FAIL |
| Paris-Lille-3D | C03_B_minus_C | 0 | >= 3 | FAIL |
| Paris-Lille-3D | C04_C_over_B | 1.0000 | <= 0.5 | FAIL |
| Paris-Lille-3D | C05_hybrid_gain_pp | 0.0000 | >= 2.0 | FAIL |
| Paris-Lille-3D | C06_ci_low_pp | -3.1250 | >= -1.0 | FAIL |
| Paris-Lille-3D | C07_net_vs_control | 0 | >= 2 | FAIL |
| Paris-Lille-3D | C08_matched_answered_gap_pp | 0.0000 | >= -2.0 | PASS |
| Paris-Lille-3D | C09_B_per_request | 0.0167 | >= 0.05 | FAIL |
| Paris-Lille-3D | C10_B_pairs | 2 | >= 3 | FAIL |
| Paris-Lille-3D | C11_comparator_quality | True | frozen sanity checks pass | PASS |
| Paris-Lille-3D | C12_stage_cost | 0.1951 | <= 0.6 | PASS |
| Paris-Lille-3D | VERDICT |  |  | FAIL |


Outcome **C** — Stop the current LLM teacher direction. Final status: **STAGE06D_COMPLETED_TEACHER_DIRECTION_REJECTED**.

## Recorded deviations

* Protocol commit order: FROZEN_STAGE06D_PROTOCOL.json was frozen and committed in a private git repository on the server (commit 26b21b69) before the first paid request; the commit in the Windows research repository (318d6e0) was made about one minute after the Toronto primary batch was submitted, before any response was read. The file is byte-identical (same sha256).
* S05 smoke step failed once on restart (an already-completed smoke run did not reload data); the wrapper was fixed before training and before the protocol was frozen; the frozen code hashes include the fix.
* Toronto E2-CrossFit: the validation-selected checkpoint is epoch 1 (flat validation curve, within 0.2 pp over 50 epochs); used as frozen, not retuned. The final-budget checkpoint is kept separately.
* Primary anchors are one per 5 m cell, so the directed-pair mix is cell-weighted rather than voxel-weighted (T06).
