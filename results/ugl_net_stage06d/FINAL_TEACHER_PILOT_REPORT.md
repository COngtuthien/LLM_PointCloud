# Stage 06D — final teacher pilot

Generated 2026-12-13T03:12:15+07:00 from saved artifacts. REFINEMENT-HEAD-OUT-OF-SAMPLE evaluation: the frozen PointNet++ backbone was trained on the whole original training split (pilot tiles included); not a fully out-of-sample evaluation of the segmentation system.

Frozen protocol sha256 `accbfb04499f580a1037d8a245dc3ab0a3e40a04c6738d71b6c034710e4a708c` (private git commit 26b21b69fd34). Teacher: gpt-6.1-terra, reasoning low, frozen Stage 06 prompt / schema / payload allowlist, store=false, Batch API. Primary population: 120 anchors / dataset from pilot tiles (natural, label-free). Conditional evaluation is primary.

| dataset | n | ABSTAIN | VALID | valid_rate | answered | coverage | abstention_rate | gt_outside_top2 |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | 120 | 67 | 53 | 1.0000 | 53 | 0.4417 | 0.5583 | 4 |
| Paris-Lille-3D | 120 | 15 | 105 | 1.0000 | 105 | 0.8750 | 0.1250 | 0 |


| dataset | method | correct | n | accuracy | accuracy_gated5 | switch_rate |
|---|---|---|---|---|---|---|
| Toronto-3D | E0 | 79 | 120 | 0.6583 | – | 0.0000 |
| Toronto-3D | E2-Historical (in-sample) | 110 | 120 | 0.9167 | 0.8583 | 0.3417 |
| Toronto-3D | E2-CrossFit | 90 | 120 | 0.7500 | 0.7583 | 0.4167 |
| Toronto-3D | GPT-Direct | 85 | 120 | 0.7083 | 0.7083 | 0.0667 |
| Toronto-3D | Hybrid-0 | 91 | 120 | 0.7583 | 0.7583 | 0.3917 |
| Toronto-3D | Non-LLM control | 91 | 120 | 0.7583 | 0.7667 | 0.4250 |
| Toronto-3D | GPT (answered only) | 49 | 53 | 0.9245 | – | – |
| Toronto-3D | E2-CrossFit (same answered) | 48 | 53 | 0.9057 | – | – |
| Paris-Lille-3D | E0 | 111 | 120 | 0.9250 | – | 0.0000 |
| Paris-Lille-3D | E2-Historical (in-sample) | 114 | 120 | 0.9500 | 0.9583 | 0.0750 |
| Paris-Lille-3D | E2-CrossFit | 113 | 120 | 0.9417 | 0.9417 | 0.0500 |
| Paris-Lille-3D | GPT-Direct | 113 | 120 | 0.9417 | 0.9417 | 0.0333 |
| Paris-Lille-3D | Hybrid-0 | 113 | 120 | 0.9417 | 0.9417 | 0.0500 |
| Paris-Lille-3D | Non-LLM control | 113 | 120 | 0.9417 | 0.9417 | 0.0667 |
| Paris-Lille-3D | GPT (answered only) | 99 | 105 | 0.9429 | – | – |
| Paris-Lille-3D | E2-CrossFit (same answered) | 99 | 105 | 0.9429 | – | – |


| dataset | diff_mean_pp | ci_low_pp | ci_high_pp | blocks | reps | seed | sufficient_blocks |
|---|---|---|---|---|---|---|---|
| Toronto-3D | 0.8333 | -1.9419 | 3.9690 | 48 | 2000 | 20261214 | True |
| Paris-Lille-3D | 0.0000 | -3.1250 | 3.4195 | 24 | 2000 | 20261214 | True |

