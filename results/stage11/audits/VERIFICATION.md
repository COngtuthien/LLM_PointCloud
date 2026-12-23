# Stage 11 verification audit

Created 2026-12-23T10:37:38+07:00. PASS 764, FAIL 16, PENDING (not yet run) 0.

| Group | Check | Status | Detail |
|---|---|---|---|
| integrity | historical artifacts unchanged (sha256 of 549 protected files) | PASS | changed [] missing [] |
| integrity | dataset split files unchanged | PASS | 11 split files |
| reconstruction | PointNet2_MSG/Toronto3D/seed123 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | PointNet2_MSG/Toronto3D/seed2027 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | PointNet2_MSG/ParisLille3D/seed123 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | PointNet2_MSG/ParisLille3D/seed2027 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | DGCNN/Toronto3D/seed123 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | DGCNN/Toronto3D/seed2027 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | DGCNN/ParisLille3D/seed123 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | DGCNN/ParisLille3D/seed2027 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | RandLANet/Toronto3D/seed123 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | RandLANet/Toronto3D/seed2027 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | RandLANet/ParisLille3D/seed123 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | RandLANet/ParisLille3D/seed2027 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | KPConv/Toronto3D/seed123 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | KPConv/Toronto3D/seed2027 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | KPConv/ParisLille3D/seed123 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | KPConv/ParisLille3D/seed2027 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | PTv3/Toronto3D/seed123 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | PTv3/Toronto3D/seed2027 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | PTv3/ParisLille3D/seed123 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | PTv3/ParisLille3D/seed2027 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | LitePT/Toronto3D/seed123 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | LitePT/Toronto3D/seed2027 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | LitePT/ParisLille3D/seed123 held-out CM == historical full_resolution_eval | PASS |  |
| reconstruction | LitePT/ParisLille3D/seed2027 held-out CM == historical full_resolution_eval | PASS |  |
| alignment | PointNet2_MSG/Toronto3D/seed123 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9772126144455747 |
| alignment | PointNet2_MSG/Toronto3D/seed123 heldout cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9813327868459484 |
| alignment | PointNet2_MSG/Toronto3D/seed2027 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9772749303606334 |
| alignment | PointNet2_MSG/Toronto3D/seed2027 heldout cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9812235050365988 |
| alignment | PointNet2_MSG/ParisLille3D/seed123 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9894370929159536 |
| alignment | PointNet2_MSG/ParisLille3D/seed123 heldout cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9890678119469369 |
| alignment | PointNet2_MSG/ParisLille3D/seed2027 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9881423779968826 |
| alignment | PointNet2_MSG/ParisLille3D/seed2027 heldout cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9885090596663245 |
| alignment | RandLANet/Toronto3D/seed42 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999989347706828 |
| alignment | RandLANet/Toronto3D/seed2027 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999994673853414 |
| alignment | KPConv/Toronto3D/seed42 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999659126618483 |
| alignment | KPConv/Toronto3D/seed123 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999440754608449 |
| alignment | KPConv/Toronto3D/seed2027 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999494016074311 |
| alignment | KPConv/ParisLille3D/seed42 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999425299538033 |
| alignment | KPConv/ParisLille3D/seed123 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999667853725402 |
| alignment | KPConv/ParisLille3D/seed2027 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999626335441079 |
| reconstruction | Toronto3D 11D in-memory pipeline (clean) reproduces cached-path held-out mIoU (E0, E3, LG) | PASS | E0 0.680477/0.680477 LG 0.692670/0.692670 |
| reconstruction | Toronto3D Stage 08 LG-CPAR seed-42 record found | PASS |  |
| reconstruction | Toronto3D LG-CPAR seed-42 held-out == Stage 08 record | PASS |  |
| reconstruction | ParisLille3D 11D in-memory pipeline (clean) reproduces cached-path held-out mIoU (E0, E3, LG) | PASS | E0 0.800379/0.800379 LG 0.815119/0.815119 |
| reconstruction | ParisLille3D Stage 08 LG-CPAR seed-42 record found | PASS |  |
| reconstruction | ParisLille3D LG-CPAR seed-42 held-out == Stage 08 record | PASS |  |
| ground_truth | Toronto3D predictions invariant to label permutation / removal (all 5 methods) | PASS | 241719 voxels |
| ground_truth | ParisLille3D predictions invariant to label permutation / removal (all 5 methods) | PASS | 390987 voxels |
| statistics | mean / sample SD (ddof=1) recomputed with the statistics module | PASS | 12/12 rows |
| statistics | paired deltas formed per seed, then averaged (recomputed) | PASS | 24/24 rows |
| timing | instrumented head breakdown reproduces the timed output | PASS |  |
| timing | >= 10 warm-up and >= 30 timed head runs | PASS |  |
| timing | >= 10 warm-up and >= 30 timed fixed-input runs | PASS |  |
| timing | end-to-end components sum to the measured total (unaccounted < 5 %) | PASS | worst unaccounted fraction 0.005 |
| timing | >= 5 timed warm full-scene runs per variant | PASS | 5 |
| llm | 11A head: 0 online LLM calls, no LLM client module loaded | PASS | [] |
| llm | 11A fixed: 0 online LLM calls, no LLM client module loaded | PASS | [] |
| llm | 11A e2e_warm: 0 online LLM calls, no LLM client module loaded | PASS | [] |
| llm | 11A e2e_cold: 0 online LLM calls, no LLM client module loaded | PASS | [] |
| llm | Stage 11 code imports no LLM / HTTP client | PASS | [] |

Rows with PASS in the groups metrics / alignment / pairing / freezing / config / seeds are counted above and listed in VERIFICATION.json.