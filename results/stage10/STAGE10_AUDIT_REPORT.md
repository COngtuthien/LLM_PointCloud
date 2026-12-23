# Stage 10 audit report

Final status: **STAGE10_COMPLETED**

## Controller steps

| Step | Status | Detail | Time |
|---|---|---|---|
| S00 | OK | environment recorded; integrity snapshot (before) already present | 2026-12-14 09:06:47 |
| S01 | OK | inventory reused (written by an earlier controller pass) | 2026-12-14 09:06:47 |
| S02 | OK | smoke test already passed | 2026-12-14 09:06:47 |
| S03 | OK | protocol frozen sha256 91596d3f before any held-out metric | 2026-12-14 09:06:47 |
| S04 | OK | 12/12 jobs completed; failed: none | 2026-12-14 09:12:25 |
| S05 | OK | aggregation written: 12/12 jobs aggregated; 4 canonical | 2026-12-14 09:12:25 |
| S06 | OK | 462 protected files; changed 0; missing 0 | 2026-12-14 09:12:28 |

## Prohibited-action checklist

| Item | Observed |
|---|---|
| Training / fine-tuning / HPO | none (no optimizer constructed; `optimizer=None`; parameters hashed before = after every job) |
| Weights, splits, historical results, configs modified | no (462 protected files unchanged) |
| LG-CPAR modified | no (Stage 08 values re-read only) |
| LLM / API calls, knowledge distillation | none (network blocked in controller; USD 0.00) |
| Held-out-based selection | no (Track A frozen in protocol before held-out; Track B labelled EXPLORATORY) |
| Unfavourable results omitted | no (PTv3 / LitePT exceed LG-CPAR and are reported as such) |
| Push to GitHub / remote | no |
| Other users' processes / sessions touched | no (GPU wait policy only) |

## Verification checks (src/stage10/verify.py)

| Check | Result | Detail |
|---|---|---|
| all evaluation jobs completed | PASS | 12/12 |
| every job REPRODUCED or not applicable, cross-check equal | PASS | 12 jobs |
| mIoU = mean of per-class IoU (all Stage 10 rows) | PASS | 24 rows; bad [] |
| OA and mIoU recomputed from held-out confusion matrices | PASS | 12 matrices; bad [] |
| canonical CSV = long CSV = extract summary | PASS | [] |
| Table I = extract summary (rounded 2 dp) | PASS | [] |
| Table I best-value flags correct (not forced to LG-CPAR) | PASS | [] |
| historical values re-read from Stage 08 long CSV (8 methods x 2 datasets) | PASS | [] |
| mean class-wise ΔIoU = Δ mIoU (8 / 9 classes) | PASS | [] |
| no NaN / inf presented in result tables | PASS | [] |
| frozen protocol sha256 matches file | PASS | 91596d3f1199994b |
| every job JSON carries the frozen protocol sha | PASS | 12 job files |
| HTML: versioned = consolidated copy, Stage 10 rows match canonical CSV, best cells bold, offline | PASS | S10 rows 24, same True, values True, bold True, offline True |
| HTML: previous version archived and Stage 08 original kept | PASS | N/A |
| HTML: all 33 historical sections kept + Stage 10 sections | PASS | 50 sections |
| XLSX: Stage 08 sheets kept, S10 sheets present, Table I sheet = CSV | PASS | 50 sheets (24 S10); mismatches [] |
| notebook 06 executed, 0 errors, Table I values in outputs | PASS | 18 code cells; errors 0 |
| notebook 06 contains no absolute server path | PASS | N/A |
| integrity: protected historical files unchanged after reporting | PASS | 462 files; changed []; missing [] |

## Recovery actions

- Job S10|ptv3_toronto_seed42|best attempt 1: FileNotFoundError (metrics directory missing when the tile file was saved). Directories created manually; frozen code unchanged; attempt 2 completed with identical results. Logged in `research_logs/stage10/JOB_ERRORS.log`.

