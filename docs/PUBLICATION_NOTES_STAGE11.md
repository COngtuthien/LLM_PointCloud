# Publication notes — research branch `research/stage11-results`

This public branch was built on 2026-12-23 from the published baseline (`main`, `v0.1.0-baselines`).
It adds explicitly reviewed files from the private research working copy.

The private development history (21 commits, Stages 05–09) was **not** published, because those commits contain private infrastructure details. Only the reviewed final files are included.

## Integrity

- No experimental measurement, table value, figure, seed result or status was changed.
- The recorded Stage 11 status stays `STAGE11_PARTIAL_COMPLETE`, with 764 PASS and 16 FAIL in independent verification. See `results/stage11/audits/VERIFICATION_FAIL_ANALYSIS.md`.
- Negative findings are kept, as are the LLM-contribution results, the limitation that Selective Context accuracy was never measured, and all historical stage results.

## Sanitisation (text only)

In text files (code, scripts, Markdown, JSON, CSV, HTML, notebooks), private infrastructure strings were replaced by placeholders:

- `<REMOTE_PROJECT_ROOT>`: project root on the GPU server.
- `<REMOTE_STORAGE_ROOT>` and `<STORAGE_MOUNT>`: storage paths.
- `<REMOTE_USER>` and `<REMOTE_HOME>`: server account.
- `<SSH_HOST>`: ssh alias.
- `<STORAGE_UUID>`: disk UUID.
- `<TMUX_SESSION>` and `<OWNER_DIR>` / `<PROJECT_DIR>`: tmux session and directory names.
- `<LOCAL_PROJECT_ROOT>`: Windows working copy.

Shell scripts use the `${NAME:-<NAME>}` form, so they stay syntactically valid; set the variables before you run them.

One audit document anonymises another project that shared the GPU (`results/stage11/audits/GPU_SCHEDULING_AMENDMENT.md`).

Because of these edits, SHA-256 values recorded in protocol and audit files (`*_PROTOCOL.sha256.json`, `VERIFICATION.json`, code hashes) refer to the unsanitised originals. They will not match the sanitised copies of these files:

- `notebooks/03_UGLNet_Training.ipynb` (12 replacements)
- `notebooks/04_UGLNet_Results.ipynb` (1 replacements)
- `notebooks/05_Final_Evaluation.ipynb` (1 replacements)
- `results/stage08/CACHE_REPORT.json` (2 replacements)
- `results/stage08/COMPLETE_RESEARCH_REPORT_DATA.json` (7 replacements)
- `results/stage08/PointCloud_Complete_Research_Report.html` (10 replacements)
- `results/stage08/recovery/RECOVERY_STATUS.json` (3 replacements)
- `results/stage08/recovery/WINDOWS_RESTART_DIAGNOSTIC.md` (1 replacements)
- `results/stage08/recovery/WINDOWS_RESTART_SUMMARY.json` (2 replacements)
- `results/stage08/recovery/WINDOWS_RESTART_TIMELINE.csv` (2 replacements)
- `results/stage09/ENVIRONMENT_REPORT.md` (4 replacements)
- `results/stage09/PREFLIGHT_REPORT.md` (1 replacements)
- `results/stage09/TRAINING_STATUS.json` (1 replacements)
- `results/stage10/ENVIRONMENT_REPORT.md` (3 replacements)
- `results/stage10/EVALUATION_STATUS.json` (1 replacements)
- `results/stage10/PointCloud_Complete_Research_Report_Stage10.html` (14 replacements)
- `results/stage10/report_data/COMPLETE_RESEARCH_REPORT_DATA_STAGE10.json` (10 replacements)
- `results/stage10/report_data/ENVIRONMENT.json` (2 replacements)
- `results/stage10/report_data/STAGE10_EXTRACT.json` (3 replacements)
- `results/stage10/report_data/STAGE10_SUMMARY.json` (3 replacements)
- `results/stage11/PointCloud_Complete_Research_Report_Stage00_11.html` (14 replacements)
- `results/stage11/STAGE11_STATUS.json` (3 replacements)
- `results/stage11/audits/GPU_SCHEDULING_AMENDMENT.md` (2 replacements)
- `results/stage11/audits/controller.py.pre_gpu_amendment_20261223` (1 replacements)
- `results/stage11/audits/pre_consolidation_code/report.py` (3 replacements)
- `results/ugl_net_stage05/manifests/run_inventory.json` (12 replacements)
- `results/ugl_net_stage06c/STAGE06C_SUMMARY.json` (2 replacements)
- `results/ugl_net_stage07_revised/EXPERIMENT_REGISTRY.json` (36 replacements)
- `results/ugl_net_stage07b/EXPERIMENT_REGISTRY.json` (36 replacements)
- `results/ugl_net_stage07b/STAGE07B_FINAL_REPORT.md` (1 replacements)
- `results/ugl_net_stage07b/STAGE07B_FINAL_REPORT_EN.md` (1 replacements)
- `scripts/build_ugl_net_notebooks.py` (1 replacements)
- `scripts/extract_report_data_remote.py` (1 replacements)
- `scripts/resume_stage09.sh` (1 replacements)
- `scripts/run_stage08.sh` (4 replacements)
- `scripts/run_stage09.sh` (4 replacements)
- `scripts/run_stage10.sh` (4 replacements)
- `scripts/run_stage11.sh` (1 replacements)
- `scripts/run_ugl_net_stage05.sh` (4 replacements)
- `scripts/run_ugl_net_stage05b.sh` (4 replacements)
- `scripts/run_ugl_net_stage06_07.sh` (4 replacements)
- `scripts/run_ugl_net_stage06c.sh` (4 replacements)
- `scripts/run_ugl_net_stage06d.sh` (4 replacements)
- `scripts/run_ugl_net_stage07_revised.sh` (4 replacements)
- `scripts/run_ugl_net_stage07b.sh` (4 replacements)
- `scripts/stage09_env.sh` (1 replacements)
- `scripts/status_stage08.sh` (4 replacements)
- `scripts/status_stage09.sh` (3 replacements)
- `scripts/status_stage10.sh` (4 replacements)
- `scripts/status_ugl_net_stage05.sh` (4 replacements)
- `scripts/status_ugl_net_stage05b.sh` (2 replacements)
- `scripts/status_ugl_net_stage06_07.sh` (2 replacements)
- `scripts/status_ugl_net_stage06c.sh` (2 replacements)
- `scripts/status_ugl_net_stage06d.sh` (2 replacements)
- `scripts/status_ugl_net_stage07_revised.sh` (3 replacements)
- `scripts/status_ugl_net_stage07b.sh` (3 replacements)
- `scripts/update_notebooks_stage11.py` (1 replacements)
- `src/stage09/controller.py` (2 replacements)
- `src/stage09/status.py` (1 replacements)
- `src/stage10/controller.py` (4 replacements)
- `src/stage10/verify.py` (1 replacements)
- `src/stage10/write_reports.py` (1 replacements)
- `src/stage11/controller.py` (1 replacements)
- `src/stage11/report.py` (3 replacements)
- `src/ugl_net/run_queue.py` (2 replacements)
- `src/ugl_net/stage05b.py` (1 replacements)
- `src/ugl_net/stage06_07.py` (4 replacements)

## Notebook outputs removed

These outputs were replaced by a one-line notice. The cell code is kept.

- `notebooks/03_UGLNet_Training.ipynb`, cell 29: credential-handling details of a shared server account
- `notebooks/04_UGLNet_Results.ipynb`, cell 37: point-geometry renders marked PRIVATE (dataset licence)
- `notebooks/04_UGLNet_Results.ipynb`, cell 76: credential-handling details of a shared server account

## Files not published

These files are kept in the private working copy and listed in `.gitignore`. Also never published:

- datasets and point clouds;
- checkpoints and feature caches (`outputs/`);
- server logs (`research_logs/`, `*.log`);
- teacher request and response caches;
- environment files.

| File | Reason |
|---|---|
| `configs/ugl_net/teacher_authorization.yaml` | credential-handling details for an API key on a shared server account |
| `results/PointCloud_Complete_Research_Report.html` | byte-identical duplicate of results/stage10/PointCloud_Complete_Research_Report_Stage10.html |
| `results/report_archive/PointCloud_Complete_Research_Report_Stage08.html` | byte-identical duplicate of results/stage08/PointCloud_Complete_Research_Report.html |
| `results/ugl_net_stage05/figures/UF10_qualitative_ParisLille3D.png` | point-geometry render marked PRIVATE (dataset licence) |
| `results/ugl_net_stage05/figures/UF10_qualitative_Toronto3D.png` | point-geometry render marked PRIVATE (dataset licence) |
| `results/ugl_net_stage06/AUTHORIZATION_STATUS.md` | credential-handling details for an API key on a shared server account |
| `scripts/push_stage09_code.sh` | operational code-push script tied to private infrastructure |
| `scripts/push_stage11.sh` | operational code-push script tied to private infrastructure |
| `scripts/push_ugl_net_stage05.sh` | operational code-push script tied to private infrastructure |
| `scripts/push_ugl_net_stage05b.sh` | operational code-push script tied to private infrastructure |
| `scripts/push_ugl_net_stage06_07.sh` | operational code-push script tied to private infrastructure |
| `scripts/sync_stage08.py` | operational server-to-Windows transfer script tied to private infrastructure |
| `scripts/sync_stage09.py` | operational server-to-Windows transfer script tied to private infrastructure |
| `scripts/sync_ugl_net_stage05.py` | operational server-to-Windows transfer script tied to private infrastructure |
| `scripts/sync_ugl_net_stage05b.py` | operational server-to-Windows transfer script tied to private infrastructure |
| `scripts/sync_ugl_net_stage06_07.py` | operational server-to-Windows transfer script tied to private infrastructure |
| `scripts/sync_ugl_net_stage06c.py` | operational server-to-Windows transfer script tied to private infrastructure |
| `scripts/sync_ugl_net_stage06d.py` | operational server-to-Windows transfer script tied to private infrastructure |
| `scripts/sync_ugl_net_stage07_revised.py` | operational server-to-Windows transfer script tied to private infrastructure |
| `scripts/sync_ugl_net_stage07b.py` | operational server-to-Windows transfer script tied to private infrastructure |

## Dataset licences

- Toronto-3D: CC BY-NC 4.0.
- Paris-Lille-3D: CC BY-NC-ND 3.0 FR.

No point coordinates, ground-truth manifests or point-geometry renders of either dataset are published here; only aggregate metrics and charts. See `THIRD_PARTY_NOTICES.md`.

## Stage 11F addition (2026-12-24)

Added: `src/stage11f/`, three Stage 11F scripts, `results/stage11f/`, the Stage 11F sections of notebooks 03/04 and the Stage 11F research-log entries. Stage 00–11 result files are unchanged. The Stage 11 statement that Selective Context accuracy was never measured describes Stage 11 only; Stage 11F measured it.

- Not published: `results/stage11f/manifests/CONTROLLER.log`, raw per-job outputs, caches and predictions. The Stage 09–11 entries of the private research log are also not included.
- The same placeholders are used (the tmux session name is shortened to `lidar_Stage11F`). Hashes in audits refer to unsanitised files.
- Files with replacements in this addition: `src/stage11f/common.py` (1), `src/stage11f/controller.py` (1), `scripts/run_stage11f.sh` (1), `scripts/update_notebooks_stage11f.py` (1), `notebooks/03_UGLNet_Training.ipynb` (2), `notebooks/04_UGLNet_Results.ipynb` (1), `docs/RESEARCH_LOG.md` (1). Unchanged Stage 00–11 text inside the combined HTML reuses the sanitised text of the published Stage 00–11 report.

## Stage 12 addition

Added: `src/stage12/`, `tests/stage12/`, five Stage 12 scripts, `results/stage12/`, the Stage 12 sections of notebooks 03/04 and the Stage 12 research-log entries. Stage 00–11F result files are unchanged.

- Not published: `results/stage12/qualitative/` (renders licensed point geometry; `src/stage12/qualitative.py` regenerates it from the licensed data), `manifests/CONTROLLER.log`, raw per-job outputs, checkpoints, caches and predictions. Text in the reports that refers to these files describes the private project.
- The same placeholders are used (the tmux session name is shortened to `lidar_Stage12`). Hashes in audits refer to unsanitised files.
- Files with replacements in this addition: `src/stage12/common.py` (1), `src/stage12/controller.py` (1), `scripts/run_stage12.sh` (1), `scripts/resume_stage12.sh` (1), `scripts/followup_stage12.sh` (1), `notebooks/03_UGLNet_Training.ipynb` (1), `notebooks/04_UGLNet_Results.ipynb` (1). Unchanged Stage 00–11F text inside the combined HTML reuses the sanitised text of the published Stage 00–11F report.
