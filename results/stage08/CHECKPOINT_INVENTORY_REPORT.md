# Stage 08 — checkpoint inventory

Discovered files: **364**; eligible: **222**; excluded: 142 ({'preflight smoke run before the official training': 16, 'smoke / unit-test artifact': 126}). Unique inference states: **159** (diagnostic-only initial snapshots: 44); deduplicated aliases: 63; cross-method identical states: 6. Evaluation jobs: {'total_jobs': 166, 'completed': 166, 'pending': 0, 'failed_job_groups_recorded': 0, 'baseline_jobs': 16, 'r2_jobs': 4, 'refinement_state_jobs': 144, 'reference_jobs': 2}. De-duplication key = dataset + architecture + sha256 of every parameter and buffer. The full per-file record (file sha256, state hash, epoch, updates, historical validation metrics, backbone / bank identity) is in STAGE08_CHECKPOINT_INVENTORY.csv/json.

**T02_model_inventory** — Model inventory (E0 reuses the PointNet++ checkpoints: no extra training run)

| method | kind | datasets | seeds | training_runs | checkpoint_files | unique_states | parameters |
|---|---|---|---|---|---|---|---|
| PointNet++ MSG | baseline | ParisLille3D, Toronto3D | 42.0 | 2 | 4 | 4 | 1882465.0000 |
| DGCNN | baseline | ParisLille3D, Toronto3D | 42.0 | 2 | 4 | 3 | 981760.0000 |
| RandLA-Net | baseline | ParisLille3D, Toronto3D | 42.0 | 2 | 4 | 4 | 4984073.0000 |
| KPConv | baseline | ParisLille3D, Toronto3D | 42.0 | 2 | 4 | 4 | 18341129.0000 |
| E1 | refinement | ParisLille3D, Toronto3D | 42.0, 123.0, 2027.0 | 6 | 18 | 18 | 109153.0000 |
| E2 | refinement | ParisLille3D, Toronto3D | 42.0, 123.0, 2027.0 | 6 | 18 | 18 | 109153.0000 |
| E3-CPAR | refinement | ParisLille3D, Toronto3D | 42.0, 123.0, 2027.0 | 6 | 18 | 18 | 110539.0000 |
| E4-Rule | refinement | ParisLille3D, Toronto3D | 42.0, 123.0, 2027.0 | 6 | 18 | 18 | 110539.0000 |
| E4-LG-CPAR | refinement | ParisLille3D, Toronto3D | 42.0, 123.0, 2027.0 | 6 | 18 | 18 | 110539.0000 |
| E5-Dynamic | refinement | ParisLille3D, Toronto3D | 42.0, 123.0, 2027.0 | 6 | 36 | 18 | 118357.0000 |
| E6-Dynamic-Rule | refinement | ParisLille3D, Toronto3D | 42.0, 123.0, 2027.0 | 6 | 36 | 18 | 118357.0000 |
| E6-Dynamic-LG | refinement | ParisLille3D, Toronto3D | 42.0, 123.0, 2027.0 | 6 | 36 | 18 | 118357.0000 |
| E2-CrossFit (suppl.) | refinement | ParisLille3D, Toronto3D | 42.0 | 2 | 8 | 6 | 109153.0000 |
| E0 (PointNet++ R2) | inference protocol | both | 42 | 0 | 0 | 0 | N/A |

