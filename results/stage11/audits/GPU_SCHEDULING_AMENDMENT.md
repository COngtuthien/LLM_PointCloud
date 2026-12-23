# Stage 11 — GPU scheduling amendment (operational, not scientific)

- **Timestamp:** 2026-12-23 (+07). The code was changed at 09:45–09:50.
  - The old controller (PID 2272191) was idle in its 600 s GPU wait, with no child process and `current = None`. It was stopped with SIGINT at 09:53:54.
  - It was restarted in the same tmux session at 09:54:10 (PID 2144387).
  - First memory-aware admission: `HEAD|LitePT|ParisLille3D|2027|LG` at 09:54:41, with free VRAM 22,125 MiB in both snapshots and foreign usage 2,400 MiB.
- **Authorised by:** the research owner, who in the 2026-12-23 request explicitly allowed controlled concurrent GPU execution when enough VRAM is free.
- **Scope:** only the GPU-admission rule of `src/stage11/controller.py`.
  - Backup of the original: `results/stage11/audits/controller.py.pre_gpu_amendment_20261223` (sha256 `694e7d66…5e53ad`).
  - Amended file sha256: `eecae66e…e7ed`.
- **Frozen protocol:** unchanged. This is an operational amendment, logged in addition to `CODE_CHANGES_AFTER_FREEZE.md`.

## Previous condition

Before every GPU job, the controller waited, polling every 600 s, while foreign processes used more than **2,000 MiB** of GPU memory. This came from the historical `src/training/run_queue.py`. After 48 h of waiting, the job became `BLOCKED`.

## New condition (`GPU_POLICY = "memory_aware"`, default; `S11_GPU_POLICY=legacy` restores the old rule exactly)

1. The original rule still admits a job: foreign processes ≤ 2,000 MiB.
2. **Additionally**, a job listed in `VRAM_REQUIREMENTS` is admitted when free VRAM (nvidia-smi `memory.total − memory.used`) is at least `required_free_mib`. This must hold in **two snapshots taken 30 s apart**, measured immediately before launch.
   - `required_free_mib` = estimated peak + 1 GiB CUDA context/allocator overhead + safety margin.
   - The margin is at least 2 GiB, and larger when the peak was not measured.
3. Otherwise the controller keeps waiting and re-checks every 600 s. The 48 h timeout is unchanged.
4. GPU utilisation is **not** required to be 0 for training or evaluation jobs.
5. CPU-only jobs (`AUDIT`, `GEOM`, `CLEAN`, `REPORT`) never waited for the GPU, and they still do not.
6. Latency jobs (`LAT|*`) keep the exclusive-GPU preference unchanged. All four are already COMPLETED and are neither modified nor repeated.
7. Jobs not listed in `VRAM_REQUIREMENTS` (for example any `TRAIN`) keep the original rule.
8. CUDA OOM handling is unchanged. The job exits with code 75 and is retried at most twice. A retry passes through the same memory-aware wait. Its log is appended, never deleted. Batch size, precision and settings are never changed by the controller.
   - The existing `pick_data_device` rule in `src/ugl_net/trainer.py` puts cached tensors on the GPU only if free VRAM exceeds need + 4 GiB. With ≥ 11 GiB required free, the remaining HEAD jobs place data on CUDA, as the historical seeds did.
9. During GPU jobs, the controller now samples nvidia-smi every 15 s and records `observed_vram_mib`: the job process tree's peak and the total GPU used peak. This is observation only.
10. Jobs admitted under the memory-aware rule get `runtime_note` in `STATE.json`: *duration is not an isolated runtime benchmark*.

## Remaining jobs affected and VRAM estimates

| Job | Estimated peak | Overhead | Margin | Required free | Basis |
|---|---|---|---|---|---|
| `HEAD|LitePT|ParisLille3D|2027|LG` | 6.89 GiB | 1 GiB | 3 GiB | 11,151 MiB | measured `peak_gpu_memory_GB`: 6.886 (seed 42, LG and NEUTRAL) and 6.887 (seed 123, LG and NEUTRAL); `max_memory_allocated` < reserved, hence 3 GiB margin |
| `HEAD|LitePT|ParisLille3D|2027|NEUTRAL` | 6.89 GiB | 1 GiB | 3 GiB | 11,151 MiB | as above |
| `HEVAL|LitePT|ParisLille3D|2027` | 9.0 GiB | 1 GiB | 4 GiB | 14,336 MiB | **not measured** by the HEVAL job; estimate = HEAD peak × held-out/validation voxels (5.56 M / 4.58 M = 1.21 → 8.4 GiB, rounded up); 4 GiB margin because unmeasured |
| `CLEAN|LitePT|ParisLille3D|2027` | — | — | — | CPU, no GPU wait | — |
| `REPORT` | — | — | — | CPU, no GPU wait | — |

`BASE` and `EXTRACT` for LitePT/Paris/2027 had already COMPLETED under the original rule on 2026-12-23 at 09:26–09:38, when foreign usage briefly dropped to ≤ 2,000 MiB. BASE top-1 agreement in the extraction check is 1.000.

## GPU contention observations

- From 04:16 to 10:00 on 2026-12-23, the controller waited (about 35 polls). In that time, foreign processes used 2,006–4,078 MiB: processes of another project on the shared GPU, which restart every ~15 min. GPU utilisation was 100 % and free VRAM was about 21.7 GB.
- Earlier, larger foreign peaks were recorded: 19,836 MiB on 12-19 13:53 and 12,210 MiB on 12-21 09:56.
  - If such a peak happens while a Stage 11 job runs, either process could hit OOM.
  - Mitigations: the remaining GPU jobs are short (HEAD ~5–10 min each, HEVAL < 1 min), use < 9 GiB, start only with ≥ 11–14 GiB free, and fail safely with exit code 75 and a retry.
- The controller never signals, pauses or modifies any foreign process.

## Observed during the amended run

- `HEAD|LitePT|ParisLille3D|2027|LG`: about 1 min after start, nvidia-smi showed the job process at **8,986 MiB**, including the CUDA context and the allocator cache. This is below the 11,151 MiB requirement.
  - `pick_data_device`: need 2.04 GB, GPU free 20.91 GB → cuda, the same placement as seeds 42 and 123.
  - Final per-job peaks are in `STATE.json` → `observed_vram_mib`.

## Final outcome of the remaining jobs (from `STATE.json`)

Durations below were measured while another project was using the GPU. They are not isolated runtime benchmarks.

| Job | Admitted by | Foreign VRAM at admission | Observed peak, job process (nvidia-smi, incl. context) | GPU total used peak | Duration | Result |
|---|---|---|---|---|---|---|
| HEAD LG | memory-aware rule (free 22,125 MiB ≥ 11,151) | 2,400 MiB | 9,964 MiB | 12,420 MiB | 628 s | COMPLETED |
| HEAD NEUTRAL | original rule (foreign ≤ 2,000 MiB) | 1,952 MiB | 9,964 MiB | 11,974 MiB | 586 s | COMPLETED |
| HEVAL | original rule (foreign ≤ 2,000 MiB) | 1,952 MiB | 8,000 MiB | 10,008 MiB | 48 s | COMPLETED |
| CLEAN | CPU job, no GPU wait | – | – | – | 2 s | COMPLETED |
| REPORT | CPU job, no GPU wait | – | – | – | 246 s | COMPLETED |

- The observed footprint of the HEAD jobs was 9,964 MiB, larger than the 6.89 GiB `max_memory_allocated` estimate.
  - The gap is the allocator cache plus the CUDA context.
  - The 3 GiB margin covered it: required free memory was 11,151 MiB.
- HEVAL used 8,000 MiB, below its 14,336 MiB requirement.
- No OOM occurred, and no retry was needed.
- After the amendment, the queue finished at 10:19:53 (264/264 terminal: 248 COMPLETED + 16 SKIPPED_VALID_EXISTING, 0 FAILED).
- The controller exited normally, and the tmux session remains as an idle shell.
- The final reports were regenerated at 10:36–10:37 by a manual `report.build_all()` run, which added the CPU-only consolidation module.
  - Log: `research_logs/stage11/jobs/REPORT__final_consolidation.log`.

## Confirmation

- No job command, configuration, seed, architecture, hyperparameter, checkpoint, checkpoint-selection rule, dataset split, evaluation setting or acceptance criterion was changed.
- No completed result was changed or re-run. Completed and skipped jobs keep their manifest entries.
- Durations of jobs run under contention, before or after this amendment, are not isolated runtime benchmarks. The controlled Stage 11A latency measurements are the only runtime benchmarks, and they are unaffected.
