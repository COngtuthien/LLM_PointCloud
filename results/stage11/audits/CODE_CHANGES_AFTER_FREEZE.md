# Stage 11 code changes after the protocol freeze (AUDIT 2026-12-18T00:24)

| Time | File | Change | Effect on results |
|---|---|---|---|
| 2026-12-18 00:35 | src/stage11/backbones.py (extract_native) | per-scene feature mean computed in place and cast to float16 in 1 M-row chunks (host-RAM bound; DGCNN Toronto train cache peaked at 14.9 GB RSS) | none: same fp32 division then fp16 cast; executed before any non-PointNet++ head was trained; DGCNN Toronto val/held-out caches built before the change were verified top-1 == BASE (0 mismatches) |
| 2026-12-18 00:50-01:10 | src/stage11/{aggregate,figures,verify,report}.py | new reporting / verification modules | reporting only; no experiment uses them |
| 2026-12-18 00:45 | src/stage11/controller.py | idle-GPU check for latency jobs throttled to once per 10 min | scheduling only |
| 2026-12-23 10:00 | src/stage11/controller.py | memory-aware GPU admission for the remaining LitePT/Paris/2027 HEAD + HEVAL jobs (free VRAM >= est. peak + overhead + margin, two snapshots 30 s apart), per-job nvidia-smi VRAM sampling, runtime_note for contended jobs; backup controller.py.pre_gpu_amendment_20261223 | scheduling only; see GPU_SCHEDULING_AMENDMENT.md |
| 2026-12-23 10:20-10:36 | src/stage11/aggregate.py | interface "alignment" description corrected to point to VERIFICATION.json (PointNet++ seeds 123/2027 differ by design; KPConv/RandLA numerical); backup audits/pre_consolidation_code/aggregate.py | reporting text only |
| 2026-12-23 10:20-10:36 | src/stage11/report.py | EN Markdown file name STAGE11_COMPLETE_REPORT_EN.md, HTML table of contents, consolidation sections inserted; backup audits/pre_consolidation_code/report.py | reporting only |
| 2026-12-23 10:20-10:36 | src/stage11/consolidate.py, consolidate_text.py (new) | CPU-only final consolidation: T11E_* tables, FigS11_* figures, FIGURE_VALUE_CHECK.json, VI report, executive summary, paper recommendations, VERIFICATION_FAIL_ANALYSIS.md | reporting only; reads finished tables, no model is run |
| 2026-12-23 10:38 | scripts/update_notebooks_stage11.py (new) | appends Stage 11 sections to notebooks 03/04 (previous versions archived) | documentation only |

Frozen hash in STAGE11_PROTOCOL.json refers to the code at freeze time; the verifier re-hashes the final code (see VERIFICATION.json).
