# Stage 06D — final research recommendation

Generated 2026-12-13T03:12:15+07:00 from saved artifacts. REFINEMENT-HEAD-OUT-OF-SAMPLE evaluation: the frozen PointNet++ backbone was trained on the whole original training split (pilot tiles included); not a fully out-of-sample evaluation of the segmentation system.

Outcome **C**: Stop the current LLM teacher direction.

Per dataset: {'Toronto3D': 'FAIL', 'ParisLille3D': 'FAIL'}.

## Primary non-LLM alternative (proposal only)

**Class-pair-aware selective refinement (pair-conditioned SWITCH thresholds + pair-balanced sampling)**

E2 already decides KEEP/SWITCH almost perfectly on its own training anchors but its benefit is concentrated in a few directed pairs and limited by Top-2 availability. A pair-conditioned head (directed-pair embedding, pair-balanced batches) with per-pair thresholds chosen on validation addresses the dominant confusions (Toronto Road<->Road_marking, Natural<->Building; Paris Natural<->Barrier, Ground<->Natural) without any external teacher.

Evidence: Stage 05B error diagnostics (pair-concentrated errors), Stage 06C pair analysis, Stage 06D E2-CrossFit vs E0 per-pair corrections. Status: proposal only — not implemented or trained in Stage 06D.

Further paid experiments: not recommended. Nothing is launched automatically.
