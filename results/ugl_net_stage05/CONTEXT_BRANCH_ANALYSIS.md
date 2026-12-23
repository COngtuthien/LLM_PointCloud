# Context Branch analysis

Evidence available in Stage 05 (no ablation was run, by design of the authorised matrix):

## Toronto-3D

- E1 (structural + context head on all voxels) ΔmIoU vs E0: +0.62 ± 0.14 pp.
- Head AUROC SWITCH vs KEEP (all voxels): 0.8463 vs probability-only 0.8530.

## Paris-Lille-3D

- E1 (structural + context head on all voxels) ΔmIoU vs E0: +0.79 ± 0.03 pp.
- Head AUROC SWITCH vs KEEP (all voxels): 0.9001 vs probability-only 0.9739.

Context-feature statistics: outputs/ugl_net/context_cache/<ds>/context_feature_stats.json (training and validation mean/std/percentiles; non-finite replacements per scene).
Non-finite values replaced (Toronto-3D train): {'L001': 0, 'L003': 0, 'L004': 0}
