# LLM contribution

Strict control: same architecture, data, seed and training; only the prior differs.

| H | Comparison | Dataset | seeds 42 / 123 / 2027 | mean effect (pp) | t95 | tile95 | ΔOA (pp) | Verdict |
|---|---|---|---|---|---|---|---|---|
| H3 | A0 - A1 | Toronto-3D | +0.023 / -0.124 / -0.016 | -0.039 | [-0.229, +0.151] | [-0.119, +0.051] | +0.009 | UNSUPPORTED |
| H4 | A0 - A8 | Toronto-3D | +0.139 / +0.198 / -0.053 | +0.094 | [-0.231, +0.420] | [-0.014, +0.205] | +0.067 | INCONCLUSIVE |
| H3 | A0 - A1 | Paris-Lille-3D | +0.232 / +0.126 / -0.435 | -0.026 | [-0.915, +0.864] | [-0.496, +0.153] | -0.014 | UNSUPPORTED |
| H4 | A0 - A8 | Paris-Lille-3D | -0.297 / +0.081 / +0.342 | +0.042 | [-0.757, +0.840] | [-0.468, +0.204] | -0.018 | INCONCLUSIVE |
| H3 | A0 - A1 | Toronto-3D | +0.052 / +0.056 / -0.028 | +0.026 | [-0.091, +0.144] | [-0.069, +0.111] | +0.007 | INCONCLUSIVE |
| H4 | A0 - A8 | Toronto-3D | +0.012 / +0.072 / -0.121 | -0.012 | [-0.257, +0.232] | [-0.132, +0.083] | +0.012 | UNSUPPORTED |
| H3 | A0 - A1 | Paris-Lille-3D | -0.035 / -0.072 / +0.015 | -0.031 | [-0.139, +0.077] | [-0.181, +0.137] | -0.003 | UNSUPPORTED |
| H4 | A0 - A8 | Paris-Lille-3D | +0.058 / -0.003 / -0.034 | +0.007 | [-0.109, +0.123] | [-0.095, +0.147] | +0.003 | INCONCLUSIVE |

H3 (Full over the same architecture without the prior): Toronto-3D: not supported (-0.039 pp); Paris-Lille-3D: not supported (-0.026 pp). For scale: training Full again with the same seed changed held-out mIoU by up to 0.25 pp.

H4: Toronto-3D: inconclusive (+0.094 pp); Paris-Lille-3D: inconclusive (+0.042 pp). One fixed permutation was tested.

Retraining the same configuration with the same seed gives this difference:

| dataset | split | seed | A0 mIoU | retrained A0 mIoU | difference (pp) | OA difference (pp) |
|---|---|---|---|---|---|---|
| Toronto-3D | validation | 42 | 77.911 | 77.916 | 0.005 | -0.145 |
| Toronto-3D | held-out | 42 | 69.267 | 69.198 | -0.069 | -0.261 |
| Paris-Lille-3D | validation | 42 | 91.303 | 91.288 | -0.015 | 0.007 |
| Paris-Lille-3D | held-out | 42 | 81.512 | 81.260 | -0.252 | -0.022 |

Notes

- The first two rows per comparison are held-out, the others validation.
- E1 is not the control for the prior: it also differs in modulation, training pool and gating.
- The prior is a table of assumed relevances produced once by an LLM; no LLM runs at inference.
