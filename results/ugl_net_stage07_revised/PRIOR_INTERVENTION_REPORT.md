# Prior interventions (inference only)

| dataset | prior at inference | mIoU | OA | dmIoU_vs_trained_prior_pp | net_points |
|---|---|---|---|---|---|
| Toronto-3D | llm | 77.88 ± 0.04 | 93.26 ± 0.18 | 0.0000 | -20371 |
| Toronto-3D | neutral | 77.93 ± 0.03 | 92.96 ± 0.15 | 0.0501 | -32289 |
| Toronto-3D | rule | 77.95 ± 0.04 | 92.97 ± 0.16 | 0.0756 | -31844 |
| Toronto-3D | shuffled_llm | 77.85 ± 0.02 | 92.76 ± 0.14 | -0.0262 | -40136 |
| Paris-Lille-3D | llm | 91.37 ± 0.13 | 98.86 ± 0.01 | 0.0000 | 4025 |
| Paris-Lille-3D | neutral | 91.22 ± 0.09 | 98.84 ± 0.00 | -0.1499 | 1628 |
| Paris-Lille-3D | rule | 91.32 ± 0.10 | 98.86 ± 0.01 | -0.0515 | 3511 |
| Paris-Lille-3D | shuffled_llm | 91.17 ± 0.08 | 98.84 ± 0.01 | -0.2004 | 370 |


Inference-only prior swaps in trained E4-LG-CPAR: Toronto-3D: neutral +0.050 pp, rule +0.076 pp, shuffled_llm -0.026 pp; Paris-Lille-3D: neutral -0.150 pp, rule -0.052 pp, shuffled_llm -0.200 pp

Interpretation: a model that uses its prior should lose accuracy when the prior is replaced; similar accuracy under neutral / rule / shuffled priors indicates the learned modulator does not depend on the GPT prior content.
