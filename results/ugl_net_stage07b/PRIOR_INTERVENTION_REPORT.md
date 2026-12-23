# Prior intervention report

Validation split only (the held-out scenes were never evaluated). No API request was made in Stage 07B (USD 0.00). Practical screening thresholds, not significance tests; the spatial-block bootstrap captures spatial evaluation uncertainty only, not seed variability.

Inference-only changes applied to the trained E6-Dyn-LG models (best ≤ 50 epochs): prior buffer replaced by the neutral, rule, shuffled-GPT or magnitude-matched GPT prior, or the gates fixed to a constant. No retraining; these probe the dependence of the trained model on its inputs, not the value of the prior during training.

| dataset | intervention | mIoU (%) | Δ vs trained GPT prior (pp) | per seed (pp) | OA (%) | net corrected | mean |Δ log w| | mean gate |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | neutral | 77.90 ± 0.05 | +0.051 | +0.061 / +0.071 / +0.020 | 93.03 ± 0.14 | -29,392 | 0.0907 | 0.879 |
| Toronto-3D | rule | 77.93 ± 0.04 | +0.076 | +0.076 / +0.100 / +0.051 | 93.04 ± 0.14 | -29,091 | 0.0815 | 0.879 |
| Toronto-3D | llm | 77.85 ± 0.02 | +0.000 | +0.000 / +0.000 / +0.000 | 93.26 ± 0.18 | -20,510 | 0.0000 | 0.879 |
| Toronto-3D | shuffled_llm | 77.81 ± 0.07 | -0.042 | +0.011 / -0.077 / -0.060 | 92.82 ± 0.16 | -37,697 | 0.1178 | 0.879 |
| Toronto-3D | llm_magnitude_matched_to_rule | 77.86 ± 0.03 | +0.003 | +0.007 / +0.000 / +0.001 | 93.24 ± 0.17 | -20,999 | 0.0039 | 0.879 |
| Toronto-3D | llm_gate_fixed_0.5 | 77.83 ± 0.04 | -0.026 | -0.010 / -0.024 / -0.043 | 92.73 ± 0.09 | -41,518 | 0.1352 | 0.500 |
| Toronto-3D | llm_gate_fixed_1 | 77.78 ± 0.08 | -0.076 | -0.194 / -0.018 / -0.017 | 93.28 ± 0.19 | -19,702 | 0.0413 | 1.000 |
| Paris-Lille-3D | neutral | 91.18 ± 0.08 | -0.119 | -0.150 / -0.059 / -0.147 | 98.85 ± 0.01 | +2,138 | 0.0921 | 0.833 |
| Paris-Lille-3D | rule | 91.24 ± 0.10 | -0.053 | -0.047 / +0.009 / -0.120 | 98.86 ± 0.01 | +3,493 | 0.0843 | 0.833 |
| Paris-Lille-3D | llm | 91.30 ± 0.04 | +0.000 | +0.000 / +0.000 / +0.000 | 98.86 ± 0.01 | +4,004 | 0.0000 | 0.833 |
| Paris-Lille-3D | shuffled_llm | 91.12 ± 0.07 | -0.174 | -0.178 / -0.141 / -0.203 | 98.84 ± 0.01 | +1,235 | 0.0830 | 0.833 |
| Paris-Lille-3D | llm_magnitude_matched_to_rule | 91.29 ± 0.05 | -0.008 | -0.003 / +0.001 / -0.021 | 98.86 ± 0.01 | +3,888 | 0.0054 | 0.833 |
| Paris-Lille-3D | llm_gate_fixed_0.5 | 91.21 ± 0.07 | -0.081 | -0.083 / -0.045 / -0.116 | 98.86 ± 0.01 | +3,758 | 0.1007 | 0.500 |
| Paris-Lille-3D | llm_gate_fixed_1 | 91.25 ± 0.05 | -0.043 | -0.009 / -0.084 / -0.037 | 98.86 ± 0.01 | +3,361 | 0.0421 | 1.000 |
