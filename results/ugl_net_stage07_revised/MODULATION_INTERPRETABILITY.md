# Modulation interpretability

| dataset | method | mean_abs_learned_log_weight | mean_abs_prior_log_weight | mean_abs_total_log_weight | corr_learned_vs_prior | min_weight | max_weight |
|---|---|---|---|---|---|---|---|
| Toronto-3D | E3-CPAR | 0.1895 | 0.0000 | 0.1895 | N/A | 0.6645 | 1.6077 |
| Toronto-3D | E4-Rule | 0.1713 | 0.1122 | 0.2048 | 0.0509 | 0.5660 | 2.0387 |
| Toronto-3D | E4-LG-CPAR | 0.1881 | 0.1190 | 0.2182 | 0.0330 | 0.5710 | 1.8492 |
| Paris-Lille-3D | E3-CPAR | 0.1870 | 0.0000 | 0.1870 | N/A | 0.6975 | 1.6523 |
| Paris-Lille-3D | E4-Rule | 0.2033 | 0.0999 | 0.2182 | -0.0084 | 0.5451 | 2.0348 |
| Paris-Lille-3D | E4-LG-CPAR | 0.2222 | 0.1078 | 0.2172 | -0.1797 | 0.5674 | 1.9507 |


Toronto-3D E4-Rule: |learned| 0.171 vs |prior| 0.112, corr(learned, prior) +0.05; Toronto-3D E4-LG-CPAR: |learned| 0.188 vs |prior| 0.119, corr(learned, prior) +0.03; Paris-Lille-3D E4-Rule: |learned| 0.203 vs |prior| 0.100, corr(learned, prior) -0.01; Paris-Lille-3D E4-LG-CPAR: |learned| 0.222 vs |prior| 0.108, corr(learned, prior) -0.18 (corr > 0: learned part reinforces the prior; < 0: compensates; ≈ 0: independent)

Feature-group masking sensitivity (diagnostic, masked group set to the training mean): see ANALYSIS.json runs.*.masking; summarised in notebook 04 S5.
