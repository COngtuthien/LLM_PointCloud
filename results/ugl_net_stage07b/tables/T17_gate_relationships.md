**T17_gate_relationships** — Gate associations (Spearman ρ, seed mean; GT/E2-error categories are local diagnostics only)

| dataset | method | ρ(gate, uncertainty_margin) | ρ(gate, column_height) | ρ(gate, local_vertical_offset) | ρ(gate, linearity) | ρ(gate, planarity) | ρ(gate, candidate_support) | gate given E2_correct | gate given E2_wrong | gate given gt_is_top1 | gate given gt_is_top2 | gate given gt_neither |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E5-Dynamic | -0.254 | 0.389 | 0.611 | 0.408 | -0.434 | -0.338 | 0.901 | 0.889 | 0.886 | 0.901 | 0.958 |
| Toronto-3D | E6-Dyn-Rule | -0.187 | -0.058 | 0.000 | 0.003 | 0.002 | 0.134 | 0.892 | 0.896 | 0.889 | 0.900 | 0.893 |
| Toronto-3D | E6-Dyn-LG | -0.223 | 0.294 | 0.338 | 0.193 | -0.226 | -0.114 | 0.878 | 0.875 | 0.872 | 0.882 | 0.889 |
| Paris-Lille-3D | E5-Dynamic | -0.313 | -0.128 | 0.018 | 0.030 | -0.183 | 0.043 | 0.836 | 0.847 | 0.835 | 0.851 | 0.845 |
| Paris-Lille-3D | E6-Dyn-Rule | -0.219 | -0.110 | 0.029 | 0.141 | -0.206 | -0.042 | 0.854 | 0.863 | 0.852 | 0.868 | 0.876 |
| Paris-Lille-3D | E6-Dyn-LG | -0.442 | 0.035 | 0.155 | 0.078 | -0.197 | 0.061 | 0.828 | 0.844 | 0.826 | 0.846 | 0.850 |
