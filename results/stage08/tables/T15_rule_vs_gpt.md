**T15_rule_vs_gpt** — GPT-derived vs rule vs neutral priors (pp)

| dataset | family | split | LG_minus_Rule_pp_mean | LG_minus_Rule_pp_sd | per_seed | LG_minus_Neutral_pp_mean | W/T/L_vs_Rule |
|---|---|---|---|---|---|---|---|
| Toronto3D | static | held-out | -0.0090 | 0.0911 | 123:+0.005; 2027:-0.106; 42:+0.074 | 0.0202 | 1/1/1 |
| Toronto3D | static | validation | 0.0317 | 0.0310 | 123:+0.043; 2027:-0.003; 42:+0.056 | 0.0261 | 1/2/0 |
| Toronto3D | dynamic | held-out | 0.0508 | 0.0579 | 123:+0.079; 2027:+0.090; 42:-0.016 | -0.0177 | 2/1/0 |
| Toronto3D | dynamic | validation | -0.0531 | 0.0167 | 123:-0.039; 2027:-0.050; 42:-0.071 | 0.0070 | 0/2/1 |
| ParisLille3D | static | held-out | 0.1056 | 0.0920 | 123:+0.208; 2027:+0.079; 42:+0.030 | 0.0985 | 2/1/0 |
| ParisLille3D | static | validation | 0.0483 | 0.1327 | 123:-0.039; 2027:+0.201; 42:-0.018 | 0.0298 | 1/2/0 |
| ParisLille3D | dynamic | held-out | -0.1442 | 0.2851 | 123:+0.030; 2027:-0.473; 42:+0.011 | 0.0623 | 0/2/1 |
| ParisLille3D | dynamic | validation | 0.0006 | 0.0997 | 123:+0.034; 2027:-0.111; 42:+0.079 | 0.0194 | 1/1/1 |
