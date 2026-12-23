**T02_parameter_counts** — Trainable parameters (refinement head; frozen backbone excluded)

| dataset | method | trainable_parameters | overhead_vs_E2 | prior_buffer_bytes | identical_common_init_to_E2 |
|---|---|---|---|---|---|
| Toronto-3D | E2 | 108865 | 0 | 0 | reference |
| Toronto-3D | E3-CPAR | 110251 | 1386 | 2560 | yes |
| Toronto-3D | E4-Rule | 110251 | 1386 | 2560 | yes |
| Toronto-3D | E4-LG-CPAR | 110251 | 1386 | 2560 | yes |
| Paris-Lille-3D | E2 | 109153 | 0 | 0 | reference |
| Paris-Lille-3D | E3-CPAR | 110539 | 1386 | 3240 | yes |
| Paris-Lille-3D | E4-Rule | 110539 | 1386 | 3240 | yes |
| Paris-Lille-3D | E4-LG-CPAR | 110539 | 1386 | 3240 | yes |
