**Refinement-head-only latency (CUDA events, bf16)**

| dataset | head | candidates | mean ms | std ms | median ms | p95 ms | candidates/s | parameters |
|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | E1 Context Refinement | 1024 | 0.2944 | 0.004 | 0.2929 | 0.3011 | 3477858 | 109153 |
| Paris-Lille-3D | E1 Context Refinement | 4096 | 0.3063 | 0.0065 | 0.3052 | 0.313 | 13373454 | 109153 |
| Paris-Lille-3D | E1 Context Refinement | 16384 | 0.8753 | 0.0019 | 0.8755 | 0.8781 | 18717099 | 109153 |
| Paris-Lille-3D | E1 Context Refinement | 65536 | 3.0646 | 0.0125 | 3.0592 | 3.0936 | 21384895 | 109153 |
| Paris-Lille-3D | E2 Uncertainty-Guided | 1024 | 0.293 | 0.0054 | 0.2924 | 0.3027 | 3494467 | 109153 |
| Paris-Lille-3D | E2 Uncertainty-Guided | 4096 | 0.3022 | 0.0046 | 0.3016 | 0.3105 | 13554727 | 109153 |
| Paris-Lille-3D | E2 Uncertainty-Guided | 16384 | 0.8761 | 0.002 | 0.8755 | 0.8802 | 18700327 | 109153 |
| Paris-Lille-3D | E2 Uncertainty-Guided | 65536 | 3.0612 | 0.0023 | 3.0618 | 3.0648 | 21408501 | 109153 |
| Paris-Lille-3D | E3-CPAR Neutral Prior | 1024 | 0.4672 | 0.0171 | 0.4623 | 0.4859 | 2191861 | 110539 |
| Paris-Lille-3D | E3-CPAR Neutral Prior | 4096 | 0.4699 | 0.012 | 0.469 | 0.4815 | 8716892 | 110539 |
| Paris-Lille-3D | E3-CPAR Neutral Prior | 16384 | 0.9971 | 0.0094 | 0.9953 | 1.0051 | 16432166 | 110539 |
| Paris-Lille-3D | E3-CPAR Neutral Prior | 65536 | 3.3818 | 0.0264 | 3.3674 | 3.4262 | 19378867 | 110539 |
| Paris-Lille-3D | LG-CPAR (Full = Selective head) | 1024 | 0.4616 | 0.0111 | 0.4608 | 0.4754 | 2218443 | 110539 |
| Paris-Lille-3D | LG-CPAR (Full = Selective head) | 4096 | 0.4692 | 0.0396 | 0.4623 | 0.4855 | 8730447 | 110539 |
| Paris-Lille-3D | LG-CPAR (Full = Selective head) | 16384 | 0.997 | 0.0052 | 0.9958 | 1.0089 | 16433854 | 110539 |
| Paris-Lille-3D | LG-CPAR (Full = Selective head) | 65536 | 3.3651 | 0.0049 | 3.3638 | 3.3737 | 19475184 | 110539 |
| Toronto-3D | E1 Context Refinement | 1024 | 0.3241 | 0.1329 | 0.2934 | 0.4167 | 3159142 | 108865 |
| Toronto-3D | E1 Context Refinement | 4096 | 0.3383 | 0.1398 | 0.3021 | 0.509 | 12107759 | 108865 |
| Toronto-3D | E1 Context Refinement | 16384 | 0.8724 | 0.0016 | 0.8724 | 0.8751 | 18779343 | 108865 |
| Toronto-3D | E1 Context Refinement | 65536 | 3.056 | 0.0038 | 3.0556 | 3.0629 | 21445087 | 108865 |
| Toronto-3D | E2 Uncertainty-Guided | 1024 | 0.3021 | 0.0128 | 0.3 | 0.3185 | 3389065 | 108865 |
| Toronto-3D | E2 Uncertainty-Guided | 4096 | 0.301 | 0.0098 | 0.299 | 0.3095 | 13610071 | 108865 |
| Toronto-3D | E2 Uncertainty-Guided | 16384 | 0.8735 | 0.0017 | 0.8735 | 0.8761 | 18756594 | 108865 |
| Toronto-3D | E2 Uncertainty-Guided | 65536 | 3.0674 | 0.0129 | 3.0618 | 3.09 | 21365382 | 108865 |
| Toronto-3D | E3-CPAR Neutral Prior | 1024 | 0.4603 | 0.0167 | 0.4582 | 0.4995 | 2224529 | 110251 |
| Toronto-3D | E3-CPAR Neutral Prior | 4096 | 0.4641 | 0.0133 | 0.4618 | 0.4775 | 8825476 | 110251 |
| Toronto-3D | E3-CPAR Neutral Prior | 16384 | 0.9934 | 0.0044 | 0.9923 | 0.9969 | 16493145 | 110251 |
| Toronto-3D | E3-CPAR Neutral Prior | 65536 | 3.3594 | 0.0067 | 3.3582 | 3.3677 | 19508230 | 110251 |
| Toronto-3D | LG-CPAR (Full = Selective head) | 1024 | 0.4564 | 0.0144 | 0.4552 | 0.4718 | 2243662 | 110251 |
| Toronto-3D | LG-CPAR (Full = Selective head) | 4096 | 0.4658 | 0.0117 | 0.4639 | 0.4742 | 8793786 | 110251 |
| Toronto-3D | LG-CPAR (Full = Selective head) | 16384 | 0.9976 | 0.0167 | 0.9943 | 1.0044 | 16422608 | 110251 |
| Toronto-3D | LG-CPAR (Full = Selective head) | 65536 | 3.3849 | 0.0203 | 3.3853 | 3.4141 | 19361280 | 110251 |
