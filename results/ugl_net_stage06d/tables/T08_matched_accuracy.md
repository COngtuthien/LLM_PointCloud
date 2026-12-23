**T08_matched_accuracy** — Primary pilot anchor accuracy (conditional; gated = 5 % training-split gate, reported apart)

| dataset | method | correct | n | accuracy | accuracy_gated5 | switch_rate |
|---|---|---|---|---|---|---|
| Toronto-3D | E0 | 79 | 120 | 0.6583 | – | 0.0000 |
| Toronto-3D | E2-Historical (in-sample) | 110 | 120 | 0.9167 | 0.8583 | 0.3417 |
| Toronto-3D | E2-CrossFit | 90 | 120 | 0.7500 | 0.7583 | 0.4167 |
| Toronto-3D | GPT-Direct | 85 | 120 | 0.7083 | 0.7083 | 0.0667 |
| Toronto-3D | Hybrid-0 | 91 | 120 | 0.7583 | 0.7583 | 0.3917 |
| Toronto-3D | Non-LLM control | 91 | 120 | 0.7583 | 0.7667 | 0.4250 |
| Toronto-3D | GPT (answered only) | 49 | 53 | 0.9245 | – | – |
| Toronto-3D | E2-CrossFit (same answered) | 48 | 53 | 0.9057 | – | – |
| Paris-Lille-3D | E0 | 111 | 120 | 0.9250 | – | 0.0000 |
| Paris-Lille-3D | E2-Historical (in-sample) | 114 | 120 | 0.9500 | 0.9583 | 0.0750 |
| Paris-Lille-3D | E2-CrossFit | 113 | 120 | 0.9417 | 0.9417 | 0.0500 |
| Paris-Lille-3D | GPT-Direct | 113 | 120 | 0.9417 | 0.9417 | 0.0333 |
| Paris-Lille-3D | Hybrid-0 | 113 | 120 | 0.9417 | 0.9417 | 0.0500 |
| Paris-Lille-3D | Non-LLM control | 113 | 120 | 0.9417 | 0.9417 | 0.0667 |
| Paris-Lille-3D | GPT (answered only) | 99 | 105 | 0.9429 | – | – |
| Paris-Lille-3D | E2-CrossFit (same answered) | 99 | 105 | 0.9429 | – | – |
