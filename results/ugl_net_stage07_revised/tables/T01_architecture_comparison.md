**T01_architecture_comparison** — Architecture of E2 and the three matched CPAR variants

| method | structural branch | context branch input | pair modulation | prior buffer | trainable modules |
|---|---|---|---|---|---|
| E2 (historical) | PN2 R2 features (frozen backbone) | z-scored context descriptors | none | none | context branch + Top-2 head |
| E3-CPAR | identical to E2 | z-scored descriptors x exp(0.35 (tanh(a)-mean) + 0.30 prior[top1,top2]) per feature group | MLP(32 -> 32 SiLU -> 10) on ordered candidate embeddings, zero-init output | neutral (all zeros) | E2 modules + pair modulator |
| E4-Rule | identical to E2 | z-scored descriptors x exp(0.35 (tanh(a)-mean) + 0.30 prior[top1,top2]) per feature group | MLP(32 -> 32 SiLU -> 10) on ordered candidate embeddings, zero-init output | deterministic rule-based ratings | E2 modules + pair modulator |
| E4-LG-CPAR | identical to E2 | z-scored descriptors x exp(0.35 (tanh(a)-mean) + 0.30 prior[top1,top2]) per feature group | MLP(32 -> 32 SiLU -> 10) on ordered candidate embeddings, zero-init output | GPT-6.1 Terra generic pair ratings | E2 modules + pair modulator |
