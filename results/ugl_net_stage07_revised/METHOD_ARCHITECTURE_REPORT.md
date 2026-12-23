# LG-CPAR method and architecture

LG-CPAR inserts one bounded, interpretable modulation step into the historical E2 refiner: the existing z-scored context descriptors are grouped into 10 feature groups (plus 6 unmodulated confidence controls); for each voxel the ordered Top-2 candidate pair (top1, top2) produces group weights w = exp(0.35 (tanh(a) − mean) + 0.30 P[top1, top2]) where a is the output of a small zero-initialised MLP over the two existing candidate embeddings and P is a frozen symmetric C×C×10 prior buffer. Everything else (backbone, structural branch, context branch, Top-2 head, loss, gate, optimiser, schedule, 50 epochs / 25,000 updates) is the unchanged E2 configuration.

Variants differ only in P: E3-CPAR (all zeros), E4-Rule (deterministic rule ratings), E4-LG-CPAR (GPT-6.1 Terra generic ratings). All use the same 0–4 → prior transform: v = (r − 2)/2, v −= mean(v), p = v / max(1, max|v|).

Figures F01 (architecture) and F02 (mechanism) are schematic.

## Architecture

| method | structural branch | context branch input | pair modulation | prior buffer | trainable modules |
|---|---|---|---|---|---|
| E2 (historical) | PN2 R2 features (frozen backbone) | z-scored context descriptors | none | none | context branch + Top-2 head |
| E3-CPAR | identical to E2 | z-scored descriptors x exp(0.35 (tanh(a)-mean) + 0.30 prior[top1,top2]) per feature group | MLP(32 -> 32 SiLU -> 10) on ordered candidate embeddings, zero-init output | neutral (all zeros) | E2 modules + pair modulator |
| E4-Rule | identical to E2 | z-scored descriptors x exp(0.35 (tanh(a)-mean) + 0.30 prior[top1,top2]) per feature group | MLP(32 -> 32 SiLU -> 10) on ordered candidate embeddings, zero-init output | deterministic rule-based ratings | E2 modules + pair modulator |
| E4-LG-CPAR | identical to E2 | z-scored descriptors x exp(0.35 (tanh(a)-mean) + 0.30 prior[top1,top2]) per feature group | MLP(32 -> 32 SiLU -> 10) on ordered candidate embeddings, zero-init output | GPT-6.1 Terra generic pair ratings | E2 modules + pair modulator |


## Parameters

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


## Verification (S10)

- passed: True; failed checks: []
- identity E3(init) vs E2(init), max |Δlogit| on real validation voxels: 0.0
- models whose common initial weights equal historical E2 initial.pth: 18
