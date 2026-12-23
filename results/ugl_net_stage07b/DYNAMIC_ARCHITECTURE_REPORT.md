# Dynamic CPAR — architecture report

Validation split only (the held-out scenes were never evaluated). No API request was made in Stage 07B (USD 0.00). Practical screening thresholds, not significance tests; the spatial-block bootstrap captures spatial evaluation uncertainty only, not seed variability.

Dynamic CPAR keeps the E2 refinement model unchanged (frozen PointNet++ R2 features, context normalisation, context branch, Top-2 KEEP/SWITCH head, loss) and inserts a per-voxel modulator between the normalised context x and the context branch. Conditioning u = [x | e1(top1) | e2(top2)] uses the E2 candidate embeddings; an encoder (D+32 → 64 → 32, SiLU) feeds a modulation head (zero-initialised) and a gating head (σ, initial value 0.5). Both the learned and the prior term are multiplied by the gate and centred across feature groups; protected confidence columns keep weight 1 (they remain inputs of the conditioning).

At initialisation the modulation head is zero, so E5 (neutral prior) reproduces E2 exactly (max |Δ logit| = 0.0); E6 variants differ from E5 only in the frozen prior buffer. The gate at 0.5 halves the initial semantic contribution relative to static CPAR — an intentional, documented difference; the gate can move towards 0 or 1 during training.

Verification: 158 checks, passed = True.

| method | context modulation | conditioning | prior buffer | added modules |
|---|---|---|---|---|
| E2 (historical) | none | — | none | — |
| Static CPAR (E3/E4, historical) | w = exp(0.35 (tanh a(c1,c2) − mean) + 0.30 P[c1,c2]) — one weight vector per ordered candidate pair | candidate embeddings only | neutral / rule / GPT | pair MLP 32 → 32 → G |
| Dynamic CPAR (E5/E6, this stage) | w = exp(0.35 centre(g ⊙ tanh a(u)) + 0.30 centre(g ⊙ P[c1,c2])) — per voxel | u = [z-scored context x | e1(top1) | e2(top2)] | E5 neutral / E6 rule / E6 GPT (Stage 07R banks, reused) | encoder (D+32) → 64 → 32 (SiLU); mod head 32 → G (zero init); gate head 32 → G (σ, init 0.5) |

| dataset | E2 | static CPAR | Dynamic (each variant) | added vs E2 | added % | encoder | modulation head | gating head | identical across E5/E6 variants | initial prior strength vs static, Rule / GPT |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | 108865 | 110251 | 117941 | 9076 | 8.34 | 8416 | 330 | 330 | True | 0.50 / 0.50 |
| Paris-Lille-3D | 109153 | 110539 | 118357 | 9204 | 8.43 | 8544 | 330 | 330 | True | 0.50 / 0.50 |

Dynamic vs static CPAR differs both in sample adaptation and in added capacity (≈9k parameters); this stage does not isolate the two.
