**T01_architecture_comparison** — E2, static CPAR and Dynamic CPAR (identical E2 backbone, loss and head)

| method | context modulation | conditioning | prior buffer | added modules |
|---|---|---|---|---|
| E2 (historical) | none | — | none | — |
| Static CPAR (E3/E4, historical) | w = exp(0.35 (tanh a(c1,c2) − mean) + 0.30 P[c1,c2]) — one weight vector per ordered candidate pair | candidate embeddings only | neutral / rule / GPT | pair MLP 32 → 32 → G |
| Dynamic CPAR (E5/E6, this stage) | w = exp(0.35 centre(g ⊙ tanh a(u)) + 0.30 centre(g ⊙ P[c1,c2])) — per voxel | u = [z-scored context x | e1(top1) | e2(top2)] | E5 neutral / E6 rule / E6 GPT (Stage 07R banks, reused) | encoder (D+32) → 64 → 32 (SiLU); mod head 32 → G (zero init); gate head 32 → G (σ, init 0.5) |
