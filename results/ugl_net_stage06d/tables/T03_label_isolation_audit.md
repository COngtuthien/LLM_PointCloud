**T03_label_isolation_audit** — Sampler-level leakage audit (0 = no violation)

| dataset | check | violations |
|---|---|---|
| Toronto-3D | train_supervised ∩ pilot = ∅ | 0.0000 |
| Toronto-3D | train_supervised ∩ buffer = ∅ | 0.0000 |
| Toronto-3D | primary_pilot_in_pilot_tiles | 0.0000 |
| Toronto-3D | historical_pilot ∩ new_pilot = ∅ (voxels) | 0.0000 |
| Toronto-3D | historical_pilot ∩ new_pilot = ∅ (sample ids) | 0.0000 |
| Toronto-3D | historical_cells ∩ new_pilot_cells = ∅ | 0.0000 |
| Toronto-3D | new_pilot ∩ validation = ∅ | 0.0000 |
| Toronto-3D | new_pilot ∩ held_out = ∅ | 0.0000 |
| Toronto-3D | secondary ∩ primary = ∅ | 0.0000 |
| Toronto-3D | sampler_max_index_within_pool | 0.0000 |
| Toronto-3D | sampler draws replayed (50 epochs) | 1,638,400,000 |
| Toronto-3D | min L-inf distance primary anchor -> supervised voxel (m) | 5.6540 |
| Paris-Lille-3D | train_supervised ∩ pilot = ∅ | 0.0000 |
| Paris-Lille-3D | train_supervised ∩ buffer = ∅ | 0.0000 |
| Paris-Lille-3D | primary_pilot_in_pilot_tiles | 0.0000 |
| Paris-Lille-3D | historical_pilot ∩ new_pilot = ∅ (voxels) | 0.0000 |
| Paris-Lille-3D | historical_pilot ∩ new_pilot = ∅ (sample ids) | 0.0000 |
| Paris-Lille-3D | historical_cells ∩ new_pilot_cells = ∅ | 0.0000 |
| Paris-Lille-3D | new_pilot ∩ validation = ∅ | 0.0000 |
| Paris-Lille-3D | new_pilot ∩ held_out = ∅ | 0.0000 |
| Paris-Lille-3D | secondary ∩ primary = ∅ | 0.0000 |
| Paris-Lille-3D | sampler_max_index_within_pool | 0.0000 |
| Paris-Lille-3D | sampler draws replayed (50 epochs) | 1,638,400,000 |
| Paris-Lille-3D | min L-inf distance primary anchor -> supervised voxel (m) | 5.0450 |
