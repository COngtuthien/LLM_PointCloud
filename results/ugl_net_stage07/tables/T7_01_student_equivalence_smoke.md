**T7_01_student_equivalence_smoke** — E3 / E2-Smooth student equivalence and GPU smoke tests (SYNTHETIC teacher cache)

| dataset | experiment | trainable_parameters | E2_trainable_parameters | identical_initial_state_to_E2 | interrupt_resume | loss_finite | kd_weighted_loss_share_ep1 (synthetic cache) |
|---|---|---|---|---|---|---|---|
| Toronto-3D | E3 | 108865 | 108865 | True | INTERRUPTED_RESUMABLE -> COMPLETED | True | 0.3016 |
| Toronto-3D | E2_Smooth | 108865 | 108865 | True | INTERRUPTED_RESUMABLE -> COMPLETED | True | 0.3014 |
| Toronto-3D | E3 (KD weight 0) vs E2 | 108865 | 108865 | True | max |loss diff| 0.0, max |weight diff| 0.0, identical weights True | True | 0.0000 |
| Paris-Lille-3D | E3 | 109153 | 109153 | True | INTERRUPTED_RESUMABLE -> COMPLETED | True | 0.6100 |
| Paris-Lille-3D | E2_Smooth | 109153 | 109153 | True | INTERRUPTED_RESUMABLE -> COMPLETED | True | 0.6083 |
| Paris-Lille-3D | E3 (KD weight 0) vs E2 | 109153 | 109153 | True | max |loss diff| 0.0, max |weight diff| 0.0, identical weights True | True | 0.0000 |
