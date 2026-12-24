**Full vs Selective in the production in-memory pipeline (seed 42, one backbone pass)**

| dataset | protocol | split | pipeline backbone top-1 mismatches vs cache | pipeline logits max |diff| vs cache | candidates equal | P(SWITCH) max |diff| | KEEP/SWITCH mismatches | final voxel mismatches | raw-point mismatches | mIoU full | mIoU selective | mIoU diff (pp) | context rows full / selective |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | single-pass | validation | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 77.182 | 77.182 | +0.0000 | 1877530 / 93879 |
| Toronto-3D | single-pass | heldout | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 67.832 | 67.832 | +0.0000 | 4255054 / 212753 |
| Toronto-3D | multipass_r2 | validation | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 77.911 | 77.911 | +0.0000 | 1877530 / 93879 |
| Toronto-3D | multipass_r2 | heldout | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 69.267 | 69.267 | +0.0000 | 4255054 / 212753 |
| Paris-Lille-3D | single-pass | validation | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 90.738 | 90.738 | +0.0000 | 4576297 / 228817 |
| Paris-Lille-3D | single-pass | heldout | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 79.818 | 79.818 | +0.0000 | 5558814 / 277941 |
| Paris-Lille-3D | multipass_r2 | validation | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 91.303 | 91.303 | +0.0000 | 4576297 / 228817 |
| Paris-Lille-3D | multipass_r2 | heldout | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 81.512 | 81.512 | +0.0000 | 5558814 / 277941 |
