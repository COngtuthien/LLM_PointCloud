# Computational efficiency

| dataset | method | trainable_parameters | MACs_per_voxel(est.) | head_latency_s | head_Mvoxel_per_s | end_to_end_s(est.) | train_min_seed42 | peak_VRAM_GB_seed42 |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E2 | 108865 | 106880 | 0.0815 | 23.0487 | 40.4267 | 3.8373 | 5.9338 |
| Toronto-3D | E3-CPAR | 110251 | 108290 | 0.0893 | 21.0297 | 40.4346 | 4.2706 | 5.9900 |
| Toronto-3D | E4-Rule | 110251 | 108290 | 0.0894 | 20.9900 | 40.4347 | 4.2949 | 5.9900 |
| Toronto-3D | E4-LG-CPAR | 110251 | 108290 | 0.0895 | 20.9761 | 40.4348 | 4.2952 | 5.9900 |
| Paris-Lille-3D | E2 | 109153 | 107136 | 0.2006 | 22.8180 | 76.2902 | 3.8112 | 7.7878 |
| Paris-Lille-3D | E3-CPAR | 110539 | 108548 | 0.2188 | 20.9112 | 76.3085 | 4.2600 | 7.8434 |
| Paris-Lille-3D | E4-Rule | 110539 | 108548 | 0.2209 | 20.7150 | 76.3106 | 4.2267 | 7.8434 |
| Paris-Lille-3D | E4-LG-CPAR | 110539 | 108548 | 0.2186 | 20.9311 | 76.3083 | 4.2475 | 7.8434 |


Offline inference check passed=True: openai imported=False, API key env present=False, network attempts=0

Toronto: +1386 trainable parameters, head latency 0.081s → 0.089s on 1.9 M voxels; prior buffer 2560 bytes
