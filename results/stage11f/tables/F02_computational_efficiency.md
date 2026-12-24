**Table F02 - Computational efficiency (controlled, uncontended GPU; seed-42 checkpoints)**

| dataset | Method | Parameters | Latency at matched input (16,384-voxel block + support, ms) | matched input voxels incl. support | End-to-end runtime (warm, s) | n warm | Throughput (raw points/s) | Peak VRAM (GB, torch max allocated) | Peak CPU RAM (GiB, process tree) |
|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | PointNet++ MSG (previous work; = E0 single-pass) | 1882336 | 600.2 ± 6.5 | 241719 | 5.91 ± 0.02 | 5 | 1739170 | 0.67 | 10.75 |
| Toronto-3D | DGCNN | 981504 | 604.7 ± 4.0 | 241719 | 6.69 ± 0.02 | 5 | 1538347 | 3.19 | 10.53 |
| Toronto-3D | RandLA-Net | 4984040 | 2078.7 ± 12.0 | 241719 | 10.28 ± 0.31 | 5 | 1000650 | 1.33 | 13.88 |
| Toronto-3D | KPConv | 18341000 | 2973.6 ± 6.7 | 241719 | 16.41 ± 0.05 | 5 | 626862 | 2.06 | 16.10 |
| Toronto-3D | Point Transformer V3 | 46154792 | 656.4 ± 5.6 | 241719 | 10.07 ± 0.02 | 5 | 1021006 | 0.81 | 10.95 |
| Toronto-3D | LitePT | 12700016 | 536.0 ± 5.4 | 241719 | 8.15 ± 0.02 | 5 | 1262353 | 2.24 | 11.50 |
| Toronto-3D | E0 (single-pass) | 1882336 | 600.2 ± 6.5 | 241719 | 5.91 ± 0.02 | 5 | 1739170 | 0.67 | 10.75 |
| Toronto-3D | E1 Context Refinement (single-pass) | 1991201 | 2930.8 ± 21.9 | 241719 | 46.59 ± 0.38 | 5 | 220727 | 6.30 | 11.02 |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | 1991201 | 2729.5 ± 12.0 | 241719 | 44.05 ± 0.18 | 5 | 233461 | 5.26 | 11.37 |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | 1992587 | 2749.9 ± 17.3 | 241719 | 44.13 ± 0.17 | 5 | 233043 | 5.26 | 11.99 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | 1992587 | 2720.3 ± 18.1 | 241719 | 43.88 ± 0.04 | 5 | 234358 | 5.26 | 11.21 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | 1992587 | 800.6 ± 9.8 | 241719 | 9.34 ± 0.05 | 5 | 1101513 | 5.26 | 11.74 |
| Toronto-3D | E0 (multipass_r2) | 1882336 | 1510.4 ± 7.8 | 241719 | 27.38 ± 0.05 | 5 | 375631 | 4.27 | 9.48 |
| Toronto-3D | E1 Context Refinement (multipass_r2) | 1991201 | 3841.2 ± 37.3 | 241719 | 68.17 ± 0.45 | 5 | 150862 | 6.30 | 9.88 |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | 1991201 | 3616.3 ± 12.3 | 241719 | 64.09 ± 0.24 | 5 | 160467 | 4.27 | 9.78 |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | 1992587 | 3619.3 ± 11.8 | 241719 | 67.02 ± 0.22 | 5 | 153454 | 4.27 | 10.03 |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | 1992587 | 3633.0 ± 13.6 | 241719 | 64.59 ± 0.18 | 5 | 159225 | 4.27 | 10.42 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | 1992587 | 1685.9 ± 8.2 | 241719 | 29.92 ± 0.25 | 5 | 343711 | 4.27 | 10.01 |
| Paris-Lille-3D | PointNet++ MSG (previous work; = E0 single-pass) | 1882465 | 978.4 ± 6.4 | 390987 | 8.00 ± 0.02 | 5 | 2675156 | 0.73 | 11.81 |
| Paris-Lille-3D | DGCNN | 981760 | 1044.5 ± 5.1 | 390987 | 9.09 ± 0.02 | 5 | 2354604 | 3.25 | 11.72 |
| Paris-Lille-3D | RandLA-Net | 4984073 | 3958.7 ± 9.7 | 390987 | 13.36 ± 0.29 | 5 | 1601990 | 1.40 | 15.60 |
| Paris-Lille-3D | KPConv | 18341129 | 5361.4 ± 13.2 | 390987 | 17.02 ± 0.21 | 5 | 1257910 | 1.80 | 16.10 |
| Paris-Lille-3D | Point Transformer V3 | 46154857 | 929.1 ± 9.0 | 390987 | 11.75 ± 0.01 | 5 | 1821661 | 0.77 | 11.54 |
| Paris-Lille-3D | LitePT | 12700089 | 765.5 ± 7.6 | 390987 | 9.21 ± 0.03 | 5 | 2324901 | 1.23 | 11.97 |
| Paris-Lille-3D | E0 (single-pass) | 1882465 | 978.4 ± 6.4 | 390987 | 8.00 ± 0.02 | 5 | 2675156 | 0.73 | 11.81 |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | 1991618 | 4798.9 ± 26.6 | 390987 | 64.63 ± 0.33 | 5 | 331158 | 6.87 | 12.01 |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | 1991618 | 4355.5 ± 20.6 | 390987 | 61.04 ± 0.13 | 5 | 350624 | 6.87 | 12.63 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | 1993004 | 4410.6 ± 28.3 | 390987 | 61.30 ± 0.16 | 5 | 349127 | 6.87 | 12.73 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | 1993004 | 4611.4 ± 24.2 | 390987 | 58.36 ± 0.38 | 5 | 366766 | 6.87 | 12.44 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | 1993004 | 1277.0 ± 13.0 | 390987 | 12.23 ± 0.06 | 5 | 1750554 | 6.87 | 13.26 |
| Paris-Lille-3D | E0 (multipass_r2) | 1882465 | 2669.7 ± 22.7 | 390987 | 35.66 ± 0.05 | 5 | 600147 | 5.58 | 9.90 |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | 1991618 | 6745.9 ± 27.0 | 390987 | 98.56 ± 0.55 | 5 | 217164 | 6.82 | 10.39 |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | 1991618 | 6070.7 ± 22.5 | 390987 | 86.99 ± 1.09 | 5 | 246053 | 5.58 | 10.29 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | 1993004 | 6008.2 ± 31.5 | 390987 | 85.70 ± 1.52 | 5 | 249813 | 5.58 | 10.53 |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | 1993004 | 6081.9 ± 16.9 | 390987 | 86.61 ± 1.33 | 5 | 247173 | 5.58 | 10.78 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | 1993004 | 2937.1 ± 13.2 | 390987 | 40.48 ± 0.06 | 5 | 528683 | 5.58 | 10.95 |
