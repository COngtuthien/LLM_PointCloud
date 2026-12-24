**Warm end-to-end runtime components (s)**

| dataset | Method | load_and_preprocess_s | backbone_s | gate_s | context_s | head_s | reconstruct_s | unaccounted_s | total_s | forward calls | forward samples | processed points | raw points |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | PointNet++ MSG | 1.99 | 3.81 | 0.00 | 0.00 | 0.00 | 0.08 | 0.03 | 5.91 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | DGCNN | 1.98 | 4.62 | 0.00 | 0.00 | 0.00 | 0.08 | 0.01 | 6.69 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | RandLA-Net | 2.22 | 7.95 | 0.00 | 0.00 | 0.00 | 0.08 | 0.03 | 10.28 | 47 | 185 | 12124160 | 10283800 |
| Toronto-3D | KPConv | 1.99 | 14.33 | 0.00 | 0.00 | 0.00 | 0.09 | 0.01 | 16.41 | 110 | 655 | 10731520 | 10283800 |
| Toronto-3D | Point Transformer V3 | 2.10 | 7.88 | 0.00 | 0.00 | 0.00 | 0.08 | 0.01 | 10.07 | 87 | 345 | 10302956 | 10283800 |
| Toronto-3D | LitePT | 2.09 | 5.96 | 0.00 | 0.00 | 0.00 | 0.08 | 0.01 | 8.15 | 87 | 345 | 10302956 | 10283800 |
| Toronto-3D | E0 (single-pass) | 1.99 | 3.81 | 0.00 | 0.00 | 0.00 | 0.08 | 0.03 | 5.91 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | E1 Context Refinement (single-pass) | 1.98 | 4.16 | 0.33 | 36.38 | 3.61 | 0.08 | 0.06 | 46.59 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | 1.98 | 4.22 | 0.34 | 36.98 | 0.40 | 0.07 | 0.06 | 44.05 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | 1.98 | 4.20 | 0.33 | 37.07 | 0.41 | 0.08 | 0.06 | 44.13 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | 1.99 | 4.03 | 0.33 | 36.99 | 0.41 | 0.08 | 0.06 | 43.88 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | 1.98 | 3.96 | 0.34 | 2.66 | 0.27 | 0.08 | 0.05 | 9.34 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | E0 (multipass_r2) | 1.98 | 25.27 | 0.00 | 0.00 | 0.00 | 0.08 | 0.05 | 27.38 | 328 | 5240 | 21463040 | 10283800 |
| Toronto-3D | E1 Context Refinement (multipass_r2) | 1.99 | 24.76 | 0.39 | 37.22 | 3.68 | 0.08 | 0.06 | 68.17 | 328 | 5240 | 21463040 | 10283800 |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | 1.98 | 24.73 | 0.40 | 36.44 | 0.41 | 0.08 | 0.06 | 64.09 | 328 | 5240 | 21463040 | 10283800 |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | 2.07 | 24.85 | 0.41 | 39.09 | 0.44 | 0.09 | 0.07 | 67.02 | 328 | 5240 | 21463040 | 10283800 |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | 1.98 | 24.51 | 0.39 | 37.16 | 0.42 | 0.08 | 0.06 | 64.59 | 328 | 5240 | 21463040 | 10283800 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | 1.98 | 24.46 | 0.40 | 2.68 | 0.28 | 0.08 | 0.04 | 29.92 | 328 | 5240 | 21463040 | 10283800 |
| Paris-Lille-3D | PointNet++ MSG | 2.56 | 5.24 | 0.00 | 0.00 | 0.00 | 0.16 | 0.03 | 8.00 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | DGCNN | 2.58 | 6.33 | 0.00 | 0.00 | 0.00 | 0.17 | 0.01 | 9.09 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | RandLA-Net | 2.93 | 10.26 | 0.00 | 0.00 | 0.00 | 0.17 | 0.01 | 13.36 | 60 | 240 | 15728640 | 21402421 |
| Paris-Lille-3D | KPConv | 2.57 | 14.26 | 0.00 | 0.00 | 0.00 | 0.17 | 0.01 | 17.02 | 143 | 855 | 14008320 | 21402421 |
| Paris-Lille-3D | Point Transformer V3 | 2.81 | 8.73 | 0.00 | 0.00 | 0.00 | 0.19 | 0.02 | 11.75 | 113 | 450 | 12841820 | 21402421 |
| Paris-Lille-3D | LitePT | 2.70 | 6.32 | 0.00 | 0.00 | 0.00 | 0.17 | 0.01 | 9.21 | 113 | 450 | 12841820 | 21402421 |
| Paris-Lille-3D | E0 (single-pass) | 2.56 | 5.24 | 0.00 | 0.00 | 0.00 | 0.16 | 0.03 | 8.00 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | 2.56 | 5.43 | 0.41 | 49.32 | 6.65 | 0.16 | 0.11 | 64.63 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | 2.66 | 5.39 | 0.43 | 51.77 | 0.49 | 0.18 | 0.12 | 61.04 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | 2.67 | 5.45 | 0.42 | 51.96 | 0.49 | 0.18 | 0.12 | 61.30 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | 2.54 | 5.34 | 0.41 | 49.35 | 0.44 | 0.16 | 0.10 | 58.36 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | 2.56 | 5.23 | 0.41 | 3.50 | 0.31 | 0.16 | 0.06 | 12.23 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | E0 (multipass_r2) | 2.57 | 32.87 | 0.00 | 0.00 | 0.00 | 0.16 | 0.06 | 35.66 | 428 | 6840 | 28016640 | 21402421 |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | 2.56 | 32.19 | 0.46 | 56.08 | 7.02 | 0.16 | 0.09 | 98.56 | 428 | 6840 | 28016640 | 21402421 |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | 2.56 | 32.63 | 0.46 | 50.66 | 0.44 | 0.16 | 0.09 | 86.99 | 428 | 6840 | 28016640 | 21402421 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | 2.56 | 32.46 | 0.46 | 49.53 | 0.44 | 0.16 | 0.09 | 85.70 | 428 | 6840 | 28016640 | 21402421 |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | 2.56 | 32.12 | 0.46 | 50.78 | 0.44 | 0.16 | 0.09 | 86.61 | 428 | 6840 | 28016640 | 21402421 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | 2.66 | 32.96 | 0.48 | 3.76 | 0.38 | 0.18 | 0.06 | 40.48 | 428 | 6840 | 28016640 | 21402421 |
