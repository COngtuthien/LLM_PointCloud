**T6_02_pilot_teacher_vs_baselines** — Frozen pilot: teacher vs E0 / E2 / probability-only on the same samples

| dataset | population | rule | n | accuracy | switched | beneficial | harmful | net | HCR |
|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | natural | teacher (GPT-6.1 Terra) | 170 | 0.559 | 27.000 | 19.000 | 4.000 | 15.000 | 0.050 |
| Toronto-3D | natural | E0 (keep Top-1) | 170 | 0.471 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | natural | E2 conditional (3-seed mean) | 170 | 0.743 | 74.333 | 51.000 | 4.667 | 46.333 | 0.058 |
| Toronto-3D | natural | E2 5 % gate (3-seed mean) | 170 | 0.725 | 69.333 | 48.000 | 4.667 | 43.333 | 0.058 |
| Toronto-3D | natural | probability-only, matched count | 170 | 0.476 | 27.000 | 14.000 | 13.000 | 1.000 | 0.163 |
| Toronto-3D | label_balanced | teacher (GPT-6.1 Terra) | 50 | 0.700 | 10.000 | 10.000 | 0.000 | 10.000 | 0.000 |
| Toronto-3D | label_balanced | E0 (keep Top-1) | 50 | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Toronto-3D | label_balanced | E2 conditional (3-seed mean) | 50 | 0.940 | 26.667 | 24.333 | 2.333 | 22.000 | 0.093 |
| Toronto-3D | label_balanced | E2 5 % gate (3-seed mean) | 50 | 0.947 | 26.333 | 24.333 | 2.000 | 22.333 | 0.080 |
| Toronto-3D | label_balanced | probability-only, matched count | 50 | 0.500 | 10.000 | 5.000 | 5.000 | 0.000 | 0.200 |
| Paris-Lille-3D | natural | teacher (GPT-6.1 Terra) | 167 | 0.784 | 17.000 | 11.000 | 3.000 | 8.000 | 0.024 |
| Paris-Lille-3D | natural | E0 (keep Top-1) | 167 | 0.737 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | natural | E2 conditional (3-seed mean) | 167 | 0.878 | 35.667 | 27.000 | 3.333 | 23.667 | 0.027 |
| Paris-Lille-3D | natural | E2 5 % gate (3-seed mean) | 167 | 0.878 | 35.667 | 27.000 | 3.333 | 23.667 | 0.027 |
| Paris-Lille-3D | natural | probability-only, matched count | 167 | 0.719 | 17.000 | 7.000 | 10.000 | -3.000 | 0.081 |
| Paris-Lille-3D | label_balanced | teacher (GPT-6.1 Terra) | 50 | 0.680 | 11.000 | 10.000 | 1.000 | 9.000 | 0.040 |
| Paris-Lille-3D | label_balanced | E0 (keep Top-1) | 50 | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Paris-Lille-3D | label_balanced | E2 conditional (3-seed mean) | 50 | 0.933 | 25.000 | 23.333 | 1.667 | 21.667 | 0.067 |
| Paris-Lille-3D | label_balanced | E2 5 % gate (3-seed mean) | 50 | 0.933 | 25.000 | 23.333 | 1.667 | 21.667 | 0.067 |
| Paris-Lille-3D | label_balanced | probability-only, matched count | 50 | 0.600 | 11.000 | 8.000 | 3.000 | 5.000 | 0.120 |
