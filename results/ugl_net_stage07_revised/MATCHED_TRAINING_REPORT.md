# Matched training

All 18 runs: historical E2 trainer, same data, sampler stream, loss, optimiser (AdamW 1e-3, wd 1e-4), cosine horizon 200 epochs, bf16, clipping 1.0, 50 epochs × 500 updates, best-validation-mIoU checkpoint. Common initial weights equal historical E2 initial.pth of the same dataset/seed; modulator initialised from a private generator (identical across variants).

| dataset | method | seed | status | epochs | updates | best_epoch | best_val_mIoU | best_val_OA | train_minutes | peak_VRAM_GB |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E3-CPAR | 42 | COMPLETED | 50 | 25000 | 21 | 0.7786 | 0.9338 | 4.2706 | 5.9900 |
| Toronto-3D | E3-CPAR | 123 | COMPLETED | 50 | 25000 | 5 | 0.7785 | 0.9301 | 4.2895 | 5.9900 |
| Toronto-3D | E3-CPAR | 2027 | COMPLETED | 50 | 25000 | 26 | 0.7785 | 0.9332 | 4.2958 | 5.9900 |
| Toronto-3D | E4-Rule | 42 | COMPLETED | 50 | 25000 | 2 | 0.7786 | 0.9305 | 4.2949 | 5.9900 |
| Toronto-3D | E4-Rule | 123 | COMPLETED | 50 | 25000 | 5 | 0.7785 | 0.9307 | 4.2938 | 5.9900 |
| Toronto-3D | E4-Rule | 2027 | COMPLETED | 50 | 25000 | 27 | 0.7784 | 0.9335 | 4.3002 | 5.9900 |
| Toronto-3D | E4-LG-CPAR | 42 | COMPLETED | 50 | 25000 | 9 | 0.7791 | 0.9333 | 4.2952 | 5.9900 |
| Toronto-3D | E4-LG-CPAR | 123 | COMPLETED | 50 | 25000 | 5 | 0.7789 | 0.9305 | 4.2995 | 5.9900 |
| Toronto-3D | E4-LG-CPAR | 2027 | COMPLETED | 50 | 25000 | 22 | 0.7783 | 0.9340 | 4.2958 | 5.9900 |
| Paris-Lille-3D | E3-CPAR | 42 | COMPLETED | 50 | 25000 | 3 | 0.9134 | 0.9888 | 4.2600 | 7.8434 |
| Paris-Lille-3D | E3-CPAR | 123 | COMPLETED | 50 | 25000 | 12 | 0.9131 | 0.9887 | 4.2782 | 7.8434 |
| Paris-Lille-3D | E3-CPAR | 2027 | COMPLETED | 50 | 25000 | 3 | 0.9137 | 0.9887 | 4.2908 | 7.8434 |
| Paris-Lille-3D | E4-Rule | 42 | COMPLETED | 50 | 25000 | 3 | 0.9132 | 0.9887 | 4.2267 | 7.8434 |
| Paris-Lille-3D | E4-Rule | 123 | COMPLETED | 50 | 25000 | 49 | 0.9132 | 0.9885 | 4.2904 | 7.8434 |
| Paris-Lille-3D | E4-Rule | 2027 | COMPLETED | 50 | 25000 | 26 | 0.9132 | 0.9886 | 4.2939 | 7.8434 |
| Paris-Lille-3D | E4-LG-CPAR | 42 | COMPLETED | 50 | 25000 | 22 | 0.9130 | 0.9885 | 4.2475 | 7.8434 |
| Paris-Lille-3D | E4-LG-CPAR | 123 | COMPLETED | 50 | 25000 | 45 | 0.9128 | 0.9887 | 4.2926 | 7.8434 |
| Paris-Lille-3D | E4-LG-CPAR | 2027 | COMPLETED | 50 | 25000 | 22 | 0.9152 | 0.9886 | 4.2920 | 7.8434 |


Protocol sha256 9deaa738be8bbdf8e35d7f01552ae2cadf5786babe985525e0d46516149873fa (private commit 93a9517e78b6).
