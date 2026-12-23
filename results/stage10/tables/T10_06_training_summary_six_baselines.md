**T10_06_training_summary_six_baselines** — Training summary of the six previous-work baselines (seed 42; development-validation sub-resolution mIoU)

| dataset | method | epochs_trained | best_epoch | stop_reason | optimizer_updates | training_hours | best_val_mIoU_sub |
|---|---|---|---|---|---|---|---|
| Toronto3D | PointNet++ MSG | 80 | 60 | early_stopping | 40000 | 1.2020 | 0.7410 |
| Toronto3D | DGCNN | 117 | 115 | early_stopping | 58500 | 2.6807 | 0.7432 |
| Toronto3D | RandLA-Net | 60 | 40 | early_stopping | 30000 | 2.1672 | 0.7370 |
| Toronto3D | KPConv | 66 | 46 | early_stopping | 33000 | 1.6633 | 0.7159 |
| Toronto3D | PTv3 | 100 | 92 | max_epochs (100) | 49977 | 3.4311 | 0.7767 |
| Toronto3D | LitePT | 86 | 66 | early_stopping (no improvement > 0.001 for 20 epochs) | 42984 | 2.0317 | 0.7897 |
| ParisLille3D | PointNet++ MSG | 100 | 82 | max_epochs | 50000 | 1.7544 | 0.8837 |
| ParisLille3D | DGCNN | 100 | 100 | max_epochs | 50000 | 2.5644 | 0.7824 |
| ParisLille3D | RandLA-Net | 93 | 73 | early_stopping | 46500 | 3.7210 | 0.8380 |
| ParisLille3D | KPConv | 65 | 45 | early_stopping | 32500 | 1.4921 | 0.8001 |
| ParisLille3D | PTv3 | 100 | 85 | max_epochs (100) | 49981 | 3.3824 | 0.9178 |
| ParisLille3D | LitePT | 100 | 82 | max_epochs (100) | 49983 | 2.0769 | 0.9241 |
