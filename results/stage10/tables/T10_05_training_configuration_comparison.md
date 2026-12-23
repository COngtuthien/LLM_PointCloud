**T10_05_training_configuration_comparison** — Training configuration of the six previous-work baselines (Stage 09 CONFIG_COMPARISON; shared protocol, model-specific recipes)

| setting | PointNet2_MSG | DGCNN | RandLANet | KPConv | ptv3_approx (PTv3) | litept_approx (LitePT-S) | stage09_note |
|---|---|---|---|---|---|---|---|
| seed | 42 | 42 | 42 | 42 | 42 | 42 | same |
| datasets / splits / buffers | frozen protocol | frozen protocol | frozen protocol | frozen protocol | frozen protocol (unchanged) | frozen protocol (unchanged) | same code (src/datasets) |
| voxel preprocessing | 0.06 m grid | 0.06 m grid | 0.06 m grid | 0.06 m grid | 0.06 m grid (unchanged cache) | 0.06 m grid (unchanged cache) | same |
| input features | XYZ rel. patch centre | XYZ rel. patch centre | XYZ rel. patch centre | XYZ rel. patch centre (+1 const) | XYZ rel. patch centre (in_channels 3) | XYZ rel. patch centre (in_channels 3) | same |
| patch M (KNN points) | 16384 | 16384 | 65536 | 16384 | 32768 | 32768 | model-specific (preflight: 4x65536 can exceed 24 GB for PTv3) |
| points fed to model N | 4096 | 4096 | 65536 | 16384 | 32768 | 32768 | model-specific |
| model-internal grid | none | none | none | 0.06 m x 2^l per layer | 0.05 m (official outdoor GridSample) | 0.05 m (official outdoor GridSample) | 11-17 % of input points share a voxel and copy its prediction |
| batch size x accumulation | 16 x 1 | 16 x 1 | 4 x 1 | 6 x 1 | 4 x 1 | 4 x 1 | model-specific (about 115k voxels per step) |
| steps per epoch | 500 | 500 | 500 | 500 | 500 | 500 | same |
| epochs (min / max / extension) | 50 / 100 / 200 | 50 / 100 / 200 | 50 / 100 / 200 | 50 / 100 / 200 | 50 / 100 / 200 | 50 / 100 / 200 | same |
| early stopping | patience 20 / min_delta 0.001 | patience 20 / min_delta 0.001 | patience 20 / min_delta 0.001 | patience 20 / min_delta 0.001 | patience 20 / min_delta 0.001 | patience 20 / min_delta 0.001 | same |
| validation frequency | every epoch | every epoch | every epoch | every epoch | every epoch | every epoch | same |
| checkpoint selection | max val mIoU | max val mIoU | max val mIoU | max val mIoU | max val mIoU | max val mIoU | same (development validation only) |
| optimizer | Adam | SGD m0.9 | Adam | SGD m0.98 | AdamW | AdamW | official recipe per architecture |
| learning rate | 1e-3 | 0.1 | 1e-2 | 1e-2 | 2e-3 (block params 2e-4) | 2e-3 (block params 2e-4) | official recipe (param_dicts keyword 'block') |
| weight decay | 1e-4 | 1e-4 | 0 | 1e-3 | 5e-3 | 5e-3 | official recipe |
| scheduler | step x0.7 / 10 ep (min 1e-5) | cosine to 1e-3 / 100 ep | exp x0.95 / ep | exp x0.1 / 150 ep | OneCycle per epoch (4 % cos warm-up; cos to lr/1000 at ep 100) | OneCycle per epoch (4 % cos warm-up; cos to lr/1000 at ep 100) | official OneCycleLR adapted to the per-epoch LR convention of the trainer |
| loss | weighted CE (ignore 255) | weighted CE (ignore 255) | weighted CE (ignore 255) | weighted CE (ignore 255) | weighted CE (ignore 255) | weighted CE (ignore 255) | same; official CE + Lovasz not used |
| class weighting | 1/sqrt(freq) | 1/sqrt(freq) | 1/sqrt(freq) | 1/sqrt(freq) | 1/sqrt(freq) | 1/sqrt(freq) | same |
| augmentation | shared | shared | shared | shared | shared (unchanged) | shared (unchanged) | same |
| mixed precision | bf16 autocast | bf16 autocast | bf16 autocast | bf16 autocast | fp16 autocast + GradScaler | fp16 autocast + GradScaler | official Pointcept/LitePT AMP; spconv computes fp16 under autocast |
| gradient clipping | 100 | 100 | 100 | 100 | 100 | 100 | same |
| drop path / dropout | dropout 0.5 | dropout 0.5 | dropout 0.5 | none | drop path 0.3 | drop path 0.3 | official |
| checkpoints | best + last | best + last | best + last | best + last | best + last + final + epoch_050/100/150/200 | best + last + final + epoch_050/100/150/200 | superset (periodic snapshots are hard links) |
| final evaluation | validation + held-out | validation + held-out | validation + held-out | validation + held-out | development validation only | development validation only | Stage 09 scope (no held-out) |
| trainable parameters (Toronto3D) | 1882336 | 981504 | 4984040 | 18341000 | 46154792 | 12700016 | N/A |
| dataloader workers | 6 | 6 | 8 | 8 | 6 | 6 | N/A |
