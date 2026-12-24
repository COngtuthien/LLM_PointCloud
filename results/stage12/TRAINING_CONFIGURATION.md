# Training configuration

Values are read from stored configs, checkpoints and logs.

## Backbone (frozen in Stage 12)

```yaml
train:
  min_epochs: 50
  max_epochs: 100
  extension_max_epochs: 200
  early_stopping: true
  patience: 20
  min_delta: 0.001
  monitor: val_mIoU
  monitor_mode: max
  ext_window: 10
  ext_min_gain: 0.005
  mixed_precision: bf16
  grad_clip_norm: 100.0
  loss: weighted_cross_entropy
  save_best_checkpoint: true
  save_last_checkpoint: true
  resume_training: true
  heartbeat_every_steps: 25
augmentation:
  rotation: z_uniform_0_2pi
  scale_min: 0.9
  scale_max: 1.1
  flip_x_prob: 0.5
  jitter_sigma: 0.01
model_cfg:
  kind: dense
  patch:
    M: 16384
    N: 4096
  batch_size: 16
  accum_steps: 1
  steps_per_epoch: 500
  num_workers: 6
  optimizer:
    name: adam
    lr: 0.001
    weight_decay: 0.0001
  scheduler:
    name: step
    step_size: 10
    gamma: 0.7
    min_lr: 1.0e-05
  arch:
    radii_scale: 5.0
    npoints:
    - 1024
    - 256
    - 64
    - 16
    dropout: 0.5
```

| dataset | seed | epochs run | best epoch | checkpoint sha256 |
|---|---|---|---|---|
| Toronto-3D | 42 | 80 | 60 | 03fe65f0d60e821d |
| Toronto-3D | 123 | 62 | 42 | acbba723aa3dbc38 |
| Toronto-3D | 2027 | 51 | 31 | d9cecca80473f295 |
| Paris-Lille-3D | 42 | 100 | 82 | 5b64cd8b15ee1140 |
| Paris-Lille-3D | 123 | 95 | 75 | 65de3d072a67fa8b |
| Paris-Lille-3D | 2027 | 100 | 87 | 908a263f1b879c06 |

## Refinement head

| item | value |
|---|---|
| seeds | 42, 123, 2027 (head seed = backbone seed) |
| batch | 16 samples x 4096 voxels = 65536 voxels per step |
| steps per epoch | 500 |
| optimizer | {"name": "AdamW", "learning_rate": 0.001, "weight_decay": 0.0001} |
| scheduler | {"name": "cosine", "horizon_epochs": 200, "min_lr": 1e-05, "unit": "epoch"}; not restarted on extension |
| loss | binary cross-entropy KEEP / SWITCH weighted by inverse-sqrt class frequency; voxels whose label is outside Top-2 are masked |
| gradient clipping | 1.000 |
| precision | bf16 |
| epochs | min 50, max 100, extension to 200 if still improving at 100 |
| early stopping | {"enabled": true, "monitor": "val_miou", "mode": "max", "patience": 20, "min_delta": 0.001} |
| selection | validation mIoU, 5 % gate, threshold 0.5 |
| training pool | 10 % lowest-margin labelled training voxels per scene |
| inference budget beta | 5 % lowest-margin voxels per scene; switch iff P > 0.5 |

Difference from the historical runs, fixed before training: the reused heads had a 50-epoch cap, new heads may continue to 100 / 200. All reused heads except A1 (Paris-Lille-3D, seed 123) already met the stopping rule at epoch 50 or 51.

Class weights: Toronto-3D [0.6685, 3.3346, 0.958, 0.8437, 3.6973, 3.3615, 1.5981, 5.139]; Paris-Lille-3D [0.7451, 0.7823, 6.379, 21.9105, 10.2251, 2.3044, 10.5075, 2.5786, 0.9827]

## Grids (frozen before training)

- alpha: [0.0, 0.15, 0.35, 0.55, 0.75]
- gamma: [0.0, 0.15, 0.3, 0.45, 0.6]
- beta: [0.0, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2] (inference only)

## Environment

```json
{
 "python": "3.10.22 (main, Oct 29 2026, 20:33:25) [GCC 14.3.0]",
 "platform": "Linux-7.0.0-43-generic-x86_64-with-glibc2.39",
 "numpy": "1.26.4",
 "time": "2026-12-13T07:20:25+07:00",
 "torch": "2.4.1+cu121",
 "cuda_runtime": "12.1",
 "cudnn": 90100,
 "cuda_available": true,
 "gpu": "NVIDIA GeForce RTX 3090",
 "gpu_capability": [
  8,
  6
 ],
 "scipy": "1.13.1",
 "pandas": "2.2.3",
 "sklearn": "1.5.2",
 "yaml": "6.0.2",
 "nvidia_driver": "580.178.04"
}
```

## Runs

| dataset | seed | config | source | epochs | best epoch | stop | extended to 200 | status |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | 42 | A0 | historical | 50 | 9 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 42 | A1 | historical | 50 | 21 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 42 | A2 | stage12 | 50 | 14 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 42 | A3 | historical | 50 | 23 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 42 | A4 | stage12 | 50 | 49 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 42 | A6 | stage12 | 50 | 2 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 42 | A7 | stage12 | 50 | 9 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 42 | A8 | stage12 | 50 | 15 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 42 | AL015 | stage12 | 50 | 45 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 42 | AL055 | stage12 | 50 | 12 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 42 | AL075 | stage12 | 50 | 18 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 42 | GA015 | stage12 | 50 | 20 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 42 | GA045 | stage12 | 50 | 17 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 42 | GA060 | stage12 | 50 | 15 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 42 | R0 | stage12 | 50 | 11 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 123 | A0 | stage11 | 50 | 20 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 123 | A1 | stage11 | 50 | 11 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 123 | A2 | stage12 | 50 | 30 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 123 | A3 | stage12 | 50 | 12 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 123 | A4 | stage12 | 63 | 43 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 123 | A6 | stage12 | 50 | 37 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 123 | A7 | stage12 | 50 | 7 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 123 | A8 | stage12 | 50 | 11 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 123 | AL015 | stage12 | 50 | 47 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 123 | AL055 | stage12 | 50 | 19 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 123 | AL075 | stage12 | 50 | 41 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 123 | GA015 | stage12 | 50 | 13 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 123 | GA045 | stage12 | 50 | 22 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 123 | GA060 | stage12 | 50 | 43 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 2027 | A0 | stage11 | 50 | 37 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 2027 | A1 | stage11 | 50 | 12 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 2027 | A2 | stage12 | 50 | 14 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 2027 | A3 | stage12 | 50 | 27 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 2027 | A4 | stage12 | 50 | 26 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 2027 | A6 | stage12 | 50 | 34 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 2027 | A7 | stage12 | 63 | 43 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 2027 | A8 | stage12 | 50 | 36 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 2027 | AL015 | stage12 | 50 | 14 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 2027 | AL055 | stage12 | 50 | 6 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 2027 | AL075 | stage12 | 50 | 48 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 2027 | GA015 | stage12 | 50 | 13 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 2027 | GA045 | stage12 | 51 | 44 | EARLY_STOPPED | False | COMPLETED |
| Toronto-3D | 2027 | GA060 | stage12 | 50 | 3 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 42 | A0 | historical | 50 | 22 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 42 | A1 | historical | 50 | 3 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 42 | A2 | stage12 | 50 | 3 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 42 | A3 | historical | 50 | 22 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 42 | A4 | stage12 | 50 | 19 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 42 | A6 | stage12 | 56 | 51 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 42 | A7 | stage12 | 50 | 16 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 42 | A8 | stage12 | 50 | 3 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 42 | AL015 | stage12 | 50 | 16 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 42 | AL055 | stage12 | 50 | 25 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 42 | AL075 | stage12 | 50 | 18 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 42 | GA015 | stage12 | 50 | 41 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 42 | GA045 | stage12 | 50 | 3 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 42 | GA060 | stage12 | 60 | 40 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 42 | R0 | stage12 | 50 | 21 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 123 | A0 | stage11 | 50 | 48 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 123 | A1 | stage12 | 53 | 33 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 123 | A2 | stage12 | 50 | 41 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 123 | A3 | stage12 | 50 | 18 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 123 | A4 | stage12 | 50 | 24 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 123 | A6 | stage12 | 65 | 62 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 123 | A7 | stage12 | 50 | 20 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 123 | A8 | stage12 | 59 | 39 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 123 | AL015 | stage12 | 50 | 10 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 123 | AL055 | stage12 | 50 | 3 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 123 | AL075 | stage12 | 61 | 41 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 123 | GA015 | stage12 | 50 | 6 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 123 | GA045 | stage12 | 50 | 39 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 123 | GA060 | stage12 | 50 | 49 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 2027 | A0 | stage11 | 50 | 1 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 2027 | A1 | stage11 | 50 | 17 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 2027 | A2 | stage12 | 50 | 9 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 2027 | A3 | stage12 | 50 | 2 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 2027 | A4 | stage12 | 50 | 1 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 2027 | A6 | stage12 | 66 | 46 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 2027 | A7 | stage12 | 50 | 31 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 2027 | A8 | stage12 | 50 | 1 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 2027 | AL015 | stage12 | 50 | 27 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 2027 | AL055 | stage12 | 50 | 3 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 2027 | AL075 | stage12 | 50 | 1 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 2027 | GA015 | stage12 | 50 | 2 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 2027 | GA045 | stage12 | 50 | 6 | EARLY_STOPPED | False | COMPLETED |
| Paris-Lille-3D | 2027 | GA060 | stage12 | 50 | 3 | EARLY_STOPPED | False | COMPLETED |
