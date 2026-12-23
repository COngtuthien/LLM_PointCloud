# Stage 09 — Environment report

## Hardware (server `<SSH_HOST>`, verified 2026-12-13)

- GPU: NVIDIA GeForce RTX 3090, 24 GB (24,576 MiB), compute capability 8.6, driver 580.178.04 (CUDA 13.0 driver API).
- CPU: 20 logical cores (Intel Core i7-12700F). RAM: 31 GiB.
- Storage:
  - Project root `<REMOTE_PROJECT_ROOT>` on the external HDD `/dev/sda2`
    (ext4, UUID <STORAGE_UUID>, checked before every write). 2.4 TB free; inodes 1 % used.
  - System NVMe `/`: 98 % full (20 GB free). Stage 09 writes nothing there.
- Shared machine: other users and projects have many tmux sessions. None of them was touched. The GPU was idle at launch.

## Software

| Component | Version |
|---|---|
| Python | 3.10.22 |
| PyTorch | 2.4.1+cu121 (CUDA runtime 12.1, cuDNN 9.1.0) |
| spconv | spconv-cu120 2.3.6 (cumm-cu120 0.4.11, pccm 0.4.16, ccimport 0.4.4) |
| torch-scatter | 2.1.2+pt24cu121 (PyG wheel) |
| addict | 2.4.0 |
| numpy / scipy / PyYAML / psutil / matplotlib | 1.26.4 / 1.13.1 / 6.0.2 / 6.1.0 / 3.9.2 |
| pytest | 9.2.0 (Stage 09 venv only, for tests) |
| Attention kernel | `torch.nn.functional.scaled_dot_product_attention` (FlashAttention-2 / memory-efficient backends of PyTorch 2.4); the `flash_attn` package is **not** installed |
| PointROPE | LitePT pure-PyTorch implementation, vendored in `src/stage09/models/litept.py`; the CUDA extension is not compiled |
| System nvcc (not used) | 12.0 |

## Isolation

- Stage 09 environment: `environments/stage09-ptv3`, a Python venv created with `--system-site-packages` on top of
  the frozen `environments/lidar-pt24` conda env (476 MB). Only spconv, cumm, pccm, ccimport, torch-scatter,
  addict and pytest were installed, and only inside this venv.
- The research environment `lidar-pt24` was **not modified**: `pip list` there still shows no spconv,
  torch-scatter or addict, and torch 2.4.1 is unchanged. The four previous baselines and Stages 05–08 still
  run in it unchanged.
- No sudo, no global installation, no change to system CUDA or drivers.
- Caches and temporary files live on the HDD and are set by `scripts/stage09_env.sh`:
  `PIP_CACHE_DIR`, `TMPDIR`, `XDG_CACHE_HOME`, `TORCH_EXTENSIONS_DIR`, `TRITON_CACHE_DIR` and `CUMM_CACHE_DIR`
  → `cache/stage09/*`; `TORCH_HOME` and `MPLCONFIGDIR` → `cache/` (from `scripts/env_vars.sh`).
- Third-party sources (read-only clones): `third_party/stage09/{Pointcept,PointTransformerV3,LitePT}` (52 MB).

## Activation (inside the training launcher)

```bash
source <REMOTE_PROJECT_ROOT>/scripts/stage09_env.sh   # sets PROJECT_ROOT, caches, S09_PY
$S09_PY -m src.stage09.train --run ptv3_toronto     # what the controller runs for each run
```

`scripts/run_stage09.sh inner` (the tmux command) sources this file explicitly and runs the controller with
`$S09_PY -u` (unbuffered). stdout and stderr go to `research_logs/stage09/controller_stdout.log` and, per run,
`outputs/stage09/<run>_seed42/train_stdout.log`.
