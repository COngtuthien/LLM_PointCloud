# Stage 09 — Implementation report: PTv3 and LitePT baselines

## 1. Classification

| Experiment | Model | Classification |
|---|---|---|
| `ptv3_approx` | Point Transformer V3 (Wu et al., CVPR 2024) | **Official architecture adapted to the project.** The full PT-v3m1 outdoor base configuration is used at its original size (46.15 M parameters; the paper reports 46.2 M). Only the attention kernel and the input / head interface are changed. |
| `litept_approx` | LitePT-S (Yue et al., CVPR 2026) | **Official architecture adapted to the project.** The LitePT-S configuration is used at its original size (12.70 M parameters; the paper reports 12.7 M). Only the attention kernel, the PointROPE implementation and the input / head interface are changed. |

Neither model has a reduced configuration: no width, depth or patch size was reduced. "approx" in the
experiment names refers to the adaptations listed below and to the project training protocol, which is not the
original benchmark protocol. Both models are trained from scratch; no pretrained or foundation-model weights
are downloaded or used.

## 2. Reference code (exact versions)

| Repository | Commit | Licence | Used for |
|---|---|---|---|
| https://github.com/Pointcept/Pointcept | `77f87abe69bf098ebccf3e9b08400963954af6ac` (2026-11-02) | MIT | `pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py` (PT-v3m1), `models/utils/structure.py` (Point), `models/utils/serialization/` (z-order and Hilbert codes), `configs/nuscenes/semseg-pt-v3m1-0-base.py` (training recipe) |
| https://github.com/Pointcept/PointTransformerV3 | `4e277e6802eb3a6299fd71f707394d918b96f5fc` (2026-10-31) | CC BY-NC 4.0 + research permission | Inspected only. The current `main` is the pip package `point-transformer-v3`, which needs torch ≥ 2.10 and Triton kernels. The classic single-file model sits on the `legacy` branch and is identical to Pointcept's PT-v3m1, which is what we adapted. |
| https://github.com/prs-eth/LitePT | `436d04801c8151faebe66a1b2d368a9711e7e6aa` (2026-09-07) | MIT | `litept/model.py` (standalone LitePT), `libs/pointrope/pointrope_torch.py`, `configs/nuscenes/semseg-litept-small-v1m1.py` (training recipe) |

Clones (read-only) are on the server in `third_party/stage09/`. The adapted code is in `src/stage09/models/`;
every file header names its source and licence.

## 3. Preserved architectural characteristics

**PTv3 (`src/stage09/models/ptv3.py`)**
- Spatial serialization with four space-filling curves (z, z-trans, Hilbert, Hilbert-trans). Each block uses one
  order (`order_index = i mod 4`), and the orders are shuffled per forward pass (`shuffle_orders`).
- Serialized patch attention over non-overlapping patches of 1024 consecutive serialized points. Clouds are
  padded by repetition to a multiple of the patch size, exactly as in the original code.
- xCPE: a submanifold sparse conv (k = 3), then a linear layer and LayerNorm, added as a residual before attention.
- Pre-norm Transformer blocks: LayerNorm, attention, DropPath, then LayerNorm, MLP (ratio 4), DropPath.
  DropPath rate 0.3.
- Stem: SubMConv3d k = 5, then BatchNorm and GELU.
- Serialized pooling (stride 2, max) and unpooling (linear + BN + GELU, with a skip connection).
- U-Net encoder-decoder. Encoder depths (2, 2, 2, 6, 2), channels (32, 64, 128, 256, 512),
  heads (2, 4, 8, 16, 32). Decoder depths (2, 2, 2, 2), channels (64, 64, 128, 256), heads (4, 4, 8, 16).
- Per-voxel classification with a linear head, as in Pointcept `DefaultSegmentorV2` (64 → C).

**LitePT-S (`src/stage09/models/litept.py`)**
- Convolution-only blocks in the high-resolution stages 0–2 (SubMConv3d k = 3, then a linear layer and
  LayerNorm, residual).
- PointROPE attention blocks without convolution in stages 3–4, with frequency 100. The rotary encoding is
  applied separately to the x, y and z grid coordinates.
- Grid pooling (stride 2, max) that re-serializes only before attention stages.
- Lightweight decoder: unpooling layers only (`dec_depths = 0`).
- Encoder depths (2, 2, 2, 6, 2), channels (36, 72, 144, 252, 504), heads (2, 4, 8, 14, 28), patch 1024.
  Decoder channels (72, 72, 144, 252).
- Linear segmentation head (72 → C).

## 4. Adaptations and simplifications (every change, with the reason)

1. **FlashAttention → PyTorch SDPA (both models).** `flash_attn` is not installed, because building it would
   require a matching CUDA toolkit. `structure.varlen_attention` computes the same block-diagonal attention over
   the `cu_seqlens` patches with `torch.nn.functional.scaled_dot_product_attention`, which on Ampere uses
   PyTorch's FlashAttention-2 or memory-efficient kernels. Patches of equal length are batched without a mask.
   Patches of unequal length (a cloud with ≤ 1024 points at a deep stage) are padded with a key mask. A unit
   test against explicit attention passes (`tests/test_stage09.py`), and the patch size of 1024 is kept.
   Pointcept's non-flash fallback, which shrinks the patch size, is not used.
2. **Removed unused branches.** RPE, PDNorm (multi-dataset prompt training) and the non-flash path are removed
   from PTv3. They are all disabled in the official outdoor configs.
3. **PointROPE (LitePT).** We use the authors' pure-PyTorch implementation, their documented fallback when the
   CUDA extension is not compiled; their README reports 78 ms versus 72 ms training latency for LitePT-S on ScanNet. Its cos/sin table is now
   cached once per (dim, device, dtype) and grown by powers of two, instead of one cache entry per distinct batch
   extent. The original cache would grow without bound during training. The values are identical (unit test
   against the official file).
4. **`timm.DropPath` → local `DropPath`** with the same semantics (per-row drop on (N, C) point features).
   `timm` would pull a second torchvision into the environment.
5. **Input.** `in_channels = 3`: XYZ relative to the patch centre, the project protocol. The official outdoor
   configs use XYZ + intensity (4 channels), which we cannot use because the protocol is XYZ-only.
6. **Project batch interface (`SparseSegmentor`, `src/stage09/data.py`).** The unchanged previous-work pipeline
   produces KNN patches of 32,768 points. Each augmented patch is voxelized on a 0.05 m grid (the official
   outdoor GridSample size), keeping one representative point per voxel: the first in the randomly permuted
   patch order, i.e. GridSample(mode = "train") semantics. The voxel predictions are copied back to every input
   point through `v_inverse`. Labels, loss, coverage inference and metrics therefore stay per point and in input
   order, as for the four previous baselines. About 11–17 % of the input points share a voxel with another point
   (measured in the preflight).
7. **spconv inference path.** With spconv 2.3.6, the implicit-GEMM tuner finds no fp16 kernel on sm_86 when a
   convolution runs with `training = False` ("can't find suitable algorithm"). `SparseSegmentor.train()`
   therefore keeps every spconv convolution on its training-mode code path, while BatchNorm, DropPath and
   dropout follow eval mode as usual. For submanifold convolutions the flag only selects the kernel and stores
   indices for the backward pass. The outputs are bit-identical in fp32 (max |Δ| = 0.0 for both models;
   preflight and unit test).
8. **Loss.** The official recipes use CE + Lovász-softmax. To keep the shared baseline protocol, we use
   class-weighted CE with weights 1/√freq and ignore 255.
9. **Optimizer / schedule.** We use the official AdamW (lr 0.002, weight decay 0.005), with parameters whose name
   contains "block" at 0.1 × lr (`param_dicts`). The official OneCycleLR (pct_start 0.04, cosine, div_factor 10,
   final_div_factor 100) is evaluated **per epoch** over t_max = 100 epochs, because the project trainer sets the
   learning rate per epoch for every baseline. After epoch 100 it stays constant at lr/1000, which keeps it
   continuous if the validation-only extension to 200 epochs is triggered.
10. **Mixed precision.** We use fp16 autocast with GradScaler, the official Pointcept/LitePT AMP mode; spconv
    casts its inputs to fp16 under any autocast anyway. The previous baselines used bf16 without a scaler.
    Steps whose scaled gradients overflow are skipped by GradScaler, as in Pointcept, and counted in
    `status.json` (`amp_skipped_steps`). A micro-batch with a non-finite fp16 loss is skipped. 20 consecutive
    non-finite losses abort the run, so a bounded retry follows.
11. **Batch / sample size.** The official recipes train on whole LiDAR sweeps, 12 per step on 4 GPUs (≈ 3 per
    GPU, ≈ 30–40 k voxels each). We use 4 KNN patches × 32,768 points (≈ 115 k voxels per step on real data),
    about the official per-GPU load. 4 × 65,536 (the RandLA-Net patch) was rejected in the preflight: a dense
    volumetric stress batch did not fit in 24 GB with PTv3 (OOM at 22.9 GB), while 4 × 32,768 peaked at
    15.5 GB in the same stress test and at 6–9 GB on real data.
12. **Epoch budget.** 500 steps per epoch, min 50 / max 100 epochs (+ extension), early stopping: unchanged
    project protocol. This replaces the official 50 epochs over the nuScenes training set.

## 5. Output and evaluation compatibility

- Output: logits of shape (Σ patch points, C) in input order. The trainer's coverage inference, metrics, export
  and full-resolution reprojection are reused without change.
- Class order, ignore label 255, the absent-class convention and 0–1 fractions: unchanged (`src/evaluation/metrics.py`).
- Verified in the preflight (`PREFLIGHT_REPORT.md`): one-hot oracle OA = 1.0 at sub-resolution; the
  voxel → point mapping is consistent; a permutation of the voxels permutes the logits identically
  (max |Δ| = 0.0); exported validation `sub_index` / labels match the processed cache.

## 6. Files

- Models and helpers: `src/stage09/models/{__init__,structure,ptv3,litept}.py` and `serialization/`.
- Data: `src/stage09/data.py`. Engine: `src/stage09/experiment.py` (subclass of the unchanged
  `src.training.trainer.Experiment`).
- CLI: `src/stage09/train.py`. Controller: `src/stage09/controller.py`. Report: `src/stage09/report.py`.
  Status: `src/stage09/status.py`.
- Configs: `configs/stage09/{ptv3,litept}_{toronto,paris}.yaml`.
- Scripts: `scripts/{run,status,resume}_stage09.sh`, `scripts/stage09_env.sh`, `scripts/push_stage09_code.sh`,
  `scripts/sync_stage09.py`.
- Tests: `tests/test_stage09.py` (9 tests).
- No existing file of Stages 01–08 was modified. The shared trainer, data pipeline, metrics and model registry
  are imported, not edited.
