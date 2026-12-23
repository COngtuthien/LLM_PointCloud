# Stage 09 — Evaluation handover (for a FUTURE evaluation stage; nothing here has been executed)

Stage 09 trained only, on development data. No held-out (L002 / Lille2) or test data was loaded and no held-out
metric was computed. This note explains how a later, separately requested evaluation stage can load and
evaluate the four trained models.

## 1. What each run provides (`outputs/stage09/<run>_seed42/`, server)

| File | Content |
|---|---|
| `checkpoints/best.pth` | Weights at the best **development-validation** mIoU epoch. This is the checkpoint to evaluate; it was selected without held-out data. |
| `checkpoints/final.pth` | Last epoch (hard link of `last.pth` at the end of training). |
| `checkpoints/last.pth` | Resumable state. |
| `checkpoints/epoch_050.pth` … | Periodic snapshots every 50 epochs. |
| `config.yaml` | Full effective configuration: `model_cfg.arch`, `pipeline.grid_size`, `patch`, `amp`, … |
| `model_summary.json` | Class names and order, ignore label, parameter counts, config hash. |
| `metrics/validation_metrics.json` | Final development-validation metrics of `best.pth` (sub- and full resolution) and the latency protocol. |
| `predictions/validation/` | Validation logits (fp16) and uncertainty arrays at 0.06 m resolution, with a `manifest.json` describing the full-resolution reconstruction. |

Each checkpoint dict holds `model` (state_dict), `optimizer`, `scaler`, `scheduler`, `state` (with `best_epoch`
and `best_score`), `config`, `config_hash`, `rng` and `stage = "stage09"`.

## 2. Rebuilding a model and predicting (the same code path as training)

```python
import torch
from src.stage09.experiment import Stage09Experiment, load_s09_config   # run with environments/stage09-ptv3
ck = torch.load("outputs/stage09/ptv3_toronto_seed42/checkpoints/best.pth", map_location="cpu", weights_only=False)
cfg = ck["config"]                       # effective config saved with the weights
exp = Stage09Experiment(cfg, "outputs/stage10_eval/ptv3_toronto_seed42", device="cuda")  # a NEW output dir
exp.model.load_state_dict(ck["model"]); exp.model.eval()
# exp.forward(batch) -> (sum of patch points, C) fp32 logits, rows in the exact order of the input points
# exp.infer(split) -> per-scene averaged logits over deterministic coverage patches (as for the baselines)
```

- Model registry: `src.stage09.models.build_s09_model(name, num_classes, model_cfg)`, with name `PTv3` or
  `LitePT`. It returns a `SparseSegmentor`.
- Input batch: built by `src.stage09.data.collate_sparse` from the unchanged `TrainPatches` /
  `CoveragePatches`, with KNN patches of `patch.M = patch.N = 32768` points and XYZ relative to the patch centre.
  Keys used by the model: `v_coord`, `v_grid`, `v_offset`, `v_inverse`.
- Class mapping: `src/datasets/dataset_info.py`, train ids 0..C−1 in `class_names` order; ignore 255.
  Toronto-3D has C = 8, Paris-Lille-3D has C = 9.
- Prediction-to-input correspondence:
  - within a patch, voxel predictions are copied to every input point through `v_inverse`;
  - `infer` accumulates patch logits on the split's subsampled points (`nbr` / `prop`, the identity because N = M);
  - `full_resolution_eval` reprojects to every original point through `raw_to_sub` (the same as the four baselines).

## 3. Compatibility notes for the existing evaluation pipeline (Stage 08 style)

- Use the Stage 09 environment (`environments/stage09-ptv3`), which has spconv and torch-scatter. The frozen
  `lidar-pt24` environment cannot import these models.
- Keep the model in `eval()`. `SparseSegmentor.train()` keeps the spconv convolutions on their training-mode kernel
  path (needed for fp16 on sm_86). BatchNorm, DropPath and dropout are in eval mode, and the outputs are
  identical to the inference path.
- PTv3 / LitePT shuffle the order of the four serialization curves on every forward pass, as in the official
  code, also at test time. For bit-reproducible predictions, call `torch.manual_seed(...)` before each pass, or
  average several passes (TTA). Differences between passes are small but not zero.
- Inference precision: fp16 autocast, as in training (`exp.forward`). In the preflight, the maximum fp16 vs fp32
  logit difference was about 0.007.
- The baseline `Experiment.final_evaluation` also evaluates held-out. The Stage 09 subclass deliberately evaluates
  validation only. A future evaluation stage must call the held-out pipeline explicitly, write into its own
  output directory, and use `best.pth` as frozen here.
- Approximate inference cost: one validation pass of 154 (Toronto-3D) or 366 (Paris-Lille-3D) coverage patches
  takes 3–7 s on the RTX 3090.
