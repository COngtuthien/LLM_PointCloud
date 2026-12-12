"""Generates notebooks/01_Previous_Work_Training.ipynb and 02_Previous_Work_Results.ipynb
(plain nbformat-4 JSON; no execution, no fabricated outputs)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def nb(cells):
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:03d}"
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "lidar-pt24", "display_name": "Python (lidar-pt24)",
                                        "language": "python"},
                         "language_info": {"name": "python", "version": "3.10"}}}


SETUP = r'''
import os, sys, json
from pathlib import Path
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()))
os.environ["PROJECT_ROOT"] = str(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np, pandas as pd, yaml, torch

# ---------------------------------------------------------------- SAFE MODE (default)
# The notebook never restarts official training by default. Official runs are executed by the
# detached CLI queue (scripts/run_all_baselines.sh in tmux), which uses exactly the same code.
RUN_SMOKE_TESTS = False     # True: run the lightweight preflight for every model/dataset (GPU)
RUN_TRAINING    = False     # True: train interactively via the same Experiment class (not recommended)
OUT = PROJECT_ROOT / "outputs/previous_work"
print(PROJECT_ROOT, "| torch", torch.__version__, "| CUDA", torch.cuda.is_available())
'''

cells1 = [
    md(r'''
# Previous-Work Baselines for Urban LiDAR Semantic Segmentation
### PointNet++ MSG · DGCNN · KPConv (rigid) · RandLA-Net on Toronto-3D and Paris-Lille-3D

This notebook documents and drives the baseline experiments that form the experimental foundation
of the UGL-Net project. **UGL-Net itself (structural/contextual branches, uncertainty-triggered LLM
reasoning, selective distillation) is not implemented here.**

## 1. Research objectives
1. Establish reproducible, fairly configured baselines of four established point-cloud segmentation
   architectures on two urban mobile-laser-scanning benchmarks.
2. Preserve, for every baseline, dense per-point logits on training, validation and held-out data so
   that later work can study prediction uncertainty and *top-k semantic ambiguity* (how often the
   correct class is ranked 2nd or 3rd when the top-1 prediction is wrong).
3. Provide a frozen, leakage-free protocol (splits, inputs, metrics) that the proposed method will
   later be evaluated under.

All models are **approximate re-implementations / adapted baselines** (see
`results/architecture_reproduction.md`); results must not be presented as exact reproductions of
published numbers.
'''),
    md(r'''
## 2. Experimental protocol
| Item | Toronto-3D | Paris-Lille-3D (coarse, 10-class file / 9 evaluated classes) |
|---|---|---|
| Training pool | L001, L003, L004 | Lille1_1, Lille1_2, Paris |
| Validation | spatially separated window (15 % of each training-pool scene along its principal axis) with a 5 m buffer | same rule |
| Held-out (local, labelled) | L002 | Lille2 |
| Official unlabeled test | – | ajaccio_2, ajaccio_57, dijon_9 (preprocessed only, never evaluated) |
| Ignored label | 0 = unclassified | 0 = unclassified |

* **Inputs:** XYZ only, expressed relative to the patch centre (no RGB, intensity, reflectance).
* **Subsampling:** 0.06 m voxel grid (barycentre, majority label); exact raw→voxel index map stored.
* **Model selection / early stopping:** validation mIoU only. The held-out scenes are evaluated once,
  with the frozen best checkpoint, and are never used for any decision.
* **Seed:** 42, single run per (dataset, model) — no statistical significance is claimed.
* **Evaluation:** full-resolution (every original labelled point) via voxel reprojection, plus the
  sub-sampled validation score used for model selection.
'''),
    code(SETUP),
    md("## 3. Hardware and software environment"),
    code(r'''
from src.utils.common import environment_info
env = environment_info(); env
'''),
    code(r'''
print(open(PROJECT_ROOT / "environments/compiler_cuda_info.txt").read())
_inf = PROJECT_ROOT / "research_logs/infrastructure_summary.md"
print(open(_inf).read()[:3000] if _inf.exists() else "infrastructure summary: local file, not part of the public repository")
'''),
    md(r'''
## 4. Global training configuration
`configs/default.yaml` holds the shared protocol (epochs, early stopping, extension rule, AMP, loss,
augmentation); `configs/models/<Model>.yaml` holds architecture-specific settings taken from the
original papers / official code where practical.
'''),
    code(r'''
from src.training.trainer import load_config
glob = yaml.safe_load(open(PROJECT_ROOT / "configs/default.yaml"))
print(yaml.safe_dump(glob["train"], sort_keys=False))
rows = []
for m in glob["models"]:
    c = load_config("Toronto3D", m)["model_cfg"]
    rows.append({"model": m, "pipeline": c["kind"], "patch M": c["patch"]["M"], "points N": c["patch"]["N"],
                 "batch": c["batch_size"], "accum": c.get("accum_steps", 1), "steps/epoch": c["steps_per_epoch"],
                 "optimizer": c["optimizer"]["name"], "lr": c["optimizer"]["lr"],
                 "wd": c["optimizer"].get("weight_decay"), "scheduler": c["scheduler"]})
pd.DataFrame(rows)
'''),
    md(r'''
## 5. Toronto-3D
Mobile laser scanning of ~1 km of Avenue Road, Toronto (Tan et al., CVPRW 2020): four tiles
L001–L004, 78.3 M points with XYZ, RGB, intensity, GPS time, scan angle and a semantic label.
Label values (from `Mavericks_classes_9.txt`): 0 Unclassified (ignored), 1 Ground ("Road" in the
paper), 2 Road marking, 3 Natural, 4 Building, 5 Utility line, 6 Pole, 7 Car, 8 Fence.

## 6. Paris-Lille-3D
Mobile laser scanning of streets in Paris and Lille (Roynard et al., IJRR 2018). We use the official
coarse-class benchmark files (`training_10_classes`): 0 unclassified (ignored), 1 ground, 2 building,
3 pole – road sign – traffic light, 4 bollard – small pole, 5 trash can, 6 barrier, 7 pedestrian,
8 car, 9 natural – vegetation. The 50-class files and raw data stay inside the untouched
`Benchmark.zip`.
'''),
    md(r'''
## 7. Dataset preparation
Implemented in `src/datasets/preprocess.py` (run once, before any training; the split is frozen):
memory-mapped PLY reading (XYZ + label only), per-scene integer offset, 0.06 m voxel-grid subsampling,
`raw_to_sub` index map for exact full-resolution reprojection, and the spatial train/validation/buffer
assignment. Command used: `python -m src.datasets.preprocess --dataset Toronto3D` (and `ParisLille3D`).
'''),
    code(r'''
print(open(PROJECT_ROOT / "src/datasets/preprocess.py").read().split('"""')[1])
'''),
    md("## 8. Dataset statistics"),
    code(r'''
from src.datasets.dataset_info import DATASETS
for ds in DATASETS:
    p = PROJECT_ROOT / f"datasets/processed/{ds}/dataset_statistics.json"
    if not p.exists():
        print(ds, "not processed yet"); continue
    st = json.load(open(p))
    print(f"=== {ds}")
    display(pd.DataFrame({s: {"role": v["role"], "raw points": v["n_raw"], "voxels (0.06 m)": v["n_sub"],
                              **{f"sub {k}": n for k, n in v["split_counts_sub"].items() if n}}
                          for s, v in st["scenes"].items()}).T)
    display(pd.DataFrame({"train voxels": st["train_class_counts_sub"],
                          "train freq": np.round(st["train_class_freq_sub"], 5),
                          "CE weight": np.round(st["ce_class_weights_inv_sqrt_freq"], 3)},
                         index=st["class_names"]))
'''),
    md(r'''
## 9. Data augmentation
Training patches only, identical for all models (`src/datasets/patch_dataset.py::augment`):
random rotation about the vertical axis in [0, 2π), isotropic scaling U(0.9, 1.1), random x-flip
(p = 0.5), Gaussian jitter σ = 1 cm (clipped at 5 cm). No augmentation at inference.

**Patch protocol.** A patch is the M-nearest-neighbour neighbourhood of a centre point inside one
split. RandLA-Net and KPConv consume the whole patch (N = M); PointNet++ and DGCNN take a random
subset of N = 4096 of M = 16384 points (the "block + random sampling" protocol of those papers).
Inference uses a deterministic greedy coverage of every point; predictions of the N inputs are
propagated to all M patch points by nearest neighbour and averaged over overlapping patches.
'''),
    md(r'''
## 10. PointNet++ MSG
Four set-abstraction levels with farthest point sampling (1024, 256, 64, 16 centroids), multi-scale
grouping with two radii per level ([0.25,0.5], [0.5,1], [1,2], [2,4] m) and nsample (16, 32), shared
MLP PointNets with max pooling, four feature-propagation levels (3-NN inverse-distance interpolation
+ skip links) and a point-wise head with dropout 0.5. Source: `src/models/pointnet2_msg.py`.

## 11. DGCNN
Three EdgeConv stages on dynamic k-NN graphs (k = 20) recomputed in feature space, edge features
[x_j − x_i, x_i], 1024-d global max-pooled feature concatenated with local features, head
512 → 256 → dropout → classes. Source: `src/models/dgcnn.py`.

## 12. KPConv (rigid KPFCNN)
Kernel point convolution with 15 rigid kernel points, linear influence (σ = 1.2·dl), radius
neighbourhoods (2.5·dl), five-level encoder of ResNet bottleneck KPConv blocks with strided KPConv
between levels (grid subsampling, dl doubling from 0.06 m), nearest-upsampling decoder with skip
concatenation. Source: `src/models/kpconv.py`.

## 13. RandLA-Net
Five dilated residual blocks (d_out 16–512) with Local Spatial Encoding and Attentive Pooling, random
sampling (ratios 4,4,4,4,2), nearest-neighbour upsampling decoder with skip connections, head
64 → 32 → dropout → classes, k = 16. Source: `src/models/randlanet.py`.
'''),
    code(r'''
from src.models import build_model, count_parameters
from src.datasets.dataset_info import num_classes
rows = []
for ds in ("Toronto3D", "ParisLille3D"):
    for m in glob["models"]:
        net = build_model(m, num_classes(ds), load_config(ds, m)["model_cfg"])
        rows.append({"dataset": ds, "model": m, "trainable parameters": count_parameters(net)})
pd.DataFrame(rows).pivot(index="model", columns="dataset", values="trainable parameters")
'''),
    md(r'''
## 14. Training pipeline
`src/training/trainer.py::Experiment.fit` — per epoch: `steps_per_epoch` optimizer updates on random
training patches (bf16 autocast, weighted cross-entropy with 1/√frequency class weights, ignore label
255, gradient-norm clipping at 100 as a safety guard), a full validation pass, history/resource
logging, atomic `last.pth` (every epoch) and `best.pth` (validation mIoU improved) checkpoints.
Learning-rate schedules are pure functions of the epoch index, so resumption and epoch extension
preserve schedule continuity.

**Early stopping / extension.** Minimum 50 epochs, default maximum 100; stop when validation mIoU has
not improved by > 0.001 for 20 epochs. At epoch 100 training is extended (once) to at most 200 epochs
iff the best validation mIoU was reached within the last 10 epochs and improved by ≥ 0.005 over the
best value 10 epochs earlier. Only validation data enter these decisions.

## 15. Validation pipeline
Deterministic coverage inference over every validation voxel (`Experiment.infer`), logits averaged
over overlapping patches; validation loss, OA, mIoU, mAcc computed on the 0.06 m validation voxels
every epoch (model selection). The final report additionally reprojects predictions to every original
validation point (full-resolution metrics).

## 16. Evaluation metrics
`src/evaluation/metrics.py`: OA, per-class IoU, mIoU, per-class precision/recall/F1, mean class
accuracy, macro-F1, top-1/2/3 accuracy, confusion matrix; ignored points are excluded everywhere.
Computational metrics: trainable parameters, wall-clock training time, epochs, peak GPU memory,
inference latency (GPU forward only, synchronised, after warm-up, data loading excluded).

## 17. Checkpoint handling
`checkpoints/last.pth` and `checkpoints/best.pth` contain model, optimizer, scheduler position,
epoch, best score, early-stopping counters, full history, RNG states and the configuration hash;
written to a temporary file and atomically renamed. The runner resumes from `last.pth`
automatically and never restarts a COMPLETED experiment.
'''),
    md(r'''
## Preflight / smoke tests (optional, GPU)
The detached runner executes these checks automatically before each official run
(`python -m src.training.train --dataset D --model M --smoke`). Results of the checks executed during
preparation are in `research_logs/smoke_tests.json`.
'''),
    code(r'''
st = json.load(open(PROJECT_ROOT / "research_logs/smoke_tests.json")) if (PROJECT_ROOT / "research_logs/smoke_tests.json").exists() else {}
pd.DataFrame({k: {"passed": v.get("passed"), "s/step": v.get("train_seconds_per_step"),
                  "peak GB": v.get("gpu_peak_mem_gb_overall"), "oracle OA": v.get("oracle_val_OA_subsampled")}
              for k, v in st.get("results", {}).items()}).T
'''),
    code(r'''
if RUN_SMOKE_TESTS:
    from src.training.train import run_smoke
    for ds in ("Toronto3D", "ParisLille3D"):
        for m in glob["models"]:
            r = run_smoke(ds, m, "cuda", OUT / ds / m / "preflight_notebook")
            print(ds, m, r["passed"], {k: v for k, v in r["checks"].items() if v is False})
'''),
    md(r'''
## 18. Training on Toronto-3D
## 19. Training on Paris-Lille-3D
Official training is run by the detached queue (identical code path):
```
tmux new-session -d -s lidar_baselines "bash scripts/run_all_baselines.sh"
```
The cell below only *reads* progress. Setting `RUN_TRAINING = True` trains the selected pair inside
this kernel (resuming from `last.pth`; a COMPLETED experiment is never restarted).
'''),
    code(r'''
def read_status():
    s = json.load(open(PROJECT_ROOT / "research_logs/TRAINING_STATUS.json"))
    print("pipeline:", s["pipeline_status"], "| heartbeat:", s["last_heartbeat"],
          "| completed", s["completed_count"], "failed", s["failed_count"], "remaining", s["remaining_count"])
    return pd.DataFrame(s["experiments"])[["run", "dataset", "model", "status", "best_val_mIoU", "epochs",
                                            "start_time", "finish_time", "failure_reason"]]
read_status()
'''),
    code(r'''
def history(ds, m):
    p = OUT / ds / m / "training_history.csv"
    return pd.read_csv(p) if p.exists() else None

for ds in ("Toronto3D", "ParisLille3D"):
    for m in glob["models"]:
        h = history(ds, m)
        if h is not None:
            print(ds, m, "epochs", len(h), "best val mIoU", round(h.val_mIoU.max(), 4))
'''),
    code(r'''
if RUN_TRAINING:
    from src.training.trainer import Experiment
    DS, MODEL = "Toronto3D", "RandLANet"
    status = json.load(open(OUT / DS / MODEL / "status.json")) if (OUT / DS / MODEL / "status.json").exists() else {}
    if status.get("status") == "COMPLETED":
        print("already completed - not restarting")
    else:
        exp = Experiment(DS, MODEL, load_config(DS, MODEL), OUT / DS / MODEL)
        exp.write_static_artifacts(); exp.fit(resume=True); exp.final_evaluation()
        exp.status("COMPLETED")
'''),
    md(r'''
## 20. Artifact export
Per experiment (`outputs/previous_work/<dataset>/<model>/`): `config.yaml`, `model_architecture.txt`,
`model_summary.json`, `environment.json`, `training_history.csv`, `training.log`,
`resource_usage.csv`, `checkpoints/{best,last}.pth`, `metrics/` (validation full-resolution and
subsampled, held-out, per-class CSV, confusion matrices CSV/NPY), `predictions/{train,validation,heldout}/`
(per scene: `sub_index`, fp16 `logits`, labels, top-1/top-3 classes and probabilities, max-softmax,
top-2 margin, entropy, correctness; see each `manifest.json` for shapes and the full-resolution
reconstruction rule) and `summary.md`.

## 21. Experiment summary
Written automatically to `results/previous_work_summary.json` when the queue finishes.
'''),
    code(r'''
p = PROJECT_ROOT / "results/previous_work_summary.json"
if p.exists():
    s = json.load(open(p))
    display(pd.json_normalize(s["experiments"]))
else:
    print("queue not finished yet")
'''),
]

cells2 = [
    md(r'''
# Previous-Work Results Analysis — SKELETON
**Status: analysis-ready skeleton. No results are inserted here; every cell reads the artifacts
produced by the detached training queue. The final analysis will be completed in a later session
once all eight runs have finished.**

Planned questions: overall and per-class performance, training dynamics, confusion structure,
top-k ambiguity (is the true class in the top-2/top-3 when top-1 is wrong?), calibration and
uncertainty (max-softmax, top-2 margin, entropy), oracle refinement bounds, computational cost.
Held-out numbers are local evaluations, not official benchmark scores; single seed.
'''),
    code(SETUP + r'''
DATASETS_ = ["Toronto3D", "ParisLille3D"]
MODELS_ = ["RandLANet", "PointNet2_MSG", "DGCNN", "KPConv"]
def exp_dir(ds, m): return OUT / ds / m
def done(ds, m): return (exp_dir(ds, m) / "summary.md").exists()
'''),
    md("## 1. Dataset statistics"),
    code(r'''
for ds in DATASETS_:
    st = json.load(open(PROJECT_ROOT / f"datasets/processed/{ds}/dataset_statistics.json"))
    display(pd.DataFrame(st["scenes"]).T[["role", "n_raw", "n_sub"]])
'''),
    md("## 2. Overall baseline performance (validation = local; held-out = local, not official)"),
    code(r'''
rows = []
for ds in DATASETS_:
    for m in MODELS_:
        if not done(ds, m): continue
        v = json.load(open(exp_dir(ds, m) / "metrics/validation_metrics.json"))
        h = json.load(open(exp_dir(ds, m) / "metrics/heldout_metrics.json"))
        for split, d in (("val_full", v["validation_full_resolution"]), ("heldout_full", h["heldout_full_resolution"])):
            rows.append({"dataset": ds, "model": m, "split": split, **{k: d.get(k) for k in
                         ("OA", "mIoU", "mAcc", "macro_F1", "top1_acc", "top2_acc", "top3_acc")}})
pd.DataFrame(rows)
'''),
    md("## 3. Per-class IoU"),
    code("# TODO (results session): per-class IoU tables from metrics/*per_class_metrics.csv"),
    md("## 4. Training curves"),
    code("# TODO: plot training_history.csv (train/val loss, val mIoU, lr) per experiment"),
    md("## 5. Confusion matrices"),
    code("# TODO: row-normalised confusion matrices from metrics/confusion_matrix.npy"),
    md("## 6. Semantic segmentation visualisations"),
    code("# TODO: render held-out predictions (sub_xyz + pred) for selected regions"),
    md("## 7. Failure cases"),
    code("# TODO"),
    md("## 8. Top-k accuracy and ambiguity"),
    code(r'''
# Fraction of wrong top-1 predictions whose true class is ranked 2nd / within top-3 (validation only).
def topk_ambiguity(ds, m, split="validation"):
    d = exp_dir(ds, m) / "predictions" / split
    man = json.load(open(d / "manifest.json"))
    wrong = in2 = in3 = 0
    for scene in man["files"]:
        lab = np.load(d / f"{scene}_labels.npy"); tk = np.load(d / f"{scene}_top3_idx.npy")
        msk = (lab != 255) & (tk[:, 0] != lab)
        wrong += msk.sum(); in2 += (tk[msk, 1] == lab[msk]).sum(); in3 += (tk[msk, :3] == lab[msk, None]).any(1).sum()
    return {"wrong_top1": int(wrong), "true_is_top2": in2 / max(wrong, 1), "true_in_top3": in3 / max(wrong, 1)}
# Example (run when available): topk_ambiguity("Toronto3D", "RandLANet")
'''),
    md("## 9. Prediction uncertainty / 10. Calibration / 11. Top-2 margin / 12. Predictive entropy"),
    code("# TODO: reliability diagrams, ECE, distributions of max_prob / margin_top2 / entropy for correct vs wrong"),
    md("## 13. Confusing class pairs"),
    code("# TODO: most frequent (true, predicted) off-diagonal pairs and (top1, top2) pairs"),
    md("## 14. Uncertainty threshold analysis (validation data only)"),
    code("# TODO: thresholds must be chosen on validation predictions, never on held-out data"),
    md("## 15. Oracle refinement"),
    code("# TODO: upper bound if uncertain points were corrected to the best of their top-2/top-3 candidates"),
    md("## 16. Computational efficiency"),
    code("# TODO: parameters, training time, peak memory, inference latency (metrics/validation_metrics.json)"),
    md("## 17. Research limitations"),
    md("To be written after the analysis: approximate re-implementations, XYZ-only inputs, single seed, local splits."),
]

(ROOT / "notebooks").mkdir(exist_ok=True)
json.dump(nb(cells1), open(ROOT / "notebooks/01_Previous_Work_Training.ipynb", "w"), indent=1)
json.dump(nb(cells2), open(ROOT / "notebooks/02_Previous_Work_Results.ipynb", "w"), indent=1)
print("notebooks written")
