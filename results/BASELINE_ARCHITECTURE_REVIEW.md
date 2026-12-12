# Baseline Architecture Review (practical)

*Date: 2026-12-12. Implementations: `src/models/{randlanet,pointnet2_msg,dgcnn,kpconv}.py` (pure PyTorch 2.4, no custom CUDA).
Design notes and references: `results/architecture_reproduction.md`. Measured probes: `results/analysis/verification/architecture_probes.json`
(`src/analysis/arch_probes.py`, validation patches, CPU, trained checkpoints for DGCNN).*

All four models are **approximate re-implementations** trained from scratch on XYZ only under one shared protocol. They are not exact
reproductions of the published systems, and their scores must not be put side by side with published RGB/intensity results.

## Summary

| Model | Assessment | Main reason |
|---|---|---|
| RandLA-Net | **ACCEPTABLE_APPROXIMATE_REIMPLEMENTATION** | Faithful port of the official TF graph (Semantic3D/Toronto-3D config); only input channels, patch sampling and inference voting differ |
| PointNet++ MSG | **ACCEPTABLE_APPROXIMATE_REIMPLEMENTATION** | Defining mechanisms intact; radii rescaled for metric outdoor patches; measured multi-scale grouping is genuine |
| DGCNN | **ACCEPTABLE_APPROXIMATE_REIMPLEMENTATION** | Same layer structure as `DGCNN_semseg`; graph verified to be dynamic in feature space |
| KPConv (rigid) | **ACCEPTABLE_WITH_LIMITATIONS** | Correct rigid KPConv/KPFCNN, but a fixed neighbour cap truncates deep-layer neighbourhoods, patches are k-NN blocks not spheres, and optimisation was noisy |

No model is labelled REQUIRES_CORRECTION: no defect was found that invalidates the trained baselines.

## Model-by-model

### RandLA-Net (4.98 M parameters)
* **Preserved**: random sampling with ratios [4,4,4,4,2], LocSE (10-d relative position encoding), attentive pooling, dilated residual blocks with 2 LFA units, a 5-level encoder–decoder, nearest upsampling with skip concatenation, FC head 64-32-dropout-C, k = 16.
* **Measured**: 65,536 → 16,384 → 4,096 → 1,024 → 256 points. The median distance to the 16th neighbour grows 0.14 → 2.2 m (Toronto-3D) and 0.12 → 1.9 m (Paris-Lille-3D). Patch extent is about 19 m / 13 m.
* **Deviations**:
  * XYZ only (the Toronto-3D reference used RGB).
  * Uniform patch centres instead of possibility sampling.
  * Single-pass coverage inference instead of voting.
  * 1/√f class weights.
* **Effect**: low risk. The ≈ 5 M parameters match the 5-layer configuration; the paper's 1.24 M refers to the SemanticKITTI configuration.

### PointNet++ MSG (1.88 M parameters)
* **Preserved**: FPS with 1024/256/64/16 centroids, 2 radii per level, shared-MLP PointNet with max pooling, 3-NN inverse-distance feature propagation.
* **Measured** (ball query = nearest nsample within radius):
  * The two scales stay distinct. On Toronto-3D level 1 the median effective radius is 0.24 m at r = 0.25 m and 0.43 m at r = 0.5 m.
  * The radius constraint is active in 86–100 % (Toronto-3D) and 52–83 % (Paris-Lille-3D) of small-scale groups, and in 22–78 % of large-scale groups.
  * MSG is therefore a real multi-scale grouping and does not degenerate into k-NN.
* **Deviations**:
  * Radii ×5.
  * Nearest-in-radius grouping instead of first-in-index.
  * 3 input channels instead of 9.
  * 4,096-of-16,384 block input with NN propagation. This caps full-resolution validation mIoU at 0.955 / 0.981 (oracle, Toronto-3D / Paris-Lille-3D).

### DGCNN (0.98 M parameters)
* **Preserved**:
  * The k = 20 k-NN graph is rebuilt in feature space at every EdgeConv, with edge features [x_j − x_i, x_i].
  * 3 EdgeConv stages, a 1024-d global max-pooled feature, and a 512-256-C head.
* **Measured with the trained checkpoints**:
  * Only 32 % / 25 % (Toronto-3D) and 27 % / 21 % (Paris-Lille-3D) of the layer-2/3 edges coincide with the XYZ graph.
  * Layer-3 neighbours lie up to about 4.2 m away (90th percentile). The graph is genuinely dynamic.
* **Deviations**:
  * XYZ only, 3 channels instead of 9.
  * Same 4,096/16,384 block protocol as PointNet++, with the same propagation cap.
  * Batch 16 on one GPU.
* **Note**: the Paris-Lille-3D run reached its best score at epoch 100 under the 100-epoch cap and may be under-trained. This is a training-budget limitation, not an architecture defect.

### KPConv rigid (18.34 M parameters)
* **Preserved**:
  * K = 15 kernel points with an energy-optimised disposition and linear influence σ = 1.2·dl.
  * Neighbourhood radius 2.5·dl.
  * KPFCNN encoder with bottleneck ResNet blocks and strided KPConv.
  * Grid subsampling that doubles dl at each level.
  * Nearest-upsampling decoder with skips.
  * SGD with lr 1e-2 and momentum 0.98.
* **Measured** (cap of 40 neighbours):

  | Layers | Rows truncated | Neighbours dropped |
  |---|---|---|
  | Shallow layers | 0.8–4.6 % | ≤ 0.4 % |
  | Layers 2–4 | 10–23 % | 2.4–7.6 % |

  The official code calibrates the cap per layer, so this deviation mostly affects coarse context.
* **Deviations**:
  * Rigid only.
  * Kernel dispositions are generated at start-up.
  * The input is a 16,384-NN patch (7–12 m), not a sphere.
* **Behaviour**:
  * Least stable validation curves (std of val mIoU over the last 20 epochs 0.034–0.039).
  * Most over-confident Toronto-3D model: 90 % of points have p ≥ 0.9, and they hold 61 % of the errors.
  * Lowest validation mIoU on Toronto-3D (0.729).
* **Assessment**: usable as a baseline, with these limitations stated.

## Implications for the comparison
* Rankings within about 3 pp (all Toronto-3D models) are not resolved with a single seed.
* Sampled-point exposure differs about 4× between RandLA-Net and the other models, so equal steps is not the same as equal data.
* The dense-pipeline propagation cap penalises PointNet++/DGCNN on small classes. Even so, PointNet++ is the best validation model on both datasets.
