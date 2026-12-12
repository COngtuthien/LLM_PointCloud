# Architecture reproduction notes — previous-work baselines

All four models are implemented in pure PyTorch 2.4 (no custom CUDA extensions) in `src/models/`.
They are **approximate re-implementations / adapted baselines**: they keep each architecture's defining
mechanisms but are not claimed to reproduce published numbers. No pretrained weights are used; every run
trains from scratch with seed 42.

Common to every model (fairness protocol): XYZ-only input (coordinates relative to the patch centre; KPConv
additionally receives the constant-1 feature of the original code); 0.06 m voxel-grid input clouds;
identical splits, label mapping, augmentation, weighted cross-entropy (1/√frequency) with ignore label;
bf16 autocast; validation-mIoU model selection. Trainable-parameter counts are taken from the actual
instantiated models (`model_summary.json` of each run; the class count changes only the last layer).

| Model | Toronto-3D (8 cl.) params | Paris-Lille-3D (9 cl.) params |
|---|---|---|
| PointNet++ MSG | 1,882,336 | 1,882,465 |
| DGCNN | 981,504 | 981,760 |
| KPConv (rigid) | 18,341,000 | 18,341,129 |
| RandLA-Net | 4,984,040 | 4,984,073 |

---

## 1. PointNet++ MSG — `src/models/pointnet2_msg.py`
* **Paper:** Qi, Yi, Su, Guibas. *PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space.* NeurIPS 2017. https://arxiv.org/abs/1706.02413
* **Reference implementation:** https://github.com/yanx27/Pointnet_Pointnet2_pytorch (MIT), `models/pointnet2_sem_seg_msg.py`, `models/pointnet2_utils.py` — re-implemented from the repository's design (code not vendored; commit hash not pinned because no file was copied).
* **Implemented:** 4 set-abstraction levels (FPS → 1024/256/64/16 centroids), multi-scale grouping (2 radii per level, nsample 16/32), shared-MLP PointNets with max pooling (same channel widths as the reference), 4 feature-propagation levels (3-NN inverse-distance interpolation + skip concatenation), head 128 → BN/ReLU → dropout 0.5 → classes.
* **Differences & reasons:**
  * Radii ×5 ([0.25,0.5], [0.5,1], [1,2], [2,4] m) — patches are metric outdoor neighbourhoods (~8 m wide) instead of normalised 1 m indoor blocks.
  * Ball query = nearest `nsample` points within the radius (top-k + radius mask, padded with the nearest point) instead of the first `nsample` in memory order — standard GPU-friendly equivalent without custom CUDA kernels.
  * Input channels 3 (XYZ) instead of 9 (XYZ, RGB, normalised XYZ) — common XYZ-only protocol.
  * FPS starts at a random point in training and at index 0 at inference (deterministic evaluation).
* **Input:** block = 16,384-NN neighbourhood, 4,096 randomly sampled points; predictions propagated to the 16,384 block points by nearest neighbour at inference.
* **Compute:** pure-PyTorch FPS loop (npoint iterations) and dense distance matrices (B×S×N) — light (≈1.5 GB at batch 16).

## 2. DGCNN — `src/models/dgcnn.py`
* **Paper:** Wang, Sun, Liu, Sarma, Bronstein, Solomon. *Dynamic Graph CNN for Learning on Point Clouds.* ACM TOG 2019. https://arxiv.org/abs/1801.07829
* **Reference implementation:** https://github.com/WangYueFt/dgcnn (MIT), `pytorch/model.py` (`DGCNN_semseg`) — re-implemented, not vendored.
* **Implemented:** dynamic k-NN graph (k = 20) recomputed in feature space at every EdgeConv, edge features [x_j − x_i, x_i], EdgeConv1 (2 conv layers) / EdgeConv2 (2) / EdgeConv3 (1) with max aggregation, 1024-d global feature by max pooling concatenated to the 192-d local features, head 512 → 256 → dropout 0.5 → classes, BN + LeakyReLU(0.2), bias-free convolutions as in the reference.
* **Differences & reasons:** 3 input channels (XYZ) instead of 9; the first graph uses XYZ (the reference used its normalised-XYZ channels); k-NN distances in fp32 under mixed precision; batch 16 on one GPU (reference: 32 over two GPUs); neighbour gathering by `index_select` (identical result, faster backward).
* **Input:** same block protocol as PointNet++ (16,384-NN → 4,096 points).
* **Compute:** O(N²) pairwise distances per layer (B×4096×4096); ≈5.4 GB at batch 16.

## 3. KPConv (rigid KPFCNN) — `src/models/kpconv.py`
* **Paper:** Thomas, Qi, Deschaud, Marcotegui, Goulette, Guibas. *KPConv: Flexible and Deformable Convolution for Point Clouds.* ICCV 2019. https://arxiv.org/abs/1904.08889
* **Reference implementation:** https://github.com/HuguesTHOMAS/KPConv-PyTorch (MIT), `models/blocks.py`, `models/architectures.py`, `kernels/kernel_points.py` — re-implemented, not vendored.
* **Selected variant:** **rigid KPConv** (KP-FCNN rigid in the paper); no deformable blocks.
* **Implemented:** kernel point convolution with K = 15 points (centre fixed) placed by repulsion/attraction energy minimisation and randomly rotated per layer, linear influence max(0, 1 − d/σ) with σ = 1.2·dl, radius neighbourhoods r = 2.5·dl capped at the 40 closest neighbours, normalisation by neighbour count; encoder `simple, resnetb, resnetb_strided, (resnetb, resnetb, resnetb_strided)×3, resnetb` with bottleneck residual blocks (out/4 inner width) and strided KPConv + max-pool shortcut; 5 levels with grid subsampling dl = 0.06·2^l m; first_features_dim 128 (128→2048 channels); decoder of nearest upsampling + skip concatenation + unary blocks; head unary 128 → classes; LeakyReLU(0.1), BN momentum 0.02.
* **Differences & reasons:**
  * Kernel dispositions generated at start-up with a fixed seed (same optimisation principle) instead of loading the cached `.ply` dispositions; kernel points span 0.66·r.
  * Neighbour normalisation counts valid (non-shadow) neighbours; shadow neighbours are redirected to the nearest neighbour with exactly zero influence (mathematically identical, avoids GPU atomic contention); features gathered in fp32.
  * Input: fixed 16,384-NN neighbourhood (≈3 m radius on the 0.06 m grid) instead of a fixed-radius sphere, batch 6 spheres; same multi-level neighbour/pool/upsample structures computed on CPU in the DataLoader.
  * Weighted CE (common protocol) instead of the reference's optional class-balanced sampling.
* **Compute:** heaviest model (≈12–14 GB at batch 6; ≈0.5 s/step on synthetic data).

## 4. RandLA-Net — `src/models/randlanet.py`
* **Paper:** Hu, Yang, Xie, Rosa, Guo, Wang, Trigoni, Markham. *RandLA-Net: Efficient Semantic Segmentation of Large-Scale Point Clouds.* CVPR 2020. https://arxiv.org/abs/1911.11236
* **Reference implementations:** https://github.com/QingyongHu/RandLA-Net (TensorFlow, CC BY-NC-SA 4.0; `RandLANet.py`, `helper_tool.py` Semantic3D config) and https://github.com/ausmlab/RandLA-Toronto3D — PyTorch port written from the official TF graph, not vendored.
* **Implemented (Semantic3D / Toronto-3D configuration):** fc0 (d_in → 8), 5 dilated residual blocks d_out = [16, 64, 128, 256, 512], Local Spatial Encoding (10-d: distance, relative, centre, neighbour coordinates), two LocSE + Attentive Pooling units per block, shortcut MLP, random sampling ratios [4, 4, 4, 4, 2] with neighbour max-pooling, decoder_0 + nearest-neighbour upsampling with skip concatenation (1×1 conv ≡ 1×1 transposed conv), head 64 → 32 → dropout 0.5 → classes, k = 16, 65,536 points per patch, batch 4, Adam 1e-2 ×0.95/epoch, 500 steps/epoch.
* **Differences & reasons:** XYZ-only input (d_in = 3; the Toronto-3D reference used XYZ+RGB); BN momentum 0.01 ≡ TF decay 0.99; weighted CE uses 1/√frequency (common protocol) instead of 1/(frequency + 0.02); patch centres drawn uniformly instead of the "possibility" scheme; inference by deterministic coverage instead of possibility-based voting.
* **Reusable features:** `forward(batch, return_features=True)` returns the 32-d per-point decoder feature and the encoder pyramid (candidate structural backbone for UGL-Net; not used yet).
* **Note:** the 5-layer configuration has ≈5 M parameters; the 1.24 M figure in the paper refers to the 4-layer SemanticKITTI configuration.

---

## Licences and attribution
Reference repositories are credited above; no source files were copied verbatim. RandLA-Net's official code is CC BY-NC-SA 4.0 — this port is for non-commercial academic research. Published scores of the original papers must be reported separately from our adapted-baseline scores, and local held-out scores (L002, Lille2) must not be presented as official benchmark results.
