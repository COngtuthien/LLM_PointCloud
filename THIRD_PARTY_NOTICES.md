# Third-party notices

This repository contains approximate re-implementations of four published point-cloud segmentation networks.
The implementations were written for this project in PyTorch, following the reference implementations listed below.
Each upstream licence applies to the parts of the corresponding file that are derived from it.

**Project licence.** No licence has yet been selected for the project's own original code. Until one is added, the
third-party terms below apply to the files they cover, and all other rights are reserved by the repository author.

## Code

| File | Upstream reference | Upstream licence | Copyright notice | Licence text |
|---|---|---|---|---|
| `src/models/pointnet2_msg.py` | [yanx27/Pointnet_Pointnet2_pytorch](https://github.com/yanx27/Pointnet_Pointnet2_pytorch): `models/pointnet2_sem_seg_msg.py`, `models/pointnet2_utils.py` | MIT | Copyright (c) 2019 benny | [`licenses/LICENSE-Pointnet_Pointnet2_pytorch-MIT.txt`](licenses/LICENSE-Pointnet_Pointnet2_pytorch-MIT.txt) |
| `src/models/dgcnn.py` | [WangYueFt/dgcnn](https://github.com/WangYueFt/dgcnn): `pytorch/model.py` (DGCNN_semseg) | MIT | Copyright (c) Massachusetts Institute of Technology and its affiliates. | [`licenses/LICENSE-dgcnn-MIT.txt`](licenses/LICENSE-dgcnn-MIT.txt) |
| `src/models/kpconv.py` | [HuguesTHOMAS/KPConv-PyTorch](https://github.com/HuguesTHOMAS/KPConv-PyTorch): `models/blocks.py`, `models/architectures.py`, `kernels/kernel_points.py` | MIT | Copyright (c) 2019 HuguesTHOMAS | [`licenses/LICENSE-KPConv-PyTorch-MIT.txt`](licenses/LICENSE-KPConv-PyTorch-MIT.txt) |
| `src/stage09/models/ptv3.py`, `src/stage09/models/structure.py`, `src/stage09/models/serialization/` (Stage 09, local branch) | [Pointcept/Pointcept](https://github.com/Pointcept/Pointcept) @ `77f87abe`: `pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py`, `models/utils/structure.py`, `models/utils/serialization/` | MIT | Copyright (c) 2023 Pointcept | [`licenses/LICENSE-Pointcept-MIT.txt`](licenses/LICENSE-Pointcept-MIT.txt) |
| `src/stage09/models/litept.py` (Stage 09, local branch) | [prs-eth/LitePT](https://github.com/prs-eth/LitePT) @ `436d0480`: `litept/model.py`, `libs/pointrope/pointrope_torch.py` | MIT | Copyright (c) 2025 Photogrammetry and Remote Sensing Lab | [`licenses/LICENSE-LitePT-MIT.txt`](licenses/LICENSE-LitePT-MIT.txt) |
| `src/models/randlanet.py` | [QingyongHu/RandLA-Net](https://github.com/QingyongHu/RandLA-Net): `RandLANet.py` (TensorFlow), ported to PyTorch | CC BY-NC-SA 4.0 | © the RandLA-Net authors (Q. Hu et al.) | [`licenses/LICENSE-RandLA-Net-CC-BY-NC-SA-4.0.md`](licenses/LICENSE-RandLA-Net-CC-BY-NC-SA-4.0.md) |

- **Licence verification.** The upstream licences were checked through the GitHub licence API on 2026-12-12. Each licence text in `licenses/` was retrieved verbatim from its upstream repository.
- **RandLA-Net terms.** `src/models/randlanet.py` is an adaptation of CC BY-NC-SA 4.0 material.
  - Under the ShareAlike clause, it is distributed under CC BY-NC-SA 4.0.
  - It may be used for non-commercial purposes only.
  - Changes from the original: the TensorFlow model was ported to PyTorch, input is XYZ only, and BatchNorm momentum was converted (see the module docstring and `results/architecture_reproduction.md`).
- **Pointcept / LitePT (Stage 09).** Licence texts were copied verbatim from the read-only upstream clones used in Stage 09 (`third_party/stage09/`, pinned commits in `results/stage09/IMPLEMENTATION_REPORT.md`). The PointTransformerV3 repository (CC BY-NC 4.0) was inspected only; no code from it is included.
- **Other code.** No other third-party source files are included. Dependencies are installed from PyPI or the PyTorch index (`requirements.txt`) and are not vendored.

## Datasets (not redistributed)

This repository contains **no dataset files**: no raw points, no processed arrays and no predictions. Derived metrics and figures are published under the terms below.

| Dataset | Licence | Source | Use in this repository |
|---|---|---|---|
| Toronto-3D | CC BY-NC 4.0 | Geospatial Intelligence Lab, University of Waterloo, [WeikaiTan/Toronto-3D](https://github.com/WeikaiTan/Toronto-3D) | Aggregate metrics and derived visualisations, attributed, non-commercial. |
| Paris-Lille-3D (coarse 10-class benchmark) | CC BY-NC-ND 3.0 FR | MINES ParisTech, [npm3d.fr/paris-lille-3d](https://npm3d.fr/paris-lille-3d) | Aggregate metrics and charts only. |

**Paris-Lille-3D exclusions.** The licence's No-Derivatives clause means that figures rendering Paris-Lille-3D point geometry, and tables containing its point coordinates, are **not** included. The affected figure IDs are:

- A3, D3, D4 and D5 for Paris-Lille-3D;
- G1 for Paris-Lille-3D;
- RF5 for Paris-Lille-3D.

They are still listed in the figure manifests and can be regenerated locally from the licensed data.

**Citations.** Please cite the dataset papers listed in `README.md` when using either dataset.
