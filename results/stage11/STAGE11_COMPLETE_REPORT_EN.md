# Stage 11 - Extended evaluation, robustness and cross-backbone generalization of LG-CPAR

## Status

**STAGE11_PARTIAL_COMPLETE** (generated 2026-12-23T10:37:38+07:00).

| criterion | met |
|---|---|
| 11A latency (head, fixed-input, end-to-end warm + cold) completed and verified | yes |
| 36/36 baseline seed combinations valid (have 36) | yes |
| 36/36 primary LG-CPAR combinations valid (have 36) | yes |
| mandatory 11D corruption evaluations (72/72 conditions) | yes |
| historical artifacts unchanged | yes |
| mandatory tables generated | yes |
| independent verification passed (0 FAIL) | NO |


Neutral-prior controls evaluated: 36/36. Controller job counts: {'COMPLETED': 248, 'SKIPPED_VALID_EXISTING': 16} (REPORT itself is RUNNING while this report is written).

## Protocol

Frozen protocol: results/stage11/configs/STAGE11_PROTOCOL.json (sha256 recorded). XYZ-only; validation-only selection; held-out L002 / Lille2 were already inspected in Stages 08-10 (Stage 11 extends, not an untouched test); 0 online LLM calls; no new LLM priors (frozen Stage 07 banks); historical artifacts read-only (hash-verified).

## 11B - Multi-seed previous-work baselines (held-out, mean ± sample SD over seeds 42/123/2027, %)

| Method | Toronto mIoU | Toronto OA | Paris mIoU | Paris OA |
|---|---|---|---|---|
| PointNet++ MSG | 67.47 ± 0.90 | 94.63 ± 0.55 | 78.08 ± 1.21 | 98.33 ± 0.05 |
| DGCNN | 69.28 ± 0.23 | 94.69 ± 0.07 | 72.01 ± 0.56 | 98.00 ± 0.06 |
| RandLA-Net | 67.94 ± 0.44 | 95.08 ± 0.08 | 74.31 ± 1.79 | 98.20 ± 0.15 |
| KPConv | 67.95 ± 1.10 | 94.82 ± 0.34 | 70.26 ± 3.94 | 96.85 ± 0.95 |
| PTv3 | 72.55 ± 1.23 | 94.37 ± 0.78 | 80.88 ± 2.34 | 98.37 ± 0.37 |
| LitePT | 73.60 ± 1.23 | 92.95 ± 0.52 | 86.49 ± 0.06 | 98.86 ± 0.06 |


Validation counterpart:

| Method | Toronto mIoU | Toronto OA | Paris mIoU | Paris OA |
|---|---|---|---|---|
| PointNet++ MSG | 76.17 ± 0.87 | 94.41 ± 0.82 | 89.74 ± 0.17 | 98.69 ± 0.08 |
| DGCNN | 75.76 ± 0.20 | 94.80 ± 0.02 | 79.58 ± 0.51 | 97.89 ± 0.05 |
| RandLA-Net | 73.22 ± 1.79 | 94.54 ± 0.45 | 85.40 ± 1.08 | 98.47 ± 0.08 |
| KPConv | 74.50 ± 1.58 | 94.73 ± 0.21 | 82.78 ± 3.78 | 97.13 ± 0.69 |
| PTv3 | 78.42 ± 1.51 | 93.79 ± 1.03 | 91.36 ± 1.39 | 98.94 ± 0.20 |
| LitePT | 79.71 ± 0.30 | 92.81 ± 0.52 | 93.54 ± 0.28 | 99.11 ± 0.09 |


![Fig11B_01_mIoU_mean_std](figures/Fig11B_01_mIoU_mean_std.png)

![Fig11B_04_seed_variability](figures/Fig11B_04_seed_variability.png)

![Fig11B_03_training_curves](figures/Fig11B_03_training_curves.png)

## 11C - Cross-backbone LG-CPAR (held-out; Delta = mean ± SD of per-seed paired differences, pp)

| Backbone | Toronto Original | Toronto +LG-CPAR | Toronto Delta | Paris Original | Paris +LG-CPAR | Paris Delta |
|---|---|---|---|---|---|---|
| PointNet++ MSG | 68.35 ± 0.62 | 69.36 ± 0.66 | 1.00 ± 0.21 | 80.25 ± 0.59 | 82.50 ± 0.86 | 2.25 ± 0.85 |
| DGCNN | 69.28 ± 0.23 | 70.39 ± 0.51 | 1.11 ± 0.29 | 72.01 ± 0.56 | 75.53 ± 0.24 | 3.53 ± 0.76 |
| RandLA-Net | 67.94 ± 0.44 | 68.22 ± 0.44 | 0.29 ± 0.35 | 74.31 ± 1.79 | 75.25 ± 1.61 | 0.94 ± 0.37 |
| KPConv | 67.95 ± 1.10 | 69.48 ± 1.48 | 1.53 ± 0.39 | 70.26 ± 3.94 | 73.85 ± 4.86 | 3.59 ± 0.99 |
| PTv3 | 72.55 ± 1.23 | 73.20 ± 0.92 | 0.65 ± 0.36 | 80.88 ± 2.34 | 83.23 ± 2.62 | 2.35 ± 0.51 |
| LitePT | 73.60 ± 1.23 | 73.87 ± 1.16 | 0.27 ± 0.07 | 86.49 ± 0.06 | 88.00 ± 0.76 | 1.51 ± 0.82 |


Validation counterpart:

| Backbone | Toronto Original | Toronto +LG-CPAR | Toronto Delta | Paris Original | Paris +LG-CPAR | Paris Delta |
|---|---|---|---|---|---|---|
| PointNet++ MSG | 76.09 ± 1.03 | 76.71 ± 1.40 | 0.63 ± 0.54 | 90.52 ± 0.07 | 91.62 ± 0.39 | 1.09 ± 0.35 |
| DGCNN | 75.76 ± 0.20 | 76.69 ± 0.13 | 0.93 ± 0.08 | 79.58 ± 0.51 | 81.53 ± 1.23 | 1.95 ± 0.74 |
| RandLA-Net | 73.22 ± 1.79 | 73.42 ± 1.85 | 0.20 ± 0.18 | 85.40 ± 1.08 | 86.62 ± 1.63 | 1.23 ± 0.56 |
| KPConv | 74.50 ± 1.59 | 75.14 ± 1.51 | 0.64 ± 0.09 | 82.78 ± 3.77 | 84.81 ± 3.80 | 2.03 ± 0.12 |
| PTv3 | 78.42 ± 1.51 | 78.90 ± 1.15 | 0.49 ± 0.40 | 91.36 ± 1.39 | 92.53 ± 1.63 | 1.18 ± 0.27 |
| LitePT | 79.71 ± 0.30 | 79.91 ± 0.22 | 0.20 ± 0.24 | 93.54 ± 0.28 | 94.15 ± 0.40 | 0.61 ± 0.16 |


| backbone | dataset | split | n_pairs | LG_delta_mean | NEUTRAL_delta_mean | LG_minus_NEUTRAL_mean | LG_minus_NEUTRAL_sd |
|---|---|---|---|---|---|---|---|
| PointNet++ MSG | Toronto-3D | validation | 3 | 0.63 | 0.60 | 0.03 | 0.05 |
| PointNet++ MSG | Toronto-3D | heldout | 3 | 1.00 | 1.04 | -0.04 | 0.08 |
| PointNet++ MSG | Paris-Lille-3D | validation | 3 | 1.09 | 1.12 | -0.03 | 0.04 |
| PointNet++ MSG | Paris-Lille-3D | heldout | 3 | 2.25 | 2.27 | -0.03 | 0.36 |
| DGCNN | Toronto-3D | validation | 3 | 0.93 | 0.95 | -0.02 | 0.08 |
| DGCNN | Toronto-3D | heldout | 3 | 1.11 | 1.24 | -0.13 | 0.17 |
| DGCNN | Paris-Lille-3D | validation | 3 | 1.95 | 2.09 | -0.13 | 0.35 |
| DGCNN | Paris-Lille-3D | heldout | 3 | 3.53 | 3.80 | -0.27 | 0.27 |
| RandLA-Net | Toronto-3D | validation | 3 | 0.20 | 0.14 | 0.06 | 0.02 |
| RandLA-Net | Toronto-3D | heldout | 3 | 0.29 | 0.05 | 0.24 | 0.09 |
| RandLA-Net | Paris-Lille-3D | validation | 3 | 1.23 | 1.20 | 0.02 | 0.15 |
| RandLA-Net | Paris-Lille-3D | heldout | 3 | 0.94 | 0.97 | -0.03 | 0.39 |
| KPConv | Toronto-3D | validation | 3 | 0.64 | 0.59 | 0.06 | 0.07 |
| KPConv | Toronto-3D | heldout | 3 | 1.53 | 1.40 | 0.13 | 0.07 |
| KPConv | Paris-Lille-3D | validation | 3 | 2.03 | 2.12 | -0.09 | 0.08 |
| KPConv | Paris-Lille-3D | heldout | 3 | 3.59 | 3.26 | 0.34 | 0.17 |
| PTv3 | Toronto-3D | validation | 3 | 0.49 | 0.45 | 0.04 | 0.06 |
| PTv3 | Toronto-3D | heldout | 3 | 0.65 | 0.54 | 0.12 | 0.13 |
| PTv3 | Paris-Lille-3D | validation | 3 | 1.18 | 1.11 | 0.07 | 0.17 |
| PTv3 | Paris-Lille-3D | heldout | 3 | 2.35 | 2.38 | -0.02 | 0.18 |
| LitePT | Toronto-3D | validation | 3 | 0.20 | 0.12 | 0.08 | 0.08 |
| LitePT | Toronto-3D | heldout | 3 | 0.27 | 0.34 | -0.07 | 0.17 |
| LitePT | Paris-Lille-3D | validation | 3 | 0.61 | 0.64 | -0.03 | 0.21 |
| LitePT | Paris-Lille-3D | heldout | 3 | 1.51 | 1.51 | -0.00 | 0.23 |


| backbone | feature_layer | native_dim | adapter | adapter_parameters | alignment | inference_protocol | feature_storage |
|---|---|---|---|---|---|---|---|
| PointNet++ MSG | fp1 output (input of the segmentation head) | 128 | identity | 0 | per-voxel; same coverage/R2 protocol and accumulation as the logits; features and logits from one pass (classifier-on-tap unit test). Top-1 agreement with BASE: see audits/VERIFICATION.json (PointNet++ seeds 123/2027: multipass_r2 cache vs single-pass BASE differ by design; KPConv/RandLA-Net <= 0.006 % numerical) | multipass_r2 (Stage 03) | float16 cache (as Stage 05) |
| DGCNN | conv8 output (256-D, before dropout + conv9 classifier) | 256 | Linear(256->128) after training-split z-score | 32896 | per-voxel; same coverage/R2 protocol and accumulation as the logits; features and logits from one pass (classifier-on-tap unit test). Top-1 agreement with BASE: see audits/VERIFICATION.json (PointNet++ seeds 123/2027: multipass_r2 cache vs single-pass BASE differ by design; KPConv/RandLA-Net <= 0.006 % numerical) | native coverage inference (Stage 08/10 BASE) | float16 cache (as Stage 05) |
| RandLA-Net | head[1] output (32-D 'feat32', before dropout + classifier) | 32 | Linear(32->128) after training-split z-score | 4224 | per-voxel; same coverage/R2 protocol and accumulation as the logits; features and logits from one pass (classifier-on-tap unit test). Top-1 agreement with BASE: see audits/VERIFICATION.json (PointNet++ seeds 123/2027: multipass_r2 cache vs single-pass BASE differ by design; KPConv/RandLA-Net <= 0.006 % numerical) | native coverage inference (Stage 08/10 BASE) | float16 cache (as Stage 05) |
| KPConv | head[0] output (128-D Unary, before the head_softmax Unary) | 128 | identity | 0 | per-voxel; same coverage/R2 protocol and accumulation as the logits; features and logits from one pass (classifier-on-tap unit test). Top-1 agreement with BASE: see audits/VERIFICATION.json (PointNet++ seeds 123/2027: multipass_r2 cache vs single-pass BASE differ by design; KPConv/RandLA-Net <= 0.006 % numerical) | native coverage inference (Stage 08/10 BASE) | float16 cache (as Stage 05) |
| PTv3 | backbone point.feat (64-D decoder output, input of seg_head) | 64 | Linear(64->128) after training-split z-score | 8320 | per-voxel; same coverage/R2 protocol and accumulation as the logits; features and logits from one pass (classifier-on-tap unit test). Top-1 agreement with BASE: see audits/VERIFICATION.json (PointNet++ seeds 123/2027: multipass_r2 cache vs single-pass BASE differ by design; KPConv/RandLA-Net <= 0.006 % numerical) | native coverage inference (Stage 08/10 BASE) | float16 cache (as Stage 05) |
| LitePT | backbone point.feat (72-D decoder output, input of seg_head) | 72 | Linear(72->128) after training-split z-score | 9344 | per-voxel; same coverage/R2 protocol and accumulation as the logits; features and logits from one pass (classifier-on-tap unit test). Top-1 agreement with BASE: see audits/VERIFICATION.json (PointNet++ seeds 123/2027: multipass_r2 cache vs single-pass BASE differ by design; KPConv/RandLA-Net <= 0.006 % numerical) | native coverage inference (Stage 08/10 BASE) | float16 cache (as Stage 05) |


![Fig11C_02_cross_backbone_delta_mIoU](figures/Fig11C_02_cross_backbone_delta_mIoU.png)

![Fig11C_01_cross_backbone_mIoU](figures/Fig11C_01_cross_backbone_mIoU.png)

![Fig11C_04_top2_correctability](figures/Fig11C_04_top2_correctability.png)

![Fig11C_03_accuracy_efficiency_tradeoff](figures/Fig11C_03_accuracy_efficiency_tradeoff.png)

## 11D - Corruption robustness (PointNet++ seed-42 family; custom corruptions, not Robo3D)

| dataset | kind | method | mean corrupted mIoU % | worst-severity mIoU % | mean degradation pp | mean retention % | LG/x - E0 pp |
|---|---|---|---|---|---|---|---|
| Toronto-3D | noise | E0 | 52.95 | 35.42 | 15.09 | 77.82 | +0.00 |
| Toronto-3D | noise | E1 | 54.05 | 36.60 | 15.03 | 78.25 | +1.10 |
| Toronto-3D | noise | E2 | 53.57 | 35.95 | 15.59 | 77.46 | +0.62 |
| Toronto-3D | noise | E3_CPAR | 53.33 | 35.79 | 15.91 | 77.02 | +0.38 |
| Toronto-3D | noise | LG_CPAR | 53.46 | 35.95 | 15.81 | 77.18 | +0.50 |
| Toronto-3D | dropout | E0 | 66.77 | 65.27 | 1.28 | 98.12 | +0.00 |
| Toronto-3D | dropout | E1 | 67.89 | 66.36 | 1.19 | 98.27 | +1.12 |
| Toronto-3D | dropout | E2 | 67.42 | 65.72 | 1.74 | 97.49 | +0.66 |
| Toronto-3D | dropout | E3_CPAR | 67.49 | 65.74 | 1.76 | 97.46 | +0.72 |
| Toronto-3D | dropout | LG_CPAR | 67.52 | 65.72 | 1.75 | 97.48 | +0.75 |
| Toronto-3D | density | E0 | 64.67 | 60.77 | 3.40 | 95.00 | +0.00 |
| Toronto-3D | density | E1 | 65.97 | 62.49 | 3.13 | 95.46 | +1.30 |
| Toronto-3D | density | E2 | 65.35 | 61.38 | 3.83 | 94.46 | +0.67 |
| Toronto-3D | density | E3_CPAR | 65.36 | 61.40 | 3.89 | 94.38 | +0.68 |
| Toronto-3D | density | LG_CPAR | 65.39 | 61.45 | 3.89 | 94.39 | +0.72 |
| Toronto-3D | occlusion | E0 | 67.75 | 67.37 | 0.02 | 99.97 | +0.00 |
| Toronto-3D | occlusion | E1 | 68.65 | 68.20 | -0.07 | 100.10 | +0.89 |
| Toronto-3D | occlusion | E2 | 68.71 | 68.30 | 0.07 | 99.90 | +0.95 |
| Toronto-3D | occlusion | E3_CPAR | 68.73 | 68.30 | 0.15 | 99.79 | +0.98 |
| Toronto-3D | occlusion | LG_CPAR | 68.80 | 68.38 | 0.13 | 99.81 | +1.04 |
| Paris-Lille-3D | noise | E0 | 62.45 | 40.00 | 17.59 | 78.03 | +0.00 |
| Paris-Lille-3D | noise | E1 | 61.47 | 38.62 | 19.71 | 75.72 | -0.98 |
| Paris-Lille-3D | noise | E2 | 61.67 | 39.11 | 19.55 | 75.93 | -0.78 |
| Paris-Lille-3D | noise | E3_CPAR | 61.90 | 39.45 | 19.38 | 76.16 | -0.55 |
| Paris-Lille-3D | noise | LG_CPAR | 61.89 | 39.16 | 19.62 | 75.93 | -0.56 |
| Paris-Lille-3D | dropout | E0 | 80.83 | 81.16 | -0.78 | 100.97 | +0.00 |
| Paris-Lille-3D | dropout | E1 | 81.67 | 82.11 | -0.49 | 100.60 | +0.84 |
| Paris-Lille-3D | dropout | E2 | 81.74 | 82.10 | -0.51 | 100.63 | +0.91 |
| Paris-Lille-3D | dropout | E3_CPAR | 81.78 | 82.16 | -0.50 | 100.62 | +0.95 |
| Paris-Lille-3D | dropout | LG_CPAR | 81.97 | 82.20 | -0.45 | 100.55 | +1.14 |
| Paris-Lille-3D | density | E0 | 78.66 | 77.47 | 1.01 | 98.70 | +0.00 |
| Paris-Lille-3D | density | E1 | 79.66 | 78.33 | 1.20 | 98.48 | +0.99 |
| Paris-Lille-3D | density | E2 | 79.78 | 78.56 | 1.08 | 98.63 | +1.12 |
| Paris-Lille-3D | density | E3_CPAR | 79.96 | 78.94 | 0.99 | 98.74 | +1.30 |
| Paris-Lille-3D | density | LG_CPAR | 79.91 | 78.55 | 1.27 | 98.40 | +1.25 |
| Paris-Lille-3D | occlusion | E0 | 79.95 | 79.31 | 0.57 | 99.28 | +0.00 |
| Paris-Lille-3D | occlusion | E1 | 80.93 | 80.10 | 1.03 | 98.74 | +0.97 |
| Paris-Lille-3D | occlusion | E2 | 80.94 | 80.35 | 0.92 | 98.88 | +0.99 |
| Paris-Lille-3D | occlusion | E3_CPAR | 80.81 | 79.85 | 1.14 | 98.60 | +0.86 |
| Paris-Lille-3D | occlusion | LG_CPAR | 81.16 | 80.55 | 0.95 | 98.84 | +1.21 |


![Fig11D_05_robustness_summary](figures/Fig11D_05_robustness_summary.png)

![Fig11D_01_noise_robustness](figures/Fig11D_01_noise_robustness.png)

![Fig11D_02_dropout_robustness](figures/Fig11D_02_dropout_robustness.png)

![Fig11D_03_density_robustness](figures/Fig11D_03_density_robustness.png)

![Fig11D_04_occlusion_robustness](figures/Fig11D_04_occlusion_robustness.png)

## 11A - Latency (RTX 3090, bf16; contention recorded per row)

| dataset | method | candidates | mean_ms | std_ms | p50_ms | p95_ms | throughput_points_per_s | contention_foreign_apps |
|---|---|---|---|---|---|---|---|---|
| Toronto3D | E1 | 1024 | 0.28927999913692476 | 0.012075883725658544 | 0.28467200696468353 | 0.31523839980363844 | 3539823.019410722 | 0 |
| Toronto3D | E1 | 4096 | 0.3211878389120102 | 0.009047529962624284 | 0.32051199674606323 | 0.33587199449539185 | 12752662.16141547 | 0 |
| Toronto3D | E1 | 16384 | 0.8835686421394349 | 0.011223095631792487 | 0.8837119936943054 | 0.9039359956979751 | 18542984.91210427 | 0 |
| Toronto3D | E1 | 65536 | 3.0724300861358644 | 0.009414925286653815 | 3.0709760189056396 | 3.088947117328644 | 21330347.042143226 | 0 |
| Toronto3D | E2 | 1024 | 0.2893823999166489 | 0.013983872562724303 | 0.28620800375938416 | 0.31375360190868373 | 3538570.418570528 | 0 |
| Toronto3D | E2 | 4096 | 0.31784959852695466 | 0.011161895127866766 | 0.31590399146080017 | 0.3361791938543319 | 12886597.997866107 | 0 |
| Toronto3D | E2 | 16384 | 0.8726323199272156 | 0.012780866678898488 | 0.8729600012302399 | 0.8953855901956558 | 18775376.0958184 | 0 |
| Toronto3D | E2 | 65536 | 2.9699686479568483 | 0.014141760679410127 | 2.9706239700317383 | 2.993151903152466 | 22066226.202449866 | 0 |
| Toronto3D | E3_CPAR | 1024 | 0.4436582404375076 | 0.012296374961683607 | 0.4423680007457733 | 0.46807040125131605 | 2308082.9040619107 | 0 |
| Toronto3D | E3_CPAR | 4096 | 0.4591001600027084 | 0.018175504342021174 | 0.4556800127029419 | 0.4882943898439407 | 8921800.419271985 | 0 |
| Toronto3D | E3_CPAR | 16384 | 0.9792512083053588 | 0.018084202013333276 | 0.9728000164031982 | 1.0092032551765442 | 16731151.17044716 | 0 |
| Toronto3D | E3_CPAR | 65536 | 3.260375027656555 | 0.014214522048434665 | 3.257856011390686 | 3.2820223569869995 | 20100755.11071038 | 0 |
| Toronto3D | LG_CPAR | 1024 | 0.446218239068985 | 0.015248222360353145 | 0.4408319890499115 | 0.47672319412231445 | 2294841.201777255 | 0 |
| Toronto3D | LG_CPAR | 4096 | 0.45578239917755126 | 0.011269223834453515 | 0.4546560049057007 | 0.47626240402460096 | 8986744.568002487 | 0 |
| Toronto3D | LG_CPAR | 16384 | 0.9840640008449555 | 0.01888049255078719 | 0.9763839840888977 | 1.0186240077018738 | 16649323.606932135 | 0 |
| Toronto3D | LG_CPAR | 65536 | 3.2676659059524535 | 0.021602647683881177 | 3.2614400386810303 | 3.302451181411743 | 20055905.923741516 | 0 |
| ParisLille3D | E1 | 1024 | 0.29229056000709536 | 0.020687053700893656 | 0.2872319966554642 | 0.31800320744514465 | 3503363.2286145077 | 0 |
| ParisLille3D | E1 | 4096 | 0.2985574394464493 | 0.005906612550961238 | 0.2969599962234497 | 0.3079680040478706 | 13719303.084841328 | 0 |
| ParisLille3D | E1 | 16384 | 0.8734720051288605 | 0.0034369285476201885 | 0.8724480271339417 | 0.8760831952095032 | 18757326.97075154 | 0 |
| ParisLille3D | E1 | 65536 | 3.0316543912887575 | 0.04227984575453829 | 3.0090240240097046 | 3.0931455492973328 | 21617239.810815185 | 0 |
| ParisLille3D | E2 | 1024 | 0.2884403192996979 | 0.011661529529878464 | 0.28518399596214294 | 0.3123199939727783 | 3550127.8132202947 | 0 |
| ParisLille3D | E2 | 4096 | 0.29880320191383364 | 0.009529930185728244 | 0.2979840040206909 | 0.3161600068211555 | 13708019.103427045 | 0 |
| ParisLille3D | E2 | 16384 | 0.8710963141918182 | 0.011543488900718565 | 0.8724480271339417 | 0.8914431929588318 | 18808482.75107291 | 0 |
| ParisLille3D | E2 | 65536 | 2.975150074958801 | 0.011474068022896583 | 2.9752320051193237 | 2.995763123035431 | 22027796.3628129 | 0 |
| ParisLille3D | E3_CPAR | 1024 | 0.44906496107578275 | 0.023297775490128587 | 0.4403199851512909 | 0.48675840497016903 | 2280293.69636611 | 0 |
| ParisLille3D | E3_CPAR | 4096 | 0.4470579212903976 | 0.00954359298469828 | 0.44646400213241577 | 0.4618239998817444 | 9162123.75384652 | 0 |
| ParisLille3D | E3_CPAR | 16384 | 0.9939558398723602 | 0.021794716984555932 | 0.986624002456665 | 1.0255871951580047 | 16483629.697375657 | 0 |
| ParisLille3D | E3_CPAR | 65536 | 3.2814284992218017 | 0.01812321158563219 | 3.2896000146865845 | 3.3004544973373413 | 19971789.7298515 | 0 |
| ParisLille3D | LG_CPAR | 1024 | 0.45148160099983214 | 0.019596009724503986 | 0.45055998861789703 | 0.4863488048315048 | 2268087.996791658 | 0 |
| ParisLille3D | LG_CPAR | 4096 | 0.47325184106826784 | 0.019469037868908207 | 0.4679679870605469 | 0.510822382569313 | 8655011.231977735 | 0 |
| ParisLille3D | LG_CPAR | 16384 | 1.0102579200267792 | 0.020330122497051455 | 1.0147839784622192 | 1.0404351890087127 | 16217640.73828365 | 0 |
| ParisLille3D | LG_CPAR | 65536 | 3.290787854194641 | 0.030460187220332138 | 3.2855039834976196 | 3.3490431904792786 | 19914987.80951916 | 0 |


| dataset | method | target_block_voxels | input_voxels_with_support | mean_ms | std_ms | p95_ms | contention_foreign_apps |
|---|---|---|---|---|---|---|---|
| Toronto3D | E0 | 4096 | 196444 | 1359.7253811409853 | 1.7773103610846406 | 1362.321076740045 | 0 |
| Toronto3D | E1 | 4096 | 196444 | 3182.3952390967556 | 13.635576807924108 | 3202.2452785022324 | 0 |
| Toronto3D | E3_CPAR | 4096 | 196444 | 2998.5019717908776 | 7.329315695012836 | 3013.155551647651 | 0 |
| Toronto3D | LG_CPAR | 4096 | 196444 | 2999.9414721309827 | 8.788583312773618 | 3016.7242299387 | 0 |
| Toronto3D | E0 | 16384 | 241719 | 1468.5345000665013 | 2.9235688904560937 | 1472.1495824691374 | 0 |
| Toronto3D | E1 | 16384 | 241719 | 3682.191464107018 | 10.232409866910222 | 3700.857600188465 | 0 |
| Toronto3D | E3_CPAR | 16384 | 241719 | 3469.6906704358603 | 10.255545883684233 | 3485.709404127556 | 0 |
| Toronto3D | LG_CPAR | 16384 | 241719 | 3473.039841861464 | 14.231173872433033 | 3497.304141439963 | 0 |
| Toronto3D | E0 | 65536 | 287664 | 1694.0139400966775 | 3.598770044657824 | 1699.9080592824612 | 0 |
| Toronto3D | E1 | 65536 | 287664 | 4318.974818770464 | 22.962984286112906 | 4354.934931223397 | 0 |
| Toronto3D | E3_CPAR | 65536 | 287664 | 4085.837466805242 | 11.259386612551673 | 4101.405477549997 | 0 |
| Toronto3D | LG_CPAR | 65536 | 287664 | 4090.386688003006 | 23.973814795431924 | 4122.182276184321 | 0 |
| ParisLille3D | E0 | 4096 | 228786 | 1540.320909471484 | 3.003136644948906 | 1545.2826896886108 | 0 |
| ParisLille3D | E1 | 4096 | 228786 | 3729.23784343487 | 14.280756643544493 | 3749.4534803263377 | 0 |
| ParisLille3D | E3_CPAR | 4096 | 228786 | 3447.3146651658076 | 14.146234044359064 | 3468.3015660528326 | 0 |
| ParisLille3D | LG_CPAR | 4096 | 228786 | 3447.5066150946077 | 11.040678633762377 | 3462.9107538814424 | 0 |
| ParisLille3D | E0 | 16384 | 390987 | 2582.7117402339354 | 4.657850663061441 | 2588.8932061905507 | 0 |
| ParisLille3D | E1 | 16384 | 390987 | 6284.609383565839 | 22.9833434873372 | 6319.49723775615 | 0 |
| ParisLille3D | E3_CPAR | 16384 | 390987 | 5820.979950697317 | 12.958551858626697 | 5843.940059753368 | 0 |
| ParisLille3D | LG_CPAR | 16384 | 390987 | 5827.527762838872 | 18.681165046655334 | 5854.539036631468 | 0 |
| ParisLille3D | E0 | 65536 | 378123 | 2425.3837936247387 | 5.7814599671982005 | 2432.2154652763857 | 0 |
| ParisLille3D | E1 | 65536 | 378123 | 6004.024992438887 | 22.26064209202086 | 6040.206404708442 | 0 |
| ParisLille3D | E3_CPAR | 65536 | 378123 | 5606.086647200088 | 21.29364416335833 | 5643.7934266839875 | 0 |
| ParisLille3D | LG_CPAR | 65536 | 378123 | 5612.237873066139 | 23.7030786488509 | 5662.287850343273 | 0 |


| dataset | method | context_scope | mode | n_runs | total_s_mean | total_s_sd | p95_s | raw_points_per_s | peak_gpu_GB_max | contention_foreign_apps_max | online_llm_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E1 | all | warm | 5 | 64.94158269379986 | 0.12761469792686297 | 65.09957127621165 | 158354.62539445964 | 6.300137996673584 | 0 | 0 |
| Toronto-3D | E0 | all | warm | 5 | 26.251506933209022 | 0.06839871359942701 | 26.324449527007527 | 391741.32083787746 | 4.267875671386719 | 0 | 0 |
| Toronto-3D | LG_CPAR | gated | warm | 5 | 29.320496310200543 | 0.0706326883901337 | 29.39916911020409 | 350737.5827203268 | 4.267875671386719 | 0 | 0 |
| Toronto-3D | LG_CPAR | all | warm | 5 | 61.52634065977763 | 0.20496911006199744 | 61.758560293354094 | 167144.67152965194 | 4.267875671386719 | 0 | 0 |
| Toronto-3D | E3_CPAR | all | warm | 5 | 61.576913261017765 | 0.2565330347681109 | 61.79909584001871 | 167007.39701595795 | 4.267875671386719 | 0 | 0 |
| Paris-Lille-3D | E1 | all | warm | 5 | 86.55467005259125 | 0.2891333392252938 | 86.7929207279929 | 247270.55151380892 | 6.82467794418335 | 0 | 0 |
| Paris-Lille-3D | E0 | all | warm | 5 | 34.36908062539296 | 0.027687980865153675 | 34.400627856818026 | 622723.1165499148 | 5.58013916015625 | 0 | 0 |
| Paris-Lille-3D | LG_CPAR | gated | warm | 5 | 37.854219687799926 | 0.2965793532781615 | 38.256830263033045 | 565390.6268974766 | 5.58013916015625 | 0 | 0 |
| Paris-Lille-3D | LG_CPAR | all | warm | 5 | 80.35872670538956 | 0.042220096489970334 | 80.40495662038447 | 266335.9895990558 | 5.58013916015625 | 0 | 0 |
| Paris-Lille-3D | E3_CPAR | all | warm | 5 | 80.3947987781954 | 0.06864108513277281 | 80.48003187816357 | 266216.48819655663 | 5.58013916015625 | 0 | 0 |
| Toronto-3D | E1 | all | cold | 3 | 66.94497429199207 | 0.1467554886493775 | 67.08604285736219 | 153615.71363289244 | 6.298892974853516 | 0 | 0 |
| Toronto-3D | E0 | all | cold | 3 | 28.610971777001396 | 0.08217279711667544 | 28.669631818903145 | 359435.53683368827 | 4.266364574432373 | 0 | 0 |
| Toronto-3D | LG_CPAR | gated | cold | 3 | 31.30948408698896 | 0.024587799475256578 | 31.33371643119026 | 328456.3862958559 | 4.266782760620117 | 0 | 0 |
| Toronto-3D | LG_CPAR | all | cold | 3 | 63.36637193897817 | 0.34707092349014984 | 63.612162822496614 | 162291.12832755048 | 4.266782760620117 | 0 | 0 |
| Toronto-3D | E3_CPAR | all | cold | 3 | 63.43124049131681 | 0.33318596724506366 | 63.659744592994684 | 162125.15978475564 | 4.266782760620117 | 0 | 0 |
| Paris-Lille-3D | E1 | all | cold | 3 | 89.12376904933869 | 0.3911658037274949 | 89.47067564690369 | 240142.68279151968 | 6.82342529296875 | 0 | 0 |
| Paris-Lille-3D | E0 | all | cold | 3 | 37.13622008068099 | 0.09458297411641856 | 37.22466921972809 | 576322.0099811389 | 5.579251766204834 | 0 | 0 |
| Paris-Lille-3D | LG_CPAR | gated | cold | 3 | 40.41062346298713 | 0.026657749459708613 | 40.434671634703406 | 529623.6277968562 | 5.579672813415527 | 0 | 0 |
| Paris-Lille-3D | LG_CPAR | all | cold | 3 | 82.38078364233176 | 0.4820131850988476 | 82.77385921628448 | 259798.70612692574 | 5.579672813415527 | 0 | 0 |
| Paris-Lille-3D | E3_CPAR | all | cold | 3 | 82.80930182134034 | 0.5320296858258027 | 83.33414856619201 | 258454.3104369526 | 5.579672813415527 | 0 | 0 |


![Fig11A_03_latency_scaling](figures/Fig11A_03_latency_scaling.png)

![Fig11A_01_latency_comparison](figures/Fig11A_01_latency_comparison.png)

![Fig11A_02_runtime_breakdown](figures/Fig11A_02_runtime_breakdown.png)

## 11E - Final consolidation status

Controller: 264/264 jobs in a valid terminal state ({'COMPLETED': 248, 'SKIPPED_VALID_EXISTING': 16}), 0 failed/blocked. Backbone training jobs: 24 new runs, 103.6 GPU-h; all job processes together 121.5 h; campaign wall time 129.4 h (2026-12-18T00:53:02+07:00 -> 2026-12-23T10:19:52+07:00).

Pre-declared completion status: **STAGE11_PARTIAL_COMPLETE**. The only unmet criterion is 'independent verification passed (0 FAIL)': 16 of 780 checks failed, all in the single check 'cached logits top-1 == BASE prediction'. 8 are the expected PointNet++ protocol difference (multipass_r2 matched reference vs single-pass BASE); 8 are numerical non-determinism of KPConv / RandLA-Net (at most 263 voxels). No experiment is affected; the status is reported as computed and is not overridden (audits/VERIFICATION_FAIL_ANALYSIS.md).

| backbone | dataset | seed | split | top1_agreement | mismatched_voxels_approx | classification |
|---|---|---|---|---|---|---|
| PointNet++ MSG | Toronto-3D | seed123 | validation | 0.9772126144455747 | 42784 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| PointNet++ MSG | Toronto-3D | seed123 | heldout | 0.9813327868459484 | 79430 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| PointNet++ MSG | Toronto-3D | seed2027 | validation | 0.9772749303606334 | 42667 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| PointNet++ MSG | Toronto-3D | seed2027 | heldout | 0.9812235050365988 | 79895 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| PointNet++ MSG | Paris-Lille-3D | seed123 | validation | 0.9894370929159536 | 48339 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| PointNet++ MSG | Paris-Lille-3D | seed123 | heldout | 0.9890678119469369 | 60770 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| PointNet++ MSG | Paris-Lille-3D | seed2027 | validation | 0.9881423779968826 | 54264 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| PointNet++ MSG | Paris-Lille-3D | seed2027 | heldout | 0.9885090596663245 | 63876 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| RandLA-Net | Toronto-3D | seed42 | validation | 0.9999989347706828 | 2 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |
| RandLA-Net | Toronto-3D | seed2027 | validation | 0.9999994673853414 | 1 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |
| KPConv | Toronto-3D | seed42 | validation | 0.9999659126618483 | 64 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |
| KPConv | Toronto-3D | seed123 | validation | 0.9999440754608449 | 105 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |
| KPConv | Toronto-3D | seed2027 | validation | 0.9999494016074311 | 95 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |
| KPConv | Paris-Lille-3D | seed42 | validation | 0.9999425299538033 | 263 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |
| KPConv | Paris-Lille-3D | seed123 | validation | 0.9999667853725402 | 152 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |
| KPConv | Paris-Lille-3D | seed2027 | validation | 0.9999626335441079 | 171 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |


## 11E.1 Previous-work comparison: six backbones x three seeds (mean ± sample SD, %)

Single-pass / native BASE inference of each original backbone (Stage 08/10 BASE procedure). Training and held-out inference times were measured on the shared GPU and are not runtime benchmarks. Per-class IoU: tables/T11B_05_per_class_stability.csv. Individual seeds: tables/T11B_02_individual_seed_results.csv.

| backbone | dataset | n_seeds | validation_mIoU | validation_OA | validation_mAcc | validation_macro_F1 | heldout_mIoU | heldout_OA | heldout_mAcc | heldout_macro_F1 | backbone_parameters | LG_CPAR_trainable_parameters | training_hours_mean_sd | best_epoch_per_seed | total_epochs_per_seed | peak_train_GPU_GB | heldout_BASE_inference_s (shared GPU, not a benchmark) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PointNet++ MSG | Toronto-3D | 3 | 76.17 ± 0.87 | 94.41 ± 0.82 | 82.09 ± 0.93 | 81.42 ± 0.78 | 67.47 ± 0.90 | 94.63 ± 0.55 | 75.61 ± 1.30 | 74.07 ± 0.91 | 1882336 | 110251 | 1.24 ± 0.34 | 60/42/31 | 80/62/51 | 1.48 ± 0.00 | 7.0 ± 1.7 |
| PointNet++ MSG | Paris-Lille-3D | 3 | 89.74 ± 0.17 | 98.69 ± 0.08 | 94.29 ± 0.22 | 94.34 ± 0.09 | 78.08 ± 1.21 | 98.33 ± 0.05 | 91.32 ± 0.56 | 86.08 ± 0.84 | 1882465 | 110539 | 1.87 ± 0.28 | 82/75/87 | 100/95/100 | 1.48 ± 0.00 | 8.0 ± 1.4 |
| DGCNN | Toronto-3D | 3 | 75.76 ± 0.20 | 94.80 ± 0.02 | 81.38 ± 0.06 | 81.06 ± 0.23 | 69.28 ± 0.23 | 94.69 ± 0.07 | 78.37 ± 0.61 | 75.95 ± 0.32 | 981504 | 143147 | 3.11 ± 0.45 | 115/89/98 | 117/100/118 | 5.38 ± 0.00 | 8.7 ± 1.8 |
| DGCNN | Paris-Lille-3D | 3 | 79.58 ± 0.51 | 97.89 ± 0.05 | 89.97 ± 0.29 | 87.75 ± 0.45 | 72.01 ± 0.56 | 98.00 ± 0.06 | 88.88 ± 0.79 | 81.83 ± 0.34 | 981760 | 143435 | 3.71 ± 1.10 | 100/93/99 | 100/113/100 | 5.38 ± 0.00 | 12.1 ± 3.5 |
| RandLA-Net | Toronto-3D | 3 | 73.22 ± 1.79 | 94.54 ± 0.45 | 79.39 ± 1.07 | 78.88 ± 1.26 | 67.94 ± 0.44 | 95.08 ± 0.08 | 74.55 ± 1.82 | 73.34 ± 0.68 | 4984040 | 114475 | 2.97 ± 0.83 | 40/46/33 | 60/66/53 | 4.86 ± 0.00 | 11.5 ± 1.1 |
| RandLA-Net | Paris-Lille-3D | 3 | 85.40 ± 1.08 | 98.47 ± 0.08 | 92.35 ± 0.71 | 91.58 ± 0.86 | 74.31 ± 1.79 | 98.20 ± 0.15 | 89.04 ± 1.99 | 83.08 ± 1.71 | 4984073 | 114763 | 4.80 ± 1.00 | 73/73/88 | 93/85/100 | 4.86 ± 0.00 | 14.4 ± 1.7 |
| KPConv | Toronto-3D | 3 | 74.50 ± 1.58 | 94.73 ± 0.21 | 80.00 ± 1.69 | 79.99 ± 1.03 | 67.95 ± 1.10 | 94.82 ± 0.34 | 75.45 ± 1.75 | 74.50 ± 0.73 | 18341585 | 110251 | 2.75 ± 1.01 | 46/59/88 | 66/79/100 | 6.13 ± 0.18 | 20.4 ± 2.5 |
| KPConv | Paris-Lille-3D | 3 | 82.78 ± 3.78 | 97.13 ± 0.69 | 89.97 ± 3.39 | 90.06 ± 2.47 | 70.26 ± 3.94 | 96.85 ± 0.95 | 84.48 ± 4.86 | 79.53 ± 2.89 | 18341714 | 110539 | 2.15 ± 0.95 | 45/85/32 | 65/100/52 | 3.83 ± 0.23 | 19.9 ± 3.5 |
| PTv3 | Toronto-3D | 3 | 78.42 ± 1.51 | 93.79 ± 1.03 | 84.17 ± 1.98 | 83.76 ± 1.85 | 72.55 ± 1.23 | 94.37 ± 0.78 | 79.52 ± 1.68 | 79.11 ± 1.70 | 46154792 | 118571 | 6.60 ± 3.56 | 92/81/37 | 100/100/57 | 9.78 ± 0.36 | 22.0 ± 11.3 |
| PTv3 | Paris-Lille-3D | 3 | 91.36 ± 1.39 | 98.94 ± 0.20 | 96.31 ± 0.57 | 95.33 ± 0.78 | 80.88 ± 2.34 | 98.37 ± 0.37 | 94.77 ± 0.84 | 87.93 ± 2.12 | 46154857 | 118859 | 4.89 ± 1.33 | 85/40/91 | 100/53/100 | 7.25 ± 0.22 | 22.1 ± 18.9 |
| LitePT | Toronto-3D | 3 | 79.71 ± 0.30 | 92.81 ± 0.52 | 85.75 ± 0.27 | 85.18 ± 0.32 | 73.60 ± 1.23 | 92.95 ± 0.52 | 80.82 ± 0.89 | 80.36 ± 1.26 | 12700016 | 119595 | 4.15 ± 1.84 | 66/65/57 | 86/85/77 | 13.26 ± 0.41 | 17.7 ± 16.1 |
| LitePT | Paris-Lille-3D | 3 | 93.54 ± 0.28 | 99.11 ± 0.09 | 96.55 ± 0.07 | 96.57 ± 0.15 | 86.49 ± 0.06 | 98.86 ± 0.06 | 94.49 ± 0.26 | 92.23 ± 0.02 | 12700089 | 119883 | 5.02 ± 5.08 | 82/81/75 | 100/100/95 | 8.04 ± 0.69 | 19.3 ± 18.7 |


Run audit (one row per trained backbone):

| backbone | dataset | seed | origin | final_epoch | best_epoch | stopping_reason | training_hours | BASE_validation | BASE_heldout | rows_in_T11B_02 | rows_in_T11C_04 | heads_evaluated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PointNet++ MSG | Toronto-3D | 42 | historical (Stage 01-03 / 09) | 80 | 60 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 80, best epoch 60, max 100] | 1.20197 | True | True | 1 | 1 | LG;NEUTRAL |
| PointNet++ MSG | Toronto-3D | 123 | Stage 11B (new) | 62 | 42 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 62, best epoch 42, max 100] | 1.6007 | True | True | 1 | 1 | LG;NEUTRAL |
| PointNet++ MSG | Toronto-3D | 2027 | Stage 11B (new) | 51 | 31 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 51, best epoch 31, max 100] | 0.919407 | True | True | 1 | 1 | LG;NEUTRAL |
| PointNet++ MSG | Paris-Lille-3D | 42 | historical (Stage 01-03 / 09) | 100 | 82 | max_epochs (100) [final epoch 100, best epoch 82, max 100] | 1.75436 | True | True | 1 | 1 | LG;NEUTRAL |
| PointNet++ MSG | Paris-Lille-3D | 123 | Stage 11B (new) | 95 | 75 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 95, best epoch 75, max 100] | 2.19362 | True | True | 1 | 1 | LG;NEUTRAL |
| PointNet++ MSG | Paris-Lille-3D | 2027 | Stage 11B (new) | 100 | 87 | max_epochs (100) [final epoch 100, best epoch 87, max 100] | 1.66578 | True | True | 1 | 1 | LG;NEUTRAL |
| DGCNN | Toronto-3D | 42 | historical (Stage 01-03 / 09) | 117 | 115 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 117, best epoch 115, max 200] | 2.68066 | True | True | 1 | 1 | LG;NEUTRAL |
| DGCNN | Toronto-3D | 123 | Stage 11B (new) | 100 | 89 | max_epochs (100) [final epoch 100, best epoch 89, max 100] | 3.57867 | True | True | 1 | 1 | LG;NEUTRAL |
| DGCNN | Toronto-3D | 2027 | Stage 11B (new) | 118 | 98 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 118, best epoch 98, max 200] | 3.07312 | True | True | 1 | 1 | LG;NEUTRAL |
| DGCNN | Paris-Lille-3D | 42 | historical (Stage 01-03 / 09) | 100 | 100 | max_epochs (100) [final epoch 100, best epoch 100, max 100] | 2.5644 | True | True | 1 | 1 | LG;NEUTRAL |
| DGCNN | Paris-Lille-3D | 123 | Stage 11B (new) | 113 | 93 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 113, best epoch 93, max 200] | 4.75744 | True | True | 1 | 1 | LG;NEUTRAL |
| DGCNN | Paris-Lille-3D | 2027 | Stage 11B (new) | 100 | 99 | max_epochs (100) [final epoch 100, best epoch 99, max 100] | 3.81441 | True | True | 1 | 1 | LG;NEUTRAL |
| RandLA-Net | Toronto-3D | 42 | historical (Stage 01-03 / 09) | 60 | 40 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 60, best epoch 40, max 100] | 2.16719 | True | True | 1 | 1 | LG;NEUTRAL |
| RandLA-Net | Toronto-3D | 123 | Stage 11B (new) | 66 | 46 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 66, best epoch 46, max 100] | 3.82836 | True | True | 1 | 1 | LG;NEUTRAL |
| RandLA-Net | Toronto-3D | 2027 | Stage 11B (new) | 53 | 33 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 53, best epoch 33, max 100] | 2.90233 | True | True | 1 | 1 | LG;NEUTRAL |
| RandLA-Net | Paris-Lille-3D | 42 | historical (Stage 01-03 / 09) | 93 | 73 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 93, best epoch 73, max 100] | 3.72097 | True | True | 1 | 1 | LG;NEUTRAL |
| RandLA-Net | Paris-Lille-3D | 123 | Stage 11B (new) | 85 | 73 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 85, best epoch 73, max 100] | 4.97344 | True | True | 1 | 1 | LG;NEUTRAL |
| RandLA-Net | Paris-Lille-3D | 2027 | Stage 11B (new) | 100 | 88 | max_epochs (100) [final epoch 100, best epoch 88, max 100] | 5.69848 | True | True | 1 | 1 | LG;NEUTRAL |
| KPConv | Toronto-3D | 42 | historical (Stage 01-03 / 09) | 66 | 46 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 66, best epoch 46, max 100] | 1.66332 | True | True | 1 | 1 | LG;NEUTRAL |
| KPConv | Toronto-3D | 123 | Stage 11B (new) | 79 | 59 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 79, best epoch 59, max 100] | 2.91411 | True | True | 1 | 1 | LG;NEUTRAL |
| KPConv | Toronto-3D | 2027 | Stage 11B (new) | 100 | 88 | max_epochs (100) [final epoch 100, best epoch 88, max 100] | 3.66529 | True | True | 1 | 1 | LG;NEUTRAL |
| KPConv | Paris-Lille-3D | 42 | historical (Stage 01-03 / 09) | 65 | 45 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 65, best epoch 45, max 100] | 1.49211 | True | True | 1 | 1 | LG;NEUTRAL |
| KPConv | Paris-Lille-3D | 123 | Stage 11B (new) | 100 | 85 | max_epochs (100) [final epoch 100, best epoch 85, max 100] | 3.24031 | True | True | 1 | 1 | LG;NEUTRAL |
| KPConv | Paris-Lille-3D | 2027 | Stage 11B (new) | 52 | 32 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 52, best epoch 32, max 100] | 1.71255 | True | True | 1 | 1 | LG;NEUTRAL |
| PTv3 | Toronto-3D | 42 | historical (Stage 01-03 / 09) | 100 | 92 | max_epochs (100) [final epoch 100, best epoch 92, max 100] | 3.43112 | True | True | 1 | 1 | LG;NEUTRAL |
| PTv3 | Toronto-3D | 123 | Stage 11B (new) | 100 | 81 | max_epochs (100) [final epoch 100, best epoch 81, max 100] | 10.4486 | True | True | 1 | 1 | LG;NEUTRAL |
| PTv3 | Toronto-3D | 2027 | Stage 11B (new) | 57 | 37 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 57, best epoch 37, max 100] | 5.92376 | True | True | 1 | 1 | LG;NEUTRAL |
| PTv3 | Paris-Lille-3D | 42 | historical (Stage 01-03 / 09) | 100 | 85 | max_epochs (100) [final epoch 100, best epoch 85, max 100] | 3.38236 | True | True | 1 | 1 | LG;NEUTRAL |
| PTv3 | Paris-Lille-3D | 123 | Stage 11B (new) | 53 | 40 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 53, best epoch 40, max 100] | 5.41478 | True | True | 1 | 1 | LG;NEUTRAL |
| PTv3 | Paris-Lille-3D | 2027 | Stage 11B (new) | 100 | 91 | max_epochs (100) [final epoch 100, best epoch 91, max 100] | 5.87673 | True | True | 1 | 1 | LG;NEUTRAL |
| LitePT | Toronto-3D | 42 | historical (Stage 01-03 / 09) | 86 | 66 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 86, best epoch 66, max 100] | 2.03171 | True | True | 1 | 1 | LG;NEUTRAL |
| LitePT | Toronto-3D | 123 | Stage 11B (new) | 85 | 65 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 85, best epoch 65, max 100] | 5.18869 | True | True | 1 | 1 | LG;NEUTRAL |
| LitePT | Toronto-3D | 2027 | Stage 11B (new) | 77 | 57 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 77, best epoch 57, max 100] | 5.23595 | True | True | 1 | 1 | LG;NEUTRAL |
| LitePT | Paris-Lille-3D | 42 | historical (Stage 01-03 / 09) | 100 | 82 | max_epochs (100) [final epoch 100, best epoch 82, max 100] | 2.07687 | True | True | 1 | 1 | LG;NEUTRAL |
| LitePT | Paris-Lille-3D | 123 | Stage 11B (new) | 100 | 81 | max_epochs (100) [final epoch 100, best epoch 81, max 100] | 2.08718 | True | True | 1 | 1 | LG;NEUTRAL |
| LitePT | Paris-Lille-3D | 2027 | Stage 11B (new) | 95 | 75 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 95, best epoch 75, max 100] | 10.8881 | True | True | 1 | 1 | LG;NEUTRAL |


## 11E.2 Historical LG-CPAR ablation (Stage 08 protocol - NOT the Stage 11 multi-backbone protocol)

Protocol: one frozen PointNet++ MSG backbone (seed 42); refinement heads with seeds 42/123/2027; held-out L002 / Lille2. These head seeds are refinement-only replicates and must not be pooled with Stage 11 seeds, which re-train the backbone.

| dataset | method | n_head_seeds | heldout_mIoU | heldout_OA | heldout_mAcc | heldout_macro_F1 | validation_mIoU |
|---|---|---|---|---|---|---|---|
| Toronto-3D | Original PointNet++ MSG (single-pass coverage inference) | 1 | 66.98 | 94.00 | 76.88 | 74.34 | 76.21 |
| Toronto-3D | E0 - matched backbone reference (PointNet++ multipass_r2) | 1 | 68.05 | 94.30 | 77.87 | 75.25 | 76.66 |
| Toronto-3D | E1 - Context Refinement | 3 | 69.11 ± 0.30 | 91.14 ± 0.06 | 79.20 ± 0.66 | 77.10 ± 0.45 | 77.28 ± 0.14 |
| Toronto-3D | E2 - Uncertainty-Guided Refinement | 3 | 69.17 ± 0.08 | 93.68 ± 0.07 | 78.26 ± 0.19 | 76.70 ± 0.13 | 77.88 ± 0.03 |
| Toronto-3D | E3-CPAR - Neutral Prior | 3 | 69.23 ± 0.06 | 93.65 ± 0.14 | 78.45 ± 0.21 | 76.82 ± 0.11 | 77.85 ± 0.01 |
| Toronto-3D | E4-Rule - Rule-Based Prior | 3 | 69.26 ± 0.06 | 93.53 ± 0.16 | 78.60 ± 0.21 | 76.86 ± 0.11 | 77.85 ± 0.01 |
| Toronto-3D | E4-LG - LG-CPAR (GPT knowledge bank) | 3 | 69.25 ± 0.09 | 93.66 ± 0.16 | 78.46 ± 0.26 | 76.82 ± 0.15 | 77.88 ± 0.04 |
| Paris-Lille-3D | Original PointNet++ MSG (single-pass coverage inference) | 1 | 78.45 | 98.29 | 91.58 | 86.40 | 89.90 |
| Paris-Lille-3D | E0 - matched backbone reference (PointNet++ multipass_r2) | 1 | 80.04 | 98.35 | 92.46 | 87.32 | 90.54 |
| Paris-Lille-3D | E1 - Context Refinement | 3 | 81.23 ± 0.22 | 98.42 ± 0.03 | 90.93 ± 0.20 | 88.00 ± 0.11 | 91.33 ± 0.03 |
| Paris-Lille-3D | E2 - Uncertainty-Guided Refinement | 3 | 81.39 ± 0.42 | 98.41 ± 0.02 | 90.75 ± 0.31 | 88.11 ± 0.30 | 91.29 ± 0.12 |
| Paris-Lille-3D | E3-CPAR - Neutral Prior | 3 | 81.50 ± 0.20 | 98.44 ± 0.02 | 91.08 ± 0.16 | 88.20 ± 0.15 | 91.34 ± 0.03 |
| Paris-Lille-3D | E4-Rule - Rule-Based Prior | 3 | 81.50 ± 0.20 | 98.43 ± 0.01 | 90.73 ± 0.48 | 88.16 ± 0.20 | 91.32 ± 0.00 |
| Paris-Lille-3D | E4-LG - LG-CPAR (GPT knowledge bank) | 3 | 81.60 ± 0.15 | 98.42 ± 0.02 | 90.67 ± 0.30 | 88.22 ± 0.10 | 91.37 ± 0.13 |


Supplementary (dynamic and diagnostic variants, same historical protocol):

| dataset | method | n_head_seeds | heldout_mIoU | heldout_OA | heldout_mAcc | heldout_macro_F1 | validation_mIoU |
|---|---|---|---|---|---|---|---|
| Toronto-3D | E1 with inference gate (diagnostic) | 3 | 69.21 ± 0.18 | 93.44 ± 0.14 | 78.86 ± 0.08 | 76.91 ± 0.19 | 77.74 ± 0.10 |
| Toronto-3D | E2-CrossFit (1 seed) | 1 | 69.34 | 93.34 | 78.90 | 77.05 | 77.59 |
| Toronto-3D | E5 - Dynamic CPAR (no prior) | 3 | 69.26 ± 0.06 | 93.64 ± 0.24 | 78.45 ± 0.21 | 76.84 ± 0.08 | 77.85 ± 0.02 |
| Toronto-3D | E6 - Dynamic CPAR + rule prior | 3 | 69.19 ± 0.10 | 93.74 ± 0.09 | 78.27 ± 0.20 | 76.70 ± 0.16 | 77.91 ± 0.04 |
| Toronto-3D | E6 - Dynamic CPAR + LLM prior | 3 | 69.24 ± 0.07 | 93.70 ± 0.07 | 78.40 ± 0.25 | 76.81 ± 0.15 | 77.85 ± 0.02 |
| Paris-Lille-3D | E1 with inference gate (diagnostic) | 3 | 81.46 ± 0.23 | 98.43 ± 0.03 | 91.22 ± 0.20 | 88.16 ± 0.13 | 91.37 ± 0.02 |
| Paris-Lille-3D | E2-CrossFit (1 seed) | 1 | 82.02 | 98.47 | 90.99 | 88.60 | 91.23 |
| Paris-Lille-3D | E5 - Dynamic CPAR (no prior) | 3 | 81.35 ± 0.17 | 98.41 ± 0.00 | 90.91 ± 0.28 | 88.04 ± 0.08 | 91.28 ± 0.06 |
| Paris-Lille-3D | E6 - Dynamic CPAR + rule prior | 3 | 81.56 ± 0.13 | 98.43 ± 0.01 | 90.62 ± 0.10 | 88.21 ± 0.11 | 91.30 ± 0.06 |
| Paris-Lille-3D | E6 - Dynamic CPAR + LLM prior | 3 | 81.42 ± 0.27 | 98.43 ± 0.01 | 91.13 ± 0.44 | 88.08 ± 0.21 | 91.30 ± 0.04 |


## 11E.3 Cross-backbone generalization: matched baseline, Neutral Prior, LG-CPAR

Held-out: 12/12 backbone x dataset cells have Δ > 0 in all three seeds (36/36 pairs); with a ±0.05 pp tie band 11/12 cells (ties: RandLA-Net / Toronto-3D seed 42 (+0.04 pp)). Validation: 11/12 cells positive in all seeds (negative pairs: LitePT / Toronto-3D seed 123 (-0.08 pp)). The matched baseline of PointNet++ is the multipass_r2 E0 reference; for the other backbones it is their native coverage inference (= BASE). Compact table:

| split | dataset | backbone | n_seeds | matched_baseline | neutral_prior | LG_CPAR | LG_minus_baseline_pp | LG_vs_baseline_W/T/L | LG_minus_neutral_pp | LG_vs_neutral_W/T/L | delta_OA_pp | net_corrected_raw_points_mean | seeds_with_negative_net_correction |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout | Toronto-3D | PointNet++ MSG | 3 | 68.35 ± 0.62 | 69.39 ± 0.72 | 69.36 ± 0.66 | +1.00 ± 0.21 | 3/0/0 | -0.04 ± 0.08 | 0/2/1 | -0.28 | -28130 | 3 |
| heldout | Toronto-3D | DGCNN | 3 | 69.28 ± 0.23 | 70.52 ± 0.41 | 70.39 ± 0.51 | +1.11 ± 0.29 | 3/0/0 | -0.13 ± 0.17 | 0/1/2 | -0.20 | -19674 | 3 |
| heldout | Toronto-3D | RandLA-Net | 3 | 67.94 ± 0.44 | 67.99 ± 0.49 | 68.22 ± 0.44 | +0.29 ± 0.35 | 2/1/0 | +0.24 ± 0.09 | 3/0/0 | +0.03 | 2555 | 1 |
| heldout | Toronto-3D | KPConv | 3 | 67.95 ± 1.10 | 69.35 ± 1.44 | 69.48 ± 1.48 | +1.53 ± 0.39 | 3/0/0 | +0.13 ± 0.07 | 2/1/0 | +0.19 | 19243 | 0 |
| heldout | Toronto-3D | PTv3 | 3 | 72.55 ± 1.23 | 73.08 ± 1.05 | 73.20 ± 0.92 | +0.65 ± 0.36 | 3/0/0 | +0.12 ± 0.13 | 2/1/0 | -0.22 | -21737 | 2 |
| heldout | Toronto-3D | LitePT | 3 | 73.60 ± 1.23 | 73.94 ± 1.32 | 73.87 ± 1.16 | +0.27 ± 0.07 | 3/0/0 | -0.07 ± 0.17 | 1/0/2 | +0.92 | 91665 | 0 |
| heldout | Paris-Lille-3D | PointNet++ MSG | 3 | 80.25 ± 0.59 | 82.53 ± 1.12 | 82.50 ± 0.86 | +2.25 ± 0.85 | 3/0/0 | -0.03 ± 0.36 | 2/0/1 | +0.09 | 18593 | 0 |
| heldout | Paris-Lille-3D | DGCNN | 3 | 72.01 ± 0.56 | 75.80 ± 0.15 | 75.53 ± 0.24 | +3.53 ± 0.76 | 3/0/0 | -0.27 ± 0.27 | 0/1/2 | +0.34 | 71385 | 0 |
| heldout | Paris-Lille-3D | RandLA-Net | 3 | 74.31 ± 1.79 | 75.28 ± 1.98 | 75.25 ± 1.61 | +0.94 ± 0.37 | 3/0/0 | -0.03 ± 0.39 | 1/0/2 | +0.06 | 11986 | 0 |
| heldout | Paris-Lille-3D | KPConv | 3 | 70.26 ± 3.94 | 73.52 ± 4.70 | 73.85 ± 4.86 | +3.59 ± 0.99 | 3/0/0 | +0.34 ± 0.17 | 3/0/0 | +0.57 | 119997 | 0 |
| heldout | Paris-Lille-3D | PTv3 | 3 | 80.88 ± 2.34 | 83.25 ± 2.45 | 83.23 ± 2.62 | +2.35 ± 0.51 | 3/0/0 | -0.02 ± 0.18 | 2/0/1 | +0.11 | 22428 | 0 |
| heldout | Paris-Lille-3D | LitePT | 3 | 86.49 ± 0.06 | 88.00 ± 0.54 | 88.00 ± 0.76 | +1.51 ± 0.82 | 3/0/0 | -0.00 ± 0.23 | 1/1/1 | +0.01 | 1545 | 1 |


Validation counterpart:

| split | dataset | backbone | n_seeds | matched_baseline | neutral_prior | LG_CPAR | LG_minus_baseline_pp | LG_vs_baseline_W/T/L | LG_minus_neutral_pp | LG_vs_neutral_W/T/L | delta_OA_pp | net_corrected_raw_points_mean | seeds_with_negative_net_correction |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| validation | Toronto-3D | PointNet++ MSG | 3 | 76.09 ± 1.03 | 76.69 ± 1.36 | 76.71 ± 1.40 | +0.63 ± 0.54 | 3/0/0 | +0.03 ± 0.05 | 2/1/0 | -0.32 | -12817 | 3 |
| validation | Toronto-3D | DGCNN | 3 | 75.76 ± 0.20 | 76.71 ± 0.06 | 76.69 ± 0.13 | +0.93 ± 0.08 | 3/0/0 | -0.02 ± 0.08 | 1/1/1 | -0.56 | -22293 | 3 |
| validation | Toronto-3D | RandLA-Net | 3 | 73.22 ± 1.79 | 73.36 ± 1.83 | 73.42 ± 1.85 | +0.20 ± 0.18 | 2/1/0 | +0.06 ± 0.02 | 2/1/0 | -0.01 | -255 | 2 |
| validation | Toronto-3D | KPConv | 3 | 74.50 ± 1.59 | 75.09 ± 1.45 | 75.14 ± 1.51 | +0.64 ± 0.09 | 3/0/0 | +0.06 ± 0.07 | 2/1/0 | +0.01 | 582 | 1 |
| validation | Toronto-3D | PTv3 | 3 | 78.42 ± 1.51 | 78.87 ± 1.10 | 78.90 ± 1.15 | +0.49 ± 0.40 | 3/0/0 | +0.04 ± 0.06 | 1/2/0 | -0.14 | -5486 | 2 |
| validation | Toronto-3D | LitePT | 3 | 79.71 ± 0.30 | 79.83 ± 0.13 | 79.91 ± 0.22 | +0.20 ± 0.24 | 2/0/1 | +0.08 ± 0.08 | 1/2/0 | +0.53 | 21078 | 1 |
| validation | Paris-Lille-3D | PointNet++ MSG | 3 | 90.52 ± 0.07 | 91.65 ± 0.42 | 91.62 ± 0.39 | +1.09 ± 0.35 | 3/0/0 | -0.03 ± 0.04 | 0/2/1 | +0.05 | 6487 | 0 |
| validation | Paris-Lille-3D | DGCNN | 3 | 79.58 ± 0.51 | 81.66 ± 0.88 | 81.53 ± 1.23 | +1.95 ± 0.74 | 3/0/0 | -0.13 ± 0.35 | 1/0/2 | +0.22 | 30587 | 0 |
| validation | Paris-Lille-3D | RandLA-Net | 3 | 85.40 ± 1.08 | 86.60 ± 1.77 | 86.62 ± 1.63 | +1.23 ± 0.56 | 3/0/0 | +0.02 ± 0.15 | 1/1/1 | +0.07 | 10121 | 0 |
| validation | Paris-Lille-3D | KPConv | 3 | 82.78 ± 3.77 | 84.90 ± 3.87 | 84.81 ± 3.80 | +2.03 ± 0.12 | 3/0/0 | -0.09 ± 0.08 | 0/2/1 | +0.42 | 57892 | 0 |
| validation | Paris-Lille-3D | PTv3 | 3 | 91.36 ± 1.39 | 92.46 ± 1.69 | 92.53 ± 1.63 | +1.18 ± 0.27 | 3/0/0 | +0.07 ± 0.17 | 2/0/1 | +0.08 | 11054 | 0 |
| validation | Paris-Lille-3D | LitePT | 3 | 93.54 ± 0.28 | 94.18 ± 0.49 | 94.15 ± 0.40 | +0.61 ± 0.16 | 3/0/0 | -0.03 ± 0.21 | 1/1/1 | +0.01 | 1688 | 1 |


Per-seed rows (paired by backbone seed; head seed = backbone seed): tables/T11E_04_cross_backbone_per_seed.csv.

![FigS11_06_corrected_vs_introduced_errors](figures/FigS11_06_corrected_vs_introduced_errors.png)

![FigS11_02_classwise_delta_Toronto3D](figures/FigS11_02_classwise_delta_Toronto3D.png)

![FigS11_02_classwise_delta_ParisLille3D](figures/FigS11_02_classwise_delta_ParisLille3D.png)

## 11E.4 Independent contribution of the language-generated prior (LG-CPAR vs Neutral Prior)

Held-out, all 12 cells: mean of cell means +0.019 pp, median -0.024 pp, 95 % t-CI [-0.085, +0.123] pp, exact sign-flip p = 0.699; pairs W/T/L 17/7/12. Cells whose 3-seed t-interval lies above 0: 1/12; below 0: 0/12. Decision rule (fixed): an independent LLM advantage is 'demonstrated' only if the cluster-level interval excludes 0 on held-out AND validation; otherwise 'not demonstrated'. Result: NOT demonstrated.

| protocol | split | scope | dataset | backbone | n | mean_pp | median_pp | sd_pp | effect_size_dz | ci95_pp | W/T/L | assumption |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stage 11 (independent backbone seeds) | heldout | pooled pairs | Toronto-3D | all | 18 | +0.040 | +0.043 | 0.169 | 0.24 | [-0.044, +0.124] | 8/5/5 | naive t-interval treating every (backbone, seed) pair as independent - ANTI-CONSERVATIVE: all pairs share the same held-out scene and dataset |
| Stage 11 (independent backbone seeds) | heldout | cluster means | Toronto-3D | all | 6 | +0.040 | +0.039 | 0.142 | 0.28 | [-0.109, +0.189] | 3/1/2 | one mean per backbone x dataset cell (seeds averaged); t-interval and exact sign-flip test over cells; cells still share scenes -> exploratory |
| Stage 11 (independent backbone seeds) | heldout | pooled pairs | Paris-Lille-3D | all | 18 | -0.002 | +0.057 | 0.296 | -0.01 | [-0.149, +0.145] | 9/2/7 | naive t-interval treating every (backbone, seed) pair as independent - ANTI-CONSERVATIVE: all pairs share the same held-out scene and dataset |
| Stage 11 (independent backbone seeds) | heldout | cluster means | Paris-Lille-3D | all | 6 | -0.002 | -0.024 | 0.194 | -0.01 | [-0.206, +0.202] | 1/4/1 | one mean per backbone x dataset cell (seeds averaged); t-interval and exact sign-flip test over cells; cells still share scenes -> exploratory |
| Stage 11 (independent backbone seeds) | heldout | pooled pairs | both | all | 36 | +0.019 | +0.044 | 0.239 | 0.08 | [-0.062, +0.100] | 17/7/12 | naive t-interval treating every (backbone, seed) pair as independent - ANTI-CONSERVATIVE: all pairs share the same held-out scene and dataset |
| Stage 11 (independent backbone seeds) | heldout | cluster means | both | all | 12 | +0.019 | -0.024 | 0.164 | 0.12 | [-0.085, +0.123] | 4/5/3 | one mean per backbone x dataset cell (seeds averaged); t-interval and exact sign-flip test over cells; cells still share scenes -> exploratory |
| Stage 11 (independent backbone seeds) | validation | pooled pairs | Toronto-3D | all | 18 | +0.041 | +0.049 | 0.062 | 0.65 | [+0.010, +0.072] | 9/8/1 | naive t-interval treating every (backbone, seed) pair as independent - ANTI-CONSERVATIVE: all pairs share the same held-out scene and dataset |
| Stage 11 (independent backbone seeds) | validation | cluster means | Toronto-3D | all | 6 | +0.041 | +0.048 | 0.034 | 1.2 | [+0.005, +0.076] | 3/3/0 | one mean per backbone x dataset cell (seeds averaged); t-interval and exact sign-flip test over cells; cells still share scenes -> exploratory |
| Stage 11 (independent backbone seeds) | validation | pooled pairs | Paris-Lille-3D | all | 18 | -0.032 | -0.043 | 0.176 | -0.18 | [-0.120, +0.056] | 5/6/7 | naive t-interval treating every (backbone, seed) pair as independent - ANTI-CONSERVATIVE: all pairs share the same held-out scene and dataset |
| Stage 11 (independent backbone seeds) | validation | cluster means | Paris-Lille-3D | all | 6 | -0.032 | -0.029 | 0.074 | -0.43 | [-0.110, +0.046] | 1/3/2 | one mean per backbone x dataset cell (seeds averaged); t-interval and exact sign-flip test over cells; cells still share scenes -> exploratory |
| Stage 11 (independent backbone seeds) | validation | pooled pairs | both | all | 36 | +0.004 | +0.018 | 0.135 | 0.03 | [-0.042, +0.050] | 14/14/8 | naive t-interval treating every (backbone, seed) pair as independent - ANTI-CONSERVATIVE: all pairs share the same held-out scene and dataset |
| Stage 11 (independent backbone seeds) | validation | cluster means | both | all | 12 | +0.004 | +0.025 | 0.067 | 0.06 | [-0.038, +0.047] | 4/6/2 | one mean per backbone x dataset cell (seeds averaged); t-interval and exact sign-flip test over cells; cells still share scenes -> exploratory |
| Stage 08 historical (one PointNet++ backbone, 3 head seeds) | heldout | LG - Rule prior | Toronto-3D | PointNet++ MSG | 3 | -0.009 |  | 0.091 |  |  | 1/1/1 | historical T15 (static family); head seeds only, same backbone |
| Stage 08 historical (one PointNet++ backbone, 3 head seeds) | heldout | LG - Neutral prior | Toronto-3D | PointNet++ MSG | 3 | +0.020 |  |  |  |  |  | historical T15 (static family); head seeds only, same backbone |
| Stage 08 historical (one PointNet++ backbone, 3 head seeds) | validation | LG - Rule prior | Toronto-3D | PointNet++ MSG | 3 | +0.032 |  | 0.031 |  |  | 1/2/0 | historical T15 (static family); head seeds only, same backbone |
| Stage 08 historical (one PointNet++ backbone, 3 head seeds) | validation | LG - Neutral prior | Toronto-3D | PointNet++ MSG | 3 | +0.026 |  |  |  |  |  | historical T15 (static family); head seeds only, same backbone |
| Stage 08 historical (one PointNet++ backbone, 3 head seeds) | heldout | LG - Rule prior | Paris-Lille-3D | PointNet++ MSG | 3 | +0.106 |  | 0.092 |  |  | 2/1/0 | historical T15 (static family); head seeds only, same backbone |
| Stage 08 historical (one PointNet++ backbone, 3 head seeds) | heldout | LG - Neutral prior | Paris-Lille-3D | PointNet++ MSG | 3 | +0.098 |  |  |  |  |  | historical T15 (static family); head seeds only, same backbone |
| Stage 08 historical (one PointNet++ backbone, 3 head seeds) | validation | LG - Rule prior | Paris-Lille-3D | PointNet++ MSG | 3 | +0.048 |  | 0.133 |  |  | 1/2/0 | historical T15 (static family); head seeds only, same backbone |
| Stage 08 historical (one PointNet++ backbone, 3 head seeds) | validation | LG - Neutral prior | Paris-Lille-3D | PointNet++ MSG | 3 | +0.030 |  |  |  |  |  | historical T15 (static family); head seeds only, same backbone |


Per cell:

| protocol | split | scope | dataset | backbone | n | mean_pp | median_pp | sd_pp | effect_size_dz | ci95_pp | W/T/L | share_of_LG_gain_attributable_to_prior | assumption |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stage 11 (independent backbone seeds) | heldout | cell | Toronto-3D | PointNet++ MSG | 3 | -0.039 | -0.016 | 0.076 | -0.51 | [-0.229, +0.151] | 0/2/1 | -0.039 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | heldout | cell | Toronto-3D | DGCNN | 3 | -0.132 | -0.128 | 0.171 | -0.77 | [-0.556, +0.292] | 0/1/2 | -0.119 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | heldout | cell | Toronto-3D | RandLA-Net | 3 | +0.237 | +0.288 | 0.090 | 2.63 | [+0.013, +0.462] | 3/0/0 | 0.832 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | heldout | cell | Toronto-3D | KPConv | 3 | +0.127 | +0.149 | 0.070 | 1.83 | [-0.046, +0.301] | 2/1/0 | 0.083 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | heldout | cell | Toronto-3D | PTv3 | 3 | +0.117 | +0.051 | 0.126 | 0.93 | [-0.197, +0.431] | 2/1/0 | 0.179 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | heldout | cell | Toronto-3D | LitePT | 3 | -0.071 | -0.135 | 0.169 | -0.42 | [-0.490, +0.348] | 1/0/2 | -0.268 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | heldout | cell | Paris-Lille-3D | PointNet++ MSG | 3 | -0.026 | +0.126 | 0.358 | -0.07 | [-0.915, +0.864] | 2/0/1 | -0.011 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | heldout | cell | Paris-Lille-3D | DGCNN | 3 | -0.270 | -0.249 | 0.268 | -1.01 | [-0.937, +0.397] | 0/1/2 | -0.077 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | heldout | cell | Paris-Lille-3D | RandLA-Net | 3 | -0.028 | -0.102 | 0.385 | -0.07 | [-0.985, +0.929] | 1/0/2 | -0.03 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | heldout | cell | Paris-Lille-3D | KPConv | 3 | +0.337 | +0.294 | 0.171 | 1.97 | [-0.088, +0.762] | 3/0/0 | 0.094 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | heldout | cell | Paris-Lille-3D | PTv3 | 3 | -0.023 | +0.075 | 0.176 | -0.13 | [-0.461, +0.415] | 2/0/1 | -0.01 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | heldout | cell | Paris-Lille-3D | LitePT | 3 | -0.002 | +0.038 | 0.231 | -0.01 | [-0.575, +0.571] | 1/1/1 | -0.001 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | validation | cell | Toronto-3D | PointNet++ MSG | 3 | +0.027 | +0.052 | 0.048 | 0.56 | [-0.092, +0.145] | 2/1/0 | 0.042 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | validation | cell | Toronto-3D | DGCNN | 3 | -0.018 | +0.004 | 0.083 | -0.22 | [-0.225, +0.189] | 1/1/1 | -0.019 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | validation | cell | Toronto-3D | RandLA-Net | 3 | +0.062 | +0.075 | 0.024 | 2.53 | [+0.001, +0.122] | 2/1/0 | 0.308 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | validation | cell | Toronto-3D | KPConv | 3 | +0.057 | +0.091 | 0.066 | 0.86 | [-0.107, +0.221] | 2/1/0 | 0.088 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | validation | cell | Toronto-3D | PTv3 | 3 | +0.039 | +0.018 | 0.060 | 0.64 | [-0.111, +0.189] | 1/2/0 | 0.08 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | validation | cell | Toronto-3D | LitePT | 3 | +0.078 | +0.045 | 0.081 | 0.96 | [-0.124, +0.279] | 1/2/0 | 0.385 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | validation | cell | Paris-Lille-3D | PointNet++ MSG | 3 | -0.031 | -0.035 | 0.044 | -0.71 | [-0.139, +0.077] | 0/2/1 | -0.028 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | validation | cell | Paris-Lille-3D | DGCNN | 3 | -0.133 | -0.134 | 0.347 | -0.38 | [-0.994, +0.728] | 1/0/2 | -0.068 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | validation | cell | Paris-Lille-3D | RandLA-Net | 3 | +0.024 | -0.038 | 0.151 | 0.16 | [-0.351, +0.398] | 1/1/1 | 0.019 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | validation | cell | Paris-Lille-3D | KPConv | 3 | -0.095 | -0.049 | 0.081 | -1.17 | [-0.297, +0.107] | 0/2/1 | -0.047 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | validation | cell | Paris-Lille-3D | PTv3 | 3 | +0.069 | +0.139 | 0.168 | 0.41 | [-0.348, +0.487] | 2/0/1 | 0.059 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |
| Stage 11 (independent backbone seeds) | validation | cell | Paris-Lille-3D | LitePT | 3 | -0.027 | +0.022 | 0.207 | -0.13 | [-0.542, +0.489] | 1/1/1 | -0.043 | t-interval over 3 per-seed paired differences (df = 2); seeds treated as independent replicates; descriptive |


Per class (held-out, mean over backbones of the per-seed LG − NEUTRAL IoU difference):

| dataset | class | backbones | LG_delta_IoU_pp_mean_over_backbones | LG_minus_NEUTRAL_IoU_pp_mean_over_backbones | backbones_LG_better/tied/worse_than_NEUTRAL |
|---|---|---|---|---|---|
| Toronto-3D | Building | 6 | +0.74 | -0.03 | 0/3/3 |
| Toronto-3D | Car | 6 | -0.49 | +0.11 | 3/3/0 |
| Toronto-3D | Fence | 6 | +1.53 | +0.35 | 4/1/1 |
| Toronto-3D | Natural | 6 | +0.36 | +0.02 | 1/5/0 |
| Toronto-3D | Pole | 6 | +1.59 | +0.06 | 2/2/2 |
| Toronto-3D | Road | 6 | -0.07 | +0.01 | 1/5/0 |
| Toronto-3D | Road_marking | 6 | +1.85 | -0.25 | 3/1/2 |
| Toronto-3D | Utility_line | 6 | +0.94 | +0.06 | 3/3/0 |
| Paris-Lille-3D | Barrier | 6 | +2.84 | +0.09 | 4/0/2 |
| Paris-Lille-3D | Bollard | 6 | +8.50 | +0.02 | 2/0/4 |
| Paris-Lille-3D | Building | 6 | +0.41 | -0.00 | 0/5/1 |
| Paris-Lille-3D | Car | 6 | +0.35 | +0.03 | 2/3/1 |
| Paris-Lille-3D | Ground | 6 | +0.06 | -0.01 | 0/6/0 |
| Paris-Lille-3D | Natural | 6 | +0.74 | -0.13 | 1/2/3 |
| Paris-Lille-3D | Pedestrian | 6 | +3.91 | +0.16 | 4/1/1 |
| Paris-Lille-3D | Pole | 6 | -0.84 | -0.18 | 2/0/4 |
| Paris-Lille-3D | Trash_can | 6 | +5.29 | +0.00 | 2/1/3 |


![FigS11_01_llm_contribution](figures/FigS11_01_llm_contribution.png)

## 11E.5 Runtime, latency and Full vs Selective Context

Stage 11A controlled measurements only (exclusive GPU, 0 foreign compute processes recorded). Stage 10 historical runtimes and the shared-GPU training/evaluation durations are not mixed in. No single-pass LG-CPAR runtime was measured; none is estimated here.

| dataset | mode | method | n_runs | total_s | overhead_vs_E0_s | overhead_vs_E0_pct | reduction_vs_LG_full_pct | speedup_vs_LG_full_x | context_rows | candidates | backbone_s | context_s | head_s | peak_gpu_GB | raw_points_per_s | foreign_gpu_apps_max | online_llm_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | warm | E0 backbone reference | 5 | 26.25 ± 0.07 | 0.0 | 0.0 | None | None | 0 | 0 | 25.64 | 0.0 | 0.0 | 4.27 | 391741 | 0 | 0 |
| Toronto-3D | warm | E1 Context Refinement | 5 | 64.94 ± 0.13 | 38.69 | 147.4 | None | None | 4255054 | 4255054 | 25.4 | 34.83 | 3.619 | 6.3 | 158355 | 0 | 0 |
| Toronto-3D | warm | E3-CPAR Neutral Prior (full context) | 5 | 61.58 ± 0.26 | 35.33 | 134.6 | None | None | 4255054 | 212753 | 25.31 | 34.9 | 0.285 | 4.27 | 167007 | 0 | 0 |
| Toronto-3D | warm | LG-CPAR Full Context | 5 | 61.53 ± 0.20 | 35.27 | 134.4 | None | None | 4255054 | 212753 | 25.36 | 34.8 | 0.283 | 4.27 | 167145 | 0 | 0 |
| Toronto-3D | warm | LG-CPAR Selective Context | 5 | 29.32 ± 0.07 | 3.07 | 11.7 | 52.3 | 2.1 | 212753 | 212753 | 25.52 | 2.56 | 0.161 | 4.27 | 350738 | 0 | 0 |
| Toronto-3D | cold | E0 backbone reference | 3 | 28.61 ± 0.08 | 0.0 | 0.0 | None | None | 0 | 0 | None | None | None | 4.27 | 359436 | 0 | 0 |
| Toronto-3D | cold | E1 Context Refinement | 3 | 66.94 ± 0.15 | 38.33 | 134.0 | None | None | 4255054 | 4255054 | None | None | None | 6.3 | 153616 | 0 | 0 |
| Toronto-3D | cold | E3-CPAR Neutral Prior (full context) | 3 | 63.43 ± 0.33 | 34.82 | 121.7 | None | None | 4255054 | 212753 | None | None | None | 4.27 | 162125 | 0 | 0 |
| Toronto-3D | cold | LG-CPAR Full Context | 3 | 63.37 ± 0.35 | 34.76 | 121.5 | None | None | 4255054 | 212753 | None | None | None | 4.27 | 162291 | 0 | 0 |
| Toronto-3D | cold | LG-CPAR Selective Context | 3 | 31.31 ± 0.02 | 2.7 | 9.4 | 50.6 | 2.02 | 212753 | 212753 | None | None | None | 4.27 | 328456 | 0 | 0 |
| Paris-Lille-3D | warm | E0 backbone reference | 5 | 34.37 ± 0.03 | 0.0 | 0.0 | None | None | 0 | 0 | 33.57 | 0.0 | 0.0 | 5.58 | 622723 | 0 | 0 |
| Paris-Lille-3D | warm | E1 Context Refinement | 5 | 86.55 ± 0.29 | 52.19 | 151.8 | None | None | 5558814 | 5558814 | 33.29 | 45.28 | 6.618 | 6.82 | 247271 | 0 | 0 |
| Paris-Lille-3D | warm | E3-CPAR Neutral Prior (full context) | 5 | 80.39 ± 0.07 | 46.03 | 133.9 | None | None | 5558814 | 277941 | 33.42 | 45.31 | 0.288 | 5.58 | 266216 | 0 | 0 |
| Paris-Lille-3D | warm | LG-CPAR Full Context | 5 | 80.36 ± 0.04 | 45.99 | 133.8 | None | None | 5558814 | 277941 | 33.41 | 45.29 | 0.288 | 5.58 | 266336 | 0 | 0 |
| Paris-Lille-3D | warm | LG-CPAR Selective Context | 5 | 37.85 ± 0.30 | 3.49 | 10.1 | 52.9 | 2.12 | 277941 | 277941 | 33.0 | 3.33 | 0.152 | 5.58 | 565391 | 0 | 0 |
| Paris-Lille-3D | cold | E0 backbone reference | 3 | 37.14 ± 0.09 | 0.0 | 0.0 | None | None | 0 | 0 | None | None | None | 5.58 | 576322 | 0 | 0 |
| Paris-Lille-3D | cold | E1 Context Refinement | 3 | 89.12 ± 0.39 | 51.99 | 140.0 | None | None | 5558814 | 5558814 | None | None | None | 6.82 | 240143 | 0 | 0 |
| Paris-Lille-3D | cold | E3-CPAR Neutral Prior (full context) | 3 | 82.81 ± 0.53 | 45.67 | 123.0 | None | None | 5558814 | 277941 | None | None | None | 5.58 | 258454 | 0 | 0 |
| Paris-Lille-3D | cold | LG-CPAR Full Context | 3 | 82.38 ± 0.48 | 45.24 | 121.8 | None | None | 5558814 | 277941 | None | None | None | 5.58 | 259799 | 0 | 0 |
| Paris-Lille-3D | cold | LG-CPAR Selective Context | 3 | 40.41 ± 0.03 | 3.27 | 8.8 | 50.9 | 2.04 | 277941 | 277941 | None | None | None | 5.58 | 529624 | 0 | 0 |
| both | offline | LLM knowledge-bank generation (one-off, Stage 07 Revised) |  | n/a |  |  |  |  |  |  |  |  |  |  |  |  |  |


Selective Context = context descriptors computed only for the 5 % gated candidates (src/stage11/pipeline.py, context_scope='gated'). Equivalence with Full Context:

| item | status | evidence |
|---|---|---|
| Selected voxel indices | identical by construction (code), NOT empirically compared | src/stage11/pipeline.py run(): the 5 % scene-wise lowest-margin gate (sel05) is computed from the backbone output BEFORE the context step, by the same code in both scopes; requires a deterministic backbone pass (PointNet++ multipass_r2 caches were bit-identical across runs). |
| Context descriptors | expected identical (same row-wise functions), NOT verified | src/stage11/context.py: 'gated' calls geometry_scene/semantic_scene with centres = gated rows: same KD-tree (whole scene), same k, same column features (computed on all voxels, indexed); chunk composition differs from the 'all' path, so floating-point equality is plausible but was never tested; tests/stage11 contain no all-vs-gated test. |
| Context normalisation | identical by construction | z-score buffers ctx_mean / ctx_std (and struct_mean / struct_std) are frozen in the trained head (src/models/ugl_net.py register_buffer); no statistic is recomputed from the evaluated rows. |
| Refinement scores P(SWITCH) | NOT measured | the end-to-end runs (src/stage11/latency.py full_scene_warm / cold) discard the predictions (`comp, _ = full_run(...)`); no score comparison was stored. |
| Final point predictions | NOT measured | as above: raw predictions discarded. |
| mIoU / OA of Selective Context | NOT measured | no accuracy evaluation used context_scope = 'gated' (11C/11D and all head evaluations use full context); the docstring claim 'output-identical for the candidates' is a design statement, not a verified result. |
| Runtime | measured (11A, exclusive GPU, 5 warm + 3 cold runs) | T11A_03 / T11A_04, T11E_08. |


![FigS11_03_full_vs_selective_runtime](figures/FigS11_03_full_vs_selective_runtime.png)

![FigS11_05_accuracy_runtime_tradeoff](figures/FigS11_05_accuracy_runtime_tradeoff.png)

![FigS11_04_model_size_cost](figures/FigS11_04_model_size_cost.png)

## 11E.6 Robustness per corruption type and severity (PointNet++ seed-42 family, 3 corruption seeds)

Only the PointNet++ seed-42 backbone and its refinement family were corrupted (not all six backbones). Mean ± SD over corruption seeds 42/123/2027.

| dataset | kind | target_level | method | n_corruption_seeds | clean_mIoU | corrupted_mIoU | corrupted_OA | delta_vs_corrupted_baseline_pp | degradation_vs_clean_pp | realised_severity_mean | realised_differs_from_target | realised_severity_note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | density | 0.25 | E0 | 3 | 68.04 | 67.49 ± 0.79 | 93.80 ± 0.29 | +0.00 ± 0.00 | 0.76 ± 0.64 | 0.25008 | False | realised removed fraction |
| Toronto-3D | density | 0.25 | E1 | 3 | 69.07 | 68.66 ± 1.09 | 90.31 ± 0.51 | +1.17 ± 0.32 | 0.61 ± 0.93 | 0.25008 | False | realised removed fraction |
| Toronto-3D | density | 0.25 | E2 | 3 | 69.17 | 68.31 ± 0.85 | 93.31 ± 0.34 | +0.82 ± 0.06 | 1.07 ± 0.68 | 0.25008 | False | realised removed fraction |
| Toronto-3D | density | 0.25 | E3_CPAR | 3 | 69.26 | 68.30 ± 0.89 | 93.41 ± 0.30 | +0.81 ± 0.11 | 1.15 ± 0.73 | 0.25008 | False | realised removed fraction |
| Toronto-3D | density | 0.25 | LG_CPAR | 3 | 69.28 | 68.35 ± 0.85 | 93.33 ± 0.31 | +0.86 ± 0.05 | 1.13 ± 0.67 | 0.25008 | False | realised removed fraction |
| Toronto-3D | density | 0.5 | E0 | 3 | 67.76 | 65.76 ± 0.23 | 92.31 ± 0.38 | +0.00 ± 0.00 | 2.05 ± 0.45 | 0.49999 | False | realised removed fraction |
| Toronto-3D | density | 0.5 | E1 | 3 | 68.60 | 66.78 ± 0.51 | 88.87 ± 0.45 | +1.02 ± 0.55 | 2.04 ± 0.23 | 0.49999 | False | realised removed fraction |
| Toronto-3D | density | 0.5 | E2 | 3 | 68.86 | 66.34 ± 0.33 | 91.98 ± 0.46 | +0.59 ± 0.17 | 2.59 ± 0.15 | 0.49999 | False | realised removed fraction |
| Toronto-3D | density | 0.5 | E3_CPAR | 3 | 68.94 | 66.37 ± 0.33 | 92.16 ± 0.41 | +0.61 ± 0.17 | 2.65 ± 0.18 | 0.49999 | False | realised removed fraction |
| Toronto-3D | density | 0.5 | LG_CPAR | 3 | 68.94 | 66.37 ± 0.34 | 92.01 ± 0.43 | +0.62 ± 0.17 | 2.68 ± 0.16 | 0.49999 | False | realised removed fraction |
| Toronto-3D | density | 0.75 | E0 | 3 | 67.59 | 60.77 ± 1.08 | 89.13 ± 0.92 | +0.00 ± 0.00 | 7.40 ± 0.22 | 0.74997 | False | realised removed fraction |
| Toronto-3D | density | 0.75 | E1 | 3 | 68.23 | 62.49 ± 1.94 | 87.89 ± 1.03 | +1.71 ± 0.89 | 6.74 ± 0.41 | 0.74997 | False | realised removed fraction |
| Toronto-3D | density | 0.75 | E2 | 3 | 68.54 | 61.38 ± 1.18 | 89.17 ± 1.00 | +0.61 ± 0.12 | 7.83 ± 0.38 | 0.74997 | False | realised removed fraction |
| Toronto-3D | density | 0.75 | E3_CPAR | 3 | 68.59 | 61.40 ± 1.16 | 89.35 ± 0.95 | +0.63 ± 0.12 | 7.87 ± 0.37 | 0.74997 | False | realised removed fraction |
| Toronto-3D | density | 0.75 | LG_CPAR | 3 | 68.64 | 61.45 ± 1.20 | 89.17 ± 1.02 | +0.68 ± 0.15 | 7.85 ± 0.38 | 0.74997 | False | realised removed fraction |
| Toronto-3D | dropout | 0.1 | E0 | 3 | 68.05 | 67.92 ± 0.48 | 94.07 ± 0.04 | +0.00 ± 0.00 | 0.12 ± 0.47 | 0.10005 | False | realised removed fraction |
| Toronto-3D | dropout | 0.1 | E1 | 3 | 69.08 | 69.26 ± 0.12 | 91.02 ± 0.15 | +1.34 ± 0.52 | -0.17 ± 0.13 | 0.10005 | False | realised removed fraction |
| Toronto-3D | dropout | 0.1 | E2 | 3 | 69.17 | 68.76 ± 0.56 | 93.52 ± 0.03 | +0.84 ± 0.08 | 0.41 ± 0.56 | 0.10005 | False | realised removed fraction |
| Toronto-3D | dropout | 0.1 | E3_CPAR | 3 | 69.25 | 68.89 ± 0.52 | 93.64 ± 0.02 | +0.97 ± 0.04 | 0.35 ± 0.52 | 0.10005 | False | realised removed fraction |
| Toronto-3D | dropout | 0.1 | LG_CPAR | 3 | 69.27 | 68.93 ± 0.51 | 93.60 ± 0.01 | +1.01 ± 0.06 | 0.34 ± 0.51 | 0.10005 | False | realised removed fraction |
| Toronto-3D | dropout | 0.3 | E0 | 3 | 68.04 | 67.11 ± 0.56 | 93.68 ± 0.11 | +0.00 ± 0.00 | 0.94 ± 0.56 | 0.30001 | False | realised removed fraction |
| Toronto-3D | dropout | 0.3 | E1 | 3 | 69.06 | 68.05 ± 0.63 | 90.24 ± 0.22 | +0.94 ± 0.08 | 1.04 ± 0.61 | 0.30001 | False | realised removed fraction |
| Toronto-3D | dropout | 0.3 | E2 | 3 | 69.16 | 67.79 ± 0.60 | 93.23 ± 0.17 | +0.68 ± 0.11 | 1.37 ± 0.59 | 0.30001 | False | realised removed fraction |
| Toronto-3D | dropout | 0.3 | E3_CPAR | 3 | 69.24 | 67.82 ± 0.55 | 93.32 ± 0.16 | +0.71 ± 0.09 | 1.43 ± 0.55 | 0.30001 | False | realised removed fraction |
| Toronto-3D | dropout | 0.3 | LG_CPAR | 3 | 69.26 | 67.91 ± 0.57 | 93.26 ± 0.18 | +0.80 ± 0.08 | 1.37 ± 0.56 | 0.30001 | False | realised removed fraction |
| Toronto-3D | dropout | 0.5 | E0 | 3 | 68.05 | 65.27 ± 0.80 | 92.23 ± 0.33 | +0.00 ± 0.00 | 2.77 ± 0.82 | 0.49998 | False | realised removed fraction |
| Toronto-3D | dropout | 0.5 | E1 | 3 | 69.07 | 66.36 ± 0.65 | 89.01 ± 0.26 | +1.09 ± 0.45 | 2.72 ± 0.65 | 0.49998 | False | realised removed fraction |
| Toronto-3D | dropout | 0.5 | E2 | 3 | 69.16 | 65.72 ± 0.64 | 91.87 ± 0.30 | +0.45 ± 0.17 | 3.43 ± 0.66 | 0.49998 | False | realised removed fraction |
| Toronto-3D | dropout | 0.5 | E3_CPAR | 3 | 69.23 | 65.74 ± 0.68 | 92.08 ± 0.30 | +0.47 ± 0.15 | 3.49 ± 0.68 | 0.49998 | False | realised removed fraction |
| Toronto-3D | dropout | 0.5 | LG_CPAR | 3 | 69.25 | 65.72 ± 0.66 | 91.93 ± 0.30 | +0.45 ± 0.16 | 3.53 ± 0.67 | 0.49998 | False | realised removed fraction |
| Toronto-3D | noise | 0.01 | E0 | 3 | 68.05 | 68.88 ± 0.19 | 93.88 ± 0.11 | +0.00 ± 0.00 | -0.84 ± 0.19 | 0.01 | False | realised sigma (m) |
| Toronto-3D | noise | 0.01 | E1 | 3 | 69.08 | 69.86 ± 0.40 | 93.17 ± 0.20 | +0.98 ± 0.32 | -0.78 ± 0.40 | 0.01 | False | realised sigma (m) |
| Toronto-3D | noise | 0.01 | E2 | 3 | 69.16 | 69.47 ± 0.23 | 93.87 ± 0.10 | +0.58 ± 0.05 | -0.30 ± 0.23 | 0.01 | False | realised sigma (m) |
| Toronto-3D | noise | 0.01 | E3_CPAR | 3 | 69.24 | 69.31 ± 0.27 | 94.16 ± 0.10 | +0.43 ± 0.12 | -0.07 ± 0.27 | 0.01 | False | realised sigma (m) |
| Toronto-3D | noise | 0.01 | LG_CPAR | 3 | 69.27 | 69.54 ± 0.21 | 93.55 ± 0.09 | +0.66 ± 0.03 | -0.28 ± 0.21 | 0.01 | False | realised sigma (m) |
| Toronto-3D | noise | 0.03 | E0 | 3 | 68.05 | 54.56 ± 0.28 | 72.85 ± 0.73 | +0.00 ± 0.00 | 13.49 ± 0.28 | 0.03 | False | realised sigma (m) |
| Toronto-3D | noise | 0.03 | E1 | 3 | 69.08 | 55.70 ± 0.47 | 73.54 ± 0.73 | +1.14 ± 0.40 | 13.38 ± 0.47 | 0.03 | False | realised sigma (m) |
| Toronto-3D | noise | 0.03 | E2 | 3 | 69.16 | 55.31 ± 0.26 | 73.07 ± 0.74 | +0.75 ± 0.03 | 13.85 ± 0.26 | 0.03 | False | realised sigma (m) |
| Toronto-3D | noise | 0.03 | E3_CPAR | 3 | 69.24 | 54.89 ± 0.27 | 72.24 ± 0.73 | +0.33 ± 0.04 | 14.35 ± 0.27 | 0.03 | False | realised sigma (m) |
| Toronto-3D | noise | 0.03 | LG_CPAR | 3 | 69.27 | 54.88 ± 0.25 | 71.87 ± 0.72 | +0.32 ± 0.04 | 14.38 ± 0.25 | 0.03 | False | realised sigma (m) |
| Toronto-3D | noise | 0.05 | E0 | 3 | 68.05 | 35.42 ± 0.74 | 39.02 ± 0.44 | +0.00 ± 0.00 | 32.63 ± 0.74 | 0.04999 | False | realised sigma (m) |
| Toronto-3D | noise | 0.05 | E1 | 3 | 69.08 | 36.60 ± 0.55 | 39.32 ± 0.43 | +1.18 ± 0.34 | 32.48 ± 0.55 | 0.04999 | False | realised sigma (m) |
| Toronto-3D | noise | 0.05 | E2 | 3 | 69.16 | 35.95 ± 0.87 | 39.16 ± 0.44 | +0.53 ± 0.23 | 33.22 ± 0.87 | 0.04999 | False | realised sigma (m) |
| Toronto-3D | noise | 0.05 | E3_CPAR | 3 | 69.24 | 35.79 ± 0.86 | 39.20 ± 0.43 | +0.37 ± 0.23 | 33.45 ± 0.86 | 0.04999 | False | realised sigma (m) |
| Toronto-3D | noise | 0.05 | LG_CPAR | 3 | 69.27 | 35.95 ± 0.83 | 39.07 ± 0.43 | +0.53 ± 0.23 | 33.32 ± 0.83 | 0.04999 | False | realised sigma (m) |
| Toronto-3D | occlusion | 0.1 | E0 | 3 | 67.71 | 68.21 ± 1.02 | 94.42 ± 0.25 | +0.00 ± 0.00 | -0.22 ± 0.77 | 0.12189 | True | realised removed fraction |
| Toronto-3D | occlusion | 0.1 | E1 | 3 | 68.26 | 69.17 ± 1.00 | 91.45 ± 0.28 | +0.96 ± 0.33 | -0.52 ± 0.67 | 0.12189 | True | realised removed fraction |
| Toronto-3D | occlusion | 0.1 | E2 | 3 | 68.61 | 69.16 ± 0.99 | 93.88 ± 0.18 | +0.95 ± 0.04 | -0.19 ± 0.68 | 0.12189 | True | realised removed fraction |
| Toronto-3D | occlusion | 0.1 | E3_CPAR | 3 | 68.70 | 69.21 ± 1.01 | 94.00 ± 0.20 | +1.01 ± 0.02 | -0.16 ± 0.70 | 0.12189 | True | realised removed fraction |
| Toronto-3D | occlusion | 0.1 | LG_CPAR | 3 | 68.71 | 69.27 ± 0.98 | 93.99 ± 0.20 | +1.06 ± 0.06 | -0.19 ± 0.66 | 0.12189 | True | realised removed fraction |
| Toronto-3D | occlusion | 0.2 | E0 | 3 | 68.26 | 67.68 ± 0.74 | 94.43 ± 0.31 | +0.00 ± 0.00 | -0.06 ± 0.40 | 0.21282 | True | realised removed fraction |
| Toronto-3D | occlusion | 0.2 | E1 | 3 | 69.33 | 68.57 ± 0.99 | 91.45 ± 0.55 | +0.89 ± 0.25 | -0.04 ± 0.44 | 0.21282 | True | realised removed fraction |
| Toronto-3D | occlusion | 0.2 | E2 | 3 | 69.34 | 68.67 ± 0.77 | 93.93 ± 0.35 | +0.99 ± 0.10 | -0.02 ± 0.28 | 0.21282 | True | realised removed fraction |
| Toronto-3D | occlusion | 0.2 | E3_CPAR | 3 | 69.42 | 68.67 ± 0.75 | 94.06 ± 0.33 | +0.99 ± 0.06 | 0.08 ± 0.29 | 0.21282 | True | realised removed fraction |
| Toronto-3D | occlusion | 0.2 | LG_CPAR | 3 | 69.48 | 68.74 ± 0.76 | 94.01 ± 0.37 | +1.06 ± 0.09 | 0.05 ± 0.26 | 0.21282 | True | realised removed fraction |
| Toronto-3D | occlusion | 0.3 | E0 | 3 | 67.88 | 67.37 ± 0.58 | 93.87 ± 0.07 | +0.00 ± 0.00 | 0.34 ± 0.63 | 0.30857 | True | realised removed fraction |
| Toronto-3D | occlusion | 0.3 | E1 | 3 | 68.52 | 68.20 ± 0.46 | 91.11 ± 0.31 | +0.83 ± 0.22 | 0.34 ± 0.21 | 0.30857 | True | realised removed fraction |
| Toronto-3D | occlusion | 0.3 | E2 | 3 | 68.81 | 68.30 ± 0.59 | 93.57 ± 0.04 | +0.93 ± 0.07 | 0.42 ± 0.55 | 0.30857 | True | realised removed fraction |
| Toronto-3D | occlusion | 0.3 | E3_CPAR | 3 | 68.95 | 68.30 ± 0.59 | 93.66 ± 0.06 | +0.93 ± 0.09 | 0.52 ± 0.56 | 0.30857 | True | realised removed fraction |
| Toronto-3D | occlusion | 0.3 | LG_CPAR | 3 | 69.00 | 68.38 ± 0.61 | 93.63 ± 0.06 | +1.01 ± 0.09 | 0.52 ± 0.56 | 0.30857 | True | realised removed fraction |
| Paris-Lille-3D | density | 0.25 | E0 | 3 | 81.07 | 81.42 ± 1.12 | 98.50 ± 0.17 | +0.00 ± 0.00 | -1.03 ± 0.70 | 0.25005 | False | realised removed fraction |
| Paris-Lille-3D | density | 0.25 | E1 | 3 | 82.48 | 82.43 ± 1.69 | 98.52 ± 0.18 | +1.02 ± 0.59 | -0.85 ± 1.14 | 0.25005 | False | realised removed fraction |
| Paris-Lille-3D | density | 0.25 | E2 | 3 | 82.40 | 82.34 ± 1.52 | 98.52 ± 0.17 | +0.92 ± 0.52 | -0.78 ± 1.11 | 0.25005 | False | realised removed fraction |
| Paris-Lille-3D | density | 0.25 | E3_CPAR | 3 | 82.58 | 82.57 ± 1.72 | 98.54 ± 0.18 | +1.15 ± 0.63 | -0.85 ± 1.22 | 0.25005 | False | realised removed fraction |
| Paris-Lille-3D | density | 0.25 | LG_CPAR | 3 | 82.74 | 82.72 ± 1.82 | 98.52 ± 0.20 | +1.30 ± 0.83 | -0.85 ± 1.34 | 0.25005 | False | realised removed fraction |
| Paris-Lille-3D | density | 0.5 | E0 | 3 | 79.91 | 77.10 ± 5.48 | 98.21 ± 0.05 | +0.00 ± 0.00 | 1.42 ± 3.66 | 0.50004 | False | realised removed fraction |
| Paris-Lille-3D | density | 0.5 | E1 | 3 | 81.13 | 78.21 ± 5.73 | 98.27 ± 0.06 | +1.11 ± 0.34 | 1.43 ± 4.19 | 0.50004 | False | realised removed fraction |
| Paris-Lille-3D | density | 0.5 | E2 | 3 | 81.23 | 78.43 ± 5.74 | 98.28 ± 0.06 | +1.34 ± 0.41 | 1.23 ± 4.03 | 0.50004 | False | realised removed fraction |
| Paris-Lille-3D | density | 0.5 | E3_CPAR | 3 | 81.16 | 78.39 ± 5.81 | 98.27 ± 0.06 | +1.29 ± 0.41 | 1.28 ± 4.29 | 0.50004 | False | realised removed fraction |
| Paris-Lille-3D | density | 0.5 | LG_CPAR | 3 | 81.57 | 78.46 ± 5.90 | 98.26 ± 0.08 | +1.36 ± 0.45 | 1.59 ± 4.35 | 0.50004 | False | realised removed fraction |
| Paris-Lille-3D | density | 0.75 | E0 | 3 | 79.29 | 77.47 ± 1.85 | 98.29 ± 0.24 | +0.00 ± 0.00 | 2.64 ± 0.57 | 0.74996 | False | realised removed fraction |
| Paris-Lille-3D | density | 0.75 | E1 | 3 | 80.40 | 78.33 ± 2.72 | 98.31 ± 0.27 | +0.86 ± 0.88 | 3.04 ± 1.00 | 0.74996 | False | realised removed fraction |
| Paris-Lille-3D | density | 0.75 | E2 | 3 | 80.60 | 78.56 ± 2.08 | 98.34 ± 0.24 | +1.09 ± 0.24 | 2.80 ± 0.48 | 0.74996 | False | realised removed fraction |
| Paris-Lille-3D | density | 0.75 | E3_CPAR | 3 | 80.78 | 78.94 ± 2.30 | 98.35 ± 0.26 | +1.47 ± 0.46 | 2.56 ± 0.62 | 0.74996 | False | realised removed fraction |
| Paris-Lille-3D | density | 0.75 | LG_CPAR | 3 | 80.97 | 78.55 ± 2.39 | 98.31 ± 0.26 | +1.08 ± 0.55 | 3.06 ± 0.77 | 0.74996 | False | realised removed fraction |
| Paris-Lille-3D | dropout | 0.1 | E0 | 3 | 80.01 | 80.15 ± 0.38 | 98.34 ± 0.02 | +0.00 ± 0.00 | -0.12 ± 0.36 | 0.10003 | False | realised removed fraction |
| Paris-Lille-3D | dropout | 0.1 | E1 | 3 | 81.16 | 80.98 ± 0.16 | 98.35 ± 0.04 | +0.83 ± 0.32 | 0.20 ± 0.15 | 0.10003 | False | realised removed fraction |
| Paris-Lille-3D | dropout | 0.1 | E2 | 3 | 81.22 | 81.08 ± 0.17 | 98.37 ± 0.03 | +0.93 ± 0.31 | 0.14 ± 0.17 | 0.10003 | False | realised removed fraction |
| Paris-Lille-3D | dropout | 0.1 | E3_CPAR | 3 | 81.27 | 81.09 ± 0.37 | 98.38 ± 0.03 | +0.94 ± 0.24 | 0.18 ± 0.37 | 0.10003 | False | realised removed fraction |
| Paris-Lille-3D | dropout | 0.1 | LG_CPAR | 3 | 81.49 | 81.43 ± 0.32 | 98.37 ± 0.02 | +1.28 ± 0.31 | 0.08 ± 0.30 | 0.10003 | False | realised removed fraction |
| Paris-Lille-3D | dropout | 0.3 | E0 | 3 | 80.02 | 81.17 ± 0.48 | 98.41 ± 0.04 | +0.00 ± 0.00 | -1.16 ± 0.50 | 0.29997 | False | realised removed fraction |
| Paris-Lille-3D | dropout | 0.3 | E1 | 3 | 81.12 | 81.92 ± 0.28 | 98.41 ± 0.01 | +0.75 ± 0.75 | -0.79 ± 0.26 | 0.29997 | False | realised removed fraction |
| Paris-Lille-3D | dropout | 0.3 | E2 | 3 | 81.19 | 82.04 ± 0.14 | 98.42 ± 0.01 | +0.86 ± 0.62 | -0.83 ± 0.13 | 0.29997 | False | realised removed fraction |
| Paris-Lille-3D | dropout | 0.3 | E3_CPAR | 3 | 81.24 | 82.10 ± 0.03 | 98.44 ± 0.01 | +0.92 ± 0.45 | -0.84 ± 0.04 | 0.29997 | False | realised removed fraction |
| Paris-Lille-3D | dropout | 0.3 | LG_CPAR | 3 | 81.46 | 82.27 ± 0.21 | 98.42 ± 0.02 | +1.10 ± 0.69 | -0.78 ± 0.20 | 0.29997 | False | realised removed fraction |
| Paris-Lille-3D | dropout | 0.5 | E0 | 3 | 80.09 | 81.16 ± 0.51 | 98.41 ± 0.04 | +0.00 ± 0.00 | -1.06 ± 0.50 | 0.50003 | False | realised removed fraction |
| Paris-Lille-3D | dropout | 0.5 | E1 | 3 | 81.23 | 82.11 ± 0.19 | 98.43 ± 0.03 | +0.94 ± 0.32 | -0.87 ± 0.17 | 0.50003 | False | realised removed fraction |
| Paris-Lille-3D | dropout | 0.5 | E2 | 3 | 81.25 | 82.10 ± 0.44 | 98.45 ± 0.03 | +0.94 ± 0.41 | -0.85 ± 0.43 | 0.50003 | False | realised removed fraction |
| Paris-Lille-3D | dropout | 0.5 | E3_CPAR | 3 | 81.29 | 82.16 ± 0.30 | 98.46 ± 0.03 | +1.00 ± 0.41 | -0.85 ± 0.31 | 0.50003 | False | realised removed fraction |
| Paris-Lille-3D | dropout | 0.5 | LG_CPAR | 3 | 81.54 | 82.20 ± 0.50 | 98.43 ± 0.05 | +1.04 ± 0.26 | -0.65 ± 0.49 | 0.50003 | False | realised removed fraction |
| Paris-Lille-3D | noise | 0.01 | E0 | 3 | 80.04 | 80.05 ± 0.59 | 98.35 ± 0.05 | +0.00 ± 0.00 | -0.02 ± 0.59 | 0.01 | False | realised sigma (m) |
| Paris-Lille-3D | noise | 0.01 | E1 | 3 | 81.18 | 79.88 ± 1.24 | 98.33 ± 0.07 | -0.17 ± 0.75 | 1.30 ± 1.24 | 0.01 | False | realised sigma (m) |
| Paris-Lille-3D | noise | 0.01 | E2 | 3 | 81.22 | 80.30 ± 0.94 | 98.36 ± 0.06 | +0.24 ± 0.46 | 0.93 ± 0.94 | 0.01 | False | realised sigma (m) |
| Paris-Lille-3D | noise | 0.01 | E3_CPAR | 3 | 81.28 | 80.47 ± 1.05 | 98.37 ± 0.06 | +0.41 ± 0.47 | 0.81 ± 1.05 | 0.01 | False | realised sigma (m) |
| Paris-Lille-3D | noise | 0.01 | LG_CPAR | 3 | 81.51 | 80.69 ± 1.04 | 98.35 ± 0.06 | +0.64 ± 0.48 | 0.82 ± 1.04 | 0.01 | False | realised sigma (m) |
| Paris-Lille-3D | noise | 0.03 | E0 | 3 | 80.04 | 67.29 ± 0.30 | 97.08 ± 0.05 | +0.00 ± 0.00 | 12.75 ± 0.30 | 0.03 | False | realised sigma (m) |
| Paris-Lille-3D | noise | 0.03 | E1 | 3 | 81.18 | 65.91 ± 0.17 | 97.03 ± 0.03 | -1.38 ± 0.19 | 15.27 ± 0.17 | 0.03 | False | realised sigma (m) |
| Paris-Lille-3D | noise | 0.03 | E2 | 3 | 81.22 | 65.62 ± 0.07 | 97.05 ± 0.03 | -1.67 ± 0.32 | 15.60 ± 0.07 | 0.03 | False | realised sigma (m) |
| Paris-Lille-3D | noise | 0.03 | E3_CPAR | 3 | 81.28 | 65.79 ± 0.18 | 97.05 ± 0.03 | -1.50 ± 0.15 | 15.49 ± 0.18 | 0.03 | False | realised sigma (m) |
| Paris-Lille-3D | noise | 0.03 | LG_CPAR | 3 | 81.51 | 65.82 ± 0.11 | 97.06 ± 0.03 | -1.47 ± 0.24 | 15.69 ± 0.11 | 0.03 | False | realised sigma (m) |
| Paris-Lille-3D | noise | 0.05 | E0 | 3 | 80.04 | 40.00 ± 0.23 | 90.87 ± 0.24 | +0.00 ± 0.00 | 40.03 ± 0.23 | 0.05 | False | realised sigma (m) |
| Paris-Lille-3D | noise | 0.05 | E1 | 3 | 81.18 | 38.62 ± 0.40 | 91.12 ± 0.24 | -1.39 ± 0.30 | 42.56 ± 0.40 | 0.05 | False | realised sigma (m) |
| Paris-Lille-3D | noise | 0.05 | E2 | 3 | 81.22 | 39.11 ± 0.31 | 91.16 ± 0.23 | -0.89 ± 0.19 | 42.11 ± 0.31 | 0.05 | False | realised sigma (m) |
| Paris-Lille-3D | noise | 0.05 | E3_CPAR | 3 | 81.28 | 39.45 ± 0.24 | 91.04 ± 0.23 | -0.55 ± 0.03 | 41.83 ± 0.24 | 0.05 | False | realised sigma (m) |
| Paris-Lille-3D | noise | 0.05 | LG_CPAR | 3 | 81.51 | 39.16 ± 0.28 | 91.17 ± 0.24 | -0.84 ± 0.12 | 42.35 ± 0.28 | 0.05 | False | realised sigma (m) |
| Paris-Lille-3D | occlusion | 0.1 | E0 | 3 | 80.17 | 81.15 ± 1.11 | 98.49 ± 0.19 | +0.00 ± 0.00 | 0.04 ± 0.27 | 0.10657 | True | realised removed fraction |
| Paris-Lille-3D | occlusion | 0.1 | E1 | 3 | 81.37 | 82.16 ± 1.50 | 98.52 ± 0.20 | +1.01 ± 0.41 | 0.50 ± 0.42 | 0.10657 | True | realised removed fraction |
| Paris-Lille-3D | occlusion | 0.1 | E2 | 3 | 81.39 | 81.89 ± 1.39 | 98.53 ± 0.20 | +0.74 ± 0.29 | 0.63 ± 0.45 | 0.10657 | True | realised removed fraction |
| Paris-Lille-3D | occlusion | 0.1 | E3_CPAR | 3 | 81.47 | 82.15 ± 1.43 | 98.54 ± 0.20 | +1.00 ± 0.32 | 0.48 ± 0.45 | 0.10657 | True | realised removed fraction |
| Paris-Lille-3D | occlusion | 0.1 | LG_CPAR | 3 | 81.67 | 82.19 ± 1.25 | 98.52 ± 0.19 | +1.04 ± 0.38 | 0.55 ± 0.58 | 0.10657 | True | realised removed fraction |
| Paris-Lille-3D | occlusion | 0.2 | E0 | 3 | 81.93 | 79.40 ± 2.56 | 98.36 ± 0.23 | +0.00 ± 0.00 | 0.72 ± 0.57 | 0.20353 | True | realised removed fraction |
| Paris-Lille-3D | occlusion | 0.2 | E1 | 3 | 83.19 | 80.52 ± 1.97 | 98.40 ± 0.21 | +1.12 ± 0.59 | 1.17 ± 0.52 | 0.20353 | True | realised removed fraction |
| Paris-Lille-3D | occlusion | 0.2 | E2 | 3 | 82.92 | 80.59 ± 1.86 | 98.41 ± 0.20 | +1.19 ± 0.71 | 0.95 ± 0.50 | 0.20353 | True | realised removed fraction |
| Paris-Lille-3D | occlusion | 0.2 | E3_CPAR | 3 | 83.14 | 80.44 ± 2.12 | 98.42 ± 0.21 | +1.04 ± 0.46 | 1.20 ± 0.59 | 0.20353 | True | realised removed fraction |
| Paris-Lille-3D | occlusion | 0.2 | LG_CPAR | 3 | 83.47 | 80.73 ± 1.87 | 98.39 ± 0.21 | +1.33 ± 0.74 | 1.15 ± 0.28 | 0.20353 | True | realised removed fraction |
| Paris-Lille-3D | occlusion | 0.3 | E0 | 3 | 80.32 | 79.31 ± 2.39 | 98.34 ± 0.21 | +0.00 ± 0.00 | 0.96 ± 2.48 | 0.30305 | True | realised removed fraction |
| Paris-Lille-3D | occlusion | 0.3 | E1 | 3 | 81.58 | 80.10 ± 2.79 | 98.34 ± 0.22 | +0.80 ± 0.41 | 1.42 ± 2.83 | 0.30305 | True | realised removed fraction |
| Paris-Lille-3D | occlusion | 0.3 | E2 | 3 | 81.25 | 80.35 ± 2.89 | 98.39 ± 0.21 | +1.04 ± 0.52 | 1.17 ± 2.71 | 0.30305 | True | realised removed fraction |
| Paris-Lille-3D | occlusion | 0.3 | E3_CPAR | 3 | 81.50 | 79.85 ± 3.38 | 98.38 ± 0.21 | +0.55 ± 0.99 | 1.75 ± 3.28 | 0.30305 | True | realised removed fraction |
| Paris-Lille-3D | occlusion | 0.3 | LG_CPAR | 3 | 81.68 | 80.55 ± 3.01 | 98.38 ± 0.20 | +1.24 ± 0.70 | 1.15 ± 3.01 | 0.30305 | True | realised removed fraction |


## 11E.7 Figure value verification

214 plotted values re-derived from their source tables; 0 mismatches (audits/FIGURE_VALUE_CHECK.json).

## Research questions

**1. Latency of E1 and LG-CPAR under standardized input sizes**  
_Evidence: verified measurement_

- Toronto-3D: E1 4,096 cand. 0.321 ± 0.009 ms (P95 0.336); E1 65,536 cand. 3.072 ± 0.009 ms (P95 3.089); LG_CPAR 4,096 cand. 0.456 ± 0.011 ms (P95 0.476); LG_CPAR 65,536 cand. 3.268 ± 0.022 ms (P95 3.302); fixed-input 16,384-voxel block E0 1469 ± 3 ms (input incl. support 241,719); fixed-input 16,384-voxel block E1 3682 ± 10 ms (input incl. support 241,719); fixed-input 16,384-voxel block LG_CPAR 3473 ± 14 ms (input incl. support 241,719); full scene warm E1/all 64.9 ± 0.1 s; full scene warm E0/all 26.3 ± 0.1 s; full scene warm LG_CPAR/gated 29.3 ± 0.1 s; full scene warm LG_CPAR/all 61.5 ± 0.2 s; full scene warm E3_CPAR/all 61.6 ± 0.3 s.
- Paris-Lille-3D: E1 4,096 cand. 0.299 ± 0.006 ms (P95 0.308); E1 65,536 cand. 3.032 ± 0.042 ms (P95 3.093); LG_CPAR 4,096 cand. 0.473 ± 0.019 ms (P95 0.511); LG_CPAR 65,536 cand. 3.291 ± 0.030 ms (P95 3.349); fixed-input 16,384-voxel block E0 2583 ± 5 ms (input incl. support 390,987); fixed-input 16,384-voxel block E1 6285 ± 23 ms (input incl. support 390,987); fixed-input 16,384-voxel block LG_CPAR 5828 ± 19 ms (input incl. support 390,987); full scene warm E1/all 86.6 ± 0.3 s; full scene warm E0/all 34.4 ± 0.0 s; full scene warm LG_CPAR/gated 37.9 ± 0.3 s; full scene warm LG_CPAR/all 80.4 ± 0.0 s; full scene warm E3_CPAR/all 80.4 ± 0.1 s.

**2. Computational overhead of the language-guided modulation**  
_Evidence: verified measurement; the language prior itself is a frozen buffer (0 online LLM calls), so LG-CPAR and E3-CPAR have identical cost by construction - the overhead is that of the class-pair modulation_

- Toronto-3D, 4,096 candidates: LG-CPAR 0.456 ms vs identical-architecture neutral prior E3-CPAR 0.459 ms (Δ -0.003 ms) and vs the unmodulated E2 head 0.318 ms (Δ +0.138 ms, +43.4 %); instrumented modulation part 0.156 ms; extra parameters 1,386 (modulator) on 110,251.
- Toronto-3D, 65,536 candidates: LG-CPAR 3.268 ms vs identical-architecture neutral prior E3-CPAR 3.260 ms (Δ +0.007 ms) and vs the unmodulated E2 head 2.970 ms (Δ +0.298 ms, +10.0 %); instrumented modulation part 0.307 ms; extra parameters 1,386 (modulator) on 110,251.
- Paris-Lille-3D, 4,096 candidates: LG-CPAR 0.473 ms vs identical-architecture neutral prior E3-CPAR 0.447 ms (Δ +0.026 ms) and vs the unmodulated E2 head 0.299 ms (Δ +0.174 ms, +58.4 %); instrumented modulation part 0.163 ms; extra parameters 1,386 (modulator) on 110,539.
- Paris-Lille-3D, 65,536 candidates: LG-CPAR 3.291 ms vs identical-architecture neutral prior E3-CPAR 3.281 ms (Δ +0.009 ms) and vs the unmodulated E2 head 2.975 ms (Δ +0.316 ms, +10.6 %); instrumented modulation part 0.306 ms; extra parameters 1,386 (modulator) on 110,539.

**3. Stability of the six previous-work architectures across three seeds**  
_Evidence: verified measurement (3 seeds: descriptive, not a significance test)_

- Toronto-3D held-out mIoU SD over seeds: DGCNN 69.28 ± 0.23 (range 0.45 pp, n=3), RandLA-Net 67.94 ± 0.44 (range 0.84 pp, n=3), PointNet++ MSG 67.47 ± 0.90 (range 1.59 pp, n=3), KPConv 67.95 ± 1.10 (range 1.93 pp, n=3), LitePT 73.60 ± 1.23 (range 2.45 pp, n=3), PTv3 72.55 ± 1.23 (range 2.22 pp, n=3). Most stable: DGCNN; least stable: PTv3.
- Paris-Lille-3D held-out mIoU SD over seeds: LitePT 86.49 ± 0.06 (range 0.12 pp, n=3), DGCNN 72.01 ± 0.56 (range 1.10 pp, n=3), PointNet++ MSG 78.08 ± 1.21 (range 2.34 pp, n=3), RandLA-Net 74.31 ± 1.79 (range 3.31 pp, n=3), PTv3 80.88 ± 2.34 (range 4.49 pp, n=3), KPConv 70.26 ± 3.94 (range 7.87 pp, n=3). Most stable: LitePT; least stable: KPConv.

**4. Is LG-CPAR effective across backbone architectures?**  
_Evidence: decision rule: 'effective' for a cell = positive paired delta in all seeds on held-out; 'not shown' otherwise. With 3 seeds no significance claim is made._

- 12/12 backbone×dataset cells improve on held-out in every seed pair; 9/12 have a 95 % t-interval of the paired delta above 0; 0 cells have a mean delta ≤ 0.
- PointNet++ MSG / Toronto-3D: held-out Δ +1.00 ± 0.21 pp (seeds: +1.22, +0.99, +0.79); validation Δ +0.63 pp; top-2 oracle headroom in the gate +4.93 pp
- PointNet++ MSG / Paris-Lille-3D: held-out Δ +2.25 ± 0.85 pp (seeds: +1.47, +3.15, +2.11); validation Δ +1.09 pp; top-2 oracle headroom in the gate +8.84 pp
- DGCNN / Toronto-3D: held-out Δ +1.11 ± 0.29 pp (seeds: +0.95, +0.92, +1.45); validation Δ +0.93 pp; top-2 oracle headroom in the gate +6.43 pp
- DGCNN / Paris-Lille-3D: held-out Δ +3.53 ± 0.76 pp (seeds: +4.31, +3.48, +2.79); validation Δ +1.95 pp; top-2 oracle headroom in the gate +9.89 pp
- RandLA-Net / Toronto-3D: held-out Δ +0.29 ± 0.35 pp (seeds: +0.04, +0.69, +0.13); validation Δ +0.20 pp; top-2 oracle headroom in the gate +4.05 pp
- RandLA-Net / Paris-Lille-3D: held-out Δ +0.94 ± 0.37 pp (seeds: +1.37, +0.80, +0.66); validation Δ +1.23 pp; top-2 oracle headroom in the gate +7.09 pp
- KPConv / Toronto-3D: held-out Δ +1.53 ± 0.39 pp (seeds: +1.29, +1.32, +1.97); validation Δ +0.64 pp; top-2 oracle headroom in the gate +4.46 pp
- KPConv / Paris-Lille-3D: held-out Δ +3.59 ± 0.99 pp (seeds: +3.18, +4.73, +2.87); validation Δ +2.03 pp; top-2 oracle headroom in the gate +6.16 pp
- PTv3 / Toronto-3D: held-out Δ +0.65 ± 0.36 pp (seeds: +0.65, +0.30, +1.01); validation Δ +0.49 pp; top-2 oracle headroom in the gate +5.21 pp
- PTv3 / Paris-Lille-3D: held-out Δ +2.35 ± 0.51 pp (seeds: +2.93, +1.96, +2.16); validation Δ +1.18 pp; top-2 oracle headroom in the gate +7.19 pp
- LitePT / Toronto-3D: held-out Δ +0.27 ± 0.07 pp (seeds: +0.35, +0.24, +0.21); validation Δ +0.20 pp; top-2 oracle headroom in the gate +4.87 pp
- LitePT / Paris-Lille-3D: held-out Δ +1.51 ± 0.82 pp (seeds: +1.83, +2.12, +0.58); validation Δ +0.61 pp; top-2 oracle headroom in the gate +7.03 pp

**5. Which backbone benefits most?**  
_Evidence: ranking of mean paired held-out deltas (descriptive)_

- Toronto-3D: KPConv (held-out Δ +1.53 ± 0.39 pp)
- Paris-Lille-3D: KPConv (held-out Δ +3.59 ± 0.99 pp)

**6. Which backbone benefits least or deteriorates?**  
_Evidence: ranking of mean paired held-out deltas (descriptive)_

- Toronto-3D: LitePT (held-out Δ +0.27 ± 0.07 pp)
- Paris-Lille-3D: RandLA-Net (held-out Δ +0.94 ± 0.37 pp)

**7. Does LG-CPAR improve robustness to noise, missing points, reduced density and occlusion?**  
_Evidence: rule: 'improves robustness' requires a larger LG−E0 gap under corruption than on clean data AND higher retention; a constant gap means the clean-data gain is preserved, not that robustness improved. Seed-42 family only; custom corruptions (not Robo3D)._

- Toronto-3D (PointNet++ seed-42 family): noise: LG−E0 +0.50 pp (clean +1.22 pp), retention LG 77.2 % vs E0 77.8 %; dropout: LG−E0 +0.75 pp (clean +1.22 pp), retention LG 97.5 % vs E0 98.1 %; density: LG−E0 +0.72 pp (clean +1.22 pp), retention LG 94.4 % vs E0 95.0 %; occlusion: LG−E0 +1.04 pp (clean +1.22 pp), retention LG 99.8 % vs E0 100.0 %.
- Paris-Lille-3D (PointNet++ seed-42 family): noise: LG−E0 -0.56 pp (clean +1.47 pp), retention LG 75.9 % vs E0 78.0 %; dropout: LG−E0 +1.14 pp (clean +1.47 pp), retention LG 100.6 % vs E0 101.0 %; density: LG−E0 +1.25 pp (clean +1.47 pp), retention LG 98.4 % vs E0 98.7 %; occlusion: LG−E0 +1.21 pp (clean +1.47 pp), retention LG 98.8 % vs E0 99.3 %.

**8. Does LG-CPAR preserve its parameter-efficiency advantage?**  
_Evidence: verified counts; the per-backbone feature caches (extraction + semantic context) are the dominant non-parametric cost and are reported in T11C_08_

- DGCNN / Paris-Lille-3D: head 143,435 parameters (adapter 32,896, modulator 1,386) = 14.61 % of the frozen backbone (981,760)
- DGCNN / Toronto-3D: head 143,147 parameters (adapter 32,896, modulator 1,386)
- KPConv / Paris-Lille-3D: head 110,539 parameters (adapter 0, modulator 1,386) = 0.60 % of the frozen backbone (18,341,129)
- KPConv / Toronto-3D: head 110,251 parameters (adapter 0, modulator 1,386) = 0.60 % of the frozen backbone (18,341,000)
- LitePT / Paris-Lille-3D: head 119,883 parameters (adapter 9,344, modulator 1,386) = 0.94 % of the frozen backbone (12,700,089)
- LitePT / Toronto-3D: head 119,595 parameters (adapter 9,344, modulator 1,386) = 0.94 % of the frozen backbone (12,700,016)
- PTv3 / Paris-Lille-3D: head 118,859 parameters (adapter 8,320, modulator 1,386) = 0.26 % of the frozen backbone (46,154,857)
- PTv3 / Toronto-3D: head 118,571 parameters (adapter 8,320, modulator 1,386) = 0.26 % of the frozen backbone (46,154,792)
- PointNet++ MSG / Paris-Lille-3D: head 110,539 parameters (adapter 0, modulator 1,386) = 5.87 % of the frozen backbone (1,882,465)
- PointNet++ MSG / Toronto-3D: head 110,251 parameters (adapter 0, modulator 1,386)
- RandLA-Net / Paris-Lille-3D: head 114,763 parameters (adapter 4,224, modulator 1,386) = 2.30 % of the frozen backbone (4,984,073)
- RandLA-Net / Toronto-3D: head 114,475 parameters (adapter 4,224, modulator 1,386) = 2.30 % of the frozen backbone (4,984,040)

**9. Main computational bottlenecks**  
_Evidence: verified measurement (warm, mean of 5 runs)_

- Toronto-3D E0/all: total 26.3 s; largest backbone 25.6 s (98 %), load_voxels_kdtree 0.5 s (2 %)
- Toronto-3D E1/all: total 64.9 s; largest context 34.8 s (54 %), backbone 25.4 s (39 %)
- Toronto-3D E3_CPAR/all: total 61.6 s; largest context 34.9 s (57 %), backbone 25.3 s (41 %)
- Toronto-3D LG_CPAR/all: total 61.5 s; largest context 34.8 s (57 %), backbone 25.4 s (41 %)
- Toronto-3D LG_CPAR/gated: total 29.3 s; largest backbone 25.5 s (87 %), context 2.6 s (9 %)
- Paris-Lille-3D E0/all: total 34.4 s; largest backbone 33.6 s (98 %), load_voxels_kdtree 0.6 s (2 %)
- Paris-Lille-3D E1/all: total 86.6 s; largest context 45.3 s (52 %), backbone 33.3 s (38 %)
- Paris-Lille-3D E3_CPAR/all: total 80.4 s; largest context 45.3 s (56 %), backbone 33.4 s (42 %)
- Paris-Lille-3D LG_CPAR/all: total 80.4 s; largest context 45.3 s (56 %), backbone 33.4 s (42 %)
- Paris-Lille-3D LG_CPAR/gated: total 37.9 s; largest backbone 33.0 s (87 %), context 3.3 s (9 %)

**10. Conclusions sufficiently supported for the conference paper**  
_Evidence: classification of evidence_

- Supported: LG-CPAR, applied unchanged (frozen operating point) to the frozen backbones, improves held-out mIoU in every seed pair for 12/12 backbone×dataset cells (T11C_05).
- Supported: Refinement-head latency is in the millisecond range for up to 65,536 candidates; the end-to-end cost is dominated by the backbone and the context-feature computation (T11A_03/04).
- Supported: Multi-seed means ± SD (n=3) for the six previous-work baselines (T11B_00/04) can replace the single-seed Stage 10 numbers, described as reproducibility / training stability.
- Hypothesis / not established: LG-CPAR minus the matched neutral-prior control (held-out, per-seed paired): mean differences from -0.27 to +0.34 pp; 1/12 cells have a 95 % t-interval above 0. Evidence for an independent prior contribution is limited to those cells (3 seeds).
- Limitation: Held-out scenes L002 / Lille2 were inspected in Stages 08-10; Stage 11 extends evaluation, it is not an untouched final test.
- Limitation: Three seeds: SDs and t-intervals are descriptive; no significance claims.
- Limitation: Corruptions are custom (not Robo3D) and evaluated on the PointNet++ seed-42 family only.
- Limitation: Latency on one shared RTX 3090; contention (if any) is recorded per row (T11A_*).
- Limitation: Non-PointNet++ backbones use their native coverage inference as the matched reference; the PointNet++ reference is the Stage 03 multipass_r2 protocol.

## Verification audit

PASS 764, FAIL 16, PENDING 0 (details: audits/VERIFICATION.md / .json).

| group | check | status | detail |
|---|---|---|---|
| alignment | PointNet2_MSG/Toronto3D/seed123 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9772126144455747 |
| alignment | PointNet2_MSG/Toronto3D/seed123 heldout cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9813327868459484 |
| alignment | PointNet2_MSG/Toronto3D/seed2027 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9772749303606334 |
| alignment | PointNet2_MSG/Toronto3D/seed2027 heldout cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9812235050365988 |
| alignment | PointNet2_MSG/ParisLille3D/seed123 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9894370929159536 |
| alignment | PointNet2_MSG/ParisLille3D/seed123 heldout cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9890678119469369 |
| alignment | PointNet2_MSG/ParisLille3D/seed2027 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9881423779968826 |
| alignment | PointNet2_MSG/ParisLille3D/seed2027 heldout cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9885090596663245 |
| alignment | RandLANet/Toronto3D/seed42 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999989347706828 |
| alignment | RandLANet/Toronto3D/seed2027 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999994673853414 |
| alignment | KPConv/Toronto3D/seed42 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999659126618483 |
| alignment | KPConv/Toronto3D/seed123 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999440754608449 |
| alignment | KPConv/Toronto3D/seed2027 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999494016074311 |
| alignment | KPConv/ParisLille3D/seed42 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999425299538033 |
| alignment | KPConv/ParisLille3D/seed123 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999667853725402 |
| alignment | KPConv/ParisLille3D/seed2027 validation cached features/logits top-1 == BASE prediction | FAIL | agreement 0.9999626335441079 |


## Artifacts

Tables: results/stage11/tables (T11A-T11D CSV). Figures: results/stage11/figures (PNG 600 dpi + PDF + SVG, plotted data in figures/data, MATLAB sources in figures/matlab - rendered with matplotlib; MATLAB is not installed). Paper-ready subset: results/stage11/paper_ready. Workbook: Stage11_Complete_Evaluation.xlsx.
