# Stage 08 — computational efficiency

Same GPU (shared RTX 3090), bf16, eval mode. End-to-end = backbone (R2 cache build or original coverage inference) + context descriptors + refinement head + raw-point reconstruction. Cached head time alone is NOT deployment latency. All inference ran with a socket guard (no network).

**T27_efficiency** — Computational efficiency on the held-out scene (seconds; cached refinement time is not deployment latency)

| dataset | method | parameters_total | trainable_historical | frozen_backbone_parameters | head_seconds | head_seconds_sd | backbone_or_model_seconds | context_seconds | reconstruction_seconds | end_to_end_seconds | raw_points_per_second | forward_only_points_per_second | peak_vram_GB | forward_passes | prior_bank_bytes | checkpoint_MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto3D | PointNet2_MSG | 1882336 | 1882336 | 0 | N/A | N/A | 8.525 | 0.000 | 0.090 | 8.615 | 1159378.916 | 976688.499 | 0.668 | 1 per coverage block | 0 | N/A |
| Toronto3D | DGCNN | 981504 | 981504 | 0 | N/A | N/A | 6.602 | 0.000 | 0.090 | 6.692 | 1492430.931 | 736577.821 | 3.189 | 1 per coverage block | 0 | N/A |
| Toronto3D | RandLANet | 4984040 | 4984040 | 0 | N/A | N/A | 10.418 | 0.000 | 0.090 | 10.508 | 950506.674 | 4391961.293 | 1.330 | 1 per coverage block | 0 | N/A |
| Toronto3D | KPConv | 18341000 | 18341000 | 0 | N/A | N/A | 17.556 | 0.000 | 0.090 | 17.646 | 565995.346 | 1409432.152 | 2.057 | 1 per coverage block | 0 | N/A |
| Toronto3D | E0 | 1882336 | 0 | 1882336 | N/A | N/A | 31.270 | 0.000 | 0.090 | 31.360 | 318483.844 | N/A | 4.266 | 8 per block (R=2 x 4 subsets) | 0 | N/A |
| Toronto3D | E1 | 1991201 | 108865 | 1882336 | 0.186 | 0.004 | 31.270 | 55.922 | 0.090 | 87.468 | 114184.834 | N/A | 6.323 | 8 per block (backbone) + 1 head pass per voxel | 0 | 0.426 |
| Toronto3D | E2 | 1991201 | 108865 | 1882336 | 0.187 | 0.005 | 31.270 | 55.922 | 0.090 | 87.469 | 114183.551 | N/A | 6.323 | 8 per block (backbone) + 1 head pass per voxel | 0 | 0.426 |
| Toronto3D | E3_CPAR | 1992587 | 110251 | 1882336 | 0.203 | 0.004 | 31.270 | 55.922 | 0.090 | 87.485 | 114163.198 | N/A | 6.379 | 8 per block (backbone) + 1 head pass per voxel | 2560 | 0.437 |
| Toronto3D | E4_Rule | 1992587 | 110251 | 1882336 | 0.202 | 0.001 | 31.270 | 55.922 | 0.090 | 87.484 | 114164.535 | N/A | 6.379 | 8 per block (backbone) + 1 head pass per voxel | 2560 | 0.437 |
| Toronto3D | E4_LG_CPAR | 1992587 | 110251 | 1882336 | 0.203 | 0.004 | 31.270 | 55.922 | 0.090 | 87.485 | 114162.465 | N/A | 6.379 | 8 per block (backbone) + 1 head pass per voxel | 2560 | 0.437 |
| Toronto3D | E5_Dynamic | 2000277 | 117941 | 1882336 | 0.215 | 0.000 | 31.270 | 55.922 | 0.090 | 87.497 | 114147.368 | N/A | 6.491 | 8 per block (backbone) + 1 head pass per voxel | 2560 | 0.467 |
| Toronto3D | E6_Dynamic_Rule | 2000277 | 117941 | 1882336 | 0.216 | 0.002 | 31.270 | 55.922 | 0.090 | 87.498 | 114146.033 | N/A | 6.491 | 8 per block (backbone) + 1 head pass per voxel | 2560 | 0.467 |
| Toronto3D | E6_Dynamic_LG | 2000277 | 117941 | 1882336 | 0.218 | 0.004 | 31.270 | 55.922 | 0.090 | 87.500 | 114142.811 | N/A | 6.491 | 8 per block (backbone) + 1 head pass per voxel | 2560 | 0.467 |
| Toronto3D | E2_CrossFit | 1991201 | 108865 | 1882336 | 0.189 | 0.007 | 31.270 | 55.922 | 0.090 | 87.470 | 114181.619 | N/A | 6.323 | 8 per block (backbone) + 1 head pass per voxel | 0 | 0.426 |
| ParisLille3D | PointNet2_MSG | 1882465 | 1882465 | 0 | N/A | N/A | 8.196 | 0.000 | 0.331 | 8.527 | 2488890.828 | 961289.663 | 0.734 | 1 per coverage block | 0 | N/A |
| ParisLille3D | DGCNN | 981760 | 981760 | 0 | N/A | N/A | 8.148 | 0.000 | 0.331 | 8.479 | 2502871.598 | 734213.365 | 3.255 | 1 per coverage block | 0 | N/A |
| ParisLille3D | RandLANet | 4984073 | 4984073 | 0 | N/A | N/A | 12.502 | 0.000 | 0.331 | 12.833 | 1653711.230 | 4393407.102 | 1.395 | 1 per coverage block | 0 | N/A |
| ParisLille3D | KPConv | 18341129 | 18341129 | 0 | N/A | N/A | 15.890 | 0.000 | 0.331 | 16.221 | 1308358.437 | 2152882.557 | 1.802 | 1 per coverage block | 0 | N/A |
| ParisLille3D | E0 | 1882465 | 0 | 1882465 | N/A | N/A | 39.468 | 0.000 | 0.331 | 39.799 | 533238.727 | N/A | 5.579 | 8 per block (R=2 x 4 subsets) | 0 | N/A |
| ParisLille3D | E1 | 1991618 | 109153 | 1882465 | 0.244 | 0.005 | 39.468 | 60.190 | 0.331 | 100.234 | 211730.842 | N/A | 6.857 | 8 per block (backbone) + 1 head pass per voxel | 0 | 0.428 |
| ParisLille3D | E2 | 1991618 | 109153 | 1882465 | 0.246 | 0.006 | 39.468 | 60.190 | 0.331 | 100.236 | 211727.060 | N/A | 6.857 | 8 per block (backbone) + 1 head pass per voxel | 0 | 0.428 |
| ParisLille3D | E3_CPAR | 1993004 | 110539 | 1882465 | 0.268 | 0.008 | 39.468 | 60.190 | 0.331 | 100.258 | 211680.412 | N/A | 6.913 | 8 per block (backbone) + 1 head pass per voxel | 3240 | 0.439 |
| ParisLille3D | E4_Rule | 1993004 | 110539 | 1882465 | 0.264 | 0.001 | 39.468 | 60.190 | 0.331 | 100.254 | 211688.584 | N/A | 6.913 | 8 per block (backbone) + 1 head pass per voxel | 3240 | 0.439 |
| ParisLille3D | E4_LG_CPAR | 1993004 | 110539 | 1882465 | 0.266 | 0.003 | 39.468 | 60.190 | 0.331 | 100.255 | 211685.785 | N/A | 6.913 | 8 per block (backbone) + 1 head pass per voxel | 3240 | 0.439 |
| ParisLille3D | E5_Dynamic | 2000822 | 118357 | 1882465 | 0.283 | 0.001 | 39.468 | 60.190 | 0.331 | 100.272 | 211649.925 | N/A | 7.025 | 8 per block (backbone) + 1 head pass per voxel | 3240 | 0.470 |
| ParisLille3D | E6_Dynamic_Rule | 2000822 | 118357 | 1882465 | 0.285 | 0.003 | 39.468 | 60.190 | 0.331 | 100.274 | 211645.440 | N/A | 7.025 | 8 per block (backbone) + 1 head pass per voxel | 3240 | 0.470 |
| ParisLille3D | E6_Dynamic_LG | 2000822 | 118357 | 1882465 | 0.282 | 0.000 | 39.468 | 60.190 | 0.331 | 100.271 | 211651.452 | N/A | 7.025 | 8 per block (backbone) + 1 head pass per voxel | 3240 | 0.470 |
| ParisLille3D | E2_CrossFit | 1991618 | 109153 | 1882465 | 0.244 | 0.004 | 39.468 | 60.190 | 0.331 | 100.233 | 211732.237 | N/A | 6.857 | 8 per block (backbone) + 1 head pass per voxel | 0 | 0.428 |


**T28_decision_matrix** — Final research decision matrix (held-out, validation_best; no aggregate score)

| method | Toronto3D_mIoU | Toronto3D_OA | Toronto3D_rare3_classes | Toronto3D_harmful_raw | Toronto3D_net_raw | ParisLille3D_mIoU | ParisLille3D_OA | ParisLille3D_rare3_classes | ParisLille3D_harmful_raw | ParisLille3D_net_raw | seed_sd_mIoU_pp_mean | val_minus_heldout_gap_pp_mean | rare3_mean_IoU | extra_params_vs_backbone | head_seconds_heldout | complexity | api_dependence | llm_evidence_role | LG_minus_Rule_pp | nondominated_accuracy_4metrics |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PointNet2_MSG | 0.6698 | 0.9400 | Fence, Utility_line, Pole | 0.0000 | 0.0000 | 0.7845 | 0.9829 | Bollard, Pedestrian, Barrier | 0.0000 | 0.0000 | N/A | 10.3411 | 0.6057 | 0 | N/A | low | none | n/a | N/A | False |
| DGCNN | 0.6926 | 0.9465 | Fence, Utility_line, Pole | 0.0000 | 0.0000 | 0.7150 | 0.9803 | Bollard, Pedestrian, Barrier | 0.0000 | 0.0000 | N/A | 6.9653 | 0.5932 | 0 | N/A | low | none | n/a | N/A | True |
| RandLANet | 0.6843 | 0.9511 | Fence, Utility_line, Pole | 0.0000 | 0.0000 | 0.7351 | 0.9803 | Bollard, Pedestrian, Barrier | 0.0000 | 0.0000 | N/A | 9.3711 | 0.5808 | 0 | N/A | low | none | n/a | N/A | True |
| KPConv | 0.6735 | 0.9461 | Fence, Utility_line, Pole | 0.0000 | 0.0000 | 0.7054 | 0.9581 | Bollard, Pedestrian, Barrier | 0.0000 | 0.0000 | N/A | 8.6621 | 0.5477 | 0 | N/A | low | none | n/a | N/A | False |
| E0 | 0.6805 | 0.9430 | Fence, Utility_line, Pole | 0.0000 | 0.0000 | 0.8004 | 0.9835 | Bollard, Pedestrian, Barrier | 0.0000 | 0.0000 | N/A | 9.5566 | 0.6261 | 0 | N/A | low (inference protocol only) | none | n/a | N/A | True |
| E1 | 0.6911 | 0.9114 | Fence, Utility_line, Pole | 483076.3333 | -315300.0000 | 0.8123 | 0.9842 | Bollard, Pedestrian, Barrier | 47631.3333 | 13089.6667 | 0.2613 | 9.1380 | 0.6541 | 108865 | 0.2153 | medium (context branch + Top-2 head) | none | n/a | N/A | False |
| E2 | 0.6917 | 0.9368 | Fence, Utility_line, Pole | 144053.6667 | -61879.3333 | 0.8139 | 0.9841 | Bollard, Pedestrian, Barrier | 53759.6667 | 12663.3333 | 0.2523 | 9.3046 | 0.6551 | 108865 | 0.2167 | medium (E1 + label-free margin gate) | none | n/a | N/A | False |
| E3_CPAR | 0.6923 | 0.9365 | Fence, Utility_line, Pole | 143789.3333 | -65178.6667 | 0.8150 | 0.9844 | Bollard, Pedestrian, Barrier | 42295.6667 | 17118.0000 | 0.1280 | 9.2280 | 0.6556 | 110251 | 0.2356 | higher (E2 + pair modulator) | none | control (neutral prior) | N/A | True |
| E4_Rule | 0.6926 | 0.9353 | Fence, Utility_line, Pole | 152095.6667 | -76816.3333 | 0.8150 | 0.9843 | Bollard, Pedestrian, Barrier | 50833.6667 | 15924.3333 | 0.1311 | 9.2049 | 0.6543 | 110251 | 0.2331 | higher (E2 + pair modulator + rule prior) | none | control (rule prior) | N/A | True |
| E4_LG_CPAR | 0.6925 | 0.9366 | Fence, Utility_line, Pole | 143117.6667 | -63459.6667 | 0.8160 | 0.9842 | Bollard, Pedestrian, Barrier | 51554.3333 | 14581.3333 | 0.1197 | 9.1966 | 0.6548 | 110251 | 0.2346 | higher (E2 + pair modulator + GPT prior) | offline prior generated once (USD 0.249); inference offline | see LG−Rule | Toronto3D: -0.009; ParisLille3D: +0.106 | True |
| E5_Dynamic | 0.6926 | 0.9364 | Fence, Utility_line, Pole | 147564.6667 | -65493.3333 | 0.8135 | 0.9841 | Bollard, Pedestrian, Barrier | 49859.0000 | 12079.3333 | 0.1136 | 9.2557 | 0.6543 | 117941 | 0.2488 | highest (E2 + dynamic encoder + gates) | none | control (neutral prior) | N/A | True |
| E6_Dynamic_Rule | 0.6919 | 0.9374 | Fence, Utility_line, Pole | 134380.6667 | -56074.0000 | 0.8156 | 0.9843 | Bollard, Pedestrian, Barrier | 50427.6667 | 15987.3333 | 0.1138 | 9.2261 | 0.6544 | 117941 | 0.2504 | highest (dynamic + rule prior) | none | control (rule prior) | N/A | True |
| E6_Dynamic_LG | 0.6924 | 0.9370 | Fence, Utility_line, Pole | 140038.6667 | -60228.6667 | 0.8142 | 0.9843 | Bollard, Pedestrian, Barrier | 47624.6667 | 15341.6667 | 0.1697 | 9.2465 | 0.6538 | 117941 | 0.2502 | highest (dynamic + GPT prior) | offline prior reused from Stage 07R; inference offline | see LG−Rule | Toronto3D: +0.051; ParisLille3D: -0.144 | True |

