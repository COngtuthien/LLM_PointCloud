# Stage 08 — previous-work baselines (local re-implementations)

Local re-implementations trained by this project (seed 42, XYZ only); NOT published pretrained models and NOT an official benchmark. best.pth held-out results had already been reported historically; Stage 08 reproduces them (T04) and adds last.pth (never evaluated on held-out before).

**T04_reproduction** — Reproduction of historical metrics (fractions; abs_diff in fraction units)

| dataset | model | what | historical | stage08 | abs_diff |
|---|---|---|---|---|---|
| Toronto3D | PointNet2_MSG | held-out mIoU (best.pth) | 0.669832 | 0.669832 | 0.000000 |
| Toronto3D | PointNet2_MSG | held-out OA (best.pth) | 0.940012 | 0.940012 | 0.000000 |
| Toronto3D | PointNet2_MSG | validation mIoU (best.pth) | 0.762138 | 0.762138 | 0.000000 |
| Toronto3D | DGCNN | held-out mIoU (best.pth) | 0.692602 | 0.692602 | 0.000000 |
| Toronto3D | DGCNN | held-out OA (best.pth) | 0.946461 | 0.946461 | 0.000000 |
| Toronto3D | DGCNN | validation mIoU (best.pth) | 0.755420 | 0.755420 | 0.000000 |
| Toronto3D | RandLANet | held-out mIoU (best.pth) | 0.684270 | 0.684270 | 0.000000 |
| Toronto3D | RandLANet | held-out OA (best.pth) | 0.951093 | 0.951093 | 0.000000 |
| Toronto3D | RandLANet | validation mIoU (best.pth) | 0.750088 | 0.750088 | 0.000000 |
| Toronto3D | KPConv | held-out mIoU (best.pth) | 0.673477 | 0.673477 | 0.000000 |
| Toronto3D | KPConv | held-out OA (best.pth) | 0.946109 | 0.946109 | 0.000000 |
| Toronto3D | KPConv | validation mIoU (best.pth) | 0.729186 | 0.729186 | 0.000000 |
| Toronto3D | E0 (R2) | held-out mIoU (Stage 03) | 0.680477 | 0.680477 | 0.000000 |
| Toronto3D | E0 (R2) | held-out OA (Stage 03) | 0.942982 | 0.942982 | 0.000000 |
| Toronto3D | E1 s123 | validation mIoU (canonical op, best.pth) | 0.772751 | 0.772751 | 0.000000 |
| Toronto3D | E1 s2027 | validation mIoU (canonical op, best.pth) | 0.771463 | 0.771463 | 0.000000 |
| Toronto3D | E1 s42 | validation mIoU (canonical op, best.pth) | 0.774260 | 0.774260 | 0.000000 |
| Toronto3D | E2 s123 | validation mIoU (canonical op, best.pth) | 0.779014 | 0.779014 | 0.000000 |
| Toronto3D | E2 s2027 | validation mIoU (canonical op, best.pth) | 0.778940 | 0.778940 | 0.000000 |
| Toronto3D | E2 s42 | validation mIoU (canonical op, best.pth) | 0.778483 | 0.778483 | 0.000000 |
| Toronto3D | E2_CrossFit s42 | validation mIoU (canonical op, best.pth) | 0.775940 | 0.775940 | 0.000000 |
| Toronto3D | E3_CPAR s123 | validation mIoU (canonical op, best.pth) | 0.778462 | 0.778462 | 0.000000 |
| Toronto3D | E3_CPAR s2027 | validation mIoU (canonical op, best.pth) | 0.778497 | 0.778497 | 0.000000 |
| Toronto3D | E3_CPAR s42 | validation mIoU (canonical op, best.pth) | 0.778592 | 0.778592 | 0.000000 |
| Toronto3D | E4_LG_CPAR s123 | validation mIoU (canonical op, best.pth) | 0.778898 | 0.778898 | 0.000000 |
| Toronto3D | E4_LG_CPAR s2027 | validation mIoU (canonical op, best.pth) | 0.778325 | 0.778325 | 0.000000 |
| Toronto3D | E4_LG_CPAR s42 | validation mIoU (canonical op, best.pth) | 0.779111 | 0.779111 | 0.000000 |
| Toronto3D | E4_Rule s123 | validation mIoU (canonical op, best.pth) | 0.778473 | 0.778473 | 0.000000 |
| Toronto3D | E4_Rule s2027 | validation mIoU (canonical op, best.pth) | 0.778357 | 0.778357 | 0.000000 |
| Toronto3D | E4_Rule s42 | validation mIoU (canonical op, best.pth) | 0.778552 | 0.778552 | 0.000000 |
| Toronto3D | E5_Dynamic s123 | validation mIoU (canonical op, best.pth) | 0.778454 | 0.778454 | 0.000000 |
| Toronto3D | E5_Dynamic s2027 | validation mIoU (canonical op, best.pth) | 0.778616 | 0.778616 | 0.000000 |
| Toronto3D | E5_Dynamic s42 | validation mIoU (canonical op, best.pth) | 0.778295 | 0.778295 | 0.000000 |
| Toronto3D | E6_Dynamic_LG s123 | validation mIoU (canonical op, best.pth) | 0.778495 | 0.778495 | 0.000000 |
| Toronto3D | E6_Dynamic_LG s2027 | validation mIoU (canonical op, best.pth) | 0.778296 | 0.778296 | 0.000000 |
| Toronto3D | E6_Dynamic_LG s42 | validation mIoU (canonical op, best.pth) | 0.778784 | 0.778784 | 0.000000 |
| Toronto3D | E6_Dynamic_Rule s123 | validation mIoU (canonical op, best.pth) | 0.778881 | 0.778881 | 0.000000 |
| Toronto3D | E6_Dynamic_Rule s2027 | validation mIoU (canonical op, best.pth) | 0.778791 | 0.778791 | 0.000000 |
| Toronto3D | E6_Dynamic_Rule s42 | validation mIoU (canonical op, best.pth) | 0.779497 | 0.779497 | 0.000000 |
| ParisLille3D | PointNet2_MSG | held-out mIoU (best.pth) | 0.784523 | 0.784523 | 0.000000 |
| ParisLille3D | PointNet2_MSG | held-out OA (best.pth) | 0.982859 | 0.982859 | 0.000000 |
| ParisLille3D | PointNet2_MSG | validation mIoU (best.pth) | 0.899040 | 0.899040 | 0.000000 |
| ParisLille3D | DGCNN | held-out mIoU (best.pth) | 0.714982 | 0.714982 | 0.000000 |
| ParisLille3D | DGCNN | held-out OA (best.pth) | 0.980337 | 0.980337 | 0.000000 |
| ParisLille3D | DGCNN | validation mIoU (best.pth) | 0.791471 | 0.791471 | 0.000000 |
| ParisLille3D | RandLANet | held-out mIoU (best.pth) | 0.735112 | 0.735112 | 0.000000 |
| ParisLille3D | RandLANet | held-out OA (best.pth) | 0.980317 | 0.980317 | 0.000000 |
| ParisLille3D | RandLANet | validation mIoU (best.pth) | 0.856716 | 0.856716 | 0.000000 |
| ParisLille3D | KPConv | held-out mIoU (best.pth) | 0.705389 | 0.705389 | 0.000000 |
| ParisLille3D | KPConv | held-out OA (best.pth) | 0.958082 | 0.958082 | 0.000000 |
| ParisLille3D | KPConv | validation mIoU (best.pth) | 0.822923 | 0.822923 | 0.000000 |
| ParisLille3D | E0 (R2) | held-out mIoU (Stage 03) | 0.800379 | 0.800379 | 0.000000 |
| ParisLille3D | E0 (R2) | held-out OA (Stage 03) | 0.983544 | 0.983544 | 0.000000 |
| ParisLille3D | E1 s123 | validation mIoU (canonical op, best.pth) | 0.913581 | 0.913581 | 0.000000 |
| ParisLille3D | E1 s2027 | validation mIoU (canonical op, best.pth) | 0.913015 | 0.913015 | 0.000000 |
| ParisLille3D | E1 s42 | validation mIoU (canonical op, best.pth) | 0.913169 | 0.913169 | 0.000000 |
| ParisLille3D | E2 s123 | validation mIoU (canonical op, best.pth) | 0.913899 | 0.913899 | 0.000000 |
| ParisLille3D | E2 s2027 | validation mIoU (canonical op, best.pth) | 0.913152 | 0.913152 | 0.000000 |
| ParisLille3D | E2 s42 | validation mIoU (canonical op, best.pth) | 0.911564 | 0.911564 | 0.000000 |
| ParisLille3D | E2_CrossFit s42 | validation mIoU (canonical op, best.pth) | 0.912306 | 0.912306 | 0.000000 |
| ParisLille3D | E3_CPAR s123 | validation mIoU (canonical op, best.pth) | 0.913115 | 0.913115 | 0.000000 |
| ParisLille3D | E3_CPAR s2027 | validation mIoU (canonical op, best.pth) | 0.913667 | 0.913667 | 0.000000 |
| ParisLille3D | E3_CPAR s42 | validation mIoU (canonical op, best.pth) | 0.913385 | 0.913385 | 0.000000 |
| ParisLille3D | E4_LG_CPAR s123 | validation mIoU (canonical op, best.pth) | 0.912798 | 0.912798 | 0.000000 |
| ParisLille3D | E4_LG_CPAR s2027 | validation mIoU (canonical op, best.pth) | 0.915234 | 0.915234 | 0.000000 |
| ParisLille3D | E4_LG_CPAR s42 | validation mIoU (canonical op, best.pth) | 0.913031 | 0.913031 | 0.000000 |
| ParisLille3D | E4_Rule s123 | validation mIoU (canonical op, best.pth) | 0.913183 | 0.913183 | 0.000000 |
| ParisLille3D | E4_Rule s2027 | validation mIoU (canonical op, best.pth) | 0.913224 | 0.913224 | 0.000000 |
| ParisLille3D | E4_Rule s42 | validation mIoU (canonical op, best.pth) | 0.913208 | 0.913208 | 0.000000 |
| ParisLille3D | E5_Dynamic s123 | validation mIoU (canonical op, best.pth) | 0.912322 | 0.912322 | 0.000000 |
| ParisLille3D | E5_Dynamic s2027 | validation mIoU (canonical op, best.pth) | 0.913489 | 0.913489 | 0.000000 |
| ParisLille3D | E5_Dynamic s42 | validation mIoU (canonical op, best.pth) | 0.912480 | 0.912480 | 0.000000 |
| ParisLille3D | E6_Dynamic_LG s123 | validation mIoU (canonical op, best.pth) | 0.913156 | 0.913156 | 0.000000 |
| ParisLille3D | E6_Dynamic_LG s2027 | validation mIoU (canonical op, best.pth) | 0.912505 | 0.912505 | 0.000000 |
| ParisLille3D | E6_Dynamic_LG s42 | validation mIoU (canonical op, best.pth) | 0.913211 | 0.913211 | 0.000000 |
| ParisLille3D | E6_Dynamic_Rule s123 | validation mIoU (canonical op, best.pth) | 0.912818 | 0.912818 | 0.000000 |
| ParisLille3D | E6_Dynamic_Rule s2027 | validation mIoU (canonical op, best.pth) | 0.913620 | 0.913620 | 0.000000 |
| ParisLille3D | E6_Dynamic_Rule s42 | validation mIoU (canonical op, best.pth) | 0.912417 | 0.912417 | 0.000000 |


**T13_previous_vs_proposed** — Previous work / E0 vs refinement

| dataset | comparison | paired_seeds | d_mIoU_pp_mean | d_mIoU_pp_sd | per_seed_d_mIoU_pp | W/T/L (±0.05pp) | d_OA_pp_mean | d_mAcc_pp_mean | d_macroF1_pp_mean | boot_CI95_mIoU_pp | boot_CI95_OA_pp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto3D | E0 (PointNet++ R2) − PointNet++ MSG | False | 1.0646 | N/A | 42:+1.065 | 1/0/0 | 0.2971 | 0.9890 | 0.9046 | [+0.620, +1.669] | [+0.183, +0.491] |
| Toronto3D | E1 − E0 (PointNet++ R2) | False | 1.0590 | 0.3049 | 123:+0.770; 2027:+1.378; 42:+1.029 | 3/0/0 | -3.1569 | 1.3334 | 1.8520 | [-0.562, +2.810] | [-4.349, -1.797] |
| Toronto3D | E1 (gated 5 %) − E0 (PointNet++ R2) | False | 1.1613 | 0.1821 | 123:+1.262; 2027:+1.271; 42:+0.951 | 3/0/0 | -0.8581 | 0.9932 | 1.6665 | [+0.632, +1.779] | [-1.326, -0.367] |
| Toronto3D | E2 − E0 (PointNet++ R2) | False | 1.1198 | 0.0796 | 123:+1.201; 2027:+1.042; 42:+1.116 | 3/0/0 | -0.6196 | 0.3958 | 1.4524 | [+0.573, +1.769] | [-0.982, -0.224] |
| ParisLille3D | E0 (PointNet++ R2) − PointNet++ MSG | False | 1.5856 | N/A | 42:+1.586 | 1/0/0 | 0.0684 | 0.8812 | 0.9123 | [+0.659, +2.601] | [-0.048, +0.152] |
| ParisLille3D | E1 − E0 (PointNet++ R2) | False | 1.1874 | 0.2176 | 123:+0.998; 2027:+1.425; 42:+1.138 | 3/0/0 | 0.0617 | -1.5303 | 0.6889 | [+0.304, +2.510] | [-0.010, +0.124] |
| ParisLille3D | E1 (gated 5 %) − E0 (PointNet++ R2) | False | 1.4190 | 0.2278 | 123:+1.240; 2027:+1.676; 42:+1.341 | 3/0/0 | 0.0748 | -1.2409 | 0.8486 | [+0.659, +2.543] | [+0.016, +0.134] |
| ParisLille3D | E2 − E0 (PointNet++ R2) | False | 1.3538 | 0.4250 | 123:+1.040; 2027:+1.837; 42:+1.184 | 3/0/0 | 0.0597 | -1.7048 | 0.7907 | [+0.546, +2.423] | [+0.006, +0.110] |

