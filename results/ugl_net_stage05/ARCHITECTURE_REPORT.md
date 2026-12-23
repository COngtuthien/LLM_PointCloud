# Architecture report — UGL-Net student (E1/E2)

```
XYZ -> frozen PointNet++ MSG (multipass_r2) -> 128-D fp1 features + R2 logits (cached)
        context descriptors (split-restricted KNN k=16/32, columns 2/5 m, neighbour probabilities)
        -> standardise (training statistics) -> ContextBranch MLP (D->128->64, LayerNorm, ReLU)
[struct 128 | context 64] + embeddings(top-1, top-2) 2x16 -> MLP 224->256->128 -> 1 logit (SWITCH)
final = top-2 if sigmoid(logit) > 0.5 [and voxel selected by the margin gate, E2] else top-1
```

- Trainable parameters: 108865 (per module {'context': 17216, 'head': 91649}); frozen backbone 1882336.
- Context descriptor dimension: 66 (36 geometric, 30 semantic).
- Loss: masked class-weighted BCE over KEEP/SWITCH targets; ground truth outside the top-2 is masked.
- Initialisation: output bias -2 (P(SWITCH)=0.12), near-zero output weights -> starts as E0.
- E1 and E2 share architecture, initial state per seed, optimizer, schedule, limits; they differ in the training pool (all vs 10 % most uncertain) and the inference gate.

Feature names: g16_linearity, g16_planarity, g16_scattering, g16_omnivariance, g16_eigenentropy, g16_curvature_change, g16_verticality, g16_principal_vertical, g16_log_ext1, g16_log_ext2, g16_log_ext3, g16_log_radius, g16_log_mean_dist, g16_z_above_min, g16_z_below_max, g16_z_minus_mean, g32_linearity, g32_planarity, g32_scattering, g32_omnivariance, g32_eigenentropy, g32_curvature_change, g32_verticality, g32_principal_vertical, g32_log_ext1, g32_log_ext2, g32_log_ext3, g32_log_radius, g32_log_mean_dist, g32_z_above_min, g32_z_below_max, g32_z_minus_mean, col2_z_above_min, col2_z_below_max, col5_z_above_min, col2_log_count, s16_meanprob_Road, s16_meanprob_Road_marking, s16_meanprob_Natural, s16_meanprob_Building, s16_meanprob_Utility_line, s16_meanprob_Pole, s16_meanprob_Car, s16_meanprob_Fence, s32_meanprob_Road, s32_meanprob_Road_marking, s32_meanprob_Natural, s32_meanprob_Building, s32_meanprob_Utility_line, s32_meanprob_Pole, s32_meanprob_Car, s32_meanprob_Fence, s16_agree_top1, s16_agree_top2, s16_support_top1, s16_support_top2, s32_agree_top1, s32_agree_top2, s32_support_top1, s32_support_top2, s32_mean_entropy_norm, s16_mean_margin, c_p_top1, c_p_top2, c_margin, c_entropy_norm
