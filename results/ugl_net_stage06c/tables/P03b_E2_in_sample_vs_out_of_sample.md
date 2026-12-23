**P03b_E2_in_sample_vs_out_of_sample**

| dataset | subset | n_pilot | validation_pool_voxels | GPT_acc_pilot (abstain -> Top-1) | natural_pilot_mass_covered | E0_acc_validation_reweighted | E2_acc_validation_reweighted_mean | E0_acc_pilot_in_sample | E2_acc_pilot_in_sample_mean | GT_in_top2_validation_reweighted | GT_in_top2_pilot | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto3D | natural: all | 170 | 158527 | 0.559 | 0.988 | 0.437 | 0.524 | 0.471 | 0.743 | 0.763 | 0.782 | voxel majority labels; anchor-like voxels matched by (pair, margin quartile); descriptive only |
| Toronto3D | natural: GPT answered | 78 | 158527 | 0.718 | 0.987 | 0.440 | 0.516 | 0.526 | 0.838 | 0.715 | 0.859 | voxel majority labels; anchor-like voxels matched by (pair, margin quartile); descriptive only |
| Toronto3D | natural: GPT abstained | 92 | 158527 | 0.424 | 0.989 | 0.435 | 0.531 | 0.424 | 0.663 | 0.803 | 0.717 | voxel majority labels; anchor-like voxels matched by (pair, margin quartile); descriptive only |
| ParisLille3D | natural: all | 167 | 403600 | 0.784 | 0.982 | 0.697 | 0.783 | 0.737 | 0.878 | 0.941 | 0.910 | voxel majority labels; anchor-like voxels matched by (pair, margin quartile); descriptive only |
| ParisLille3D | natural: GPT answered | 113 | 403600 | 0.894 | 0.991 | 0.777 | 0.825 | 0.823 | 0.923 | 0.958 | 0.938 | voxel majority labels; anchor-like voxels matched by (pair, margin quartile); descriptive only |
| ParisLille3D | natural: GPT abstained | 54 | 403600 | 0.556 | 0.963 | 0.524 | 0.691 | 0.556 | 0.784 | 0.903 | 0.852 | voxel majority labels; anchor-like voxels matched by (pair, margin quartile); descriptive only |
