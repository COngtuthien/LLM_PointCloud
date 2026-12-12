**T18. Structural and spatial failure analysis (validation voxels; uncertain set = 10% smallest top-2 margin; regions = 0.25 m connectivity).**

| dataset | model | error_neighbour_enrichment | boundary_voxel_share | share_errors_at_boundary | err_rate_boundary | err_rate_interior | err_rate_sparsest_Q1 | err_rate_densest_Q5 | uncertain_regions | regions_ge10 | share_unc_in_regions_ge10 | request_reduction_x | candidate_pair_consistency | region_oracle_retains | top_pair | best_descriptor_AUC | model_prob_AUC_on_pair |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | 15.517 | 0.046 | 0.365 | 0.411 | 0.035 | 0.086 | 0.046 | 5962 | 616 | 0.938 | 28.265 | 0.903 | 0.440 | Road / Road_marking | vert_extent 0.63 | 0.543 |
| Toronto-3D | PointNet++ MSG | 12.742 | 0.046 | 0.297 | 0.416 | 0.048 | 0.122 | 0.058 | 12389 | 1047 | 0.870 | 13.601 | 0.953 | 0.643 | Road / Road_marking | vert_extent 0.61 | 0.562 |
| Toronto-3D | DGCNN | 14.973 | 0.046 | 0.367 | 0.413 | 0.035 | 0.079 | 0.050 | 6227 | 760 | 0.928 | 27.061 | 0.956 | 0.488 | Road / Road_marking | vert_extent 0.62 | 0.549 |
| Toronto-3D | KPConv (rigid) | 14.215 | 0.046 | 0.333 | 0.408 | 0.040 | 0.093 | 0.053 | 17109 | 1082 | 0.825 | 9.849 | 0.790 | 0.583 | Road / Road_marking | l3 0.78 | 0.920 |
| Paris-Lille-3D | RandLA-Net | 34.650 | 0.023 | 0.237 | 0.241 | 0.018 | 0.038 | 0.009 | 5433 | 1213 | 0.978 | 82.892 | 0.681 | -0.283 | Barrier / Natural | verticality 0.71 | 0.899 |
| Paris-Lille-3D | PointNet++ MSG | 38.567 | 0.023 | 0.303 | 0.275 | 0.015 | 0.029 | 0.009 | 5354 | 1209 | 0.977 | 84.115 | 0.666 | -0.512 | Building / Barrier | l3 0.67 | 0.876 |
| Paris-Lille-3D | DGCNN | 26.833 | 0.023 | 0.213 | 0.277 | 0.024 | 0.034 | 0.015 | 4213 | 1121 | 0.981 | 106.896 | 0.681 | -0.056 | Building / Barrier | verticality 0.59 | 0.878 |
| Paris-Lille-3D | KPConv (rigid) | 15.416 | 0.023 | 0.104 | 0.262 | 0.052 | 0.115 | 0.022 | 5651 | 1406 | 0.976 | 79.694 | 0.665 | 0.785 | Building / Natural | verticality 0.65 | 0.893 |
