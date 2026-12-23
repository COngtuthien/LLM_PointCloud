# Feature-group schema

| group | source | computation | physical meaning | Toronto-3D columns | Paris-Lille-3D columns |
|---|---|---|---|---|---|
| linearity | geometry | (l1 - l2) / l1 of the covariance eigenvalues of the k nearest voxels | how line-like / elongated the local structure is (wires, thin poles) | 2 | 2 |
| planarity | geometry | (l2 - l3) / l1 | how flat / surface-like the local structure is (ground, facades, car bodies) | 2 | 2 |
| scattering | geometry | scattering l3/l1, omnivariance (e1 e2 e3)^(1/3), eigenentropy -sum e ln e, change of curvature e3 | volumetric, irregular spread of points (foliage, people, clutter) | 8 | 8 |
| orientation | geometry | verticality 1 - |n_z| (normal = eigenvector of l3) and |v1_z| (principal axis) | whether local surfaces are vertical/horizontal and whether the dominant direction is vertical | 4 | 4 |
| local_extent | geometry | log sqrt(l1), log sqrt(l2), log sqrt(l3) | size of the local neighbourhood along its three principal directions (thickness across the thinnest direction) | 6 | 6 |
| density | geometry | log distance to the k-th neighbour, log mean neighbour distance, log voxel count in the 2 m xy column | local sampling density / point spacing (depends on range to the scanner and on surface orientation) | 5 | 5 |
| local_vertical_offset | geometry | z - min z, max z - z, z - mean z within the k nearest voxels | vertical position of a point inside its small neighbourhood (top / bottom / middle of a local structure) | 6 | 6 |
| column_height | geometry | z - min z and max z - z in the 2 m xy column, z - min z in the 5 m xy column | elevation above the lowest point of the surrounding vertical column (approx. height above ground) and distance below the highest point | 3 | 3 |
| semantic_context | prediction | mean predicted class-probability vector of the 16 / 32 nearest other voxels (frozen backbone) | which classes the frozen model predicts in the surrounding neighbourhood | 16 | 18 |
| candidate_support | prediction | fraction of the 16 / 32 neighbours predicted as the centre's top-1 / top-2 class and their mean probability of top-1 / top-2 | how strongly the neighbourhood supports each of the two candidate classes | 8 | 8 |
| unmodulated (weight 1) | prediction | candidate confidence / margin / entropy | gate-like uncertainty controls, never modulated | 6 | 6 |


Schema hashes: Toronto-3D ac840b0cc0b4b177, Paris-Lille-3D 144e19fa1472f711
