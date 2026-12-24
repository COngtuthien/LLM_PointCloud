# Dataset splits and preprocessing

Counts are read from the processed arrays.

## Toronto-3D

- Files: L001.ply, L002.ply, L003.ply, L004.ply. Release version string: UNVERIFIED (the shipped files carry no version field).
- Training and validation: spatially disjoint parts of L001, L003, L004; held-out: L002.
- Unlabelled official test files (not used): none.
- Ignored: raw label 0 (unclassified) -> 255, excluded from loss and metrics.

## Paris-Lille-3D

- Files: test_10_classes/ajaccio_2.ply, test_10_classes/ajaccio_57.ply, test_10_classes/dijon_9.ply, training_10_classes/Lille1_1.ply, training_10_classes/Lille1_2.ply, training_10_classes/Lille2.ply, training_10_classes/Paris.ply. Release version string: UNVERIFIED (the shipped files carry no version field).
- Training and validation: spatially disjoint parts of Lille1_1, Lille1_2, Paris; held-out: Lille2.
- Unlabelled official test files (not used): ajaccio_2, ajaccio_57, dijon_9.
- Ignored: raw label 0 (unclassified) -> 255, excluded from loss and metrics.

## Scenes

| dataset | split | scene | raw points | ignored raw points | voxels (0.06 m) |
|---|---|---|---|---|---|
| Toronto-3D | train | L001 | 19857593 | 194786 | 3242831 |
| Toronto-3D | train | L003 | 37682951 | 1317622 | 4133635 |
| Toronto-3D | train | L004 | 5419157 | 438459 | 2875110 |
| Toronto-3D | validation | L001 | 1342379 | 122642 | 601623 |
| Toronto-3D | validation | L003 | 1852800 | 30707 | 745026 |
| Toronto-3D | validation | L004 | 1071663 | 127098 | 530881 |
| Toronto-3D | heldout | L002 | 10283800 | 296282 | 4255054 |
| Paris-Lille-3D | train | Lille1_1 | 25139519 | 132252 | 7939058 |
| Paris-Lille-3D | train | Lille1_2 | 24978377 | 211127 | 7363015 |
| Paris-Lille-3D | train | Paris | 32038987 | 842853 | 9942173 |
| Paris-Lille-3D | validation | Lille1_1 | 4457393 | 66797 | 1430065 |
| Paris-Lille-3D | validation | Lille1_2 | 4427960 | 36054 | 1332026 |
| Paris-Lille-3D | validation | Paris | 5202274 | 146127 | 1814206 |
| Paris-Lille-3D | heldout | Lille2 | 21402421 | 179841 | 5558814 |

## Classes

| dataset | train id | class | raw label | train raw points | validation raw points | heldout raw points |
|---|---|---|---|---|---|---|
| Toronto-3D | 0 | Road | 1 | 32313169 | 2627304 | 6305463 |
| Toronto-3D | 1 | Road_marking | 2 | 1309384 | 116884 | 296140 |
| Toronto-3D | 2 | Natural | 3 | 4068499 | 433453 | 1921653 |
| Toronto-3D | 3 | Building | 4 | 17662657 | 506175 | 883714 |
| Toronto-3D | 4 | Utility_line | 5 | 546779 | 37232 | 85041 |
| Toronto-3D | 5 | Pole | 6 | 686039 | 51356 | 154246 |
| Toronto-3D | 6 | Car | 7 | 4117323 | 172687 | 323003 |
| Toronto-3D | 7 | Fence | 8 | 304984 | 41304 | 18258 |
| Paris-Lille-3D | 0 | Ground | 1 | 43786731 | 8105518 | 12042099 |
| Paris-Lille-3D | 1 | Building | 2 | 21557909 | 3674253 | 7193259 |
| Paris-Lille-3D | 2 | Pole | 3 | 439658 | 84353 | 109906 |
| Paris-Lille-3D | 3 | Bollard | 4 | 42088 | 10603 | 7298 |
| Paris-Lille-3D | 4 | Trash_can | 5 | 146737 | 31954 | 115885 |
| Paris-Lille-3D | 5 | Barrier | 6 | 3498245 | 432795 | 54818 |
| Paris-Lille-3D | 6 | Pedestrian | 7 | 126165 | 31728 | 11233 |
| Paris-Lille-3D | 7 | Car | 8 | 3014706 | 403591 | 770451 |
| Paris-Lille-3D | 8 | Natural | 9 | 8358412 | 1063854 | 917631 |

## Preprocessing

- Grid subsampling at 0.06 m; predictions return to raw points through the saved raw-to-voxel map.
- Input: XYZ relative to the patch centre (no colour, no intensity).
- A 5 m buffer separates training and validation voxels; every neighbourhood is computed inside one split of one scene.
- Context neighbourhoods: 16 and 32 nearest voxels; vertical columns of 2 m and 5 m.
- The held-out scenes were already evaluated in Stages 08 to 11F. They are not used for any choice here, but they are not an untouched test set.
