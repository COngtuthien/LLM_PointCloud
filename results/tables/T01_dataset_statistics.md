**T01. Dataset statistics and frozen split protocol (raw = original points; 0.06 m voxel grid; validation = 15% window per training scene by voxels + 5 m buffer along the principal axis).**

| dataset | scene | role | raw_points | voxels_0.06m | train_raw | validation_raw | buffer_raw | heldout_raw | unlabelled_test_raw | ignored_raw | points_per_voxel | min_train_val_dist_m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | L001 | train_pool | 21567172 | 4010813 | 19857593 | 1342379 | 367200 | 0 | 0 | 347037 | 5.3800 | 5.0020 |
| Toronto-3D | L003 | train_pool | 39721590 | 4966830 | 37682951 | 1852800 | 185839 | 0 | 0 | 1350782 | 8.0000 | 5.0034 |
| Toronto-3D | L004 | train_pool | 6747648 | 3539201 | 5419157 | 1071663 | 256828 | 0 | 0 | 592162 | 1.9100 | 5.0009 |
| Toronto-3D | L002 | heldout | 10283800 | 4255054 | 0 | 0 | 0 | 10283800 | 0 | 296282 | 2.4200 | n/a |
| Paris-Lille-3D | Lille1_1 | train_pool | 30033430 | 9533758 | 25139519 | 4457393 | 436518 | 0 | 0 | 199627 | 3.1500 | 5.0025 |
| Paris-Lille-3D | Lille1_2 | train_pool | 30014988 | 8880167 | 24978377 | 4427960 | 608651 | 0 | 0 | 270626 | 3.3800 | 5.0015 |
| Paris-Lille-3D | Paris | train_pool | 38332543 | 12094697 | 32038987 | 5202274 | 1091282 | 0 | 0 | 992204 | 3.1700 | 5.0008 |
| Paris-Lille-3D | Lille2 | heldout | 21402421 | 5558814 | 0 | 0 | 0 | 21402421 | 0 | 179841 | 3.8500 | n/a |
| Paris-Lille-3D | ajaccio_2 | unlabeled_test | 10000000 | 2900778 | 0 | 0 | 0 | 0 | 10000000 | 10000000 | 3.4500 | n/a |
| Paris-Lille-3D | ajaccio_57 | unlabeled_test | 10000000 | 2547002 | 0 | 0 | 0 | 0 | 10000000 | 10000000 | 3.9300 | n/a |
| Paris-Lille-3D | dijon_9 | unlabeled_test | 10000000 | 2406905 | 0 | 0 | 0 | 0 | 10000000 | 10000000 | 4.1500 | n/a |
