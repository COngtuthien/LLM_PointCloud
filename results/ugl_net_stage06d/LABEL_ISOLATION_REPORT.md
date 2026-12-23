# Stage 06D — label isolation

Generated 2026-12-13T03:12:15+07:00 from saved artifacts. REFINEMENT-HEAD-OUT-OF-SAMPLE evaluation: the frozen PointNet++ backbone was trained on the whole original training split (pilot tiles included); not a fully out-of-sample evaluation of the segmentation system.

Audit passed: **True**.

| dataset | check | violations |
|---|---|---|
| Toronto-3D | train_supervised ∩ pilot = ∅ | 0.0000 |
| Toronto-3D | train_supervised ∩ buffer = ∅ | 0.0000 |
| Toronto-3D | primary_pilot_in_pilot_tiles | 0.0000 |
| Toronto-3D | historical_pilot ∩ new_pilot = ∅ (voxels) | 0.0000 |
| Toronto-3D | historical_pilot ∩ new_pilot = ∅ (sample ids) | 0.0000 |
| Toronto-3D | historical_cells ∩ new_pilot_cells = ∅ | 0.0000 |
| Toronto-3D | new_pilot ∩ validation = ∅ | 0.0000 |
| Toronto-3D | new_pilot ∩ held_out = ∅ | 0.0000 |
| Toronto-3D | secondary ∩ primary = ∅ | 0.0000 |
| Toronto-3D | sampler_max_index_within_pool | 0.0000 |
| Toronto-3D | sampler draws replayed (50 epochs) | 1,638,400,000 |
| Toronto-3D | min L-inf distance primary anchor -> supervised voxel (m) | 5.6540 |
| Paris-Lille-3D | train_supervised ∩ pilot = ∅ | 0.0000 |
| Paris-Lille-3D | train_supervised ∩ buffer = ∅ | 0.0000 |
| Paris-Lille-3D | primary_pilot_in_pilot_tiles | 0.0000 |
| Paris-Lille-3D | historical_pilot ∩ new_pilot = ∅ (voxels) | 0.0000 |
| Paris-Lille-3D | historical_pilot ∩ new_pilot = ∅ (sample ids) | 0.0000 |
| Paris-Lille-3D | historical_cells ∩ new_pilot_cells = ∅ | 0.0000 |
| Paris-Lille-3D | new_pilot ∩ validation = ∅ | 0.0000 |
| Paris-Lille-3D | new_pilot ∩ held_out = ∅ | 0.0000 |
| Paris-Lille-3D | secondary ∩ primary = ∅ | 0.0000 |
| Paris-Lille-3D | sampler_max_index_within_pool | 0.0000 |
| Paris-Lille-3D | sampler draws replayed (50 epochs) | 1,638,400,000 |
| Paris-Lille-3D | min L-inf distance primary anchor -> supervised voxel (m) | 5.0450 |


## Toronto-3D

* dataset_indexing: CachedSplit(train, pool=0.10) with select() restricted to the permitted region; pool_index == CrossFit pool (crossfit_isolation_audit.json)
* sampling_with_replacement: sampler replayed for every epoch; all draws index the CrossFit pool
* training_patches: none: E2 samples individual cached voxels (no spatial patches)
* candidate_targets_and_loss_masks: targets/masks are computed only for sampled pool voxels
* normalization: fitted on train minus pilot minus buffer (features only, no labels)
* class_weighting: preprocess.py formula over permitted labelled voxels
* checkpoint_selection: original validation split, 5 % budget mIoU (no pilot label)
* hyperparameters: historical E2 configuration, not tuned
* disclosed — frozen_backbone: PointNet++ MSG was trained on the whole original training split, pilot tiles included: REFINEMENT-HEAD-OUT-OF-SAMPLE only
* disclosed — label_free_context: context features of voxels near the tile border use neighbouring geometry and frozen structural predictions (no labels); 5 m buffer >= 99.9 % k32 radius and the 2 m / 5 m column cells align with the 40 m tiles
* disclosed — pilot_payload_features: payloads use label-free context only

## Paris-Lille-3D

* dataset_indexing: CachedSplit(train, pool=0.10) with select() restricted to the permitted region; pool_index == CrossFit pool (crossfit_isolation_audit.json)
* sampling_with_replacement: sampler replayed for every epoch; all draws index the CrossFit pool
* training_patches: none: E2 samples individual cached voxels (no spatial patches)
* candidate_targets_and_loss_masks: targets/masks are computed only for sampled pool voxels
* normalization: fitted on train minus pilot minus buffer (features only, no labels)
* class_weighting: preprocess.py formula over permitted labelled voxels
* checkpoint_selection: original validation split, 5 % budget mIoU (no pilot label)
* hyperparameters: historical E2 configuration, not tuned
* disclosed — frozen_backbone: PointNet++ MSG was trained on the whole original training split, pilot tiles included: REFINEMENT-HEAD-OUT-OF-SAMPLE only
* disclosed — label_free_context: context features of voxels near the tile border use neighbouring geometry and frozen structural predictions (no labels); 5 m buffer >= 99.9 % k32 radius and the 2 m / 5 m column cells align with the 40 m tiles
* disclosed — pilot_payload_features: payloads use label-free context only

