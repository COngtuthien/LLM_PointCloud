# Stage 06D — E2-CrossFit training

Generated 2026-12-13T03:12:15+07:00 from saved artifacts. REFINEMENT-HEAD-OUT-OF-SAMPLE evaluation: the frozen PointNet++ backbone was trained on the whole original training split (pilot tiles included); not a fully out-of-sample evaluation of the segmentation system.

Two runs only (seed 42, seed-42 initialisation identical to historical E2 seed42), historical E2 architecture, loss and optimizer (AdamW 1e-3 / 1e-4, cosine horizon 200, batch 16 x 4096, 500 steps / epoch, bf16, clip 1.0), matched budget 50 epochs = 25,000 updates (historical E2 seed42 also stopped at 50 epochs), no extension. Training pool = original 10 % gate (ranked over the full training split) minus pilot tiles and buffer; class weights and feature normalisation refitted on the permitted region; best checkpoint by original validation mIoU (5 % budget); final-budget checkpoint kept separately (final_budget.pth).

Pre-declared quality check: all updates, finite losses, parameter count, frozen backbone, zero pilot / buffer voxels in the pool, recomputed class weights, initial state equal to historical E2 seed42, validation mIoU drop <= 2 pp, no collapse below E0.

| run | epochs | updates | best_epoch | hist_best_epoch | stop | train_pool_voxels | hist_train_pool_voxels | trainable_params | final_train_loss | hist_final_train_loss | quality_check | failed_checks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E2-CrossFit_Toronto-3D_seed42 | 50 | 25000 | 1 | 23 | EARLY_STOPPED | 734789 | 913244 | 108865 | 0.1660 | 0.1924 | PASS | - |
| E2-CrossFit_Paris-Lille-3D_seed42 | 50 | 25000 | 21 | 22 | EARLY_STOPPED | 1747644 | 2286866 | 109153 | 0.0337 | 0.0420 | PASS | - |


| dataset | E0_mIoU | hist_E2_mIoU | CrossFit_mIoU | drop_pp | hist_OA | CrossFit_OA | hist_switch_rate_b05 | CrossFit_switch_rate_b05 | IoU_Road_dpp | IoU_Road_marking_dpp | IoU_Natural_dpp | IoU_Building_dpp | IoU_Utility_line_dpp | IoU_Pole_dpp | IoU_Car_dpp | IoU_Fence_dpp | IoU_Ground_dpp | IoU_Bollard_dpp | IoU_Trash_can_dpp | IoU_Barrier_dpp | IoU_Pedestrian_dpp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | 0.7666 | 0.7785 | 0.7759 | 0.2544 | 0.9328 | 0.9265 | 0.0232 | 0.0256 | -0.9437 | 0.3458 | 0.1152 | 0.0665 | -0.2823 | -0.5125 | -0.7895 | -0.0347 | – | – | – | – | – |
| Paris-Lille-3D | 0.9054 | 0.9116 | 0.9123 | -0.0742 | 0.9886 | 0.9886 | 0.0101 | 0.0101 | – | – | -0.0312 | -0.0116 | – | -0.9276 | 0.0040 | – | -0.0122 | 0.1921 | 0.7321 | 0.2321 | 0.4902 |

