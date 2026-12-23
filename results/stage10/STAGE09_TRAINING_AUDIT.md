# Stage 09 training audit (Stage 10, step 1)

Generated from `results/stage10/STAGE09_RUN_STATUS.csv` (written by `src/stage10/inventory.py`, controller step S01). Audit run: 2026-12-14 09:06:00. Scope: the four official Stage 09 runs, seed 42. Preflight runs are excluded from evaluation.

## Result

**4/4 runs VALID_COMPLETED → case A (all runs complete and valid): evaluation of all four runs proceeded.**

| Run | Model | Dataset | Status | Epochs | Stop reason | Best epoch | Best dev-val mIoU (sub) | Final dev-val mIoU (full res.) | Optimizer updates | AMP skipped steps | Non-finite loss batches | Train h | Peak GPU GB | Config hash | Failed checks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ptv3_toronto_seed42 | PTv3 | Toronto-3D | VALID_COMPLETED | 100/100 | max_epochs (100) | 92 | 0.7767 | 0.7931 | 49977 | 23 | 0 | 3.43 | 10.0 | `552440aad5c12fb6` | none |
| ptv3_paris_seed42 | PTv3 | Paris-Lille-3D | VALID_COMPLETED | 100/100 | max_epochs (100) | 85 | 0.9178 | 0.9283 | 49981 | 19 | 0 | 3.38 | 7.5 | `0e055f2d5fa551ba` | none |
| litept_toronto_seed42 | LitePT | Toronto-3D | VALID_COMPLETED | 86/100 | early_stopping (no improvement > 0.001 for 20 epochs) | 66 | 0.7897 | 0.8028 | 42984 | 16 | 0 | 2.03 | 12.9 | `6e92705cd8f8151b` | none |
| litept_paris_seed42 | LitePT | Paris-Lille-3D | VALID_COMPLETED | 100/100 | max_epochs (100) | 82 | 0.9241 | 0.9341 | 49983 | 17 | 0 | 2.08 | 7.5 | `2e016d2a2f4ad7cc` | none |

## Checks applied to every run

| Check | Meaning |
|---|---|
| status_completed, training_finished_flag | `status.json` reports COMPLETED and the trainer wrote its finished flag |
| stop_reason_valid | stop = max_epochs, or early stopping after ≥ min epochs (no improvement > 0.001 for the configured patience) |
| required_checkpoints_present | best.pth, last.pth, final.pth, epoch_050.pth (and epoch_100.pth when trained that long) exist |
| history_rows_equal_epochs, history_metrics_finite, validation_metrics_present | one finite history row per epoch; validation metrics present |
| best_epoch_consistent, best_epoch_is_history_argmax | best.pth epoch = status best epoch = argmax of the validation-mIoU history |
| config_hash_matches, config_yaml_equals_checkpoint_config | configuration stored in the checkpoint equals config.yaml and its hash |
| not_smoke_run, stage_tag_stage09, model_and_dataset_match, seed_42 | official run identity |
| no_heldout_scene_in_training_log, train_validation_scenes_within_train_pool | scenes parsed from training.log (ast.literal_eval) contain no L002 / Lille2 |
| no_heldout_artifacts, export_splits_validation_only | no held-out prediction or metric was produced by Stage 09 |

## Scenes seen in training logs

| Run | Train scenes | Validation scenes |
|---|---|---|
| ptv3_toronto_seed42 | L001;L003;L004 | L001;L003;L004 |
| ptv3_paris_seed42 | Lille1_1;Lille1_2;Paris | Lille1_1;Lille1_2;Paris |
| litept_toronto_seed42 | L001;L003;L004 | L001;L003;L004 |
| litept_paris_seed42 | Lille1_1;Lille1_2;Paris | Lille1_1;Lille1_2;Paris |

Held-out scenes (Toronto-3D **L002**, Paris-Lille-3D **Lille2**) never appear: no leakage. Development validation uses a spatial hold-out inside the training pool (frozen `src/datasets/dataset_info.py`).

## Notes

- LitePT Toronto stopped by early stopping (no improvement > 0.001 for 20 epochs); its `final.pth`/`last.pth` are the epoch-86 state.
- The other three runs reached the 100-epoch cap; the validation-only 200-epoch extension was not triggered.
- AMP-skipped steps are GradScaler overflow skips (expected with fp16); no run aborted on non-finite losses.

