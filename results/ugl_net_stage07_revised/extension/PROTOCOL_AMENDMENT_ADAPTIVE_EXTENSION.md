# Stage 07 Revised — adaptive-training extension (protocol amendment, supplementary)

Recorded 2026-12-13T08:56:15+07:00. requested and recorded AFTER Stage 07 Revised main training had completed (controller finished 2026-12-13T08:41:29+07:00); a protocol amendment made after training had started.

Rule applied: the Stage 05 early-stopping controller with the adaptive settings of `configs/ugl_net/common.yaml` (min 50, initial max 100, absolute max 200, patience 20, min_delta 0.001 mIoU, extension 100 -> 200 only if the best epoch is within 91-100 with a >= 0.001 gain, no early stop and finite training). A run already satisfying the early-stopping criterion at epoch 50 is not extended.

Result: 0 of 24 runs meet the continuation criterion; 0 runs lack resume state. Decisions: {'NO_EXTENSION_EARLY_STOPPED_AT_50': 24}.

Every run (the 18 CPAR runs and the 6 historical E2 runs) had at least 20 consecutive epochs without a >= 0.001 validation-mIoU improvement at epoch 50, so early stopping fires at epoch 50 under the adaptive protocol too. Replaying each recorded score sequence through the controller reproduces the original stop reason for every run: True.

Consequences:

- No extension training was launched; no checkpoint, history or frozen file was written or changed (SHA-256 of every last.pth / best.pth recorded in the JSON).
- Table B (adaptive) contains the same models as Table A (matched 50 epochs): the adaptive protocol selects epoch-50 training for all methods, including the historical E2, which was itself trained under max 100 / 200 and early-stopped at 50.
- The primary comparison and the outcome-E decision are unchanged.

Tables: `extension/tables/X01_convergence_inspection`, `X02_tableA_matched_50_epochs`, `X03_tableB_adaptive_up_to_200_epochs`.

Note: 'plateau' here means no >= 0.001 improvement in validation mIoU for >= 20 epochs; it is a statement about the monitored score, not a proof that the training loss has converged.
