# E3 architecture report

Status: **STAGE06_07_COMPLETED_TEACHER_REJECTED** · 0/12 E3 / E2-Smooth runs COMPLETED

## Protocol (matched)
- Identical to E2:
  - frozen PointNet++ backbone, student architecture and initial state per seed;
  - training population (10 % uncertainty gate), optimizer, scheduler and sample stream;
  - 50 epochs = 25,000 updates;
  - model selection by validation mIoU.
- E3 objective: L_E2 + 0.30 · BCE(z, q_teacher) on the teacher targets that the E2 stream draws.
- E2-Smooth: the same hits, weight and normalisation, with q = the mean teacher score of the same (GT target, candidate pair). It controls for soft-label smoothing without per-sample teacher knowledge.
- Evaluation (validation only):
  - primary point: 5 % gate, threshold 0.50;
  - Stage 05B calibrated points: Toronto 2 %/0.30, Paris 2 %/0.75.
- Equivalence checks:
  - E3 with KD weight 0 is bit-identical to E2 (Toronto-3D: True, Paris-Lille-3D: True);
  - the analysis reproduces historical E2 exactly (max |ΔmIoU| 0.0).


