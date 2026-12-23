# Stage 05B — Probability-only control

Binary targets (labelled raw points, raw-weighted):
- **error**: positive = E0 wrong, negative = E0 right (general error detection);
- **recoverable**: positive = ground truth equals the E0 top-2, negative = all other points;
- **beneficial**: positive = switching to top-2 helps (label = top-2), negative = switching hurts (label = top-1); points labelled outside the top-2 are excluded.
Signals: p_top2 (the exact Stage 05 probability-only score), −margin, p2/(p1+p2), −max softmax, normalised entropy; learned heads (raw logits); two *inference-time probes* of E2 (structural or context input replaced by its training mean). Probes are not ablations: the head never saw such inputs during training.
Domains: inside the scene-wise 2/5/10 % gates and over all voxels. Values: assessment subset, mean of 3 seeds (C11; calibration and full in the CSV).

## Toronto-3D
- Inside the 5 % gate (beneficial target): E2 head AUROC **0.636** vs best probability-only signal top2_conditional p2/(p1+p2) 0.601 (Stage 05 score p_top2 0.586); E1 head 0.594. Inside the 2 % gate: E2 0.622 vs 0.548.
- Over all voxels: E2 head 0.781 vs probability-only 0.846 — the head is a *within-gate* ranker (E2 was trained only on the 10 % lowest-margin voxels); probability margins remain the better global error detector and are what the gate uses.
- Same number of switches inside the original 5 % gate (k from E2): ΔmIoU on assessment E2 +2.61 pp vs probability-only p_top2 +0.75 pp and −margin -0.08 pp; net corrected points -3,984 vs -6,074 / -1,915.
- Probes inside the 5 % gate: context neutralised 0.607, structural neutralised 0.670 (full model 0.636).

## Paris-Lille-3D
- Inside the 5 % gate (beneficial target): E2 head AUROC **0.748** vs best probability-only signal top2_conditional p2/(p1+p2) 0.672 (Stage 05 score p_top2 0.671); E1 head 0.754. Inside the 2 % gate: E2 0.733 vs 0.592.
- Over all voxels: E2 head 0.804 vs probability-only 0.974 — the head is a *within-gate* ranker (E2 was trained only on the 10 % lowest-margin voxels); probability margins remain the better global error detector and are what the gate uses.
- Same number of switches inside the original 5 % gate (k from E2): ΔmIoU on assessment E2 +0.65 pp vs probability-only p_top2 -0.48 pp and −margin -0.38 pp; net corrected points +6,923 vs -3,171 / -2,668.
- Probes inside the 5 % gate: context neutralised 0.578, structural neutralised 0.725 (full model 0.748).

## Answers

1. **Does E2 provide ranking information beyond the original probabilities?** Yes, inside the gate: the E2 head has higher AUROC and AUPRC than every probability-only signal for all three targets in the 2 % and 5 % gates on both datasets. At an equal number of switches inside the original 5 % gate, E2 gives a larger mIoU gain than both probability-only rules (assessment: Toronto-3D +2.61 pp vs +0.75 (p_top2) / -0.08 (−margin); Paris-Lille-3D +0.65 pp vs -0.48 (p_top2) / -0.38 (−margin)). On Toronto-3D the −margin rule has a less negative net correction count (-1,915 vs -3,984) but no mIoU gain, i.e. E2 trades pointwise accuracy for rare-class IoU. The Stage 05 statement of 'limited' additional discrimination is refined: the AUROC gain is modest on Toronto-3D and clear on Paris-Lille-3D; the decision-level difference is large on both.
2. **Does geometric context improve beneficial-switch detection?** Not established. The inference probes suggest the context input matters for Paris-Lille-3D (AUROC 0.748 → 0.578 without it), while on Toronto-3D neutralising the structural features changes AUROC 0.636 → 0.670 and neutralising context → 0.607. Probes feed out-of-distribution inputs; a retrained ablation would be needed for a causal statement.
3. **Is the head mainly correcting class imbalance?** Partly, on Toronto-3D. E2 (original) switches 68,612 raw points to Road_marking with precision 0.25 (3.0 originally-correct points corrupted per point recovered). With class weights w(Road) = 0.669 and w(Road_marking) = 3.335, a weighted-BCE score thresholded at 0.5 corresponds to switching when P(Road_marking) ≳ 0.17, consistent with the observed precision. Switches towards Road are accurate (precision 0.87). On Paris-Lille-3D there is no comparable collapse for rare target classes (precision Pole 0.30, Bollard 0.51, Trash_can 0.40, Pedestrian 0.60) relative to frequent ones (Building 0.45, Ground 0.68, Natural 0.58), and the switched volume towards rare classes is small.
4. **Class pairs suited to context-based reasoning:** pairs with high E2 switch precision and positive net corrections (CLASS_PAIR_DIAGNOSTICS.md) — e.g. Toronto-3D: Road_marking->Road (0.91), Building->Natural (0.79), Fence->Building (0.60); Paris-Lille-3D: Barrier->Ground (0.77), Ground->Building (0.64), Barrier->Natural (0.74). Low-precision pairs with ≥ 500 switched voxels (precision ≤ 0.35): Road->Road_marking 0.25, Road->Car 0.02, Building->Natural 0.26, Barrier->Building 0.26, Natural->Ground 0.30, Natural->Barrier 0.31 — where XYZ context appears insufficient or misleading. Associations, not causal claims.

