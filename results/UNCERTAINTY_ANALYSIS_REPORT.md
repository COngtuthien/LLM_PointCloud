# Uncertainty, Ambiguity and Oracle Analysis Report

*Date: 2026-12-12. Data: **validation split only**, full raw-point resolution (each voxel weighted by its raw-label counts).
Code: `src/analysis/uncertainty_analysis.py`, `structural_analysis.py`. Per-run outputs: `results/analysis/uncertainty/<ds>_<model>.json|_curves.npz|_examples.csv`,
`results/analysis/structure/<ds>_<model>.json`. Tables T09–T19, figures E1–E6, F1–F6, G1–G3 in `results/tables|figures`.
Single seed: descriptive findings only. All thresholds explored here are preliminary and validation-only.*

## 1. Top-k ambiguity (T09, T10, E1, E2)

| Dataset | Model | Top-1 | Top-2 | Top-3 | Errors with GT ranked 2nd | GT within top-3 | GT outside top-3 |
|---|---|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | 0.950 | 0.995 | 0.998 | 89.3 % | 95.5 % | 4.5 % |
| Toronto-3D | PointNet++ MSG | 0.935 | 0.994 | 0.998 | 91.3 % | 97.0 % | 3.0 % |
| Toronto-3D | DGCNN | 0.949 | 0.994 | 0.998 | 89.2 % | 95.3 % | 4.7 % |
| Toronto-3D | KPConv | 0.945 | 0.992 | 0.998 | 85.5 % | 96.5 % | 3.5 % |
| Paris-Lille-3D | RandLA-Net | 0.986 | 0.997 | 0.998 | 77.6 % | 88.0 % | 12.0 % |
| Paris-Lille-3D | PointNet++ MSG | 0.986 | 0.998 | 1.000 | 87.4 % | 96.8 % | 3.2 % |
| Paris-Lille-3D | DGCNN | 0.979 | 0.995 | 0.999 | 76.6 % | 92.8 % | 7.3 % |
| Paris-Lille-3D | KPConv | 0.966 | 0.989 | 0.997 | 66.1 % | 91.6 % | 8.4 % |

**Dominant pairs.**
* Toronto-3D: Road ↔ Road_marking makes up 59–64 % of all errors.
* Then Building ↔ Natural (11–13 % for RandLA-Net/PointNet++), Building ↔ Fence and Road ↔ Car/Building.
* Paris-Lille-3D: Barrier ↔ Natural, Barrier ↔ Building, Building ↔ Ground and Building ↔ Natural.

**Per class.** How recoverable a class's errors are differs strongly:

| Class or pair | Top-2 recovery | Top-3 recovery |
|---|---|---|
| Road_marking → Road | 99–100 % | |
| Utility_line ↔ Pole | 65–97 % | |
| Barrier → Building | 85–92 % | |
| Bollard | 17–37 % | 40–64 % |
| Pedestrian | 21–48 % | 23–72 % |

Small objects (Bollard, Pedestrian) are often absorbed into Barrier or Building with their true class ranked low.

**Confidence patterns** (T09 notebook section 12):
* Two-way ties (p1 − p2 < 0.1, p3 < 0.05):
  * 0.15–1.9 % of points, 41–51 % of them wrong.
  * Top-2 recovers 91–100 % of their errors, which makes them the ideal binary case.
* Three-way competitions:
  * 0.05–0.8 % of points, 53–65 % of them wrong.
  * Top-2 recovers only 43–56 % of their errors.
* High-confidence errors (p ≥ 0.9):
  * 12–35 % of all errors, and 61 % for Toronto-3D KPConv.
  * No uncertainty trigger can reach them.

## 2. Error detection (T12, E3, E5, E6)

* AUROC is 0.77–0.85 on Toronto-3D and 0.96–0.98 on Paris-Lille-3D.
* The three scores (1 − max p, 1 − margin, normalised entropy) differ by ≤ 0.013 AUROC.
* Entropy is marginally best for 3 of 4 Toronto-3D models. Confidence and margin are marginally best on Paris-Lille-3D.
* AUPRC is 0.20–0.32 on Toronto-3D and 0.37–0.47 on Paris-Lille-3D.

Toronto-3D is harder because Road_marking errors sit at the same moderate confidence as correct road points.

**Default trigger: top-2 margin.** It is equivalent in quality to the alternatives and directly encodes the binary candidate choice.

## 3. Calibration (T13, E4)

* **Well calibrated**: all Paris-Lille-3D models and Toronto-3D KPConv (ECE15 ≤ 0.01).
* **Under-confident**: Toronto-3D RandLA-Net, PointNet++ and DGCNN.
  * ECE 0.065–0.072, almost entirely due to under-confidence.
  * Mean confidence is 0.87–0.89 against an accuracy of 0.93–0.95.
  * This fits the weighted loss spreading probability mass from Road to Road_marking.
* **Temperature scaling**: fitted on the first half of each validation window and evaluated on the spatially separate second half.
  * It gives T = 0.68–0.71.
  * ECE falls from about 0.07 to 0.03, and NLL falls 0.015–0.022.
* Calibrated values are analytical only; the original predictions remain the reference.

## 4. Selective budgets (T14, T14b, F1, F2)

Errors captured by the most uncertain points (margin), compared with matched random selection:

| Budget | Toronto-3D | Paris-Lille-3D | Random |
|---|---|---|---|
| 5 % | 24–31 % | 65–86 % | 5 % |
| 10 % | 37–49 % | 86–97 % | 10 % |
| 20 % | 54–71 % | 95–100 % | 20 % |

* The error rate inside a 10 % selection is 18–32 % on Toronto-3D and 13–29 % on Paris-Lille-3D, against base rates of 5–6.5 % and 1.4–3.4 %.
* Among the selected errors, the true class is in the top-2 for 65–94 % and in the top-3 for 87–98 %.
* The threshold `p1 − p2 < 0.1` selects 0.2–2.3 % of points with error rates of 44–58 % and captures 5–18 % of all errors.

## 5. Oracle refinement — THEORETICAL UPPER BOUND, NOT ACTUAL LLM PERFORMANCE (T15, T16, F3–F5)

The ideal candidate oracle fixes a selected error if and only if its true class is in the top-k. Metrics are recomputed from the updated confusion matrix.

| Dataset | Selection | top-2 ΔmIoU (pp) | top-2 ΔOA (pp) | top-3 ΔmIoU (pp) | top-2 ΔmIoU excl. Road_marking |
|---|---|---|---|---|---|
| Toronto-3D | global (100 %) | +20.5 … +22.2 | +4.4 … +5.9 | +22.6 … +25.6 | +7.9 … +9.2 |
| Toronto-3D | margin 5 % | +4.5 … +5.8 | +1.0 … +1.8 | +5.0 … +7.8 | +2.5 … +5.8 |
| Toronto-3D | margin 10 % | +7.4 … +8.7 | +1.5 … +3.0 | +8.1 … +10.2 | +3.3 … +7.4 |
| Toronto-3D | margin 20 % | +11.1 … +13.2 | +2.3 … +4.3 | +12.3 … +14.2 | +3.7 … +8.2 |
| Toronto-3D | random 10 % | +1.6 … +2.1 | +0.4 … +0.6 | +1.8 … +2.4 | +0.7 … +0.9 |
| Paris-Lille-3D | global | +6.5 … +13.6 | +1.1 … +2.3 | +8.6 … +17.6 | — |
| Paris-Lille-3D | margin 5 % | +5.7 … +10.9 | +1.0 … +1.4 | +7.7 … +14.0 | — |
| Paris-Lille-3D | margin 10 % | +6.3 … +13.1 | +1.1 … +1.9 | +8.3 … +17.0 | — |
| Paris-Lille-3D | random 10 % | +0.6 … +1.1 | +0.1 … +0.2 | +0.8 … +1.4 | — |

* On Paris-Lille-3D a 5 % budget already reaches 73–90 % of the global top-2 gain, and gains saturate around 10 %.
* On Toronto-3D most of the oracle gain is Road_marking. Excluding it, the selective gain drops by about half for RandLA-Net, PointNet++ and DGCNN.
* The largest per-class gains (T16, F5; margin 10 %, top-2) are Road_marking on Toronto-3D (+32 pp IoU for RandLA-Net). On Paris-Lille-3D they are Barrier (+17 to +23 pp), Trash can (up to +36 pp for DGCNN), and Bollard and Pole (+13 to +17 pp).

### Imperfect reasoning — HYPOTHETICAL SIMULATION (T19, F6)

A reasoner chooses the true class among the top-k with success rate *s*. Otherwise it picks a wrong candidate, which also damages correct points.

ΔmIoU in pp, margin 10 %, top-2:

| Dataset | Model | s = 0.5 | s = 0.75 | s = 0.9 | s = 1.0 |
|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | −1.3 | +2.4 | +5.1 | +7.4 |
| Toronto-3D | PointNet++ | −0.6 | +3.2 | +6.0 | +8.3 |
| Toronto-3D | DGCNN | −0.4 | +3.4 | +6.2 | +8.6 |
| Toronto-3D | KPConv | −10.1 | −2.0 | +3.4 | +7.3 |
| Paris-Lille-3D | RandLA-Net | −19.3 | −8.3 | −0.0 | +6.5 |
| Paris-Lille-3D | PointNet++ | −24.1 | −11.6 | −1.7 | +6.5 |
| Paris-Lille-3D | DGCNN | −20.5 | −7.9 | +2.8 | +12.4 |
| Paris-Lille-3D | KPConv | −16.5 | −5.5 | +2.2 | +8.0 |

* Break-even is s ≈ 0.55–0.7 on Toronto-3D (≈ 0.8 for KPConv) and **s ≈ 0.85–0.95 on Paris-Lille-3D**, where most selected points are already correct.
* Applying the reasoner globally is harmful even at s = 0.9: −2.9 to −8.5 pp on Toronto-3D and −11 to −32 pp on Paris-Lille-3D.

## 6. Structural and spatial patterns (T18, G1–G3)

* **Clustering**: a neighbour of an error is itself wrong 13–39 × more often than the base rate; uncertainty is 8–9 × clustered.
* **Boundaries**: GT boundary voxels are 2.3–4.6 % of all voxels but hold 10–37 % of the errors (error rate 24–42 % at boundaries, 1.5–5 % inside objects).
* **Density and height**: the sparsest density quintile has 2–5 × the error rate of the densest. The 0.3–3 m height band is worst.
* **Descriptors versus model probability**: label-free geometric descriptors separate the dominant pairs within the uncertain set only moderately (AUC mostly 0.59–0.77), usually below the model's own probability (0.80–0.94 on Paris-Lille-3D). There are exceptions:

  | Pair | Descriptor AUC | Model AUC |
  |---|---|---|
  | Road / Car (verticality) | 0.90 | 0.67–0.80 |
  | Road / Natural, DGCNN (l3) | 0.86 | 0.56 |
  | Ground / Building, KPConv (relative height) | 0.84 | 0.81 |

  Road vs Road_marking cannot be separated by geometry.
* **Regions** (the 10 % most uncertain voxels, linked within 0.25 m):
  * 4–17 k regions, with 82–98 % of uncertain voxels in regions of ≥ 10 voxels.
  * Requests drop 10–28 × (Toronto-3D) and 80–107 × (Paris-Lille-3D).
  * Candidate-pair consistency within regions is 0.79–0.96 on Toronto-3D and 0.67–0.68 on Paris-Lille-3D.
  * One label per region keeps 44–64 % of the point-oracle gain on Toronto-3D and *loses* mIoU for 3 of 4 Paris-Lille-3D models.

## 7. Take-aways

1. The ambiguity is mostly binary and lies in the top-2. Paris-Lille-3D is the dataset where uncertainty isolates it efficiently.
2. Toronto-3D's headline recoverable ambiguity (Road_marking) cannot be resolved without intensity or colour. Every Toronto-3D oracle number must be read together with its excl.-Road_marking column.
3. The value of selective reasoning depends on very high decision accuracy (≥ 0.85–0.95 on Paris-Lille-3D). Strong non-LLM refiners are the obvious competitors.
4. Regions are useful for batching requests and supplying context, but decisions must stay at sub-region or point level.
