# Previous-Work Final Report: Verified Baselines and Ambiguity Analysis for Uncertainty-Guided Reasoning

*Date: 2026-12-12. Project root (server): `<REMOTE_PROJECT_ROOT>`; local: `<LOCAL_PROJECT_ROOT>`.
Main notebook: `notebooks/02_Previous_Work_Results.ipynb` (executed). Detailed reports: `EXPERIMENT_VERIFICATION_REPORT.md`,
`BASELINE_ARCHITECTURE_REVIEW.md`, `UNCERTAINTY_ANALYSIS_REPORT.md`, internal planning notes (not published).*

**Reading conventions.**

* *Validation* means local, spatially separated validation windows; this is the split used for model selection and for every research decision.
* *Held-out* means Toronto-3D L002 and Paris-Lille-3D Lille2. These are local evaluations used for reporting only: they are not official benchmark scores and drove no decision.
* All metrics are at full raw-point resolution unless stated otherwise.
* There is a single seed (42), so no claims of significance are made.
* Oracle results are **THEORETICAL UPPER BOUNDS — NOT ACTUAL LLM PERFORMANCE**.

## 1. Setup and protocol
* **Models.** Four approximate re-implementations in pure PyTorch, trained from scratch:
  * RandLA-Net, 4.98 M parameters;
  * PointNet++ MSG, 1.88 M;
  * DGCNN, 0.98 M;
  * rigid KPConv, 18.34 M.
* **Datasets.**
  * Toronto-3D: 8 classes; training pool L001, L003, L004; held-out L002.
  * Paris-Lille-3D coarse: 9 classes; training pool Lille1_1, Lille1_2, Paris; held-out Lille2. The official test is unlabelled and was never evaluated.
* **Frozen protocol** (identical for every run):
  * Inputs and data: XYZ only, 0.06 m voxels.
  * Validation split: a 15 % window per training scene with a 5 m buffer.
  * Loss: 1/√f weighted cross-entropy.
  * Augmentation: rotation, scaling, flip and jitter.
  * Schedule: 500 steps per epoch.
  * Early stopping: minimum 50 / maximum 100 epochs, patience 20.
  * Extension: up to 200 epochs if the best epoch fell in the last 10.
  * Precision: bf16.
* **Hardware and software.** Shared RTX 3090, PyTorch 2.4.1 + CUDA 12.1.
* **Verified separation.** Train and validation are separated by at least 5.00 m. Class weights use training data only. The voxel-majority ceiling is OA 0.996 / 0.999 (Toronto-3D / Paris-Lille-3D).

## 2. Verification (T02; `EXPERIMENT_VERIFICATION_REPORT.md`)
All 8 runs are **COMPLETED** and pass every check:

* Artifacts are complete and the configuration hash matches.
* An independent replay of the stopping rules reproduces every stop.
* Checkpoints load strictly.
* Re-inference with `best.pth` reproduces the logged best score to 1e-9.
* Full-resolution confusion matrices recomputed independently (own code and scikit-learn) are identical to the saved ones.
* FP16 logits agree with the saved predictions on ≥ 99.99 % of points.

The oracle-mapping values (1.000 for RandLA-Net/KPConv; 0.991 / 0.998 for PointNet++/DGCNN) reflect the dense block protocol: 4,096 of 16,384 points are predicted and the rest are propagated. On the full validation split this caps PointNet++ and DGCNN at full-resolution mIoU 0.955 (Toronto-3D) and 0.981 (Paris-Lille-3D).

**Issues (none invalidating):**

* Paris-Lille-3D DGCNN may be under-trained: its best epoch is 100 of 100.
* KPConv optimisation is noisy.
* Exposure to sampled points differs about 4× across models.

## 3. Architecture review (T03; `BASELINE_ARCHITECTURE_REVIEW.md`)
* **RandLA-Net, PointNet++ MSG and DGCNN**: ACCEPTABLE_APPROXIMATE_REIMPLEMENTATION.
  * Probes confirm genuine multi-scale grouping in PointNet++.
  * They also confirm a dynamic feature-space graph in DGCNN: only 21–32 % of edges are shared with the XYZ graph.
* **KPConv**: ACCEPTABLE_WITH_LIMITATIONS.
  * The fixed 40-neighbour cap truncates 10–23 % of neighbourhoods in deep layers.
  * Patches are k-NN rather than spherical.
  * Training was noisy.

## 4. Results

### 4.1 Validation (T05, B1)
| Dataset | Model | OA | mIoU | mAcc | F1 |
|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | 0.950 | 0.750 | 0.806 | 0.801 |
| Toronto-3D | PointNet++ MSG | 0.935 | **0.762** | 0.831 | 0.820 |
| Toronto-3D | DGCNN | 0.948 | 0.755 | 0.814 | 0.808 |
| Toronto-3D | KPConv | 0.945 | 0.729 | 0.782 | 0.790 |
| Paris-Lille-3D | RandLA-Net | 0.986 | 0.857 | 0.927 | 0.918 |
| Paris-Lille-3D | PointNet++ MSG | 0.986 | **0.899** | 0.942 | 0.944 |
| Paris-Lille-3D | DGCNN | 0.979 | 0.792 | 0.897 | 0.874 |
| Paris-Lille-3D | KPConv | 0.966 | 0.823 | 0.903 | 0.899 |

The Toronto-3D models span only 3.3 pp, which one seed cannot resolve.

### 4.2 Held-out, reporting only (T06, B3)
Toronto-3D L002 mIoU:

| Model | mIoU |
|---|---|
| DGCNN | 0.693 |
| RandLA-Net | 0.684 |
| KPConv | 0.674 |
| PointNet++ MSG | 0.670 |

Paris-Lille-3D Lille2 mIoU:

| Model | mIoU |
|---|---|
| PointNet++ MSG | 0.785 |
| RandLA-Net | 0.735 |
| DGCNN | 0.715 |
| KPConv | 0.705 |

* Moving from validation to held-out scenes lowers mIoU by 5.5–9 pp on Toronto-3D and 7–12 pp on Paris-Lille-3D.
* On Toronto-3D the order of the models changes, which again shows that the small validation differences are not reliable.

### 4.3 Per class and confusions (T07, T08, T11, B2, D1, D2)
* **Toronto-3D.**
  * Road_marking is essentially unlearnable from XYZ: validation IoU 0.00–0.05, training IoU ≤ 0.17.
  * Road ↔ Road_marking makes up 59–64 % of all errors.
  * Fence is next hardest (IoU 0.51–0.63).
* **Paris-Lille-3D.** The hardest classes are Bollard (0.58–0.72), Barrier (0.63–0.77) and Trash can (0.52–0.87). The dominant confusions are Barrier ↔ Building, Barrier ↔ Natural, Building ↔ Ground and Building ↔ Natural.

### 4.4 Convergence (C1, notebook §8)
* Five runs stopped early.
* Two Paris-Lille-3D runs (PointNet++, DGCNN) stopped at 100 epochs.
* Toronto-3D DGCNN was extended and stopped at 117.
* Train–validation gaps are small (0.01–0.05 voxel mIoU).
* KPConv is the least stable run (std of the last 20 epochs 0.034–0.039).

## 5. Ambiguity, uncertainty and calibration (T09–T14, E1–E6, F1–F2)
* **Top-k.**
  * Top-2 accuracy is at least 0.989 everywhere.
  * Among top-1 errors, the true class is ranked 2nd in 86–91 % of cases (Toronto-3D) and 66–87 % (Paris-Lille-3D).
  * It is within the top-3 in 95–97 % and 88–97 % of cases.
  * Small objects recover poorly: only 17–48 % of Bollard and Pedestrian errors have the true class in the top-2.
* **Error detection.**
  * AUROC is 0.77–0.85 on Toronto-3D and 0.96–0.98 on Paris-Lille-3D.
  * Confidence, margin and entropy are within 0.013 of each other; margin is the default trigger.
  * Between 12 % and 61 % of errors have p ≥ 0.9 and cannot be reached by any uncertainty trigger.
* **Calibration.**
  * The Paris-Lille-3D models and Toronto-3D KPConv are well calibrated (ECE ≤ 0.01).
  * Toronto-3D RandLA-Net, PointNet++ and DGCNN are under-confident (ECE ≈ 0.07). Temperature T ≈ 0.7 brings ECE to ≈ 0.03 on a spatially separate half.
* **Budgets.** Share of errors captured by the most uncertain points (random selection captures 5 % / 10 %):

  | Budget | Paris-Lille-3D | Toronto-3D |
  |---|---|---|
  | 5 % | 65–86 % | 24–31 % |
  | 10 % | 86–97 % | 37–49 % |

## 6. Oracle refinement — THEORETICAL UPPER BOUND, NOT ACTUAL LLM PERFORMANCE (T15, T16, T19, F3–F6)
* **Selective top-2 at a 10 % margin budget.**

  | Dataset | ΔmIoU | ΔOA | ΔmIoU excluding Road_marking |
  |---|---|---|---|
  | Toronto-3D | +7.4 to +8.7 pp | +1.5 to +3.0 pp | +3.3 to +7.4 pp |
  | Paris-Lille-3D | +6.3 to +13.1 pp | +1.1 to +1.9 pp | — |
  | Random 10 % (both) | +0.6 to +2.1 pp | — | — |

* **Global oracle.** It reaches +20.5 to +22.2 pp mIoU on Toronto-3D, mostly from Road_marking, and +6.5 to +13.6 pp on Paris-Lille-3D.
* **Hypothetical imperfect reasoner.**
  * The gain turns positive only above a success rate of about 0.55–0.7 on Toronto-3D and about 0.85–0.95 on Paris-Lille-3D.
  * Applying the reasoner globally is harmful even at s = 0.9.

## 7. Structural failure analysis (T18, G1–G3)
* **Clustering.** Errors are clustered 13–39× above chance and uncertainty 8–9×.
* **Boundaries.** Boundary voxels (2.3–4.6 % of all voxels) hold 10–37 % of errors.
* **Hard regions.** The sparsest density quintile and the 0.3–3 m height band have the highest error rates.
* **Descriptors.** Label-free descriptors separate the confused pairs only moderately (AUC 0.59–0.77), below the model's own probability (0.80–0.94 on Paris-Lille-3D). Exceptions: Road/Car verticality 0.90, and Road/Road_marking, which no descriptor separates.
* **Regions.** Grouping uncertain voxels into regions cuts requests 10–107×. Labelling each region with a single class, however, keeps only 44–64 % of the point-oracle gain on Toronto-3D and is harmful for 3 of 4 Paris-Lille-3D models.

## 8. Efficiency (T17, H1, H2)
| Model | Training time | Peak GPU | Forward throughput |
|---|---|---|---|
| PointNet++ MSG | 1.2–1.8 h | 1.5 GB | 0.96 M pts/s |
| DGCNN | 2.6–2.7 h | 5.4 GB | 0.72 M pts/s |
| KPConv | 1.5–1.7 h | 3.7–5.9 GB | 1.5–2.0 M pts/s |
| RandLA-Net | 2.2–3.7 h | 4.9 GB | 4.4 M pts/s |

Full validation inference takes 2–13 s.

## 9. Conclusions and direction
* **Structural branch (provisional).** Use PointNet++ MSG, with multi-pass coverage inference added, and keep RandLA-Net as the scalable alternative (Q1 in internal planning notes (not published)).
* **Feasibility.** **PROMISING_BUT_REQUIRES_FURTHER_EVIDENCE.**
  * The ambiguity is real, mostly binary, and on Paris-Lille-3D it is efficiently isolated by uncertainty.
  * However, Toronto-3D's main ambiguity cannot be recovered from geometry, and a reasoner must be very accurate.
  * Nothing yet shows that an LLM beats non-LLM refiners.
* **Next stage.** Build a selective top-2 disambiguation benchmark with strong non-LLM refiners at fixed budgets. After that, run a bounded reasoning pilot measured against the break-even curve (internal planning notes (not published)).

## 10. Limitations
* Single seed.
* The models are approximate re-implementations trained on XYZ only, so they are not comparable with published RGB or intensity results.
* Validation and held-out sets are local splits, not official test servers.
* Inference is a single coverage pass, and the dense pipelines carry a propagation cap.
* Paris-Lille-3D DGCNN is possibly under-trained, and KPConv training is noisy.
* The oracle assumes ideal choices and the simulation assumes success rates. The structure analysis is at voxel level with simple k-NN descriptors.
