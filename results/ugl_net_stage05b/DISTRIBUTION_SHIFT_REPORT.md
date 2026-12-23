# Stage 05B — Training-to-validation distribution shift

**The training-cache predictions are IN-SAMPLE**: the frozen backbone was trained on those very points. They are not independent predictions. Voxel-level statistics over labelled voxels; each split's gate uses its own scene-wise margin ranking. Tables C13 / C13b, figure BF12.

## Toronto-3D
- E0 voxel error rate: train 4.47 % vs validation 6.12 % (×1.4); inside the 10 % gate 30.0 % vs 33.7 %.
- SWITCH-target share in the 10 % gate (the E2 training pool): train 26.4 % vs validation 29.5 %; outside-top-2 share of errors 9.3 % vs 15.9 %.
- Median margin inside the 10 % gate: train 0.245 vs validation 0.217. KS distances: margin (all) 0.145, margin (gate_0.10) 0.178, margin (gate_0.05) 0.154
- Largest class-wise error-rate ratios (validation / train): Fence 2.1 % → 19.7 %, Building 3.5 % → 8.0 %, Natural 3.1 % → 5.2 %, Road_marking 75.1 % → 94.5 %
- Geometry descriptors: median |SMD| 0.106, max 0.261 (col2_log_count) — the input geometry shifts little; the shift is in the backbone's confidence and error pattern.
- Recoverable training errors inside the 10 % gate by true class: Road 76,274, Road_marking 63,284, Building 53,567, Natural 27,865, Car 12,398, Pole 4,933, Utility_line 1,857, Fence 880

## Paris-Lille-3D
- E0 voxel error rate: train 0.65 % vs validation 1.77 % (×2.7); inside the 10 % gate 7.1 % vs 17.3 %.
- SWITCH-target share in the 10 % gate (the E2 training pool): train 6.6 % vs validation 15.4 %; outside-top-2 share of errors 6.4 % vs 11.5 %.
- Median margin inside the 10 % gate: train 0.956 vs validation 0.880. KS distances: margin (all) 0.033, margin (gate_0.10) 0.271, margin (gate_0.05) 0.307
- Largest class-wise error-rate ratios (validation / train): Pedestrian 0.6 % → 9.3 %, Bollard 1.7 % → 22.9 %, Barrier 2.4 % → 13.0 %, Natural 0.8 % → 2.7 %
- Geometry descriptors: median |SMD| 0.032, max 0.124 (col5_z_above_min) — the input geometry shifts little; the shift is in the backbone's confidence and error pattern.
- Recoverable training errors inside the 10 % gate by true class: Ground 43,762, Natural 40,724, Building 40,582, Barrier 21,770, Car 2,246, Pole 2,099, Trash_can 367, Pedestrian 256, Bollard 147

## Implications for E3
- The training cache under-represents the errors that occur on new data (fewer, more confident errors; much lower error rates for rare classes such as Bollard, Pedestrian, Barrier and Fence). A teacher queried on training voxels would mostly confirm the in-sample top-1, and distillation targets would be skewed toward the in-sample error pattern.
- The training gate still contains enough recoverable errors for a 500-sample pilot (tens of thousands per frequent class), but rare-class recoverable errors are scarce (hundreds of voxels), so a pilot cannot estimate rare-class teacher accuracy precisely.
- **Smallest corrective experiment (not executed):** train ONE additional PointNet++ MSG per dataset with the protocol frozen, excluding a fixed spatial subset of training tiles (e.g. the teacher_generation tiles), and cache its predictions on that subset. This gives genuinely out-of-sample refinement-training data for both E2 and E3 at the cost of two backbone trainings; full K-fold cross-fitting is the more expensive alternative.
