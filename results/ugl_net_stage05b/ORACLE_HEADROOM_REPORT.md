# Stage 05B — Remaining oracle headroom

**THEORETICAL UPPER BOUND — NOT ACTUAL LLM PERFORMANCE**

Definitions (frozen E0 candidate sets; raw-resolution W-weighted evaluation):
- **Voxel-label Top-2 oracle** (same decision space as the refinement head): inside the gate, switch a voxel to its top-2 iff it contains more labelled raw points of the top-2 class than of the top-1 class (ties keep top-1). It maximises correct raw points per voxel (pointwise objective); it is not guaranteed to be the global mIoU optimum, which would require a combinatorial search over voxels.
- **Unconstrained raw-point oracle**: inside the gate, every raw point labelled top-1 or top-2 is assigned correctly even when a voxel mixes both labels. NOT achievable by any voxel-level model; shown only to bound the voxelisation loss. Labels outside the top-2 are never 'recovered' by either oracle.
- Stage 05 reported +4.89 pp (Toronto-3D) and +4.13 pp (Paris-Lille-3D) for the 5 % voxel oracle; the values below are recomputed independently.

| Dataset | Budget | Subset | E0 mIoU | Voxel oracle mIoU (Δ vs E0) | Raw-point oracle (Δ vs E0) | Δ vs E2 original | Δ vs E2 calibrated |
|---|---|---|---:|---:|---:|---:|---:|
| Toronto-3D | 0.02 | assessment | 0.7569 | 0.7789 (+2.20) | 0.7797 (+2.28) | -0.41 | +1.19 |
| Toronto-3D | 0.02 | full | 0.7666 | 0.7846 (+1.80) | 0.7852 (+1.86) | +0.58 | +1.28 |
| Toronto-3D | 0.05 | assessment | 0.7569 | 0.8193 (+6.24) | 0.8226 (+6.57) | +3.63 | +5.23 |
| Toronto-3D | 0.05 | full | 0.7666 | 0.8155 (+4.89) | 0.8177 (+5.11) | +3.67 | +4.36 |
| Toronto-3D | 0.1 | assessment | 0.7569 | 0.8728 (+11.59) | 0.8812 (+12.43) | +8.98 | +10.58 |
| Toronto-3D | 0.1 | full | 0.7666 | 0.8626 (+9.60) | 0.8686 (+10.20) | +8.38 | +9.07 |
| Toronto-3D | all | assessment | 0.7569 | 0.9588 (+20.19) | 0.9752 (+21.84) | +17.58 | +19.17 |
| Toronto-3D | all | full | 0.7666 | 0.9546 (+18.80) | 0.9703 (+20.37) | +17.58 | +18.27 |
| Paris-Lille-3D | 0.02 | assessment | 0.8605 | 0.8847 (+2.43) | 0.8863 (+2.58) | +1.78 | +1.75 |
| Paris-Lille-3D | 0.02 | full | 0.9054 | 0.9312 (+2.58) | 0.9337 (+2.83) | +1.84 | +1.88 |
| Paris-Lille-3D | 0.05 | assessment | 0.8605 | 0.9006 (+4.01) | 0.9035 (+4.30) | +3.37 | +3.33 |
| Paris-Lille-3D | 0.05 | full | 0.9054 | 0.9467 (+4.13) | 0.9512 (+4.58) | +3.38 | +3.43 |
| Paris-Lille-3D | 0.1 | assessment | 0.8605 | 0.9078 (+4.74) | 0.9110 (+5.06) | +4.09 | +4.06 |
| Paris-Lille-3D | 0.1 | full | 0.9054 | 0.9549 (+4.95) | 0.9599 (+5.45) | +4.20 | +4.25 |
| Paris-Lille-3D | all | assessment | 0.8605 | 0.9137 (+5.32) | 0.9170 (+5.65) | +4.67 | +4.64 |
| Paris-Lille-3D | all | full | 0.9054 | 0.9596 (+5.42) | 0.9646 (+5.92) | +4.67 | +4.71 |

'Δ vs E2 original' compares each oracle budget with the original E2 operating point (5 %, 0.50); 'Δ vs E2 calibrated' with the selected calibrated point. Same-budget comparisons are in C12.
These are upper bounds of any Top-2 decision rule, including an LLM-distilled one; they say nothing about how much an LLM teacher would actually recover.
