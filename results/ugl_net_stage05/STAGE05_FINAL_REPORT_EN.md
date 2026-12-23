# Stage 05 — UGL-Net E1 / E2 final report (validation only)

Generated automatically by `src/ugl_net/analysis.py` on 2026-12-12T16:24:30+07:00. 12/12 runs completed.

Scope: E1 (Structural + Context refinement) and E2 (+ uncertainty-gated selective refinement) on top of the frozen previous-work PointNet++ MSG (seed 42, multipass_r2 protocol). Three refinement-training seeds (42, 123, 2027) with ONE fixed pretrained backbone: seed variation measures the refinement module only, not independently trained backbones. No held-out scene, no LLM call, no E3.

## Main results (full-resolution validation, mean ± sample SD over seeds)

**U04_E0_E1_E2_comparison** — Full-resolution validation

       dataset         model E0_mIoU            mIoU     dmIoU_pp  E0_OA              OA       dOA_pp seeds_improving_mIoU
    Toronto-3D            E1  0.7666 0.7728 ± 0.0014 +0.62 ± 0.14 0.9377 0.9047 ± 0.0070 -3.30 ± 0.70                  3/3
    Toronto-3D E1 + gate 5 %  0.7666 0.7774 ± 0.0010 +1.08 ± 0.10 0.9377 0.9300 ± 0.0006 -0.77 ± 0.06                  3/3
    Toronto-3D      E2 (5 %)  0.7666 0.7788 ± 0.0003 +1.22 ± 0.03 0.9377 0.9331 ± 0.0007 -0.46 ± 0.07                  3/3
Paris-Lille-3D            E1  0.9054 0.9133 ± 0.0003 +0.79 ± 0.03 0.9883 0.9886 ± 0.0001 +0.02 ± 0.01                  3/3
Paris-Lille-3D E1 + gate 5 %  0.9054 0.9137 ± 0.0002 +0.83 ± 0.02 0.9883 0.9886 ± 0.0001 +0.03 ± 0.01                  3/3
Paris-Lille-3D      E2 (5 %)  0.9054 0.9129 ± 0.0012 +0.75 ± 0.12 0.9883 0.9886 ± 0.0000 +0.03 ± 0.00                  3/3


## Answers to the Stage 05 questions

### Toronto-3D

1. **E1 vs E0**: ΔmIoU +0.62 ± 0.14 pp, ΔOA -3.30 ± 0.70 pp — yes — consistent improvement in 3/3 seeds. CAVEAT: OA decreases (-3.30 pp) and the net number of corrected raw points is -131679 — the mIoU gain comes from rare-class recall at the cost of more corrupted points.
2. **E2 (5 %) vs E0**: ΔmIoU +1.22 ± 0.03 pp, ΔOA -0.46 ± 0.07 pp — yes — consistent improvement in 3/3 seeds. CAVEAT: OA decreases (-0.46 pp) and the net number of corrected raw points is -18320 — the mIoU gain comes from rare-class recall at the cost of more corrupted points.
3. **E2 vs E1** (paired by seed, 5 %): +0.60 ± 0.16 pp — yes — consistent improvement in 3/3 seeds.
4. **Inference gate alone** (E1+gate 5 % − E1): +0.45 ± 0.23 pp; additional effect of training on uncertain voxels (E2 − E1+gate): +0.14 ± 0.07 pp.
5. **Classes benefiting most** (E2 5 %, mean ΔIoU pp): Road_marking +6.86, Fence +1.42, Building +0.89
6. **Classes degrading most**: Car -0.92, Road -0.91, Natural +0.78
7. **Corrected E0 errors** (raw points, seed mean, E2 5 %): 43512 of 248341 E0 errors (ECR 17.52 %).
8. **Corrupted E0-correct points**: 61832 (HCR 1.6541 %); net -18320 points.
9. **Best budget** (validation mean mIoU, E2): 0.10 0.02: 0.7721, 0.05: 0.7788, 0.10: 0.7811 — recommended deployment budget = 0.10 (chosen on validation; held-out untouched).
10. **Seed stability**: SD of E1 mIoU 0.00140, E2 (5 %) 0.00029; range E2 0.7785–0.7790. Three seeds characterise reproducibility; they do not establish statistical significance.
11. **Information beyond the original probabilities**: raw-weighted AUROC for SWITCH vs KEEP inside the 5 % selection — learned head 0.6125 vs probability-only score (p_top2) 0.5852; over all voxels the probability-only AUROC is 0.8530. A higher head AUROC indicates that structural + context features add information; structural and context contributions are not separated (no ablation was run in this stage).
12. **Extra computation**: 108865 trainable parameters vs 1882336 frozen; validation-split end-to-end 40.4 s of which context descriptors 26.8 s and head 0.080 s (see U08/U09).
13. **E2 as non-LLM control for E3**: E2 uses the same student, budget and supervision a future E3 would use, with ΔmIoU +1.22 ± 0.03 pp over E0; it is the matched control (same initial states, update counts recorded per run).
14. **Errors suited to language reasoning**: top residual confusion pairs inside the 5 % selection: Road->Road_marking (28.2 % of E0 errors), Road_marking->Road (3.5 % of E0 errors), Road->Car (2.9 % of E0 errors), Fence->Building (1.5 % of E0 errors), Natural->Building (1.3 % of E0 errors)
15. **Fundamentally hard with XYZ only**: errors outside the top-2 candidates 8.0 % of E0 errors (unreachable by a Top-2 head); top residual pairs outside the selection: Road_marking->Road (34.1 %), Road->Road_marking (8.6 %), Natural->Building (4.4 %), Building->Natural (4.3 %). Road↔Road_marking is a colour/intensity distinction, not separable from geometry.
16. **Room for an LLM teacher**: top-2-recoverable errors still unrecovered inside the 5 % selection = 14.03 % of E0 errors; ground-truth Top-2 oracle at 5 % (THEORETICAL UPPER BOUND, not an LLM result): mIoU 0.8155 (ΔmIoU +4.89 pp vs E0).

### Paris-Lille-3D

1. **E1 vs E0**: ΔmIoU +0.79 ± 0.03 pp, ΔOA +0.02 ± 0.01 pp — yes — consistent improvement in 3/3 seeds.
2. **E2 (5 %) vs E0**: ΔmIoU +0.75 ± 0.12 pp, ΔOA +0.03 ± 0.00 pp — yes — consistent improvement in 3/3 seeds.
3. **E2 vs E1** (paired by seed, 5 %): -0.04 ± 0.11 pp — no — negative on average (2/3 seeds positive).
4. **Inference gate alone** (E1+gate 5 % − E1): +0.05 ± 0.01 pp; additional effect of training on uncertain voxels (E2 − E1+gate): -0.08 ± 0.11 pp.
5. **Classes benefiting most** (E2 5 %, mean ΔIoU pp): Trash_can +3.38, Bollard +2.18, Pedestrian +0.99
6. **Classes degrading most**: Barrier -0.83, Building -0.07, Natural +0.05
7. **Corrected E0 errors** (raw points, seed mean, E2 5 %): 34400 of 161545 E0 errors (ECR 21.29 %).
8. **Corrupted E0-correct points**: 30094 (HCR 0.2200 %); net 4306 points.
9. **Best budget** (validation mean mIoU, E2): 0.05 0.02: 0.9126, 0.05: 0.9129, 0.10: 0.9127 — recommended deployment budget = 0.05 (chosen on validation; held-out untouched).
10. **Seed stability**: SD of E1 mIoU 0.00029, E2 (5 %) 0.00119; range E2 0.9116–0.9139. Three seeds characterise reproducibility; they do not establish statistical significance.
11. **Information beyond the original probabilities**: raw-weighted AUROC for SWITCH vs KEEP inside the 5 % selection — learned head 0.6842 vs probability-only score (p_top2) 0.6782; over all voxels the probability-only AUROC is 0.9739. A higher head AUROC indicates that structural + context features add information; structural and context contributions are not separated (no ablation was run in this stage).
12. **Extra computation**: 109153 trainable parameters vs 1882465 frozen; validation-split end-to-end 76.3 s of which context descriptors 46.1 s and head 0.199 s (see U08/U09).
13. **E2 as non-LLM control for E3**: E2 uses the same student, budget and supervision a future E3 would use, with ΔmIoU +0.75 ± 0.12 pp over E0; it is the matched control (same initial states, update counts recorded per run).
14. **Errors suited to language reasoning**: top residual confusion pairs inside the 5 % selection: Barrier->Building (19.1 % of E0 errors), Natural->Barrier (8.8 % of E0 errors), Building->Natural (4.9 % of E0 errors), Building->Ground (4.9 % of E0 errors), Natural->Ground (4.0 % of E0 errors)
15. **Fundamentally hard with XYZ only**: errors outside the top-2 candidates 11.1 % of E0 errors (unreachable by a Top-2 head); top residual pairs outside the selection: Barrier->Building (17.0 %), Building->Ground (4.8 %), Natural->Ground (3.4 %), Natural->Barrier (1.6 %).
16. **Room for an LLM teacher**: top-2-recoverable errors still unrecovered inside the 5 % selection = 38.49 % of E0 errors; ground-truth Top-2 oracle at 5 % (THEORETICAL UPPER BOUND, not an LLM result): mIoU 0.9467 (ΔmIoU +4.13 pp vs E0).

## Limitations

- Single pretrained backbone (seed 42); seeds vary only the refinement modules.
- Refinement training uses the backbone's in-sample predictions on the training split (it was trained there): training-split error rates are lower than validation error rates, so the error distribution seen in training differs from deployment.
- Voxel-level supervision (majority label); evaluation is exact raw-point (full resolution).
- No ablation separating structural vs context inputs; context descriptors are hand-crafted.
- Fixed decision threshold 0.5 (not tuned); three seeds do not give statistical significance.
- Validation-only; the held-out comparison of E0–E3 is deferred until the full protocol is frozen.
