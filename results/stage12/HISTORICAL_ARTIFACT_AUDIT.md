# Stage 12 - audit of historical artifacts

Generated 2026-12-24T11:44:22+07:00 from checkpoints and source code.

## Verified re-weighting operation (src/ugl_net/cpar/modulation.py)

```
a      = Linear(32->10)(SiLU(Linear(32->32)([e1 | e2])))        e1, e2 = ordered candidate class embeddings (16-D)
log w  = alpha * (tanh(a) - mean_g tanh(a)) + gamma * P[c1, c2]  P = frozen centred prior, symmetric in (c1, c2)
x_mod  = x_norm * exp(log w)[group(column)]                      6 confidence control columns keep weight 1
```

alpha = `learned_coef` = 0.35, gamma = `prior_coef` = 0.30, beta = 0.05 = scene-wise fraction of lowest-margin voxels refined at inference (training pool: 10 %). A switch needs P(SWITCH) > 0.5. The gate selects voxels by margin rank; beta is a budget, not a margin threshold.

## Components

| component | implementation |
|---|---|
| structural features | 128-D fp1 output of the frozen PointNet++ MSG, z-scored on the training split, clipped at 8 |
| geometric context | 36 columns, 8 groups: covariance shape, orientation, extent, density, height (k = 16 / 32, 2 m / 5 m columns) |
| neighbourhood semantic context | 2 groups from frozen backbone predictions of neighbours: mean class probabilities, candidate agreement/support |
| confidence controls | 6 unmodulated columns: 4 centre-voxel (p1, p2, margin, entropy), 2 neighbourhood (mean entropy, mean margin) |
| context encoder | Linear(D,128)-LayerNorm-ReLU-Linear(128,64)-LayerNorm-ReLU |
| class-pair modulation | PairModulator on ordered class embeddings, 10 group logits, last layer initialised to zero |
| LLM relevance prior | frozen buffer (C, C, 10); identical for (c1,c2) and (c2,c1) |
| binary head | [128 \| 64 \| 16 \| 16] -> 256 -> 128 -> 1, dropout 0.1, bias -2 |

## Equivalences used for reuse

- **A1 = E3-CPAR / Neutral**: identical module and training; its prior buffer is exactly zero, so gamma has no effect. A unit test shows bit-identical outputs for gamma = 0.
- **A3 = E2**: with alpha = gamma = 0 all weights are 1; module, parameter count, initial weights and outputs are bit-identical to E2. E2 exists only on backbone seed 42; seeds 123 / 2027 are trained.
- **E1 is not A1**: E1 has no modulation, trains on all voxels and refines all voxels. It keeps its historical name `E1 - Context Refinement (Without LLM)` and exists only on backbone seed 42.
- **A5** and the beta curve reuse the A0 checkpoints and scores (inference only).

## Known confound

alpha = 0 with gamma = 0.30 (A2) and gamma = 0 with alpha = 0.35 (A1) are also the end points of the two sensitivity curves; they are trained once and shared.

## Checks

- PASS: A0 uses the LLM bank with alpha 0.35 / gamma 0.30
- PASS: A1 (Neutral) has a zero prior and otherwise the A0 coefficients
- PASS: same optimisation protocol and code hash in every reused head
- PASS: one backbone checkpoint per (dataset, backbone seed)
- PASS: Stage 12 stopping rule met by all reused A0 / A3 heads
- PASS: only the known A1 head needs a continuation

- Heads that had not met the Stage 12 stopping rule at their last epoch: ['A1hist Paris-Lille-3D seed 123']. The A1 head is continued from a copy of its last state; the original is kept.
- 228 historical input files hashed before training (`audits/INTEGRITY_BEFORE.json`).

## Reuse map

| config | description | alpha | gamma | context | prior bank | Toronto s42 | Toronto s123 | Toronto s2027 | ParisLi s42 | ParisLi s123 | ParisLi s2027 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | LG-CPAR Full | 0.350 | 0.300 | full | llm | reuse | reuse | reuse | reuse | reuse | reuse |
| A1 | w/o LLM Prior | 0.350 | 0.000 | full | neutral | reuse | reuse | reuse | reuse | train | reuse |
| A2 | w/o Adaptive Modulation | 0.000 | 0.300 | full | llm | train | train | train | train | train | train |
| A3 | w/o Re-weighting | 0.000 | 0.000 | full | llm | reuse | train | train | reuse | train | train |
| A4 | w/o Context Branch | 0.000 | 0.000 | none | llm | train | train | train | train | train | train |
| A5 | w/o Selective Refinement | 0.350 | 0.300 | full | llm | reuse | reuse | reuse | reuse | reuse | reuse |
| A6 | w/o Geometric Context | 0.350 | 0.300 | no_geometry | llm | train | train | train | train | train | train |
| A7 | w/o Neighborhood Semantic Context | 0.350 | 0.300 | no_semantic | llm | train | train | train | train | train | train |
| A8 | Shuffled Prior | 0.350 | 0.300 | full | llm_shuffled | train | train | train | train | train | train |
| AL015 | alpha = 0.15 | 0.150 | 0.300 | full | llm | train | train | train | train | train | train |
| AL055 | alpha = 0.55 | 0.550 | 0.300 | full | llm | train | train | train | train | train | train |
| AL075 | alpha = 0.75 | 0.750 | 0.300 | full | llm | train | train | train | train | train | train |
| GA015 | gamma = 0.15 | 0.350 | 0.150 | full | llm | train | train | train | train | train | train |
| GA045 | gamma = 0.45 | 0.350 | 0.450 | full | llm | train | train | train | train | train | train |
| GA060 | gamma = 0.60 | 0.350 | 0.600 | full | llm | train | train | train | train | train | train |
| R0 | Reproduction of A0 (verification only) | 0.350 | 0.300 | full | llm | train | - | - | train | - | - |

## Reused heads

| config | dataset | backbone_seed | head_seed | source | experiment | alpha | gamma | bank | train_pool | selection_budget | threshold | epochs | best_epoch | stage12_rule_at_last_epoch | stop_epoch_stage12_rule | backbone_sha256 | checkpoint_sha256 | path |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | Toronto-3D | 42 | 42 | historical | E4_LG_CPAR | 0.350 | 0.300 | llm | 0.100 | 0.050 | 0.500 | 50 | 9 | EARLY_STOPPED | 50 | 03fe65f0d60e821d | c73fd540578bbf76 | outputs/ugl_net/E4_LG_CPAR/Toronto3D/seed42 |
| A1hist | Toronto-3D | 42 | 42 | historical | E3_CPAR | 0.350 | 0.300 | neutral | 0.100 | 0.050 | 0.500 | 50 | 21 | EARLY_STOPPED | 50 | 03fe65f0d60e821d | 4e8b5083d452b1cc | outputs/ugl_net/E3_CPAR/Toronto3D/seed42 |
| A3 | Toronto-3D | 42 | 42 | historical | E2 | N/A | N/A | none | 0.100 | 0.050 | 0.500 | 50 | 23 | EARLY_STOPPED | 50 | 03fe65f0d60e821d | 093a3177227b7a8d | outputs/ugl_net/E2/Toronto3D/seed42 |
| A0 | Toronto-3D | 123 | 123 | stage11 | E4_LG_CPAR | 0.350 | 0.300 | llm | 0.100 | 0.050 | 0.500 | 50 | 20 | EARLY_STOPPED | 50 | acbba723aa3dbc38 | 8242fe39c97c2c82 | outputs/stage11/cross_backbone/PointNet2_MSG/Toronto3D/seed123/LG |
| A1hist | Toronto-3D | 123 | 123 | stage11 | E3_CPAR | 0.350 | 0.300 | neutral | 0.100 | 0.050 | 0.500 | 50 | 11 | EARLY_STOPPED | 50 | acbba723aa3dbc38 | fa0e0c12110040ba | outputs/stage11/cross_backbone/PointNet2_MSG/Toronto3D/seed123/NEUTRAL |
| A0 | Toronto-3D | 2027 | 2027 | stage11 | E4_LG_CPAR | 0.350 | 0.300 | llm | 0.100 | 0.050 | 0.500 | 50 | 37 | EARLY_STOPPED | 50 | d9cecca80473f295 | a340802b9ae9a715 | outputs/stage11/cross_backbone/PointNet2_MSG/Toronto3D/seed2027/LG |
| A1hist | Toronto-3D | 2027 | 2027 | stage11 | E3_CPAR | 0.350 | 0.300 | neutral | 0.100 | 0.050 | 0.500 | 50 | 12 | EARLY_STOPPED | 50 | d9cecca80473f295 | e6f59f85996a1bfd | outputs/stage11/cross_backbone/PointNet2_MSG/Toronto3D/seed2027/NEUTRAL |
| E1__h42 | Toronto-3D | 42 | 42 | historical | E1 | N/A | N/A | none | all | all | 0.500 | 50 | 1 | EARLY_STOPPED | 50 | 03fe65f0d60e821d | 71e37315351e5908 | outputs/ugl_net/E1/Toronto3D/seed42 |
| E1__h123 | Toronto-3D | 42 | 123 | historical | E1 | N/A | N/A | none | all | all | 0.500 | 50 | 14 | EARLY_STOPPED | 50 | 03fe65f0d60e821d | f7160eefb8895caa | outputs/ugl_net/E1/Toronto3D/seed123 |
| E1__h2027 | Toronto-3D | 42 | 2027 | historical | E1 | N/A | N/A | none | all | all | 0.500 | 50 | 4 | EARLY_STOPPED | 50 | 03fe65f0d60e821d | 6add770194c70ffd | outputs/ugl_net/E1/Toronto3D/seed2027 |
| E2__h42 | Toronto-3D | 42 | 42 | historical | E2 | N/A | N/A | none | 0.100 | 0.050 | 0.500 | 50 | 23 | EARLY_STOPPED | 50 | 03fe65f0d60e821d | 093a3177227b7a8d | outputs/ugl_net/E2/Toronto3D/seed42 |
| E2__h123 | Toronto-3D | 42 | 123 | historical | E2 | N/A | N/A | none | 0.100 | 0.050 | 0.500 | 50 | 17 | EARLY_STOPPED | 50 | 03fe65f0d60e821d | ac6a8fbbfa44fed3 | outputs/ugl_net/E2/Toronto3D/seed123 |
| E2__h2027 | Toronto-3D | 42 | 2027 | historical | E2 | N/A | N/A | none | 0.100 | 0.050 | 0.500 | 50 | 44 | EARLY_STOPPED | 50 | 03fe65f0d60e821d | 741962a4ae319540 | outputs/ugl_net/E2/Toronto3D/seed2027 |
| E3_CPAR__h42 | Toronto-3D | 42 | 42 | historical | E3_CPAR | 0.350 | 0.300 | neutral | 0.100 | 0.050 | 0.500 | 50 | 21 | EARLY_STOPPED | 50 | 03fe65f0d60e821d | 4e8b5083d452b1cc | outputs/ugl_net/E3_CPAR/Toronto3D/seed42 |
| E3_CPAR__h123 | Toronto-3D | 42 | 123 | historical | E3_CPAR | 0.350 | 0.300 | neutral | 0.100 | 0.050 | 0.500 | 50 | 5 | EARLY_STOPPED | 50 | 03fe65f0d60e821d | 87292851723961c3 | outputs/ugl_net/E3_CPAR/Toronto3D/seed123 |
| E3_CPAR__h2027 | Toronto-3D | 42 | 2027 | historical | E3_CPAR | 0.350 | 0.300 | neutral | 0.100 | 0.050 | 0.500 | 50 | 26 | EARLY_STOPPED | 50 | 03fe65f0d60e821d | e7e10d82faf1c260 | outputs/ugl_net/E3_CPAR/Toronto3D/seed2027 |
| LG__h42 | Toronto-3D | 42 | 42 | historical | E4_LG_CPAR | 0.350 | 0.300 | llm | 0.100 | 0.050 | 0.500 | 50 | 9 | EARLY_STOPPED | 50 | 03fe65f0d60e821d | c73fd540578bbf76 | outputs/ugl_net/E4_LG_CPAR/Toronto3D/seed42 |
| LG__h123 | Toronto-3D | 42 | 123 | historical | E4_LG_CPAR | 0.350 | 0.300 | llm | 0.100 | 0.050 | 0.500 | 50 | 5 | EARLY_STOPPED | 50 | 03fe65f0d60e821d | 4b1c8d04e0f733c1 | outputs/ugl_net/E4_LG_CPAR/Toronto3D/seed123 |
| LG__h2027 | Toronto-3D | 42 | 2027 | historical | E4_LG_CPAR | 0.350 | 0.300 | llm | 0.100 | 0.050 | 0.500 | 50 | 22 | EARLY_STOPPED | 50 | 03fe65f0d60e821d | a9d142a88a99c107 | outputs/ugl_net/E4_LG_CPAR/Toronto3D/seed2027 |
| A0 | Paris-Lille-3D | 42 | 42 | historical | E4_LG_CPAR | 0.350 | 0.300 | llm | 0.100 | 0.050 | 0.500 | 50 | 22 | EARLY_STOPPED | 50 | 5b64cd8b15ee1140 | 4b8845539a2030a5 | outputs/ugl_net/E4_LG_CPAR/ParisLille3D/seed42 |
| A1hist | Paris-Lille-3D | 42 | 42 | historical | E3_CPAR | 0.350 | 0.300 | neutral | 0.100 | 0.050 | 0.500 | 50 | 3 | EARLY_STOPPED | 50 | 5b64cd8b15ee1140 | 4f7ae45714b9e42c | outputs/ugl_net/E3_CPAR/ParisLille3D/seed42 |
| A3 | Paris-Lille-3D | 42 | 42 | historical | E2 | N/A | N/A | none | 0.100 | 0.050 | 0.500 | 50 | 22 | EARLY_STOPPED | 50 | 5b64cd8b15ee1140 | 09cb1f60aba15dd2 | outputs/ugl_net/E2/ParisLille3D/seed42 |
| A0 | Paris-Lille-3D | 123 | 123 | stage11 | E4_LG_CPAR | 0.350 | 0.300 | llm | 0.100 | 0.050 | 0.500 | 50 | 48 | EARLY_STOPPED | 50 | 65de3d072a67fa8b | cb2b1a929c21f7a5 | outputs/stage11/cross_backbone/PointNet2_MSG/ParisLille3D/seed123/LG |
| A1hist | Paris-Lille-3D | 123 | 123 | stage11 | E3_CPAR | 0.350 | 0.300 | neutral | 0.100 | 0.050 | 0.500 | 50 | 33 | NOT_MET (counter 17) | 50 | 65de3d072a67fa8b | 7cfe306663e1edb8 | outputs/stage11/cross_backbone/PointNet2_MSG/ParisLille3D/seed123/NEUTRAL |
| A0 | Paris-Lille-3D | 2027 | 2027 | stage11 | E4_LG_CPAR | 0.350 | 0.300 | llm | 0.100 | 0.050 | 0.500 | 50 | 1 | EARLY_STOPPED | 50 | 908a263f1b879c06 | a98952f0c11d0f07 | outputs/stage11/cross_backbone/PointNet2_MSG/ParisLille3D/seed2027/LG |
| A1hist | Paris-Lille-3D | 2027 | 2027 | stage11 | E3_CPAR | 0.350 | 0.300 | neutral | 0.100 | 0.050 | 0.500 | 50 | 17 | EARLY_STOPPED | 50 | 908a263f1b879c06 | 1cba3aab489553c7 | outputs/stage11/cross_backbone/PointNet2_MSG/ParisLille3D/seed2027/NEUTRAL |
| E1__h42 | Paris-Lille-3D | 42 | 42 | historical | E1 | N/A | N/A | none | all | all | 0.500 | 51 | 42 | EARLY_STOPPED | 51 | 5b64cd8b15ee1140 | 77375730bff5a616 | outputs/ugl_net/E1/ParisLille3D/seed42 |
| E1__h123 | Paris-Lille-3D | 42 | 123 | historical | E1 | N/A | N/A | none | all | all | 0.500 | 50 | 27 | EARLY_STOPPED | 50 | 5b64cd8b15ee1140 | 42094da6e49a8fc5 | outputs/ugl_net/E1/ParisLille3D/seed123 |
| E1__h2027 | Paris-Lille-3D | 42 | 2027 | historical | E1 | N/A | N/A | none | all | all | 0.500 | 50 | 6 | EARLY_STOPPED | 50 | 5b64cd8b15ee1140 | 8d1cfc7f6ce3cc06 | outputs/ugl_net/E1/ParisLille3D/seed2027 |
| E2__h42 | Paris-Lille-3D | 42 | 42 | historical | E2 | N/A | N/A | none | 0.100 | 0.050 | 0.500 | 50 | 22 | EARLY_STOPPED | 50 | 5b64cd8b15ee1140 | 09cb1f60aba15dd2 | outputs/ugl_net/E2/ParisLille3D/seed42 |
| E2__h123 | Paris-Lille-3D | 42 | 123 | historical | E2 | N/A | N/A | none | 0.100 | 0.050 | 0.500 | 50 | 12 | EARLY_STOPPED | 50 | 5b64cd8b15ee1140 | 6e29f1af01e45dd7 | outputs/ugl_net/E2/ParisLille3D/seed123 |
| E2__h2027 | Paris-Lille-3D | 42 | 2027 | historical | E2 | N/A | N/A | none | 0.100 | 0.050 | 0.500 | 50 | 27 | EARLY_STOPPED | 50 | 5b64cd8b15ee1140 | ca87e9e183015d47 | outputs/ugl_net/E2/ParisLille3D/seed2027 |
| E3_CPAR__h42 | Paris-Lille-3D | 42 | 42 | historical | E3_CPAR | 0.350 | 0.300 | neutral | 0.100 | 0.050 | 0.500 | 50 | 3 | EARLY_STOPPED | 50 | 5b64cd8b15ee1140 | 4f7ae45714b9e42c | outputs/ugl_net/E3_CPAR/ParisLille3D/seed42 |
| E3_CPAR__h123 | Paris-Lille-3D | 42 | 123 | historical | E3_CPAR | 0.350 | 0.300 | neutral | 0.100 | 0.050 | 0.500 | 50 | 12 | EARLY_STOPPED | 50 | 5b64cd8b15ee1140 | 2dea9b8d3932b72c | outputs/ugl_net/E3_CPAR/ParisLille3D/seed123 |
| E3_CPAR__h2027 | Paris-Lille-3D | 42 | 2027 | historical | E3_CPAR | 0.350 | 0.300 | neutral | 0.100 | 0.050 | 0.500 | 50 | 3 | EARLY_STOPPED | 50 | 5b64cd8b15ee1140 | 127f6fe3d1f59b7d | outputs/ugl_net/E3_CPAR/ParisLille3D/seed2027 |
| LG__h42 | Paris-Lille-3D | 42 | 42 | historical | E4_LG_CPAR | 0.350 | 0.300 | llm | 0.100 | 0.050 | 0.500 | 50 | 22 | EARLY_STOPPED | 50 | 5b64cd8b15ee1140 | 4b8845539a2030a5 | outputs/ugl_net/E4_LG_CPAR/ParisLille3D/seed42 |
| LG__h123 | Paris-Lille-3D | 42 | 123 | historical | E4_LG_CPAR | 0.350 | 0.300 | llm | 0.100 | 0.050 | 0.500 | 50 | 45 | EARLY_STOPPED | 50 | 5b64cd8b15ee1140 | 847d922eb8990174 | outputs/ugl_net/E4_LG_CPAR/ParisLille3D/seed123 |
| LG__h2027 | Paris-Lille-3D | 42 | 2027 | historical | E4_LG_CPAR | 0.350 | 0.300 | llm | 0.100 | 0.050 | 0.500 | 50 | 22 | EARLY_STOPPED | 50 | 5b64cd8b15ee1140 | c1e56b26f83958a1 | outputs/ugl_net/E4_LG_CPAR/ParisLille3D/seed2027 |
