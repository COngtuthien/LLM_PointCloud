# Multi-seed analysis (seeds 42, 123, 2027; fixed backbone)

**U02_individual_seed_results** — Validation, full resolution, primary setting (E1: all voxels; E2: 5 % budget)

experiment        dataset  seed    status        setting     mIoU       OA     mAcc  macro_F1  dmIoU_pp    dOA_pp  best_epoch  epochs          stop
        E1     Toronto-3D    42 COMPLETED             E1 0.774260 0.912306 0.856710  0.840603  0.766976 -2.539638           1      50 EARLY_STOPPED
        E1     Toronto-3D   123 COMPLETED             E1 0.772751 0.903003 0.856234  0.839294  0.616099 -3.469952          14      50 EARLY_STOPPED
        E1     Toronto-3D  2027 COMPLETED             E1 0.771463 0.898702 0.859411  0.838293  0.487304 -3.900065           4      50 EARLY_STOPPED
        E1 Paris-Lille-3D    42 COMPLETED             E1 0.913169 0.988595 0.935104  0.952626  0.777196  0.026852          42      51 EARLY_STOPPED
        E1 Paris-Lille-3D   123 COMPLETED             E1 0.913581 0.988628 0.936483  0.952824  0.818325  0.030169          27      50 EARLY_STOPPED
        E1 Paris-Lille-3D  2027 COMPLETED             E1 0.913015 0.988460 0.935555  0.952445  0.761753  0.013361           6      50 EARLY_STOPPED
        E2     Toronto-3D    42 COMPLETED E2_budget_0.05 0.778483 0.932833 0.843434  0.838542  1.189346 -0.486956          23      50 EARLY_STOPPED
        E2     Toronto-3D   123 COMPLETED E2_budget_0.05 0.779014 0.932613 0.844283  0.839260  1.242399 -0.508981          17      50 EARLY_STOPPED
        E2     Toronto-3D  2027 COMPLETED E2_budget_0.05 0.778940 0.933875 0.842899  0.838811  1.235039 -0.382752          44      50 EARLY_STOPPED
        E2 Paris-Lille-3D    42 COMPLETED E2_budget_0.05 0.911564 0.988615 0.933676  0.951615  0.616668  0.028854          22      50 EARLY_STOPPED
        E2 Paris-Lille-3D   123 COMPLETED E2_budget_0.05 0.913899 0.988647 0.935350  0.952934  0.850171  0.032012          12      50 EARLY_STOPPED
        E2 Paris-Lille-3D  2027 COMPLETED E2_budget_0.05 0.913152 0.988651 0.933709  0.952578  0.775449  0.032489          27      50 EARLY_STOPPED


**U03_mean_sd** — Mean ± sample SD over seeds 42/123/2027 (E0: fixed single checkpoint, no SD)

       dataset                           model  n            mIoU              OA            mAcc        macro_F1     dmIoU_pp       dOA_pp
    Toronto-3D E0 (single checkpoint, seed 42)  1          0.7666          0.9377          0.8321          0.8218          ref          ref
    Toronto-3D                 E1 (all voxels)  3 0.7728 ± 0.0014 0.9047 ± 0.0070 0.8575 ± 0.0017 0.8394 ± 0.0012 +0.62 ± 0.14 -3.30 ± 0.70
    Toronto-3D                   E2 (5 % gate)  3 0.7788 ± 0.0003 0.9331 ± 0.0007 0.8435 ± 0.0007 0.8389 ± 0.0004 +1.22 ± 0.03 -0.46 ± 0.07
Paris-Lille-3D E0 (single checkpoint, seed 42)  1          0.9054          0.9883          0.9425          0.9481          ref          ref
Paris-Lille-3D                 E1 (all voxels)  3 0.9133 ± 0.0003 0.9886 ± 0.0001 0.9357 ± 0.0007 0.9526 ± 0.0002 +0.79 ± 0.03 +0.02 ± 0.01
Paris-Lille-3D                   E2 (5 % gate)  3 0.9129 ± 0.0012 0.9886 ± 0.0000 0.9342 ± 0.0010 0.9524 ± 0.0007 +0.75 ± 0.12 +0.03 ± 0.00


**U12_paired_seed_differences** — Paired by seed (same initial state)

       dataset budget  seed  E2_minus_E1_pp  E1gate_minus_E1_pp  E2_minus_E1gate_pp
    Toronto-3D   0.02    42          -0.224              -0.332               0.108
    Toronto-3D   0.02   123          -0.057              -0.099               0.042
    Toronto-3D   0.02  2027           0.065               0.017               0.048
    Toronto-3D   0.05    42           0.422               0.197               0.226
    Toronto-3D   0.05   123           0.626               0.537               0.089
    Toronto-3D   0.05  2027           0.748               0.630               0.118
    Toronto-3D   0.10    42           0.626               0.291               0.335
    Toronto-3D   0.10   123           0.812               0.733               0.079
    Toronto-3D   0.10  2027           1.050               0.791               0.260
Paris-Lille-3D   0.02    42          -0.119              -0.005              -0.115
Paris-Lille-3D   0.02   123          -0.049              -0.017              -0.032
Paris-Lille-3D   0.02  2027          -0.024               0.015              -0.039
Paris-Lille-3D   0.05    42          -0.161               0.043              -0.203
Paris-Lille-3D   0.05   123           0.032               0.035              -0.003
Paris-Lille-3D   0.05  2027           0.014               0.058              -0.044
Paris-Lille-3D   0.10    42          -0.199               0.000              -0.199
Paris-Lille-3D   0.10   123           0.017              -0.001               0.018
Paris-Lille-3D   0.10  2027           0.001               0.002              -0.001


E0 is a single fixed checkpoint: no standard deviation is reported for it (its uncertainty is unknown, not zero). Sample SD uses ddof = 1.
