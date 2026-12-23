**U03_mean_sd** — Mean ± sample SD over seeds 42/123/2027 (E0: fixed single checkpoint, no SD)

       dataset                           model  n            mIoU              OA            mAcc        macro_F1     dmIoU_pp       dOA_pp
    Toronto-3D E0 (single checkpoint, seed 42)  1          0.7666          0.9377          0.8321          0.8218          ref          ref
    Toronto-3D                 E1 (all voxels)  3 0.7728 ± 0.0014 0.9047 ± 0.0070 0.8575 ± 0.0017 0.8394 ± 0.0012 +0.62 ± 0.14 -3.30 ± 0.70
    Toronto-3D                   E2 (5 % gate)  3 0.7788 ± 0.0003 0.9331 ± 0.0007 0.8435 ± 0.0007 0.8389 ± 0.0004 +1.22 ± 0.03 -0.46 ± 0.07
Paris-Lille-3D E0 (single checkpoint, seed 42)  1          0.9054          0.9883          0.9425          0.9481          ref          ref
Paris-Lille-3D                 E1 (all voxels)  3 0.9133 ± 0.0003 0.9886 ± 0.0001 0.9357 ± 0.0007 0.9526 ± 0.0002 +0.79 ± 0.03 +0.02 ± 0.01
Paris-Lille-3D                   E2 (5 % gate)  3 0.9129 ± 0.0012 0.9886 ± 0.0000 0.9342 ± 0.0010 0.9524 ± 0.0007 +0.75 ± 0.12 +0.03 ± 0.00
