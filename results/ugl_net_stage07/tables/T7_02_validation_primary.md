**T7_02_validation_primary** — Full validation, primary operating point (5 % gate, threshold 0.50; E1: no gate)

| dataset | method | n_seeds | mIoU_mean | mIoU_sd | OA_mean | OA_sd | status |
|---|---|---|---|---|---|---|---|
| Toronto-3D | E0 | fixed | 0.7666 | – | 0.9377 | – | measured |
| Toronto-3D | E1 | 3 | 0.7728 | 0.0014 | 0.9047 | 0.0070 | measured |
| Toronto-3D | E2 | 3 | 0.7788 | 0.0003 | 0.9331 | 0.0007 | measured |
| Toronto-3D | E2_Smooth | 0 | – | – | – | – | NOT RUN (no validated teacher cache) |
| Toronto-3D | E3 | 0 | – | – | – | – | NOT RUN (no validated teacher cache) |
| Paris-Lille-3D | E0 | fixed | 0.9054 | – | 0.9883 | – | measured |
| Paris-Lille-3D | E1 | 3 | 0.9133 | 0.0003 | 0.9886 | 0.0001 | measured |
| Paris-Lille-3D | E2 | 3 | 0.9129 | 0.0012 | 0.9886 | 0.0000 | measured |
| Paris-Lille-3D | E2_Smooth | 0 | – | – | – | – | NOT RUN (no validated teacher cache) |
| Paris-Lille-3D | E3 | 0 | – | – | – | – | NOT RUN (no validated teacher cache) |
