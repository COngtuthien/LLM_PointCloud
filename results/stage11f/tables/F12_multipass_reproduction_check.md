**Multipass recomputation vs the recorded historical numbers**

| dataset | backbone_seed | method | head_seed | split | Stage 11F mIoU | historical mIoU | abs diff | exact (<1e-9) | source |
|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | 42 | E0 |  | validation | 0.7665899486482488 | 0.7665899486482488 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E1 | 42 | validation | 0.7742597052012936 | 0.7742597052012936 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E1 | 123 | validation | 0.7727509337367423 | 0.7727509337367423 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E1 | 2027 | validation | 0.7714629846288685 | 0.7714629846288685 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E2 | 42 | validation | 0.7784834041181893 | 0.7784834041181893 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E2 | 123 | validation | 0.7790139359816239 | 0.7790139359816239 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E2 | 2027 | validation | 0.7789403371601646 | 0.7789403371601646 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E3_CPAR | 42 | validation | 0.7785919356937935 | 0.7785919356937935 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E3_CPAR | 123 | validation | 0.7784623850636094 | 0.7784623850636094 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E3_CPAR | 2027 | validation | 0.778497280291695 | 0.778497280291695 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | LG_FULL | 42 | validation | 0.7791108722849525 | 0.7791108722849525 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | LG_FULL | 123 | validation | 0.7788981628861074 | 0.7788981628861074 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | LG_FULL | 2027 | validation | 0.7783250765981615 | 0.7783250765981615 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E0 |  | heldout | 0.680477254819613 | 0.680477254819613 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E1 | 42 | heldout | 0.6907717428844228 | 0.6907717428844228 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E1 | 123 | heldout | 0.6881766282359343 | 0.6881766282359343 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E1 | 2027 | heldout | 0.6942533927125496 | 0.6942533927125496 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E2 | 42 | heldout | 0.6916421437500728 | 0.6916421437500728 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E2 | 123 | heldout | 0.6924878421338266 | 0.6924878421338266 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E2 | 2027 | heldout | 0.6908961899080808 | 0.6908961899080808 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E3_CPAR | 42 | heldout | 0.6924373495681748 | 0.6924373495681748 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E3_CPAR | 123 | heldout | 0.6928346629579403 | 0.6928346629579403 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E3_CPAR | 2027 | heldout | 0.6916454236047052 | 0.6916454236047052 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | LG_FULL | 42 | heldout | 0.6926704073319792 | 0.6926704073319792 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | LG_FULL | 123 | heldout | 0.6932675838597548 | 0.6932675838597548 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | LG_FULL | 2027 | heldout | 0.691586115278163 | 0.691586115278163 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 123 | E0 |  | validation | 0.7670325277109704 | 0.7670325277109704 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 123 | LG_FULL | 123 | validation | 0.770634582909765 | 0.770634582909765 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 123 | E3_CPAR | 123 | validation | 0.7700762544625868 | 0.7700762544625868 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 123 | E0 |  | heldout | 0.6906668394496126 | 0.6906668394496126 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 123 | LG_FULL | 123 | heldout | 0.7005434374535096 | 0.7005434374535096 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 123 | E3_CPAR | 123 | heldout | 0.7017845505335896 | 0.7017845505335896 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 2027 | E0 |  | validation | 0.7489960878770581 | 0.7489960878770581 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 2027 | LG_FULL | 2027 | validation | 0.7516961071844098 | 0.7516961071844098 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 2027 | E3_CPAR | 2027 | validation | 0.7519786196297827 | 0.7519786196297827 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 2027 | E0 |  | heldout | 0.6795029151325066 | 0.6795029151325066 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 2027 | LG_FULL | 2027 | heldout | 0.6874412662450236 | 0.6874412662450236 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 2027 | E3_CPAR | 2027 | heldout | 0.6875976825942137 | 0.6875976825942137 | 0.0 | True | Stage 11 HEVAL |
| Paris-Lille-3D | 42 | E0 |  | validation | 0.9053975020637854 | 0.9053975020637854 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E1 | 42 | validation | 0.913169464901449 | 0.913169464901449 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E1 | 123 | validation | 0.9135807481382547 | 0.9135807481382547 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E1 | 2027 | validation | 0.9130150306844974 | 0.9130150306844974 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E2 | 42 | validation | 0.9115641851247402 | 0.9115641851247402 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E2 | 123 | validation | 0.9138992089068846 | 0.9138992089068846 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E2 | 2027 | validation | 0.913151990735015 | 0.913151990735015 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E3_CPAR | 42 | validation | 0.9133847457594116 | 0.9133847457594116 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E3_CPAR | 123 | validation | 0.9131154149257582 | 0.9131154149257582 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E3_CPAR | 2027 | validation | 0.9136672715475075 | 0.9136672715475075 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | LG_FULL | 42 | validation | 0.913030600298187 | 0.913030600298187 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | LG_FULL | 123 | validation | 0.9127977473786112 | 0.9127977473786112 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | LG_FULL | 2027 | validation | 0.9152340855838396 | 0.9152340855838396 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E0 |  | heldout | 0.8003785526625876 | 0.8003785526625876 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E1 | 42 | heldout | 0.8117618551913526 | 0.8117618551913526 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E1 | 123 | heldout | 0.8103635519448456 | 0.8103635519448456 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E1 | 2027 | heldout | 0.8146318451682704 | 0.8146318451682704 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E2 | 42 | heldout | 0.8122205647369777 | 0.8122205647369777 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E2 | 123 | heldout | 0.8107767586870502 | 0.8107767586870502 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E2 | 2027 | heldout | 0.8187525703977637 | 0.8187525703977637 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E3_CPAR | 42 | heldout | 0.8128008696015905 | 0.8128008696015905 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E3_CPAR | 123 | heldout | 0.8164024281087786 | 0.8164024281087786 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E3_CPAR | 2027 | heldout | 0.8159193331459468 | 0.8159193331459468 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | LG_FULL | 42 | heldout | 0.8151192444084763 | 0.8151192444084763 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | LG_FULL | 123 | heldout | 0.8151517714380697 | 0.8151517714380697 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | LG_FULL | 2027 | heldout | 0.8178059087375708 | 0.8178059087375708 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 123 | E0 |  | validation | 0.9058735251396158 | 0.9058735251396158 | 0.0 | True | Stage 11 HEVAL |
| Paris-Lille-3D | 123 | LG_FULL | 123 | validation | 0.9205214472115115 | 0.9205214472115115 | 0.0 | True | Stage 11 HEVAL |
| Paris-Lille-3D | 123 | E3_CPAR | 123 | validation | 0.9212419041098298 | 0.9212419041098298 | 0.0 | True | Stage 11 HEVAL |
| Paris-Lille-3D | 123 | E0 |  | heldout | 0.7980518519360539 | 0.7980518519360539 | 0.0 | True | Stage 11 HEVAL |
| Paris-Lille-3D | 123 | LG_FULL | 123 | heldout | 0.8295874204966311 | 0.8295874204966311 | 0.0 | True | Stage 11 HEVAL |
| Paris-Lille-3D | 123 | E3_CPAR | 123 | heldout | 0.8283320787513015 | 0.8283320787513015 | 0.0 | True | Stage 11 HEVAL |
| Paris-Lille-3D | 2027 | E0 |  | validation | 0.9044358215314414 | 0.9044358215314414 | 0.0 | True | Stage 11 HEVAL |
| Paris-Lille-3D | 2027 | LG_FULL | 2027 | validation | 0.914969297902629 | 0.914969297902629 | 0.0 | True | Stage 11 HEVAL |
| Paris-Lille-3D | 2027 | E3_CPAR | 2027 | validation | 0.9148218250664413 | 0.9148218250664413 | 0.0 | True | Stage 11 HEVAL |
| Paris-Lille-3D | 2027 | E0 |  | heldout | 0.8091683781296477 | 0.8091683781296477 | 0.0 | True | Stage 11 HEVAL |
| Paris-Lille-3D | 2027 | LG_FULL | 2027 | heldout | 0.8302946314563825 | 0.8302946314563825 | 0.0 | True | Stage 11 HEVAL |
| Paris-Lille-3D | 2027 | E3_CPAR | 2027 | heldout | 0.8346397793486104 | 0.8346397793486104 | 0.0 | True | Stage 11 HEVAL |
