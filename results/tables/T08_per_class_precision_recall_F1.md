**T08. Per-class precision, recall, F1 and IoU (validation, full resolution).**

| dataset | model | class | IoU | precision | recall | F1 | support |
|---|---|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | Road | 0.9482 | 0.9517 | 0.9962 | 0.9734 | 2627304 |
| Toronto-3D | RandLA-Net | Road_marking | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 116884 |
| Toronto-3D | RandLA-Net | Natural | 0.9191 | 0.9722 | 0.9438 | 0.9578 | 433453 |
| Toronto-3D | RandLA-Net | Building | 0.9039 | 0.9465 | 0.9526 | 0.9495 | 506175 |
| Toronto-3D | RandLA-Net | Utility_line | 0.8976 | 0.9704 | 0.9228 | 0.9460 | 37232 |
| Toronto-3D | RandLA-Net | Pole | 0.8808 | 0.9103 | 0.9645 | 0.9366 | 51356 |
| Toronto-3D | RandLA-Net | Car | 0.9405 | 0.9713 | 0.9673 | 0.9693 | 172687 |
| Toronto-3D | RandLA-Net | Fence | 0.5107 | 0.6544 | 0.6992 | 0.6761 | 41304 |
| Toronto-3D | PointNet++ MSG | Road | 0.9270 | 0.9554 | 0.9689 | 0.9621 | 2627304 |
| Toronto-3D | PointNet++ MSG | Road_marking | 0.0495 | 0.1278 | 0.0748 | 0.0943 | 116884 |
| Toronto-3D | PointNet++ MSG | Natural | 0.8988 | 0.9515 | 0.9420 | 0.9467 | 433453 |
| Toronto-3D | PointNet++ MSG | Building | 0.8908 | 0.9465 | 0.9381 | 0.9423 | 506175 |
| Toronto-3D | PointNet++ MSG | Utility_line | 0.9040 | 0.9404 | 0.9590 | 0.9496 | 37232 |
| Toronto-3D | PointNet++ MSG | Pole | 0.8893 | 0.9210 | 0.9628 | 0.9414 | 51356 |
| Toronto-3D | PointNet++ MSG | Car | 0.9054 | 0.9185 | 0.9845 | 0.9503 | 172687 |
| Toronto-3D | PointNet++ MSG | Fence | 0.6321 | 0.7349 | 0.8189 | 0.7746 | 41304 |
| Toronto-3D | DGCNN | Road | 0.9445 | 0.9513 | 0.9926 | 0.9715 | 2627304 |
| Toronto-3D | DGCNN | Road_marking | 0.0036 | 0.0494 | 0.0039 | 0.0072 | 116884 |
| Toronto-3D | DGCNN | Natural | 0.9119 | 0.9573 | 0.9505 | 0.9539 | 433453 |
| Toronto-3D | DGCNN | Building | 0.9070 | 0.9600 | 0.9426 | 0.9512 | 506175 |
| Toronto-3D | DGCNN | Utility_line | 0.9030 | 0.9484 | 0.9497 | 0.9490 | 37232 |
| Toronto-3D | DGCNN | Pole | 0.8175 | 0.8917 | 0.9076 | 0.8996 | 51356 |
| Toronto-3D | DGCNN | Car | 0.9395 | 0.9644 | 0.9733 | 0.9688 | 172687 |
| Toronto-3D | DGCNN | Fence | 0.6164 | 0.7346 | 0.7929 | 0.7627 | 41304 |
| Toronto-3D | KPConv (rigid) | Road | 0.9474 | 0.9509 | 0.9961 | 0.9730 | 2627304 |
| Toronto-3D | KPConv (rigid) | Road_marking | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 116884 |
| Toronto-3D | KPConv (rigid) | Natural | 0.9176 | 0.9725 | 0.9420 | 0.9570 | 433453 |
| Toronto-3D | KPConv (rigid) | Building | 0.8664 | 0.9036 | 0.9547 | 0.9284 | 506175 |
| Toronto-3D | KPConv (rigid) | Utility_line | 0.8988 | 0.9425 | 0.9509 | 0.9467 | 37232 |
| Toronto-3D | KPConv (rigid) | Pole | 0.8308 | 0.8794 | 0.9376 | 0.9076 | 51356 |
| Toronto-3D | KPConv (rigid) | Car | 0.8520 | 0.9696 | 0.8754 | 0.9201 | 172687 |
| Toronto-3D | KPConv (rigid) | Fence | 0.5205 | 0.7929 | 0.6024 | 0.6847 | 41304 |
| Paris-Lille-3D | RandLA-Net | Ground | 0.9929 | 0.9963 | 0.9966 | 0.9964 | 8105518 |
| Paris-Lille-3D | RandLA-Net | Building | 0.9782 | 0.9883 | 0.9896 | 0.9890 | 3674253 |
| Paris-Lille-3D | RandLA-Net | Pole | 0.8878 | 0.9184 | 0.9638 | 0.9406 | 84353 |
| Paris-Lille-3D | RandLA-Net | Bollard | 0.6118 | 0.8273 | 0.7013 | 0.7591 | 10603 |
| Paris-Lille-3D | RandLA-Net | Trash_can | 0.7359 | 0.7731 | 0.9386 | 0.8479 | 31954 |
| Paris-Lille-3D | RandLA-Net | Barrier | 0.7717 | 0.8511 | 0.8921 | 0.8711 | 432795 |
| Paris-Lille-3D | RandLA-Net | Pedestrian | 0.8602 | 0.8966 | 0.9550 | 0.9248 | 31728 |
| Paris-Lille-3D | RandLA-Net | Car | 0.9645 | 0.9941 | 0.9701 | 0.9819 | 403591 |
| Paris-Lille-3D | RandLA-Net | Natural | 0.9075 | 0.9651 | 0.9383 | 0.9515 | 1063854 |
| Paris-Lille-3D | PointNet++ MSG | Ground | 0.9916 | 0.9949 | 0.9966 | 0.9958 | 8105518 |
| Paris-Lille-3D | PointNet++ MSG | Building | 0.9701 | 0.9826 | 0.9871 | 0.9848 | 3674253 |
| Paris-Lille-3D | PointNet++ MSG | Pole | 0.9442 | 0.9569 | 0.9862 | 0.9713 | 84353 |
| Paris-Lille-3D | PointNet++ MSG | Bollard | 0.7200 | 0.8750 | 0.8026 | 0.8372 | 10603 |
| Paris-Lille-3D | PointNet++ MSG | Trash_can | 0.8696 | 0.9023 | 0.9600 | 0.9303 | 31954 |
| Paris-Lille-3D | PointNet++ MSG | Barrier | 0.7687 | 0.8895 | 0.8498 | 0.8692 | 432795 |
| Paris-Lille-3D | PointNet++ MSG | Pedestrian | 0.8989 | 0.9556 | 0.9380 | 0.9467 | 31728 |
| Paris-Lille-3D | PointNet++ MSG | Car | 0.9877 | 0.9937 | 0.9939 | 0.9938 | 403591 |
| Paris-Lille-3D | PointNet++ MSG | Natural | 0.9405 | 0.9762 | 0.9626 | 0.9694 | 1063854 |
| Paris-Lille-3D | DGCNN | Ground | 0.9921 | 0.9952 | 0.9968 | 0.9960 | 8105518 |
| Paris-Lille-3D | DGCNN | Building | 0.9616 | 0.9722 | 0.9888 | 0.9804 | 3674253 |
| Paris-Lille-3D | DGCNN | Pole | 0.7872 | 0.8488 | 0.9155 | 0.8809 | 84353 |
| Paris-Lille-3D | DGCNN | Bollard | 0.5829 | 0.6731 | 0.8131 | 0.7365 | 10603 |
| Paris-Lille-3D | DGCNN | Trash_can | 0.5164 | 0.5459 | 0.9053 | 0.6811 | 31954 |
| Paris-Lille-3D | DGCNN | Barrier | 0.6671 | 0.8409 | 0.7635 | 0.8003 | 432795 |
| Paris-Lille-3D | DGCNN | Pedestrian | 0.7806 | 0.9646 | 0.8037 | 0.8768 | 31728 |
| Paris-Lille-3D | DGCNN | Car | 0.9435 | 0.9752 | 0.9667 | 0.9709 | 403591 |
| Paris-Lille-3D | DGCNN | Natural | 0.8919 | 0.9694 | 0.9177 | 0.9428 | 1063854 |
| Paris-Lille-3D | KPConv (rigid) | Ground | 0.9885 | 0.9898 | 0.9988 | 0.9942 | 8105518 |
| Paris-Lille-3D | KPConv (rigid) | Building | 0.9116 | 0.9884 | 0.9215 | 0.9538 | 3674253 |
| Paris-Lille-3D | KPConv (rigid) | Pole | 0.7674 | 0.9037 | 0.8357 | 0.8684 | 84353 |
| Paris-Lille-3D | KPConv (rigid) | Bollard | 0.6678 | 0.7767 | 0.8266 | 0.8008 | 10603 |
| Paris-Lille-3D | KPConv (rigid) | Trash_can | 0.8122 | 0.9052 | 0.8877 | 0.8964 | 31954 |
| Paris-Lille-3D | KPConv (rigid) | Barrier | 0.6334 | 0.7181 | 0.8431 | 0.7756 | 432795 |
| Paris-Lille-3D | KPConv (rigid) | Pedestrian | 0.9006 | 0.9674 | 0.9287 | 0.9477 | 31728 |
| Paris-Lille-3D | KPConv (rigid) | Car | 0.9163 | 0.9719 | 0.9412 | 0.9563 | 403591 |
| Paris-Lille-3D | KPConv (rigid) | Natural | 0.8084 | 0.8487 | 0.9445 | 0.8940 | 1063854 |
