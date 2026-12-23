**C10_Road_marking_analysis** — Toronto-3D Road_marking decomposition (official 8-class mIoU; the 7-class mean is a supplementary diagnostic only)

| subset | config | mIoU_8class | mean_IoU_excl_Road_marking_7class | OA | IoU_Road_marking | precision_Road_marking | recall_Road_marking | Road_switched_to_Road_marking_corrupted | Road_marking_recovered_from_Road |
|---|---|---|---|---|---|---|---|---|---|
| full | E0 | 0.7666 | 0.8697 | 0.9377 | 0.0448 | 0.1256 | 0.0650 | 0.0000 | 0.0000 |
| full | E1 | 0.7728 | 0.8620 | 0.9047 | 0.1486 | 0.1837 | 0.4411 | 197,515 | 44809.3333 |
| full | E1 + gate 5 % | 0.7774 | 0.8716 | 0.9300 | 0.1175 | 0.1990 | 0.2231 | 60693.0000 | 19214.0000 |
| full | E2 original | 0.7788 | 0.8739 | 0.9331 | 0.1133 | 0.2053 | 0.2019 | 51310.3333 | 17300.6667 |
| full | E2 calibrated | 0.7719 | 0.8730 | 0.9375 | 0.0636 | 0.1580 | 0.0963 | 17272.3333 | 5467.6667 |
| assessment | E0 | 0.7569 | 0.8540 | 0.9256 | 0.0774 | 0.3496 | 0.0904 | 0.0000 | 0.0000 |
| assessment | E1 | 0.7889 | 0.8723 | 0.8965 | 0.2055 | 0.2652 | 0.4850 | 67861.6667 | 22528.0000 |
| assessment | E1 + gate 5 % | 0.7817 | 0.8668 | 0.9211 | 0.1859 | 0.3493 | 0.2845 | 21124.0000 | 11358.6667 |
| assessment | E2 original | 0.7830 | 0.8684 | 0.9226 | 0.1851 | 0.3632 | 0.2742 | 18969.6667 | 10889.6667 |
| assessment | E2 calibrated | 0.7671 | 0.8614 | 0.9256 | 0.1069 | 0.3554 | 0.1326 | 5842.6667 | 3315.6667 |
| calibration | E0 | 0.7431 | 0.8452 | 0.9371 | 0.0277 | 0.0452 | 0.0669 | 0.0000 | 0.0000 |
| calibration | E1 | 0.7091 | 0.8018 | 0.8964 | 0.0608 | 0.0717 | 0.2912 | 74850.6667 | 5905.0000 |
| calibration | E1 + gate 5 % | 0.7364 | 0.8343 | 0.9276 | 0.0510 | 0.0708 | 0.1549 | 21371.0000 | 2380.6667 |
| calibration | E2 original | 0.7396 | 0.8393 | 0.9322 | 0.0421 | 0.0618 | 0.1162 | 17800.3333 | 1768.0000 |
| calibration | E2 calibrated | 0.7431 | 0.8447 | 0.9371 | 0.0320 | 0.0515 | 0.0783 | 7290.6667 | 744.0000 |
