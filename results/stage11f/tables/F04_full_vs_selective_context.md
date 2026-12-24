**Table F04 - Full Context versus Selective Context**

| Dataset | Inference protocol | checks (seed x split x LG head) | Descriptor agreement (context fp16 exact fraction, min) | descriptor max |diff| | Prediction agreement (voxel, min) | voxel mismatches (total) | raw-point mismatches (total) | mIoU difference (pp, max |.|) | Runtime reduction (%) warm e2e | Context-stage reduction (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | single-pass | 10 | 1.000000 | 0 | 1.000000 | 0 | 0 | +0.0000 | 78.7 | 92.8 |
| Toronto-3D | multipass_r2 | 10 | 1.000000 | 0 | 1.000000 | 0 | 0 | +0.0000 | 53.7 | 92.8 |
| Paris-Lille-3D | single-pass | 10 | 1.000000 | 0 | 1.000000 | 0 | 0 | +0.0000 | 79.0 | 92.9 |
| Paris-Lille-3D | multipass_r2 | 10 | 1.000000 | 0 | 1.000000 | 0 | 0 | +0.0000 | 53.3 | 92.6 |
