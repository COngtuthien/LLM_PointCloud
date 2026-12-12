**R06. Inference computation (RTX 3090 shared; bf16; forward batch 16 inputs of 4,096 points; end-to-end includes KNN block extraction and data loading). Multi-pass uses a larger inference budget.**

| dataset | split | protocol | blocks | forward_inputs | forward_calls | inputs_per_block | gpu_forward_s | gpu_ms_per_call | gpu_Mpts_per_s | end_to_end_s | voxels_per_s_e2e | peak_GPU_GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | validation | single_pass | 285 | 285 | 18 | 1.0000 | 0.8776 | 67.5042 | 0.9568 | 2.0935 | 896836.2405 | 0.5975 |
| Toronto-3D | validation | multipass_r1 | 285 | 1140 | 72 | 4.0000 | 4.5324 | 67.6481 | 0.9579 | 5.5125 | 340594.8022 | 0.5978 |
| Toronto-3D | validation | multipass_r2 | 285 | 2280 | 143 | 8.0000 | 9.3032 | 67.4143 | 0.9686 | 10.5714 | 177605.0229 | 0.5984 |
| Toronto-3D | validation | propagated_x8 | 285 | 2280 | 143 | 8.0000 | 9.5115 | 68.9243 | 0.9474 | 11.4263 | 164316.7619 | 0.5964 |
| Toronto-3D | heldout | single_pass | 655 | 655 | 41 | 1.0000 | 2.4287 | 67.4631 | 0.9697 | 4.0856 | 1041479.9523 | 0.6848 |
| Toronto-3D | heldout | multipass_r2 | 655 | 5240 | 328 | 8.0000 | 21.8993 | 67.7997 | 0.9651 | 24.0307 | 177067.4744 | 0.6858 |
| Paris-Lille-3D | validation | single_pass | 709 | 709 | 45 | 1.0000 | 2.6782 | 66.9548 | 0.9620 | 4.2877 | 1067298.9305 | 0.7155 |
| Paris-Lille-3D | validation | multipass_r1 | 709 | 2836 | 178 | 4.0000 | 11.6725 | 67.4710 | 0.9671 | 13.1233 | 348716.6923 | 0.7159 |
| Paris-Lille-3D | validation | multipass_r2 | 709 | 5672 | 355 | 8.0000 | 23.7057 | 67.7306 | 0.9662 | 25.8468 | 177054.6064 | 0.7162 |
| Paris-Lille-3D | validation | propagated_x8 | 709 | 5672 | 355 | 8.0000 | 24.0732 | 68.7806 | 0.9515 | 27.2162 | 168146.0608 | 0.7170 |
| Paris-Lille-3D | heldout | single_pass | 855 | 855 | 54 | 1.0000 | 3.2972 | 67.2898 | 0.9628 | 5.1450 | 1080434.7807 | 0.7545 |
| Paris-Lille-3D | heldout | multipass_r2 | 855 | 6840 | 428 | 8.0000 | 28.6616 | 67.7578 | 0.9661 | 31.2039 | 178145.0373 | 0.7556 |
