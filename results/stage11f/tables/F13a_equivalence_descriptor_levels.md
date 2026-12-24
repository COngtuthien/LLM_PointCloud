**Full vs Selective: descriptor levels**

| dataset | protocol | seed | split | candidates | candidate indices equal | neighbour lists equal | neighbour mismatching entries | geometry exact fraction | geometry max |diff| | semantic exact fraction | semantic max |diff| | context fp16 exact fraction | context fp16 max |diff| | support = complete scene | neighbour slots outside candidates | selective context CPU s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | single-pass | 42 | validation | 93879 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.2675 | 1.32 |
| Toronto-3D | single-pass | 42 | heldout | 212753 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.2505 | 2.79 |
| Toronto-3D | single-pass | 123 | validation | 93879 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.2413 | 1.1 |
| Toronto-3D | single-pass | 123 | heldout | 212753 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.2142 | 3.22 |
| Toronto-3D | single-pass | 2027 | validation | 93879 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.2387 | 1.13 |
| Toronto-3D | single-pass | 2027 | heldout | 212753 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.2032 | 2.97 |
| Toronto-3D | multipass_r2 | 42 | validation | 93879 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.4439 | 1.13 |
| Toronto-3D | multipass_r2 | 42 | heldout | 212753 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.397 | 3.01 |
| Toronto-3D | multipass_r2 | 123 | validation | 93879 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.3976 | 1.13 |
| Toronto-3D | multipass_r2 | 123 | heldout | 212753 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.3207 | 3.05 |
| Toronto-3D | multipass_r2 | 2027 | validation | 93879 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.4018 | 1.12 |
| Toronto-3D | multipass_r2 | 2027 | heldout | 212753 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.3261 | 2.91 |
| Paris-Lille-3D | single-pass | 42 | validation | 228817 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.1857 | 2.79 |
| Paris-Lille-3D | single-pass | 42 | heldout | 277941 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.1734 | 3.46 |
| Paris-Lille-3D | single-pass | 123 | validation | 228817 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.1884 | 2.79 |
| Paris-Lille-3D | single-pass | 123 | heldout | 277941 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.169 | 4.0 |
| Paris-Lille-3D | single-pass | 2027 | validation | 228817 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.1836 | 2.79 |
| Paris-Lille-3D | single-pass | 2027 | heldout | 277941 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.1674 | 3.61 |
| Paris-Lille-3D | multipass_r2 | 42 | validation | 228817 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.2452 | 2.81 |
| Paris-Lille-3D | multipass_r2 | 42 | heldout | 277941 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.2303 | 3.45 |
| Paris-Lille-3D | multipass_r2 | 123 | validation | 228817 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.2497 | 2.75 |
| Paris-Lille-3D | multipass_r2 | 123 | heldout | 277941 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.2199 | 3.66 |
| Paris-Lille-3D | multipass_r2 | 2027 | validation | 228817 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.2477 | 2.74 |
| Paris-Lille-3D | multipass_r2 | 2027 | heldout | 277941 | True | True | 0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | True | 0.2241 | 3.61 |
