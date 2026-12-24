**Single-pass caches: reproduction of the stored BASE predictions and SP-vs-MP shift**

| dataset | seed | split | voxels | SP top-1 agreement with stored BASE | mismatches vs BASE | SP vs MP top-1 agreement | feature cosine SP vs MP | feature mean |diff| | median margin SP | median margin MP | 5 % gate Jaccard SP vs MP | SP extraction s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | 42 | validation | 1877530 | 1.0 | 0 | 0.96849 | 0.9819 | 0.0263 | 0.955 | 0.9541 | 0.3461 | 10.7 |
| Toronto-3D | 42 | heldout | 4255054 | 1.0 | 0 | 0.97001 | 0.9824 | 0.0261 | 0.9784 | 0.9794 | 0.3792 | 15.5 |
| Toronto-3D | 123 | validation | 1877530 | 1.0 | 0 | 0.97721 | 0.9843 | 0.0265 | 0.9408 | 0.9388 | 0.4141 | 8.2 |
| Toronto-3D | 123 | heldout | 4255054 | 1.0 | 0 | 0.98133 | 0.9851 | 0.027 | 0.9617 | 0.9645 | 0.4824 | 15.4 |
| Toronto-3D | 2027 | validation | 1877530 | 1.0 | 0 | 0.97727 | 0.9861 | 0.0303 | 0.8575 | 0.8595 | 0.3914 | 7.7 |
| Toronto-3D | 2027 | heldout | 4255054 | 1.0 | 0 | 0.98122 | 0.9862 | 0.0314 | 0.9241 | 0.9286 | 0.4657 | 15.5 |
| Paris-Lille-3D | 42 | validation | 4576297 | 1.0 | 0 | 0.98902 | 0.9879 | 0.018 | 0.9998 | 0.9998 | 0.6474 | 18.7 |
| Paris-Lille-3D | 42 | heldout | 5558814 | 1.0 | 0 | 0.9888 | 0.9872 | 0.0182 | 0.9998 | 0.9998 | 0.6449 | 21.1 |
| Paris-Lille-3D | 123 | validation | 4576297 | 1.0 | 0 | 0.98944 | 0.9894 | 0.0195 | 0.9998 | 0.9998 | 0.6472 | 17.4 |
| Paris-Lille-3D | 123 | heldout | 5558814 | 1.0 | 0 | 0.98907 | 0.9886 | 0.0195 | 0.9998 | 0.9998 | 0.6598 | 20.6 |
| Paris-Lille-3D | 2027 | validation | 4576297 | 0.9999995629654281 | 2 | 0.98814 | 0.989 | 0.0191 | 0.9998 | 0.9998 | 0.6349 | 16.9 |
| Paris-Lille-3D | 2027 | heldout | 5558814 | 1.0 | 0 | 0.98851 | 0.9888 | 0.019 | 0.9998 | 0.9998 | 0.6454 | 18.8 |
