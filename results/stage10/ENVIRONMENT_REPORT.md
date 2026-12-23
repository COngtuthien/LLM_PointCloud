# Stage 10 environment report

| Item | Value |
|---|---|
| python | 3.10.22 (main, Oct 29 2026, 20:33:25) [GCC 14.3.0] |
| platform | Linux-7.0.0-43-generic-x86_64-with-glibc2.39 |
| torch | 2.4.1+cu121 |
| cuda | 12.1 |
| cudnn | 90100 |
| gpu | NVIDIA GeForce RTX 3090 |
| hostname | nd-System-Product-Name |
| executable | `<REMOTE_PROJECT_ROOT>/environments/stage09-ptv3/bin/python` |
| spconv | 2.3.6 |
| torch_scatter | 2.1.2+pt24cu121 |
| cumm | 0.4.11 |
| addict | 2.4.0 |
| numpy | 1.26.4 |
| yaml | 6.0.2 |
| nvidia_smi | NVIDIA GeForce RTX 3090, 580.178.04, 24576 MiB |
| hdd | `/dev/sda2 <STORAGE_UUID>  2.4T` |

- Evaluation and reporting ran on the shared server `<SSH_HOST>` under the approved project root on the external HDD (mount UUID verified at controller start); nothing was written to the system NVMe except transient pipe buffers.
- Python environment: `environments/stage09-ptv3` (Stage 09 environment, unchanged; no package installed in Stage 10). Reporting additionally used pandas / matplotlib / openpyxl / nbformat / nbclient already present in the project environment.
- Network access was blocked inside the controller (`block_network`); no API key was loaded; no LLM call was made.
- GPU usage: one evaluation process at a time; the controller waits (never kills) when another user's compute process holds the GPU.
- Windows side: Python 3.13 (stdlib only) for the HTML generator and verification; no dataset extracted locally.

