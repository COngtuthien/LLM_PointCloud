# Khuyến nghị sửa bài báo (6 trang IEEE conference)

Diện tích là ước lượng để lập kế hoạch, chưa dàn trang thử.

| Vị trí | Nội dung | Nguồn | Diện tích (ước lượng) |
|---|---|---|---|
| Bài chính | Bảng ablation held-out: E0, Full và tám biến thể; mIoU, OA, ΔmIoU | PAPER_READY_TABLES.tex (abl-*) | 0,35 trang |
| Bài chính | Bảng corrected / introduced / net, Correction Rate, Regression Rate, Top-2 Coverage (chỉ E0-Full, w/o LLM Prior, w/o Selective) | PAPER_READY_TABLES.tex (ref-*) | 0,2 trang |
| Bài chính | Đường cong beta: mIoU, OA và hai tỉ lệ | figures/Fig12_02_sensitivity_beta_validation | 0,25 trang |
| Bài chính | ΔIoU theo lớp hoặc ma trận hiệu Full − E0 (chọn một) | figures/Fig12_03_class_delta_* hoặc Fig12_05_* | 0,25 trang |
| Bài chính | Một vùng success và một vùng regression | qualitative/ (kiểm tra giấy phép) | 0,3 trang |
| Bài chính | Đoạn thiết lập: split, seed, optimizer, luật dừng, alpha, gamma, beta | TRAINING_CONFIGURATION.md, DATASET_SPLITS.md | 0,15 trang |
| Phụ lục | Đường cong alpha và gamma, bảng từng seed, validation, cặp lớp, oracle | SENSITIVITY_*.csv, ABLATION_PER_SEED.csv, TOP2_ORACLE_ANALYSIS.csv | - |
| Phụ lục | Prompt đầy đủ, prior bank và heatmap | LLM_PROMPT.md, LLM_PRIOR_BANK.json, prior_bank/ | - |

## Phát biểu nào dùng được

| Phát biểu | Toronto-3D | Paris-Lille-3D | Khuyến nghị |
|---|---|---|---|
| tinh chỉnh theo ngữ cảnh cải thiện backbone | SUPPORTED | SUPPORTED | có thể khẳng định cho cả hai bộ dữ liệu |
| điều biến theo cặp lớp tăng độ chính xác | INCONCLUSIVE | INCONCLUSIVE | không khẳng định; chỉ báo cáo chênh lệch đo được |
| LLM prior tăng độ chính xác | UNSUPPORTED | UNSUPPORTED | không khẳng định; chỉ báo cáo chênh lệch đo được |
| prior đúng tốt hơn prior xáo trộn | INCONCLUSIVE | INCONCLUSIVE | không khẳng định; chỉ báo cáo chênh lệch đo được |
| gating giảm lỗi mới phát sinh | SUPPORTED | UNSUPPORTED | chỉ khẳng định cho Toronto-3D |
| độ chính xác ổn định trên các lưới đã thử | SUPPORTED | SUPPORTED | có thể khẳng định cho cả hai bộ dữ liệu |

Số liệu đứng sau các kết luận (held-out):

| H | Comparison | Dataset | seeds 42 / 123 / 2027 | mean effect (pp) | t95 | tile95 | ΔOA (pp) | Verdict |
|---|---|---|---|---|---|---|---|---|
| H1 | A3 - E0 | Toronto-3D | +1.116 / +1.046 / +0.940 | +1.034 | [+0.814, +1.255] | [+0.639, +1.454] | -0.266 | SUPPORTED |
| H2 | A1 - A3 | Toronto-3D | +0.080 / +0.065 / -0.131 | +0.005 | [-0.287, +0.297] | [-0.121, +0.112] | -0.024 | INCONCLUSIVE |
| H3 | A0 - A1 | Toronto-3D | +0.023 / -0.124 / -0.016 | -0.039 | [-0.229, +0.151] | [-0.119, +0.051] | +0.009 | UNSUPPORTED |
| H4 | A0 - A8 | Toronto-3D | +0.139 / +0.198 / -0.053 | +0.094 | [-0.231, +0.420] | [-0.014, +0.205] | +0.067 | INCONCLUSIVE |
| H5 | A5 - A0 introduced errors (% of points) | Toronto-3D | +3.612 / +6.177 / +4.187 | +4.659 | [+1.315, +8.003] | - | - | SUPPORTED |
| H6 | range over grid: alpha 0.067, gamma 0.153 pp | Toronto-3D | - | N/A | - | - | N/A | SUPPORTED |
| H1 | A3 - E0 | Paris-Lille-3D | +1.184 / +2.714 / +2.358 | +2.085 | [+0.097, +4.074] | [+1.436, +2.736] | +0.102 | SUPPORTED |
| H2 | A1 - A3 | Paris-Lille-3D | +0.058 / +0.314 / +0.189 | +0.187 | [-0.131, +0.505] | [-0.015, +0.635] | -0.000 | INCONCLUSIVE |
| H3 | A0 - A1 | Paris-Lille-3D | +0.232 / +0.126 / -0.435 | -0.026 | [-0.915, +0.864] | [-0.496, +0.153] | -0.014 | UNSUPPORTED |
| H4 | A0 - A8 | Paris-Lille-3D | -0.297 / +0.081 / +0.342 | +0.042 | [-0.757, +0.840] | [-0.468, +0.204] | -0.018 | INCONCLUSIVE |
| H5 | A5 - A0 introduced errors (% of points) | Paris-Lille-3D | +0.027 / +0.023 / +0.010 | +0.020 | [-0.002, +0.041] | - | - | UNSUPPORTED |
| H6 | range over grid: alpha 0.427, gamma 0.197 pp | Paris-Lille-3D | - | N/A | - | - | N/A | SUPPORTED |

## Cách viết

- Báo cáo mIoU và OA cùng nhau; nếu OA giảm thì nói rõ trong phần kết quả, không để ở phụ lục.
- Ghi 'ba seed, trung bình ± SD mẫu' ở mọi bảng. Không so SD của ba backbone với SD của ba head seed.
- Phân biệt biến thể huấn luyện lại (A1-A4, A6-A8) với biến thể chỉ suy luận (A5, beta).
- Gọi E1 là 'Context Refinement (Without LLM)'. Đối chứng chặt cho LLM là 'LG-CPAR w/o LLM Prior', không phải E1.
- Nêu trong phần hạn chế: held-out đã được xem ở các stage trước; một scene held-out cho mỗi bộ dữ liệu.
- Không gọi oracle là kết quả đạt được.
