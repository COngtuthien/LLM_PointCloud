# Báo cáo cuối Stage 08 — Đánh giá held-out toàn diện

Sinh tự động: 2026-12-13 13:04 · scripts/generate_complete_research_html.py

## Trạng thái

- Trạng thái cuối: **STAGE08_COMPLETED_ALL_EVALUATIONS**
- Job: 166/166 (lỗi: 0); baseline 16, R2 4, refinement-state 144, reference 2
- Checkpoint: 364 phát hiện, 222 hợp lệ, 159 state duy nhất (44 chẩn đoán)
- Integrity: 987 file không đổi; ledger SHA-256 `7c1362eef6e42e1a…` không đổi
- API: USD 0.0; huấn luyện: 0
- Protocol SHA-256: `ce83d46895ab0728028ed1440211a6542ac3a5126d6592a365e5c3dfdce61a4f`

## Kết quả held-out chính (checkpoint chọn theo validation, mean ± SD)

| Method | Toronto-3D mIoU | Toronto-3D OA | n | Paris-Lille-3D mIoU | Paris-Lille-3D OA | n |
|---|---:|---:|---:|---:|---:|---:|
| PointNet++ MSG | 66.98 | 94.00 | 1 | 78.45 | 98.29 | 1 |
| DGCNN | 69.26 | 94.65 | 1 | 71.50 | 98.03 | 1 |
| RandLA-Net | 68.43 | 95.11 | 1 | 73.51 | 98.03 | 1 |
| KPConv | 67.35 | 94.61 | 1 | 70.54 | 95.81 | 1 |
| E0 (PointNet++ R2) | 68.05 | 94.30 | 1 | 80.04 | 98.35 | 1 |
| E1 | 69.11 ± 0.30 | 91.14 ± 0.06 | 3 | 81.23 ± 0.22 | 98.42 ± 0.03 | 3 |
| E1 (gated 5 %) | 69.21 ± 0.18 | 93.44 ± 0.14 | 3 | 81.46 ± 0.23 | 98.43 ± 0.03 | 3 |
| E2 | 69.17 ± 0.08 | 93.68 ± 0.07 | 3 | 81.39 ± 0.42 | 98.41 ± 0.02 | 3 |
| E2-CrossFit (suppl.) | 69.34 | 93.34 | 1 | 82.02 | 98.47 | 1 |
| E3-CPAR | 69.23 ± 0.06 | 93.65 ± 0.14 | 3 | 81.50 ± 0.20 | 98.44 ± 0.02 | 3 |
| E4-Rule | 69.26 ± 0.06 | 93.53 ± 0.16 | 3 | 81.50 ± 0.20 | 98.43 ± 0.01 | 3 |
| E4-LG-CPAR | 69.25 ± 0.09 | 93.66 ± 0.16 | 3 | 81.60 ± 0.15 | 98.42 ± 0.02 | 3 |
| E5-Dynamic | 69.26 ± 0.06 | 93.64 ± 0.24 | 3 | 81.35 ± 0.17 | 98.41 ± 0.00 | 3 |
| E6-Dynamic-Rule | 69.19 ± 0.10 | 93.74 ± 0.09 | 3 | 81.56 ± 0.13 | 98.43 ± 0.01 | 3 |
| E6-Dynamic-LG | 69.24 ± 0.07 | 93.70 ± 0.07 | 3 | 81.42 ± 0.27 | 98.43 ± 0.01 | 3 |

## So sánh cặp chính (pp, paired by seed)

| Dataset | So sánh | Δ mIoU | CI95 | W/T/L |
|---|---|---:|---|---|
| Toronto-3D | E2 − E0 (PointNet++ R2) | +1.120 | [+0.573, +1.769] | 3/0/0 |
| Toronto-3D | E2 − E1 | +0.061 | [-1.319, +1.431] | 2/0/1 |
| Toronto-3D | E3-CPAR − E2 | +0.063 | [+0.014, +0.102] | 2/1/0 |
| Toronto-3D | E4-LG-CPAR − E4-Rule | −0.009 | [-0.102, +0.066] | 1/1/1 |
| Toronto-3D | E5-Dynamic − E2 | +0.090 | [+0.019, +0.170] | 1/2/0 |
| Toronto-3D | E6-Dynamic-LG − E6-Dynamic-Rule | +0.051 | [-0.050, +0.144] | 2/1/0 |
| Paris-Lille-3D | E2 − E0 (PointNet++ R2) | +1.354 | [+0.546, +2.423] | 3/0/0 |
| Paris-Lille-3D | E2 − E1 | +0.166 | [-0.443, +0.589] | 1/2/0 |
| Paris-Lille-3D | E3-CPAR − E2 | +0.112 | [-0.135, +0.680] | 2/0/1 |
| Paris-Lille-3D | E4-LG-CPAR − E4-Rule | +0.106 | [-0.141, +0.406] | 2/1/0 |
| Paris-Lille-3D | E5-Dynamic − E2 | −0.039 | [-0.188, +0.346] | 2/0/1 |
| Paris-Lille-3D | E6-Dynamic-LG − E6-Dynamic-Rule | −0.144 | [-0.391, +0.321] | 0/2/1 |

## Kết luận

1. E2 cải thiện E0 ổn định trên cả hai dataset (3/3 seed). Đây là phương pháp được giữ lại.
2. Mọi biến thể CPAR tĩnh/động với prior Neutral, Rule hay GPT nằm trong 0.09 pp (Toronto) và 0.25 pp (Paris) của nhau và của E2 — không cải thiện có ý nghĩa.
3. Prior do LLM sinh không tốt hơn prior quy tắc tất định; hướng LLM-teacher đã bị bác bỏ ở Stage 06/06D.
4. Tương quan thứ hạng validation ↔ held-out: Toronto ρ = 0.379, Paris ρ = 0.874.
5. Oracle 5 % (chẩn đoán): +4.85 / +8.70 pp so với E0; E2 khai thác 0.23 / 0.16.
6. Bảng chọn theo held-out (best seed / best checkpoint) chỉ mang tính EXPLORATORY.
7. L002 và Lille2 nay đã bị lộ cho mọi method; thay đổi thiết kế tiếp theo cần tập đánh giá độc lập.

## Khởi động lại Windows

- WINDOWS_RESTART_CAUSE_CONFIRMED: Windows Update theo lịch (KB5143899), không liên quan tới dự án; Stage 08 chạy trên server và hoàn tất đầy đủ.
- results/stage08/recovery/WINDOWS_RESTART_DIAGNOSTIC.md, RECOVERY_STATUS.json

## Artifact

- results/stage08/PointCloud_Complete_Research_Report.html
- results/stage08/COMPLETE_RESEARCH_REPORT_DATA.json
- results/stage08/Stage08_Complete_Evaluation.xlsx
- results/stage08/STAGE08_CHECKPOINT_INVENTORY.csv / .json
- results/stage08/EVALUATION_REGISTRY.json
- results/stage08/tables/ (T01–T29, ALL_CHECKPOINT_RESULTS_LONG.csv)
- results/stage08/figures/ (23 PNG + PDF)
- notebooks/05_Final_Evaluation.ipynb
