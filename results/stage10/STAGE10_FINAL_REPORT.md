# Báo cáo cuối Stage 10 (tóm tắt tiếng Việt)

Trạng thái: **STAGE10_COMPLETED**. Báo cáo chính (tiếng Anh): `STAGE10_FINAL_REPORT_EN.md`.

## Đã làm

- Kiểm toán 4 run Stage 09 (PTv3, LitePT × Toronto-3D, Paris-Lille-3D; seed 42): 4/4 hợp lệ, không rò rỉ held-out.
- Đánh giá 12/12 job (4 canonical + 8 exploratory) bằng đúng quy trình Stage 08; mọi validation tái lập trong dung sai 0.005.
- Protocol đóng băng trước metric held-out đầu tiên (sha256 `91596d3f1199994b…`). Không huấn luyện, không gọi API (USD 0), không chọn theo held-out.
- Tích hợp bảy phương pháp, bảng/hình cho bài báo, workbook, notebook, báo cáo HTML.

## Kết quả chính (held-out, %)

| Method | Year | LLM usage | Toronto-3D mIoU (%) | Toronto-3D OA (%) | Paris-Lille-3D mIoU (%) | Paris-Lille-3D OA (%) | Seeds |
|---|---|---|---|---|---|---|---|
| PointNet++ MSG | 2017 | No | 66.98 | 94.00 | 78.45 | 98.29 | 1 (seed 42) |
| DGCNN | 2019 | No | 69.26 | 94.65 | 71.50 | 98.03 | 1 (seed 42) |
| RandLA-Net | 2020 | No | 68.43 | **95.11** | 73.51 | 98.03 | 1 (seed 42) |
| KPConv | 2019 | No | 67.35 | 94.61 | 70.54 | 95.81 | 1 (seed 42) |
| Point Transformer V3 | 2024 | No | **73.17** | 93.93 | 81.66 | 98.63 | 1 (seed 42) |
| LitePT | 2026 | No | 72.31 | 93.18 | **86.49** | **98.79** | 1 (seed 42) |
| LG-CPAR (Proposed) | 2026 (ours) | Yes (offline; frozen LLM-generated class-pair prior, no LLM call at inference) | 69.25 ± 0.09 | 93.66 ± 0.16 | 81.60 ± 0.15 | 98.42 ± 0.02 | 3 (refinement seeds 42/123/2027; mean ± SD) |

## Ablation E0 → E1 → E2 → LG-CPAR (held-out mIoU %)

| Dataset | E0 | E1 | E2 | LG-CPAR | Tổng Δ (pp) |
|---|---|---|---|---|---|
| Toronto-3D | 68.05 | 69.11 | 69.17 | 69.25 | +1.20 |
| Paris-Lille-3D | 80.04 | 81.23 | 81.39 | 81.60 | +1.56 |

## Nhận định trung thực

- PTv3 / LitePT (bản tái lập, 1 seed) vượt LG-CPAR trên Toronto-3D (+3.92 pp, 95 % CI [+1.748, +6.814] cho PTv3); trên Paris-Lille-3D LitePT dẫn đầu, PTv3 ≈ LG-CPAR.
- LG-CPAR là module refinement nhẹ cải thiện ổn định backbone PointNet++ của nó; phần lớn lợi ích đến từ E1. Không tuyên bố SOTA.
- Lợi ích riêng của prior LLM chưa được xác lập thống kê.
- Hạn chế: 1 seed cho baseline, 1 scene held-out / dataset (đã lộ), khác biệt suy luận (R2 8 lượt) và precision (fp16 / bf16).

## Toàn vẹn: 462 file lịch sử được kiểm tra, thay đổi 0.

