# Stage 11 - Báo cáo tổng hợp cuối cùng (tiếng Việt)

_Tạo tự động lúc 2026-12-23T10:42:34+07:00 bởi `src/stage11/consolidate_text.py` từ các bảng trong `results/stage11/tables`. Số liệu được tính từ bảng. Mục 9.1 tóm tắt các câu trả lời tiếng Anh đã sinh tự động theo quy tắc khai báo trước; giá trị ở đó được trích nguyên văn từ STAGE11_COMPLETE_REPORT_EN.md._

## 1. Trạng thái

- **Trạng thái theo tiêu chí đã khai báo trước: `STAGE11_PARTIAL_COMPLETE`**.
- Job: **264/264** ở trạng thái kết thúc hợp lệ; chi tiết {'COMPLETED': 248, 'SKIPPED_VALID_EXISTING': 16}.
  - FAILED/BLOCKED: 0.
- Huấn luyện backbone mới (11B): 24 run, tổng **103.6 giờ GPU**.
  - Tổng thời gian mọi job: 121.5 giờ.
  - Thời gian thực của chiến dịch: 129.4 giờ (2026-12-18T00:53:02+07:00 → 2026-12-23T10:19:52+07:00).
- Kiểm định độc lập: 764 PASS, **16 FAIL**, 0 PENDING. Tất cả các FAIL đều thuộc một phép kiểm tra duy nhất: "top-1 của logits trong cache == dự đoán BASE".
  - 8 FAIL là khác biệt giao thức có chủ đích của PointNet++. Tham chiếu E0 ghép cặp dùng multipass_r2 (Stage 03), còn BASE là suy luận một lượt của backbone gốc.
  - 8 FAIL là sai khác số học không tất định của KPConv / RandLA-Net (tối đa khoảng 263 voxel).
  - Không thí nghiệm nào bị ảnh hưởng. Trạng thái được giữ đúng như tính ra, không bị ghi đè. Xem `audits/VERIFICATION_FAIL_ANALYSIS.md`.
- Tiêu chí còn lại đều đạt:
  - 11A latency (head, fixed-input, end-to-end warm + cold) completed and verified: đạt
  - 36/36 baseline seed combinations valid (have 36): đạt
  - 36/36 primary LG-CPAR combinations valid (have 36): đạt
  - mandatory 11D corruption evaluations (72/72 conditions): đạt
  - historical artifacts unchanged: đạt
  - mandatory tables generated: đạt
  - independent verification passed (0 FAIL): KHÔNG đạt
- Điều chỉnh vận hành ngày 23/12: lập lịch GPU theo bộ nhớ (memory-aware), chỉ áp dụng cho các job HEAD/HEVAL còn lại của LitePT/Paris/2027. Không thay đổi cấu hình khoa học nào. Xem `audits/GPU_SCHEDULING_AMENDMENT.md`.

## 2. Giao thức

- Chỉ dùng XYZ, chọn checkpoint chỉ theo validation (best.pth).
- Seed 42/123/2027: mỗi seed huấn luyện lại backbone, và head của LG-CPAR/Neutral dùng cùng seed với backbone.
- Held-out L002 / Lille2 đã được xem ở Stage 08–10, nên Stage 11 là đánh giá mở rộng, không phải tập kiểm tra chưa từng chạm tới.
- 0 lời gọi LLM trực tuyến. Prior LLM là ngân hàng tri thức đóng băng của Stage 07 Revised.
- Hai giao thức tách biệt, không trộn lẫn:
  - **Stage 08 (lịch sử):** một backbone PointNet++ seed 42 với 3 seed head.
  - **Stage 11:** ba backbone huấn luyện độc lập cho mỗi kiến trúc.
- Cũng không trộn kết quả "single-pass baseline" (BASE) với "tham chiếu backbone ghép cặp multipass" (E0 của PointNet++).

## 3. So sánh các công trình trước (6 backbone × 3 seed)

Bảng T11E_01 (mean ± SD mẫu, %). Thời gian huấn luyện và suy luận đo trên GPU dùng chung, nên không phải benchmark. IoU theo lớp xem `tables/T11B_05_per_class_stability.csv`.

| backbone | dataset | heldout_mIoU | heldout_OA | heldout_mAcc | heldout_macro_F1 | validation_mIoU | backbone_parameters | LG_CPAR_trainable_parameters | training_hours_mean_sd | peak_train_GPU_GB |
|---|---|---|---|---|---|---|---|---|---|---|
| PointNet++ MSG | Toronto-3D | 67.47 ± 0.90 | 94.63 ± 0.55 | 75.61 ± 1.30 | 74.07 ± 0.91 | 76.17 ± 0.87 | 1882336 | 110251 | 1.24 ± 0.34 | 1.48 ± 0.00 |
| PointNet++ MSG | Paris-Lille-3D | 78.08 ± 1.21 | 98.33 ± 0.05 | 91.32 ± 0.56 | 86.08 ± 0.84 | 89.74 ± 0.17 | 1882465 | 110539 | 1.87 ± 0.28 | 1.48 ± 0.00 |
| DGCNN | Toronto-3D | 69.28 ± 0.23 | 94.69 ± 0.07 | 78.37 ± 0.61 | 75.95 ± 0.32 | 75.76 ± 0.20 | 981504 | 143147 | 3.11 ± 0.45 | 5.38 ± 0.00 |
| DGCNN | Paris-Lille-3D | 72.01 ± 0.56 | 98.00 ± 0.06 | 88.88 ± 0.79 | 81.83 ± 0.34 | 79.58 ± 0.51 | 981760 | 143435 | 3.71 ± 1.10 | 5.38 ± 0.00 |
| RandLA-Net | Toronto-3D | 67.94 ± 0.44 | 95.08 ± 0.08 | 74.55 ± 1.82 | 73.34 ± 0.68 | 73.22 ± 1.79 | 4984040 | 114475 | 2.97 ± 0.83 | 4.86 ± 0.00 |
| RandLA-Net | Paris-Lille-3D | 74.31 ± 1.79 | 98.20 ± 0.15 | 89.04 ± 1.99 | 83.08 ± 1.71 | 85.40 ± 1.08 | 4984073 | 114763 | 4.80 ± 1.00 | 4.86 ± 0.00 |
| KPConv | Toronto-3D | 67.95 ± 1.10 | 94.82 ± 0.34 | 75.45 ± 1.75 | 74.50 ± 0.73 | 74.50 ± 1.58 | 18341585 | 110251 | 2.75 ± 1.01 | 6.13 ± 0.18 |
| KPConv | Paris-Lille-3D | 70.26 ± 3.94 | 96.85 ± 0.95 | 84.48 ± 4.86 | 79.53 ± 2.89 | 82.78 ± 3.78 | 18341714 | 110539 | 2.15 ± 0.95 | 3.83 ± 0.23 |
| PTv3 | Toronto-3D | 72.55 ± 1.23 | 94.37 ± 0.78 | 79.52 ± 1.68 | 79.11 ± 1.70 | 78.42 ± 1.51 | 46154792 | 118571 | 6.60 ± 3.56 | 9.78 ± 0.36 |
| PTv3 | Paris-Lille-3D | 80.88 ± 2.34 | 98.37 ± 0.37 | 94.77 ± 0.84 | 87.93 ± 2.12 | 91.36 ± 1.39 | 46154857 | 118859 | 4.89 ± 1.33 | 7.25 ± 0.22 |
| LitePT | Toronto-3D | 73.60 ± 1.23 | 92.95 ± 0.52 | 80.82 ± 0.89 | 80.36 ± 1.26 | 79.71 ± 0.30 | 12700016 | 119595 | 4.15 ± 1.84 | 13.26 ± 0.41 |
| LitePT | Paris-Lille-3D | 86.49 ± 0.06 | 98.86 ± 0.06 | 94.49 ± 0.26 | 92.23 ± 0.02 | 93.54 ± 0.28 | 12700089 | 119883 | 5.02 ± 5.08 | 8.04 ± 0.69 |

Kiểm toán từng run (epoch cuối, epoch tốt nhất, lý do dừng, thời gian huấn luyện, checkpoint, sự có mặt của đánh giá validation/held-out và số dòng kết quả):

| backbone | dataset | seed | final_epoch | best_epoch | stopping_reason | training_hours | BASE_validation | BASE_heldout | rows_in_T11B_02 | rows_in_T11C_04 | heads_evaluated |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PointNet++ MSG | Toronto-3D | 42 | 80 | 60 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 80, best epoch 60, max 100] | 1.20197 | True | True | 1 | 1 | LG;NEUTRAL |
| PointNet++ MSG | Toronto-3D | 123 | 62 | 42 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 62, best epoch 42, max 100] | 1.6007 | True | True | 1 | 1 | LG;NEUTRAL |
| PointNet++ MSG | Toronto-3D | 2027 | 51 | 31 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 51, best epoch 31, max 100] | 0.919407 | True | True | 1 | 1 | LG;NEUTRAL |
| PointNet++ MSG | Paris-Lille-3D | 42 | 100 | 82 | max_epochs (100) [final epoch 100, best epoch 82, max 100] | 1.75436 | True | True | 1 | 1 | LG;NEUTRAL |
| PointNet++ MSG | Paris-Lille-3D | 123 | 95 | 75 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 95, best epoch 75, max 100] | 2.19362 | True | True | 1 | 1 | LG;NEUTRAL |
| PointNet++ MSG | Paris-Lille-3D | 2027 | 100 | 87 | max_epochs (100) [final epoch 100, best epoch 87, max 100] | 1.66578 | True | True | 1 | 1 | LG;NEUTRAL |
| DGCNN | Toronto-3D | 42 | 117 | 115 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 117, best epoch 115, max 200] | 2.68066 | True | True | 1 | 1 | LG;NEUTRAL |
| DGCNN | Toronto-3D | 123 | 100 | 89 | max_epochs (100) [final epoch 100, best epoch 89, max 100] | 3.57867 | True | True | 1 | 1 | LG;NEUTRAL |
| DGCNN | Toronto-3D | 2027 | 118 | 98 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 118, best epoch 98, max 200] | 3.07312 | True | True | 1 | 1 | LG;NEUTRAL |
| DGCNN | Paris-Lille-3D | 42 | 100 | 100 | max_epochs (100) [final epoch 100, best epoch 100, max 100] | 2.5644 | True | True | 1 | 1 | LG;NEUTRAL |
| DGCNN | Paris-Lille-3D | 123 | 113 | 93 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 113, best epoch 93, max 200] | 4.75744 | True | True | 1 | 1 | LG;NEUTRAL |
| DGCNN | Paris-Lille-3D | 2027 | 100 | 99 | max_epochs (100) [final epoch 100, best epoch 99, max 100] | 3.81441 | True | True | 1 | 1 | LG;NEUTRAL |
| RandLA-Net | Toronto-3D | 42 | 60 | 40 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 60, best epoch 40, max 100] | 2.16719 | True | True | 1 | 1 | LG;NEUTRAL |
| RandLA-Net | Toronto-3D | 123 | 66 | 46 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 66, best epoch 46, max 100] | 3.82836 | True | True | 1 | 1 | LG;NEUTRAL |
| RandLA-Net | Toronto-3D | 2027 | 53 | 33 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 53, best epoch 33, max 100] | 2.90233 | True | True | 1 | 1 | LG;NEUTRAL |
| RandLA-Net | Paris-Lille-3D | 42 | 93 | 73 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 93, best epoch 73, max 100] | 3.72097 | True | True | 1 | 1 | LG;NEUTRAL |
| RandLA-Net | Paris-Lille-3D | 123 | 85 | 73 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 85, best epoch 73, max 100] | 4.97344 | True | True | 1 | 1 | LG;NEUTRAL |
| RandLA-Net | Paris-Lille-3D | 2027 | 100 | 88 | max_epochs (100) [final epoch 100, best epoch 88, max 100] | 5.69848 | True | True | 1 | 1 | LG;NEUTRAL |
| KPConv | Toronto-3D | 42 | 66 | 46 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 66, best epoch 46, max 100] | 1.66332 | True | True | 1 | 1 | LG;NEUTRAL |
| KPConv | Toronto-3D | 123 | 79 | 59 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 79, best epoch 59, max 100] | 2.91411 | True | True | 1 | 1 | LG;NEUTRAL |
| KPConv | Toronto-3D | 2027 | 100 | 88 | max_epochs (100) [final epoch 100, best epoch 88, max 100] | 3.66529 | True | True | 1 | 1 | LG;NEUTRAL |
| KPConv | Paris-Lille-3D | 42 | 65 | 45 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 65, best epoch 45, max 100] | 1.49211 | True | True | 1 | 1 | LG;NEUTRAL |
| KPConv | Paris-Lille-3D | 123 | 100 | 85 | max_epochs (100) [final epoch 100, best epoch 85, max 100] | 3.24031 | True | True | 1 | 1 | LG;NEUTRAL |
| KPConv | Paris-Lille-3D | 2027 | 52 | 32 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 52, best epoch 32, max 100] | 1.71255 | True | True | 1 | 1 | LG;NEUTRAL |
| PTv3 | Toronto-3D | 42 | 100 | 92 | max_epochs (100) [final epoch 100, best epoch 92, max 100] | 3.43112 | True | True | 1 | 1 | LG;NEUTRAL |
| PTv3 | Toronto-3D | 123 | 100 | 81 | max_epochs (100) [final epoch 100, best epoch 81, max 100] | 10.4486 | True | True | 1 | 1 | LG;NEUTRAL |
| PTv3 | Toronto-3D | 2027 | 57 | 37 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 57, best epoch 37, max 100] | 5.92376 | True | True | 1 | 1 | LG;NEUTRAL |
| PTv3 | Paris-Lille-3D | 42 | 100 | 85 | max_epochs (100) [final epoch 100, best epoch 85, max 100] | 3.38236 | True | True | 1 | 1 | LG;NEUTRAL |
| PTv3 | Paris-Lille-3D | 123 | 53 | 40 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 53, best epoch 40, max 100] | 5.41478 | True | True | 1 | 1 | LG;NEUTRAL |
| PTv3 | Paris-Lille-3D | 2027 | 100 | 91 | max_epochs (100) [final epoch 100, best epoch 91, max 100] | 5.87673 | True | True | 1 | 1 | LG;NEUTRAL |
| LitePT | Toronto-3D | 42 | 86 | 66 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 86, best epoch 66, max 100] | 2.03171 | True | True | 1 | 1 | LG;NEUTRAL |
| LitePT | Toronto-3D | 123 | 85 | 65 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 85, best epoch 65, max 100] | 5.18869 | True | True | 1 | 1 | LG;NEUTRAL |
| LitePT | Toronto-3D | 2027 | 77 | 57 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 77, best epoch 57, max 100] | 5.23595 | True | True | 1 | 1 | LG;NEUTRAL |
| LitePT | Paris-Lille-3D | 42 | 100 | 82 | max_epochs (100) [final epoch 100, best epoch 82, max 100] | 2.07687 | True | True | 1 | 1 | LG;NEUTRAL |
| LitePT | Paris-Lille-3D | 123 | 100 | 81 | max_epochs (100) [final epoch 100, best epoch 81, max 100] | 2.08718 | True | True | 1 | 1 | LG;NEUTRAL |
| LitePT | Paris-Lille-3D | 2027 | 95 | 75 | early_stopping (no improvement > 0.001 for 20 epochs) [final epoch 95, best epoch 75, max 100] | 10.8881 | True | True | 1 | 1 | LG;NEUTRAL |

Đánh giá thiếu hoặc trùng lặp: 0 run (mỗi run phải có đúng 1 dòng trong T11B_02 và 1 dòng trong T11C_04).

## 4. Ablation LG-CPAR lịch sử (giao thức Stage 08)

Một backbone PointNet++ seed 42 và 3 seed head. Các số này không được gộp với seed Stage 11.

| dataset | method | n_head_seeds | heldout_mIoU | heldout_OA | heldout_mAcc | heldout_macro_F1 | validation_mIoU |
|---|---|---|---|---|---|---|---|
| Toronto-3D | Original PointNet++ MSG (single-pass coverage inference) | 1 | 66.98 | 94.00 | 76.88 | 74.34 | 76.21 |
| Toronto-3D | E0 - matched backbone reference (PointNet++ multipass_r2) | 1 | 68.05 | 94.30 | 77.87 | 75.25 | 76.66 |
| Toronto-3D | E1 - Context Refinement | 3 | 69.11 ± 0.30 | 91.14 ± 0.06 | 79.20 ± 0.66 | 77.10 ± 0.45 | 77.28 ± 0.14 |
| Toronto-3D | E2 - Uncertainty-Guided Refinement | 3 | 69.17 ± 0.08 | 93.68 ± 0.07 | 78.26 ± 0.19 | 76.70 ± 0.13 | 77.88 ± 0.03 |
| Toronto-3D | E3-CPAR - Neutral Prior | 3 | 69.23 ± 0.06 | 93.65 ± 0.14 | 78.45 ± 0.21 | 76.82 ± 0.11 | 77.85 ± 0.01 |
| Toronto-3D | E4-Rule - Rule-Based Prior | 3 | 69.26 ± 0.06 | 93.53 ± 0.16 | 78.60 ± 0.21 | 76.86 ± 0.11 | 77.85 ± 0.01 |
| Toronto-3D | E4-LG - LG-CPAR (GPT knowledge bank) | 3 | 69.25 ± 0.09 | 93.66 ± 0.16 | 78.46 ± 0.26 | 76.82 ± 0.15 | 77.88 ± 0.04 |
| Paris-Lille-3D | Original PointNet++ MSG (single-pass coverage inference) | 1 | 78.45 | 98.29 | 91.58 | 86.40 | 89.90 |
| Paris-Lille-3D | E0 - matched backbone reference (PointNet++ multipass_r2) | 1 | 80.04 | 98.35 | 92.46 | 87.32 | 90.54 |
| Paris-Lille-3D | E1 - Context Refinement | 3 | 81.23 ± 0.22 | 98.42 ± 0.03 | 90.93 ± 0.20 | 88.00 ± 0.11 | 91.33 ± 0.03 |
| Paris-Lille-3D | E2 - Uncertainty-Guided Refinement | 3 | 81.39 ± 0.42 | 98.41 ± 0.02 | 90.75 ± 0.31 | 88.11 ± 0.30 | 91.29 ± 0.12 |
| Paris-Lille-3D | E3-CPAR - Neutral Prior | 3 | 81.50 ± 0.20 | 98.44 ± 0.02 | 91.08 ± 0.16 | 88.20 ± 0.15 | 91.34 ± 0.03 |
| Paris-Lille-3D | E4-Rule - Rule-Based Prior | 3 | 81.50 ± 0.20 | 98.43 ± 0.01 | 90.73 ± 0.48 | 88.16 ± 0.20 | 91.32 ± 0.00 |
| Paris-Lille-3D | E4-LG - LG-CPAR (GPT knowledge bank) | 3 | 81.60 ± 0.15 | 98.42 ± 0.02 | 90.67 ± 0.30 | 88.22 ± 0.10 | 91.37 ± 0.13 |

Bổ sung: các biến thể động và chẩn đoán, cùng giao thức lịch sử:

| dataset | method | n_head_seeds | heldout_mIoU | heldout_OA | validation_mIoU |
|---|---|---|---|---|---|
| Toronto-3D | E1 with inference gate (diagnostic) | 3 | 69.21 ± 0.18 | 93.44 ± 0.14 | 77.74 ± 0.10 |
| Toronto-3D | E2-CrossFit (1 seed) | 1 | 69.34 | 93.34 | 77.59 |
| Toronto-3D | E5 - Dynamic CPAR (no prior) | 3 | 69.26 ± 0.06 | 93.64 ± 0.24 | 77.85 ± 0.02 |
| Toronto-3D | E6 - Dynamic CPAR + rule prior | 3 | 69.19 ± 0.10 | 93.74 ± 0.09 | 77.91 ± 0.04 |
| Toronto-3D | E6 - Dynamic CPAR + LLM prior | 3 | 69.24 ± 0.07 | 93.70 ± 0.07 | 77.85 ± 0.02 |
| Paris-Lille-3D | E1 with inference gate (diagnostic) | 3 | 81.46 ± 0.23 | 98.43 ± 0.03 | 91.37 ± 0.02 |
| Paris-Lille-3D | E2-CrossFit (1 seed) | 1 | 82.02 | 98.47 | 91.23 |
| Paris-Lille-3D | E5 - Dynamic CPAR (no prior) | 3 | 81.35 ± 0.17 | 98.41 ± 0.00 | 91.28 ± 0.06 |
| Paris-Lille-3D | E6 - Dynamic CPAR + rule prior | 3 | 81.56 ± 0.13 | 98.43 ± 0.01 | 91.30 ± 0.06 |
| Paris-Lille-3D | E6 - Dynamic CPAR + LLM prior | 3 | 81.42 ± 0.27 | 98.43 ± 0.01 | 91.30 ± 0.04 |

## 5. Tổng quát hoá trên nhiều backbone (11C)

- **Held-out:** 12/12 ô backbone × dataset có Δ > 0 ở cả 3 seed (36/36 cặp seed dương).
  - Với ngưỡng hoà ±0,05 pp: 11/12 ô thắng ở cả 3 seed, 35/36 cặp. Cặp hoà: RandLA-Net / Toronto-3D seed 42 (+0.04 pp).
- **Validation:** 11/12 ô có Δ > 0 ở cả 3 seed (35/36 cặp dương). Với ngưỡng ±0,05 pp: 10/12 ô.
  - Cặp âm: LitePT / Toronto-3D seed 123 (-0.08 pp).
- Toronto-3D: mức tăng held-out trong khoảng +0.27 đến +1.53 pp.
  - Lợi nhiều nhất: **KPConv** (+1.53 ± 0.39 pp).
  - Lợi ít nhất: LitePT (+0.27 ± 0.07 pp).
- Paris-Lille-3D: mức tăng held-out trong khoảng +0.94 đến +3.59 pp.
  - Lợi nhiều nhất: **KPConv** (+3.59 ± 0.99 pp).
  - Lợi ít nhất: RandLA-Net (+0.94 ± 0.37 pp).
- OA: các ô có ΔOA trung bình âm trên held-out: PointNet++ MSG / Toronto-3D, DGCNN / Toronto-3D, PTv3 / Toronto-3D.
- Số điểm được sửa ròng âm (sửa ít hơn số lỗi mới gây ra) xuất hiện ở 10 cặp seed held-out, thuộc các ô: PointNet++ MSG / Toronto-3D, DGCNN / Toronto-3D, RandLA-Net / Toronto-3D, PTv3 / Toronto-3D, LitePT / Paris-Lille-3D.
  - Nghĩa là mIoU tăng chủ yếu nhờ sửa các lớp hiếm, đôi khi phải trả giá bằng OA và số điểm ở lớp phổ biến.

Bảng gọn (held-out; thích hợp đưa vào bài báo sau khi rút cột):

| dataset | backbone | matched_baseline | neutral_prior | LG_CPAR | LG_minus_baseline_pp | LG_vs_baseline_W/T/L | LG_minus_neutral_pp | LG_vs_neutral_W/T/L | delta_OA_pp | net_corrected_raw_points_mean |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | PointNet++ MSG | 68.35 ± 0.62 | 69.39 ± 0.72 | 69.36 ± 0.66 | +1.00 ± 0.21 | 3/0/0 | -0.04 ± 0.08 | 0/2/1 | -0.28 | -28130 |
| Toronto-3D | DGCNN | 69.28 ± 0.23 | 70.52 ± 0.41 | 70.39 ± 0.51 | +1.11 ± 0.29 | 3/0/0 | -0.13 ± 0.17 | 0/1/2 | -0.20 | -19674 |
| Toronto-3D | RandLA-Net | 67.94 ± 0.44 | 67.99 ± 0.49 | 68.22 ± 0.44 | +0.29 ± 0.35 | 2/1/0 | +0.24 ± 0.09 | 3/0/0 | +0.03 | 2555 |
| Toronto-3D | KPConv | 67.95 ± 1.10 | 69.35 ± 1.44 | 69.48 ± 1.48 | +1.53 ± 0.39 | 3/0/0 | +0.13 ± 0.07 | 2/1/0 | +0.19 | 19243 |
| Toronto-3D | PTv3 | 72.55 ± 1.23 | 73.08 ± 1.05 | 73.20 ± 0.92 | +0.65 ± 0.36 | 3/0/0 | +0.12 ± 0.13 | 2/1/0 | -0.22 | -21737 |
| Toronto-3D | LitePT | 73.60 ± 1.23 | 73.94 ± 1.32 | 73.87 ± 1.16 | +0.27 ± 0.07 | 3/0/0 | -0.07 ± 0.17 | 1/0/2 | +0.92 | 91665 |
| Paris-Lille-3D | PointNet++ MSG | 80.25 ± 0.59 | 82.53 ± 1.12 | 82.50 ± 0.86 | +2.25 ± 0.85 | 3/0/0 | -0.03 ± 0.36 | 2/0/1 | +0.09 | 18593 |
| Paris-Lille-3D | DGCNN | 72.01 ± 0.56 | 75.80 ± 0.15 | 75.53 ± 0.24 | +3.53 ± 0.76 | 3/0/0 | -0.27 ± 0.27 | 0/1/2 | +0.34 | 71385 |
| Paris-Lille-3D | RandLA-Net | 74.31 ± 1.79 | 75.28 ± 1.98 | 75.25 ± 1.61 | +0.94 ± 0.37 | 3/0/0 | -0.03 ± 0.39 | 1/0/2 | +0.06 | 11986 |
| Paris-Lille-3D | KPConv | 70.26 ± 3.94 | 73.52 ± 4.70 | 73.85 ± 4.86 | +3.59 ± 0.99 | 3/0/0 | +0.34 ± 0.17 | 3/0/0 | +0.57 | 119997 |
| Paris-Lille-3D | PTv3 | 80.88 ± 2.34 | 83.25 ± 2.45 | 83.23 ± 2.62 | +2.35 ± 0.51 | 3/0/0 | -0.02 ± 0.18 | 2/0/1 | +0.11 | 22428 |
| Paris-Lille-3D | LitePT | 86.49 ± 0.06 | 88.00 ± 0.54 | 88.00 ± 0.76 | +1.51 ± 0.82 | 3/0/0 | -0.00 ± 0.23 | 1/1/1 | +0.01 | 1545 |

Từng seed (Backbone | Seed | Baseline | Neutral | LG-CPAR | LG − Baseline | LG − Neutral; %, pp):

| dataset | backbone | seed | baseline | neutral | LG | LG−Base | LG−Neutral | ΔOA | net corrected |
|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | PointNet++ MSG | 42 | 68.05 | 69.24 | 69.27 | +1.22 | +0.02 | -0.54 | -53618 |
| Toronto-3D | PointNet++ MSG | 123 | 69.07 | 70.18 | 70.05 | +0.99 | -0.12 | -0.13 | -13118 |
| Toronto-3D | PointNet++ MSG | 2027 | 67.95 | 68.76 | 68.74 | +0.79 | -0.02 | -0.18 | -17653 |
| Toronto-3D | DGCNN | 42 | 69.26 | 70.52 | 70.21 | +0.95 | -0.30 | -0.11 | -11203 |
| Toronto-3D | DGCNN | 123 | 69.07 | 70.11 | 69.99 | +0.92 | -0.13 | -0.12 | -11898 |
| Toronto-3D | DGCNN | 2027 | 69.52 | 70.93 | 70.96 | +1.45 | +0.04 | -0.36 | -35921 |
| Toronto-3D | RandLA-Net | 42 | 68.43 | 68.33 | 68.46 | +0.04 | +0.13 | -0.04 | -4275 |
| Toronto-3D | RandLA-Net | 123 | 67.80 | 68.20 | 68.49 | +0.69 | +0.29 | +0.03 | 2843 |
| Toronto-3D | RandLA-Net | 2027 | 67.58 | 67.43 | 67.72 | +0.13 | +0.29 | +0.09 | 9097 |
| Toronto-3D | KPConv | 42 | 67.35 | 68.48 | 68.63 | +1.29 | +0.15 | +0.27 | 27221 |
| Toronto-3D | KPConv | 123 | 67.29 | 68.56 | 68.61 | +1.32 | +0.05 | +0.30 | 30420 |
| Toronto-3D | KPConv | 2027 | 69.22 | 71.01 | 71.19 | +1.97 | +0.18 | +0.00 | 89 |
| Toronto-3D | PTv3 | 42 | 73.17 | 73.78 | 73.82 | +0.65 | +0.04 | -0.24 | -23723 |
| Toronto-3D | PTv3 | 123 | 73.34 | 73.59 | 73.64 | +0.30 | +0.05 | +0.08 | 7756 |
| Toronto-3D | PTv3 | 2027 | 71.12 | 71.88 | 72.14 | +1.01 | +0.26 | -0.49 | -49245 |
| Toronto-3D | LitePT | 42 | 72.31 | 72.54 | 72.66 | +0.35 | +0.12 | +0.68 | 67563 |
| Toronto-3D | LitePT | 123 | 73.73 | 74.11 | 73.98 | +0.24 | -0.14 | +0.66 | 65491 |
| Toronto-3D | LitePT | 2027 | 74.76 | 75.17 | 74.97 | +0.21 | -0.20 | +1.42 | 141942 |
| Paris-Lille-3D | PointNet++ MSG | 42 | 80.04 | 81.28 | 81.51 | +1.47 | +0.23 | +0.05 | 9770 |
| Paris-Lille-3D | PointNet++ MSG | 123 | 79.81 | 82.83 | 82.96 | +3.15 | +0.13 | +0.11 | 22465 |
| Paris-Lille-3D | PointNet++ MSG | 2027 | 80.92 | 83.46 | 83.03 | +2.11 | -0.43 | +0.11 | 23543 |
| Paris-Lille-3D | DGCNN | 42 | 71.50 | 75.83 | 75.81 | +4.31 | -0.01 | +0.33 | 70924 |
| Paris-Lille-3D | DGCNN | 123 | 71.92 | 75.65 | 75.40 | +3.48 | -0.25 | +0.37 | 79045 |
| Paris-Lille-3D | DGCNN | 2027 | 72.60 | 75.94 | 75.39 | +2.79 | -0.55 | +0.30 | 64186 |
| Paris-Lille-3D | RandLA-Net | 42 | 73.51 | 74.98 | 74.88 | +1.37 | -0.10 | +0.10 | 20212 |
| Paris-Lille-3D | RandLA-Net | 123 | 73.06 | 73.47 | 73.86 | +0.80 | +0.39 | +0.05 | 10930 |
| Paris-Lille-3D | RandLA-Net | 2027 | 76.36 | 77.39 | 77.02 | +0.66 | -0.37 | +0.02 | 4815 |
| Paris-Lille-3D | KPConv | 42 | 70.54 | 73.42 | 73.72 | +3.18 | +0.29 | +0.65 | 137375 |
| Paris-Lille-3D | KPConv | 123 | 74.06 | 78.26 | 78.78 | +4.73 | +0.53 | +0.40 | 85643 |
| Paris-Lille-3D | KPConv | 2027 | 66.19 | 68.87 | 69.06 | +2.87 | +0.19 | +0.65 | 136974 |
| Paris-Lille-3D | PTv3 | 42 | 81.66 | 84.52 | 84.59 | +2.94 | +0.08 | +0.08 | 15945 |
| Paris-Lille-3D | PTv3 | 123 | 78.24 | 80.43 | 80.21 | +1.96 | -0.23 | +0.23 | 48026 |
| Paris-Lille-3D | PTv3 | 2027 | 82.73 | 84.81 | 84.89 | +2.16 | +0.08 | +0.02 | 3313 |
| Paris-Lille-3D | LitePT | 42 | 86.49 | 88.28 | 88.32 | +1.83 | +0.04 | +0.03 | 6891 |
| Paris-Lille-3D | LitePT | 123 | 86.43 | 88.35 | 88.55 | +2.12 | +0.21 | +0.02 | 3982 |
| Paris-Lille-3D | LitePT | 2027 | 86.55 | 87.38 | 87.13 | +0.58 | -0.25 | -0.03 | -6237 |

## 6. Đóng góp độc lập của prior do LLM sinh ra

Quy tắc quyết định (cố định trước khi đọc số): chỉ kết luận "có lợi thế độc lập" khi khoảng tin cậy ở mức cụm (mỗi ô backbone × dataset là một giá trị) loại trừ 0 trên **cả** held-out và validation.

- **Held-out, 12 ô:** trung bình +0.019 pp, trung vị -0.024 pp.
  - 95 % t-CI: [-0.085, +0.123] pp; sign-flip p = 0.699.
  - Theo cặp seed: W/T/L 17/7/12; dz = 0.08.
  - Toronto-3D: trung bình các ô +0.040 pp, CI [-0.109, +0.189] pp, W/T/L theo cặp 8/5/5.
  - Paris-Lille-3D: trung bình các ô -0.002 pp, CI [-0.206, +0.202] pp, W/T/L theo cặp 9/2/7.
- **Validation, 12 ô:** trung bình +0.004 pp, trung vị +0.025 pp.
  - 95 % t-CI: [-0.038, +0.047] pp; sign-flip p = 0.828.
  - Theo cặp seed: W/T/L 14/14/8; dz = 0.03.
  - Toronto-3D: trung bình các ô +0.041 pp, CI [+0.005, +0.076] pp, W/T/L theo cặp 9/8/1.
  - Paris-Lille-3D: trung bình các ô -0.032 pp, CI [-0.110, +0.046] pp, W/T/L theo cặp 5/6/7.
- Số ô có khoảng 3 seed nằm trên 0 (held-out): 1/12; nằm dưới 0: 0/12.
- Phần mức tăng LG − Baseline có thể quy cho prior, tức (LG − Neutral)/(LG − Baseline), held-out: trung vị -0.01, khoảng -0.27 đến +0.83.
  - Phần lớn mức tăng đến từ kiến trúc tinh chỉnh (Neutral Prior cũng đạt được), không đến từ LLM.
- Lịch sử (Stage 08, một backbone PointNet++), LG − Rule prior, held-out/validation:
  - Toronto-3D heldout: -0.009 ± 0.091 pp (W/T/L 1/1/1).
  - Toronto-3D validation: +0.032 ± 0.031 pp (W/T/L 1/2/0).
  - Paris-Lille-3D heldout: +0.106 ± 0.092 pp (W/T/L 2/1/0).
  - Paris-Lille-3D validation: +0.048 ± 0.133 pp (W/T/L 1/2/0).
- **Kết luận:** lợi thế độc lập của prior do LLM sinh ra **KHÔNG được chứng minh** theo quy tắc trên.
  - Đây là so sánh thăm dò: 3 seed mỗi ô, một cảnh held-out cho mỗi dataset dùng chung cho mọi ô, nên các ô không độc lập. Khoảng tin cậy gộp theo cặp ở bảng T11E_06 là quá lạc quan (anti-conservative).

Theo lớp (held-out; trung bình qua backbone của hiệu LG − Neutral):

| dataset | class | backbones | LG_delta_IoU_pp_mean_over_backbones | LG_minus_NEUTRAL_IoU_pp_mean_over_backbones | backbones_LG_better/tied/worse_than_NEUTRAL |
|---|---|---|---|---|---|
| Toronto-3D | Building | 6 | +0.74 | -0.03 | 0/3/3 |
| Toronto-3D | Car | 6 | -0.49 | +0.11 | 3/3/0 |
| Toronto-3D | Fence | 6 | +1.53 | +0.35 | 4/1/1 |
| Toronto-3D | Natural | 6 | +0.36 | +0.02 | 1/5/0 |
| Toronto-3D | Pole | 6 | +1.59 | +0.06 | 2/2/2 |
| Toronto-3D | Road | 6 | -0.07 | +0.01 | 1/5/0 |
| Toronto-3D | Road_marking | 6 | +1.85 | -0.25 | 3/1/2 |
| Toronto-3D | Utility_line | 6 | +0.94 | +0.06 | 3/3/0 |
| Paris-Lille-3D | Barrier | 6 | +2.84 | +0.09 | 4/0/2 |
| Paris-Lille-3D | Bollard | 6 | +8.50 | +0.02 | 2/0/4 |
| Paris-Lille-3D | Building | 6 | +0.41 | -0.00 | 0/5/1 |
| Paris-Lille-3D | Car | 6 | +0.35 | +0.03 | 2/3/1 |
| Paris-Lille-3D | Ground | 6 | +0.06 | -0.01 | 0/6/0 |
| Paris-Lille-3D | Natural | 6 | +0.74 | -0.13 | 1/2/3 |
| Paris-Lille-3D | Pedestrian | 6 | +3.91 | +0.16 | 4/1/1 |
| Paris-Lille-3D | Pole | 6 | -0.84 | -0.18 | 2/0/4 |
| Paris-Lille-3D | Trash_can | 6 | +5.29 | +0.00 | 2/1/3 |

## 7. Thời gian chạy và độ trễ (11A, GPU độc quyền)

- **Toronto-3D, cả cảnh held-out, warm (5 lần đo):**
  - E0: 26.25 ± 0.07 s; E1: 64.94 ± 0.13 s (+147.4 %).
  - LG-CPAR Full: 61.53 ± 0.20 s (+134.4 % so với E0).
  - LG-CPAR Selective: 29.32 ± 0.07 s (+11.7 % so với E0; giảm 52.3 % so với Full, tức nhanh hơn ×2.1).
  - Thời gian tính context: Full 34.8 s, Selective 2.56 s (212753 hàng so với 4255054).
  - Cold (3 tiến trình mới): E0 28.61 ± 0.08 s; Full 63.37 ± 0.35 s; Selective 31.31 ± 0.02 s.
  - Peak VRAM: E0 4.27 GB, E1 6.3 GB, LG 4.27 GB.
- **Paris-Lille-3D, cả cảnh held-out, warm (5 lần đo):**
  - E0: 34.37 ± 0.03 s; E1: 86.55 ± 0.29 s (+151.8 %).
  - LG-CPAR Full: 80.36 ± 0.04 s (+133.8 % so với E0).
  - LG-CPAR Selective: 37.85 ± 0.30 s (+10.1 % so với E0; giảm 52.9 % so với Full, tức nhanh hơn ×2.12).
  - Thời gian tính context: Full 45.29 s, Selective 3.33 s (277941 hàng so với 5558814).
  - Cold (3 tiến trình mới): E0 37.14 ± 0.09 s; Full 82.38 ± 0.48 s; Selective 40.41 ± 0.03 s.
  - Peak VRAM: E0 5.58 GB, E1 6.82 GB, LG 5.58 GB.
- Chỉ riêng head, Toronto-3D: với 4.096 ứng viên, E2 0.318 ms, Neutral 0.459 ms, LG 0.456 ms; với 65.536 ứng viên, E2 2.970 ms, LG 3.268 ms.
- Chỉ riêng head, Paris-Lille-3D: với 4.096 ứng viên, E2 0.299 ms, Neutral 0.447 ms, LG 0.473 ms; với 65.536 ứng viên, E2 2.975 ms, LG 3.291 ms.
- Chi phí LLM ngoại tuyến (một lần): USD 0.2488 cho 131 request (Stage 07 Revised).
  - Khi suy luận: 0 lời gọi LLM. Prior là buffer (C, C, G) đóng băng, nên LG-CPAR và Neutral Prior có cùng chi phí theo cấu trúc.
- Thời gian Stage 10 (lịch sử) và thời gian huấn luyện/đánh giá trên GPU dùng chung không được trộn với số 11A.
  - Không có số đo nào cho LG-CPAR single-pass, và không ước tính.

### Selective Context so với Full Context

Selective Context (`context_scope='gated'`, `src/stage11/pipeline.py`) chỉ tính descriptor ngữ cảnh cho 5 % voxel có margin thấp nhất của mỗi cảnh:
- KNN được truy vấn trên KD-tree của cả cảnh.
- Column features được tính trên mọi voxel rồi đánh chỉ số.
- Chuẩn hoá dùng buffer đóng băng trong head.

| item | status |
|---|---|
| Selected voxel indices | identical by construction (code), NOT empirically compared |
| Context descriptors | expected identical (same row-wise functions), NOT verified |
| Context normalisation | identical by construction |
| Refinement scores P(SWITCH) | NOT measured |
| Final point predictions | NOT measured |
| mIoU / OA of Selective Context | NOT measured |
| Runtime | measured (11A, exclusive GPU, 5 warm + 3 cold runs) |

**Kết luận:**
- Tương đương về chỉ số voxel được chọn và về chuẩn hoá: đúng theo cấu trúc mã, nhưng chưa so sánh thực nghiệm.
- Tương đương về descriptor, điểm tinh chỉnh, dự đoán cuối và mIoU/OA: **CHƯA ĐƯỢC KIỂM CHỨNG**.
- Không được tuyên bố Selective Context giữ nguyên độ chính xác cho đến khi có phép so sánh trực tiếp (có thể làm hoàn toàn trên CPU, nhưng cần được cho phép).

## 8. Độ bền trước nhiễu (11D)

- Chỉ backbone PointNet++ seed 42 và họ tinh chỉnh của nó, với 3 seed nhiễu (42/123/2027). Không phải cả 6 backbone.
- Nhiễu tự thiết kế, không phải Robo3D.
- Toronto-3D, mức nặng nhất: noise 0.05: E0 35.42 ± 0.74 → LG 35.95 ± 0.83 (Δ +0.53 ± 0.23 pp); dropout 0.5: E0 65.27 ± 0.80 → LG 65.72 ± 0.66 (Δ +0.45 ± 0.16 pp); density 0.75: E0 60.77 ± 1.08 → LG 61.45 ± 1.20 (Δ +0.68 ± 0.15 pp); occlusion 0.3: E0 67.37 ± 0.58 → LG 68.38 ± 0.61 (Δ +1.01 ± 0.09 pp).
- Paris-Lille-3D, mức nặng nhất: noise 0.05: E0 40.00 ± 0.23 → LG 39.16 ± 0.28 (Δ -0.84 ± 0.12 pp); dropout 0.5: E0 81.16 ± 0.51 → LG 82.20 ± 0.50 (Δ +1.04 ± 0.26 pp); density 0.75: E0 77.47 ± 1.85 → LG 78.55 ± 2.39 (Δ +1.08 ± 0.55 pp); occlusion 0.3: E0 79.31 ± 2.39 → LG 80.55 ± 3.01 (Δ +1.24 ± 0.70 pp).
- **Kết quả âm:** LG-CPAR thấp hơn E0 đã bị nhiễu ở 2 điều kiện: Paris-Lille-3D noise 0.03 (-1.47 ± 0.24 pp), Paris-Lille-3D noise 0.05 (-0.84 ± 0.12 pp).
  - Đáng chú ý: nhiễu Gaussian mạnh trên Paris-Lille-3D.
- Với nhiễu Gaussian, mức tăng của LG so với E0 nhỏ hơn mức tăng trên dữ liệu sạch, và retention của LG thấp hơn E0.
  - Theo quy tắc đã khai báo, LG-CPAR **giữ một phần** mức tăng khi có dropout, mật độ thay đổi hoặc bị che khuất.
  - LG-CPAR **không cải thiện độ bền** (retention không cao hơn E0).
- Số điều kiện (dataset × loại × mức) có mức nhiễu thực tế lệch quá 1 % so với mục tiêu: 6/24.
  - Toronto-3D occlusion mục tiêu 0.1 → thực tế 0.12189; Toronto-3D occlusion mục tiêu 0.2 → thực tế 0.21282; Toronto-3D occlusion mục tiêu 0.3 → thực tế 0.30857; Paris-Lille-3D occlusion mục tiêu 0.1 → thực tế 0.10657; Paris-Lille-3D occlusion mục tiêu 0.2 → thực tế 0.20353; Paris-Lille-3D occlusion mục tiêu 0.3 → thực tế 0.30305.

Chi tiết từng mức (T11E_10):

| dataset | kind | target_level | method | corrupted_mIoU | corrupted_OA | delta_vs_corrupted_baseline_pp | degradation_vs_clean_pp | realised_severity_mean |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | density | 0.25 | E0 | 67.49 ± 0.79 | 93.80 ± 0.29 | +0.00 ± 0.00 | 0.76 ± 0.64 | 0.25008 |
| Toronto-3D | density | 0.25 | E1 | 68.66 ± 1.09 | 90.31 ± 0.51 | +1.17 ± 0.32 | 0.61 ± 0.93 | 0.25008 |
| Toronto-3D | density | 0.25 | E2 | 68.31 ± 0.85 | 93.31 ± 0.34 | +0.82 ± 0.06 | 1.07 ± 0.68 | 0.25008 |
| Toronto-3D | density | 0.25 | E3_CPAR | 68.30 ± 0.89 | 93.41 ± 0.30 | +0.81 ± 0.11 | 1.15 ± 0.73 | 0.25008 |
| Toronto-3D | density | 0.25 | LG_CPAR | 68.35 ± 0.85 | 93.33 ± 0.31 | +0.86 ± 0.05 | 1.13 ± 0.67 | 0.25008 |
| Toronto-3D | density | 0.5 | E0 | 65.76 ± 0.23 | 92.31 ± 0.38 | +0.00 ± 0.00 | 2.05 ± 0.45 | 0.49999 |
| Toronto-3D | density | 0.5 | E1 | 66.78 ± 0.51 | 88.87 ± 0.45 | +1.02 ± 0.55 | 2.04 ± 0.23 | 0.49999 |
| Toronto-3D | density | 0.5 | E2 | 66.34 ± 0.33 | 91.98 ± 0.46 | +0.59 ± 0.17 | 2.59 ± 0.15 | 0.49999 |
| Toronto-3D | density | 0.5 | E3_CPAR | 66.37 ± 0.33 | 92.16 ± 0.41 | +0.61 ± 0.17 | 2.65 ± 0.18 | 0.49999 |
| Toronto-3D | density | 0.5 | LG_CPAR | 66.37 ± 0.34 | 92.01 ± 0.43 | +0.62 ± 0.17 | 2.68 ± 0.16 | 0.49999 |
| Toronto-3D | density | 0.75 | E0 | 60.77 ± 1.08 | 89.13 ± 0.92 | +0.00 ± 0.00 | 7.40 ± 0.22 | 0.74997 |
| Toronto-3D | density | 0.75 | E1 | 62.49 ± 1.94 | 87.89 ± 1.03 | +1.71 ± 0.89 | 6.74 ± 0.41 | 0.74997 |
| Toronto-3D | density | 0.75 | E2 | 61.38 ± 1.18 | 89.17 ± 1.00 | +0.61 ± 0.12 | 7.83 ± 0.38 | 0.74997 |
| Toronto-3D | density | 0.75 | E3_CPAR | 61.40 ± 1.16 | 89.35 ± 0.95 | +0.63 ± 0.12 | 7.87 ± 0.37 | 0.74997 |
| Toronto-3D | density | 0.75 | LG_CPAR | 61.45 ± 1.20 | 89.17 ± 1.02 | +0.68 ± 0.15 | 7.85 ± 0.38 | 0.74997 |
| Toronto-3D | dropout | 0.1 | E0 | 67.92 ± 0.48 | 94.07 ± 0.04 | +0.00 ± 0.00 | 0.12 ± 0.47 | 0.10005 |
| Toronto-3D | dropout | 0.1 | E1 | 69.26 ± 0.12 | 91.02 ± 0.15 | +1.34 ± 0.52 | -0.17 ± 0.13 | 0.10005 |
| Toronto-3D | dropout | 0.1 | E2 | 68.76 ± 0.56 | 93.52 ± 0.03 | +0.84 ± 0.08 | 0.41 ± 0.56 | 0.10005 |
| Toronto-3D | dropout | 0.1 | E3_CPAR | 68.89 ± 0.52 | 93.64 ± 0.02 | +0.97 ± 0.04 | 0.35 ± 0.52 | 0.10005 |
| Toronto-3D | dropout | 0.1 | LG_CPAR | 68.93 ± 0.51 | 93.60 ± 0.01 | +1.01 ± 0.06 | 0.34 ± 0.51 | 0.10005 |
| Toronto-3D | dropout | 0.3 | E0 | 67.11 ± 0.56 | 93.68 ± 0.11 | +0.00 ± 0.00 | 0.94 ± 0.56 | 0.30001 |
| Toronto-3D | dropout | 0.3 | E1 | 68.05 ± 0.63 | 90.24 ± 0.22 | +0.94 ± 0.08 | 1.04 ± 0.61 | 0.30001 |
| Toronto-3D | dropout | 0.3 | E2 | 67.79 ± 0.60 | 93.23 ± 0.17 | +0.68 ± 0.11 | 1.37 ± 0.59 | 0.30001 |
| Toronto-3D | dropout | 0.3 | E3_CPAR | 67.82 ± 0.55 | 93.32 ± 0.16 | +0.71 ± 0.09 | 1.43 ± 0.55 | 0.30001 |
| Toronto-3D | dropout | 0.3 | LG_CPAR | 67.91 ± 0.57 | 93.26 ± 0.18 | +0.80 ± 0.08 | 1.37 ± 0.56 | 0.30001 |
| Toronto-3D | dropout | 0.5 | E0 | 65.27 ± 0.80 | 92.23 ± 0.33 | +0.00 ± 0.00 | 2.77 ± 0.82 | 0.49998 |
| Toronto-3D | dropout | 0.5 | E1 | 66.36 ± 0.65 | 89.01 ± 0.26 | +1.09 ± 0.45 | 2.72 ± 0.65 | 0.49998 |
| Toronto-3D | dropout | 0.5 | E2 | 65.72 ± 0.64 | 91.87 ± 0.30 | +0.45 ± 0.17 | 3.43 ± 0.66 | 0.49998 |
| Toronto-3D | dropout | 0.5 | E3_CPAR | 65.74 ± 0.68 | 92.08 ± 0.30 | +0.47 ± 0.15 | 3.49 ± 0.68 | 0.49998 |
| Toronto-3D | dropout | 0.5 | LG_CPAR | 65.72 ± 0.66 | 91.93 ± 0.30 | +0.45 ± 0.16 | 3.53 ± 0.67 | 0.49998 |
| Toronto-3D | noise | 0.01 | E0 | 68.88 ± 0.19 | 93.88 ± 0.11 | +0.00 ± 0.00 | -0.84 ± 0.19 | 0.01 |
| Toronto-3D | noise | 0.01 | E1 | 69.86 ± 0.40 | 93.17 ± 0.20 | +0.98 ± 0.32 | -0.78 ± 0.40 | 0.01 |
| Toronto-3D | noise | 0.01 | E2 | 69.47 ± 0.23 | 93.87 ± 0.10 | +0.58 ± 0.05 | -0.30 ± 0.23 | 0.01 |
| Toronto-3D | noise | 0.01 | E3_CPAR | 69.31 ± 0.27 | 94.16 ± 0.10 | +0.43 ± 0.12 | -0.07 ± 0.27 | 0.01 |
| Toronto-3D | noise | 0.01 | LG_CPAR | 69.54 ± 0.21 | 93.55 ± 0.09 | +0.66 ± 0.03 | -0.28 ± 0.21 | 0.01 |
| Toronto-3D | noise | 0.03 | E0 | 54.56 ± 0.28 | 72.85 ± 0.73 | +0.00 ± 0.00 | 13.49 ± 0.28 | 0.03 |
| Toronto-3D | noise | 0.03 | E1 | 55.70 ± 0.47 | 73.54 ± 0.73 | +1.14 ± 0.40 | 13.38 ± 0.47 | 0.03 |
| Toronto-3D | noise | 0.03 | E2 | 55.31 ± 0.26 | 73.07 ± 0.74 | +0.75 ± 0.03 | 13.85 ± 0.26 | 0.03 |
| Toronto-3D | noise | 0.03 | E3_CPAR | 54.89 ± 0.27 | 72.24 ± 0.73 | +0.33 ± 0.04 | 14.35 ± 0.27 | 0.03 |
| Toronto-3D | noise | 0.03 | LG_CPAR | 54.88 ± 0.25 | 71.87 ± 0.72 | +0.32 ± 0.04 | 14.38 ± 0.25 | 0.03 |
| Toronto-3D | noise | 0.05 | E0 | 35.42 ± 0.74 | 39.02 ± 0.44 | +0.00 ± 0.00 | 32.63 ± 0.74 | 0.04999 |
| Toronto-3D | noise | 0.05 | E1 | 36.60 ± 0.55 | 39.32 ± 0.43 | +1.18 ± 0.34 | 32.48 ± 0.55 | 0.04999 |
| Toronto-3D | noise | 0.05 | E2 | 35.95 ± 0.87 | 39.16 ± 0.44 | +0.53 ± 0.23 | 33.22 ± 0.87 | 0.04999 |
| Toronto-3D | noise | 0.05 | E3_CPAR | 35.79 ± 0.86 | 39.20 ± 0.43 | +0.37 ± 0.23 | 33.45 ± 0.86 | 0.04999 |
| Toronto-3D | noise | 0.05 | LG_CPAR | 35.95 ± 0.83 | 39.07 ± 0.43 | +0.53 ± 0.23 | 33.32 ± 0.83 | 0.04999 |
| Toronto-3D | occlusion | 0.1 | E0 | 68.21 ± 1.02 | 94.42 ± 0.25 | +0.00 ± 0.00 | -0.22 ± 0.77 | 0.12189 |
| Toronto-3D | occlusion | 0.1 | E1 | 69.17 ± 1.00 | 91.45 ± 0.28 | +0.96 ± 0.33 | -0.52 ± 0.67 | 0.12189 |
| Toronto-3D | occlusion | 0.1 | E2 | 69.16 ± 0.99 | 93.88 ± 0.18 | +0.95 ± 0.04 | -0.19 ± 0.68 | 0.12189 |
| Toronto-3D | occlusion | 0.1 | E3_CPAR | 69.21 ± 1.01 | 94.00 ± 0.20 | +1.01 ± 0.02 | -0.16 ± 0.70 | 0.12189 |
| Toronto-3D | occlusion | 0.1 | LG_CPAR | 69.27 ± 0.98 | 93.99 ± 0.20 | +1.06 ± 0.06 | -0.19 ± 0.66 | 0.12189 |
| Toronto-3D | occlusion | 0.2 | E0 | 67.68 ± 0.74 | 94.43 ± 0.31 | +0.00 ± 0.00 | -0.06 ± 0.40 | 0.21282 |
| Toronto-3D | occlusion | 0.2 | E1 | 68.57 ± 0.99 | 91.45 ± 0.55 | +0.89 ± 0.25 | -0.04 ± 0.44 | 0.21282 |
| Toronto-3D | occlusion | 0.2 | E2 | 68.67 ± 0.77 | 93.93 ± 0.35 | +0.99 ± 0.10 | -0.02 ± 0.28 | 0.21282 |
| Toronto-3D | occlusion | 0.2 | E3_CPAR | 68.67 ± 0.75 | 94.06 ± 0.33 | +0.99 ± 0.06 | 0.08 ± 0.29 | 0.21282 |
| Toronto-3D | occlusion | 0.2 | LG_CPAR | 68.74 ± 0.76 | 94.01 ± 0.37 | +1.06 ± 0.09 | 0.05 ± 0.26 | 0.21282 |
| Toronto-3D | occlusion | 0.3 | E0 | 67.37 ± 0.58 | 93.87 ± 0.07 | +0.00 ± 0.00 | 0.34 ± 0.63 | 0.30857 |
| Toronto-3D | occlusion | 0.3 | E1 | 68.20 ± 0.46 | 91.11 ± 0.31 | +0.83 ± 0.22 | 0.34 ± 0.21 | 0.30857 |
| Toronto-3D | occlusion | 0.3 | E2 | 68.30 ± 0.59 | 93.57 ± 0.04 | +0.93 ± 0.07 | 0.42 ± 0.55 | 0.30857 |
| Toronto-3D | occlusion | 0.3 | E3_CPAR | 68.30 ± 0.59 | 93.66 ± 0.06 | +0.93 ± 0.09 | 0.52 ± 0.56 | 0.30857 |
| Toronto-3D | occlusion | 0.3 | LG_CPAR | 68.38 ± 0.61 | 93.63 ± 0.06 | +1.01 ± 0.09 | 0.52 ± 0.56 | 0.30857 |
| Paris-Lille-3D | density | 0.25 | E0 | 81.42 ± 1.12 | 98.50 ± 0.17 | +0.00 ± 0.00 | -1.03 ± 0.70 | 0.25005 |
| Paris-Lille-3D | density | 0.25 | E1 | 82.43 ± 1.69 | 98.52 ± 0.18 | +1.02 ± 0.59 | -0.85 ± 1.14 | 0.25005 |
| Paris-Lille-3D | density | 0.25 | E2 | 82.34 ± 1.52 | 98.52 ± 0.17 | +0.92 ± 0.52 | -0.78 ± 1.11 | 0.25005 |
| Paris-Lille-3D | density | 0.25 | E3_CPAR | 82.57 ± 1.72 | 98.54 ± 0.18 | +1.15 ± 0.63 | -0.85 ± 1.22 | 0.25005 |
| Paris-Lille-3D | density | 0.25 | LG_CPAR | 82.72 ± 1.82 | 98.52 ± 0.20 | +1.30 ± 0.83 | -0.85 ± 1.34 | 0.25005 |
| Paris-Lille-3D | density | 0.5 | E0 | 77.10 ± 5.48 | 98.21 ± 0.05 | +0.00 ± 0.00 | 1.42 ± 3.66 | 0.50004 |
| Paris-Lille-3D | density | 0.5 | E1 | 78.21 ± 5.73 | 98.27 ± 0.06 | +1.11 ± 0.34 | 1.43 ± 4.19 | 0.50004 |
| Paris-Lille-3D | density | 0.5 | E2 | 78.43 ± 5.74 | 98.28 ± 0.06 | +1.34 ± 0.41 | 1.23 ± 4.03 | 0.50004 |
| Paris-Lille-3D | density | 0.5 | E3_CPAR | 78.39 ± 5.81 | 98.27 ± 0.06 | +1.29 ± 0.41 | 1.28 ± 4.29 | 0.50004 |
| Paris-Lille-3D | density | 0.5 | LG_CPAR | 78.46 ± 5.90 | 98.26 ± 0.08 | +1.36 ± 0.45 | 1.59 ± 4.35 | 0.50004 |
| Paris-Lille-3D | density | 0.75 | E0 | 77.47 ± 1.85 | 98.29 ± 0.24 | +0.00 ± 0.00 | 2.64 ± 0.57 | 0.74996 |
| Paris-Lille-3D | density | 0.75 | E1 | 78.33 ± 2.72 | 98.31 ± 0.27 | +0.86 ± 0.88 | 3.04 ± 1.00 | 0.74996 |
| Paris-Lille-3D | density | 0.75 | E2 | 78.56 ± 2.08 | 98.34 ± 0.24 | +1.09 ± 0.24 | 2.80 ± 0.48 | 0.74996 |
| Paris-Lille-3D | density | 0.75 | E3_CPAR | 78.94 ± 2.30 | 98.35 ± 0.26 | +1.47 ± 0.46 | 2.56 ± 0.62 | 0.74996 |
| Paris-Lille-3D | density | 0.75 | LG_CPAR | 78.55 ± 2.39 | 98.31 ± 0.26 | +1.08 ± 0.55 | 3.06 ± 0.77 | 0.74996 |
| Paris-Lille-3D | dropout | 0.1 | E0 | 80.15 ± 0.38 | 98.34 ± 0.02 | +0.00 ± 0.00 | -0.12 ± 0.36 | 0.10003 |
| Paris-Lille-3D | dropout | 0.1 | E1 | 80.98 ± 0.16 | 98.35 ± 0.04 | +0.83 ± 0.32 | 0.20 ± 0.15 | 0.10003 |
| Paris-Lille-3D | dropout | 0.1 | E2 | 81.08 ± 0.17 | 98.37 ± 0.03 | +0.93 ± 0.31 | 0.14 ± 0.17 | 0.10003 |
| Paris-Lille-3D | dropout | 0.1 | E3_CPAR | 81.09 ± 0.37 | 98.38 ± 0.03 | +0.94 ± 0.24 | 0.18 ± 0.37 | 0.10003 |
| Paris-Lille-3D | dropout | 0.1 | LG_CPAR | 81.43 ± 0.32 | 98.37 ± 0.02 | +1.28 ± 0.31 | 0.08 ± 0.30 | 0.10003 |
| Paris-Lille-3D | dropout | 0.3 | E0 | 81.17 ± 0.48 | 98.41 ± 0.04 | +0.00 ± 0.00 | -1.16 ± 0.50 | 0.29997 |
| Paris-Lille-3D | dropout | 0.3 | E1 | 81.92 ± 0.28 | 98.41 ± 0.01 | +0.75 ± 0.75 | -0.79 ± 0.26 | 0.29997 |
| Paris-Lille-3D | dropout | 0.3 | E2 | 82.04 ± 0.14 | 98.42 ± 0.01 | +0.86 ± 0.62 | -0.83 ± 0.13 | 0.29997 |
| Paris-Lille-3D | dropout | 0.3 | E3_CPAR | 82.10 ± 0.03 | 98.44 ± 0.01 | +0.92 ± 0.45 | -0.84 ± 0.04 | 0.29997 |
| Paris-Lille-3D | dropout | 0.3 | LG_CPAR | 82.27 ± 0.21 | 98.42 ± 0.02 | +1.10 ± 0.69 | -0.78 ± 0.20 | 0.29997 |
| Paris-Lille-3D | dropout | 0.5 | E0 | 81.16 ± 0.51 | 98.41 ± 0.04 | +0.00 ± 0.00 | -1.06 ± 0.50 | 0.50003 |
| Paris-Lille-3D | dropout | 0.5 | E1 | 82.11 ± 0.19 | 98.43 ± 0.03 | +0.94 ± 0.32 | -0.87 ± 0.17 | 0.50003 |
| Paris-Lille-3D | dropout | 0.5 | E2 | 82.10 ± 0.44 | 98.45 ± 0.03 | +0.94 ± 0.41 | -0.85 ± 0.43 | 0.50003 |
| Paris-Lille-3D | dropout | 0.5 | E3_CPAR | 82.16 ± 0.30 | 98.46 ± 0.03 | +1.00 ± 0.41 | -0.85 ± 0.31 | 0.50003 |
| Paris-Lille-3D | dropout | 0.5 | LG_CPAR | 82.20 ± 0.50 | 98.43 ± 0.05 | +1.04 ± 0.26 | -0.65 ± 0.49 | 0.50003 |
| Paris-Lille-3D | noise | 0.01 | E0 | 80.05 ± 0.59 | 98.35 ± 0.05 | +0.00 ± 0.00 | -0.02 ± 0.59 | 0.01 |
| Paris-Lille-3D | noise | 0.01 | E1 | 79.88 ± 1.24 | 98.33 ± 0.07 | -0.17 ± 0.75 | 1.30 ± 1.24 | 0.01 |
| Paris-Lille-3D | noise | 0.01 | E2 | 80.30 ± 0.94 | 98.36 ± 0.06 | +0.24 ± 0.46 | 0.93 ± 0.94 | 0.01 |
| Paris-Lille-3D | noise | 0.01 | E3_CPAR | 80.47 ± 1.05 | 98.37 ± 0.06 | +0.41 ± 0.47 | 0.81 ± 1.05 | 0.01 |
| Paris-Lille-3D | noise | 0.01 | LG_CPAR | 80.69 ± 1.04 | 98.35 ± 0.06 | +0.64 ± 0.48 | 0.82 ± 1.04 | 0.01 |
| Paris-Lille-3D | noise | 0.03 | E0 | 67.29 ± 0.30 | 97.08 ± 0.05 | +0.00 ± 0.00 | 12.75 ± 0.30 | 0.03 |
| Paris-Lille-3D | noise | 0.03 | E1 | 65.91 ± 0.17 | 97.03 ± 0.03 | -1.38 ± 0.19 | 15.27 ± 0.17 | 0.03 |
| Paris-Lille-3D | noise | 0.03 | E2 | 65.62 ± 0.07 | 97.05 ± 0.03 | -1.67 ± 0.32 | 15.60 ± 0.07 | 0.03 |
| Paris-Lille-3D | noise | 0.03 | E3_CPAR | 65.79 ± 0.18 | 97.05 ± 0.03 | -1.50 ± 0.15 | 15.49 ± 0.18 | 0.03 |
| Paris-Lille-3D | noise | 0.03 | LG_CPAR | 65.82 ± 0.11 | 97.06 ± 0.03 | -1.47 ± 0.24 | 15.69 ± 0.11 | 0.03 |
| Paris-Lille-3D | noise | 0.05 | E0 | 40.00 ± 0.23 | 90.87 ± 0.24 | +0.00 ± 0.00 | 40.03 ± 0.23 | 0.05 |
| Paris-Lille-3D | noise | 0.05 | E1 | 38.62 ± 0.40 | 91.12 ± 0.24 | -1.39 ± 0.30 | 42.56 ± 0.40 | 0.05 |
| Paris-Lille-3D | noise | 0.05 | E2 | 39.11 ± 0.31 | 91.16 ± 0.23 | -0.89 ± 0.19 | 42.11 ± 0.31 | 0.05 |
| Paris-Lille-3D | noise | 0.05 | E3_CPAR | 39.45 ± 0.24 | 91.04 ± 0.23 | -0.55 ± 0.03 | 41.83 ± 0.24 | 0.05 |
| Paris-Lille-3D | noise | 0.05 | LG_CPAR | 39.16 ± 0.28 | 91.17 ± 0.24 | -0.84 ± 0.12 | 42.35 ± 0.28 | 0.05 |
| Paris-Lille-3D | occlusion | 0.1 | E0 | 81.15 ± 1.11 | 98.49 ± 0.19 | +0.00 ± 0.00 | 0.04 ± 0.27 | 0.10657 |
| Paris-Lille-3D | occlusion | 0.1 | E1 | 82.16 ± 1.50 | 98.52 ± 0.20 | +1.01 ± 0.41 | 0.50 ± 0.42 | 0.10657 |
| Paris-Lille-3D | occlusion | 0.1 | E2 | 81.89 ± 1.39 | 98.53 ± 0.20 | +0.74 ± 0.29 | 0.63 ± 0.45 | 0.10657 |
| Paris-Lille-3D | occlusion | 0.1 | E3_CPAR | 82.15 ± 1.43 | 98.54 ± 0.20 | +1.00 ± 0.32 | 0.48 ± 0.45 | 0.10657 |
| Paris-Lille-3D | occlusion | 0.1 | LG_CPAR | 82.19 ± 1.25 | 98.52 ± 0.19 | +1.04 ± 0.38 | 0.55 ± 0.58 | 0.10657 |
| Paris-Lille-3D | occlusion | 0.2 | E0 | 79.40 ± 2.56 | 98.36 ± 0.23 | +0.00 ± 0.00 | 0.72 ± 0.57 | 0.20353 |
| Paris-Lille-3D | occlusion | 0.2 | E1 | 80.52 ± 1.97 | 98.40 ± 0.21 | +1.12 ± 0.59 | 1.17 ± 0.52 | 0.20353 |
| Paris-Lille-3D | occlusion | 0.2 | E2 | 80.59 ± 1.86 | 98.41 ± 0.20 | +1.19 ± 0.71 | 0.95 ± 0.50 | 0.20353 |
| Paris-Lille-3D | occlusion | 0.2 | E3_CPAR | 80.44 ± 2.12 | 98.42 ± 0.21 | +1.04 ± 0.46 | 1.20 ± 0.59 | 0.20353 |
| Paris-Lille-3D | occlusion | 0.2 | LG_CPAR | 80.73 ± 1.87 | 98.39 ± 0.21 | +1.33 ± 0.74 | 1.15 ± 0.28 | 0.20353 |
| Paris-Lille-3D | occlusion | 0.3 | E0 | 79.31 ± 2.39 | 98.34 ± 0.21 | +0.00 ± 0.00 | 0.96 ± 2.48 | 0.30305 |
| Paris-Lille-3D | occlusion | 0.3 | E1 | 80.10 ± 2.79 | 98.34 ± 0.22 | +0.80 ± 0.41 | 1.42 ± 2.83 | 0.30305 |
| Paris-Lille-3D | occlusion | 0.3 | E2 | 80.35 ± 2.89 | 98.39 ± 0.21 | +1.04 ± 0.52 | 1.17 ± 2.71 | 0.30305 |
| Paris-Lille-3D | occlusion | 0.3 | E3_CPAR | 79.85 ± 3.38 | 98.38 ± 0.21 | +0.55 ± 0.99 | 1.75 ± 3.28 | 0.30305 |
| Paris-Lille-3D | occlusion | 0.3 | LG_CPAR | 80.55 ± 3.01 | 98.38 ± 0.20 | +1.24 ± 0.70 | 1.15 ± 3.01 | 0.30305 |

## 9. Trả lời câu hỏi nghiên cứu

### 9.1 Mười câu hỏi của giao thức Stage 11

Các câu trả lời được sinh từ quy tắc đã khai báo trước, bằng tiếng Anh, trong `STAGE11_COMPLETE_REPORT_EN.md`, mục "Research questions". Tóm tắt:

1. Độ trễ của E1/LG-CPAR theo kích thước đầu vào: đã đo (mục 7). Head chạy trong cỡ mili-giây.
2. Chi phí của phần điều biến bằng ngôn ngữ: so với E2, LG-CPAR tốn thêm cỡ 0,14–0,32 ms ở mức head; so với Neutral Prior thì không đáng kể (cùng kiến trúc).
3. Độ ổn định của 6 kiến trúc qua 3 seed: xem T11B_04.
   - Toronto: ổn định nhất là DGCNN, kém nhất là PTv3.
   - Paris: ổn định nhất là LitePT, kém nhất là KPConv (SD 3,94 pp).
4. LG-CPAR có hiệu quả trên nhiều kiến trúc không: có, ở mức mô tả. 12/12 ô dương ở mọi seed trên held-out (11/12 với ngưỡng hoà ±0,05 pp). Không có khẳng định ý nghĩa thống kê.
5. Lợi nhiều nhất: KPConv (Toronto), KPConv (Paris).
6. Lợi ít nhất: LitePT (Toronto), RandLA-Net (Paris). Không ô nào có trung bình âm.
7. Độ bền: không cải thiện. Mức tăng được giữ một phần, và âm dưới nhiễu Gaussian mạnh trên Paris (mục 8).
8. Hiệu quả tham số: head 110–143 nghìn tham số, tức 0,26–14,6 % số tham số của backbone đóng băng.
   - Chi phí chính không nằm ở tham số mà ở việc tính cache đặc trưng và ngữ cảnh.
9. Nút thắt tính toán:
   - Với E0 và Selective Context, backbone chiếm khoảng 87–98 % thời gian.
   - Với E1 và Full Context, việc tính descriptor ngữ cảnh chiếm khoảng 52–57 % và backbone khoảng 38–42 %.
10. Kết luận đủ bằng chứng: xem mục 10.

### 9.2 Mười câu hỏi bổ sung

1. **LG-CPAR có cải thiện cả 6 backbone không?** Có về trung bình: không ô nào có trung bình âm. Theo từng seed: held-out 12/12 ô dương ở mọi seed (11/12 với ngưỡng ±0,05 pp).
   - Validation: 11/12 ô dương ở mọi seed. Cặp âm: LitePT / Toronto-3D seed 123 (-0.08 pp).
2. **Có nhất quán qua 3 seed không?** Có: held-out 36/36 cặp dương (35 vượt +0,05 pp); validation 35/36.
   - Mức tăng dao động đáng kể theo seed (xem cột SD).
3. **Backbone nào hưởng lợi nhiều nhất?** KPConv ở Toronto (+1.53 ± 0.39 pp) và KPConv ở Paris (+3.59 ± 0.99 pp).
   - LitePT và RandLA-Net hưởng lợi ít nhất ở cả hai dataset. PTv3 hưởng lợi ít ở Toronto nhưng ở mức trung bình ở Paris.
4. **LLM có lợi thế độc lập so với Neutral Prior không?** Không chứng minh được.
   - Held-out: +0.019 pp, CI [-0.085, +0.123].
   - Validation: +0.004 pp, CI [-0.038, +0.047].
5. **Phương pháp có cải thiện độ bền không?** Không. Mức tăng được giữ một phần dưới dropout/mật độ/che khuất, và âm dưới nhiễu Gaussian mạnh.
6. **Các trường hợp thất bại:**
   - Nhiễu Gaussian mạnh (Paris, mức tăng âm).
   - OA giảm và số điểm sửa ròng âm ở một số cặp seed: mIoU tăng nhưng OA giảm.
   - Mức tăng nhỏ trên LitePT/RandLA-Net ở Toronto.
   - LG-CPAR thua Neutral Prior ở 12/36 cặp seed trên held-out (0 ô có khoảng tin cậy 3 seed nằm hẳn dưới 0).
   - Lớp Road_marking/lớp hiếm vẫn còn khoảng trống so với oracle top-2.
7. **Chi phí thời gian chạy thêm vào:** so với E0, Full Context +134.4 % (Toronto) và +133.8 % (Paris); Selective Context +11.7 % và +10.1 %. Riêng head chỉ dưới 3,3 ms.
8. **Selective Context có tương đương Full Context không?** CHƯA KIỂM CHỨNG.
   - Thời gian chạy đã đo. Độ chính xác và đầu ra chưa được so sánh.
9. **Kết quả nào ủng hộ các đóng góp của bài báo?**
   - LG-CPAR là một module tinh chỉnh hậu kỳ cắm vào được, cải thiện mIoU một cách nhất quán trên 6 backbone đóng băng, 2 dataset và 3 seed.
   - Chi phí tham số và độ trễ của head nhỏ.
   - Selective Context giảm thời gian chạy (đã đo).
   - Đóng góp riêng của LLM không được ủng hộ.
10. **Còn thiếu bằng chứng gì trước khi nộp?**
    - Phép so sánh tương đương Full và Selective (đầu ra, mIoU/OA).
    - Kiểm định trên tập chưa từng chạm tới (held-out đã được xem).
    - Độ bền trên nhiều backbone hơn hoặc với Robo3D.
    - Nhiều cảnh độc lập hơn để có suy diễn thống kê.
    - Ablation LLM so với Rule prior trên nhiều backbone (Rule prior chỉ có ở giao thức lịch sử).

## 10. Phân loại bằng chứng

- **Đã chứng minh (mô tả, 3 seed):**
  - Mức tăng mIoU của LG-CPAR trên 6 backbone × 2 dataset.
  - Độ trễ head cỡ mili-giây và chi phí tham số nhỏ.
  - Thời gian chạy E0/E1/Full/Selective (11A).
  - Độ ổn định đa seed của 6 baseline.
- **Sơ bộ:**
  - Độ bền (chỉ PointNet++ seed 42).
  - Khác biệt theo lớp.
  - Mức tăng theo backbone (xếp hạng mô tả).
- **Không được ủng hộ:**
  - Lợi thế độc lập của prior LLM.
  - "Cải thiện độ bền".
  - "Selective Context giữ nguyên độ chính xác".
  - Mọi khẳng định SOTA: PTv3/LitePT gốc vẫn mạnh hơn PointNet++ + LG-CPAR.

## 11. Tệp kết quả

- Bảng:
  - `results/stage11/tables/T11A_*`, `T11B_*`, `T11C_*`, `T11D_*` (sinh bởi aggregate).
  - `T11E_*` (tổng hợp cuối, sinh bởi consolidate).
- Hình:
  - `results/stage11/figures/Fig11*` và `FigS11_*`, dạng PNG 600 dpi + PDF + SVG.
  - Dữ liệu vẽ hình nằm trong `figures/data`.
  - Kiểm tra giá trị hình: `audits/FIGURE_VALUE_CHECK.json`.
- Báo cáo:
  - `STAGE11_COMPLETE_REPORT_EN.md`
  - `STAGE11_COMPLETE_REPORT.html`
  - `PointCloud_Complete_Research_Report_Stage00_11.html`
  - `STAGE11_EXECUTIVE_SUMMARY.md`
  - `STAGE11_PAPER_RECOMMENDATIONS.md`
- Workbook: `Stage11_Complete_Evaluation.xlsx`.
