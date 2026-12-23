# Stage 11 - Tóm tắt điều hành

_2026-12-23T10:42:34+07:00; mọi số đọc từ results/stage11/tables._

- **Trạng thái:** `STAGE11_PARTIAL_COMPLETE`.
  - 264/264 job hợp lệ, 0 lỗi.
  - 24 run huấn luyện mới, 103.6 giờ GPU.
  - Kiểm định: 764 PASS / 16 FAIL. Các FAIL là kiểm tra căn chỉnh quá chặt: khác biệt giao thức có chủ đích của PointNet++, và sai số không tất định ≤ 0,006 % voxel. Không ảnh hưởng kết quả.
- **Tổng quát hoá:** LG-CPAR tăng mIoU held-out ở **12/12** ô backbone × dataset, ở mọi seed (36/36 cặp seed; 11/12 ô nếu coi |Δ| ≤ 0,05 pp là hoà).
  - Toronto: +0.27 đến +1.53 pp.
  - Paris: +0.94 đến +3.59 pp.
  - Lợi nhiều nhất: KPConv / KPConv.
  - Lợi ít nhất: LitePT / RandLA-Net.
- **Đóng góp riêng của LLM:** KHÔNG được chứng minh.
  - LG − Neutral trên held-out: +0.019 pp, CI [-0.085, +0.123].
  - Validation: +0.004 pp.
  - Mức tăng chủ yếu đến từ kiến trúc tinh chỉnh (Neutral Prior đạt gần như tương đương).
- **Độ bền (chỉ PointNet++ seed 42):** mức tăng được giữ một phần dưới dropout, mật độ thay đổi và che khuất. Âm dưới nhiễu Gaussian mạnh trên Paris. Không cải thiện retention.
- **Thời gian chạy (11A, warm, cả cảnh):** Full Context +134.4 % / +133.8 % so với E0. Selective +11.7 % / +10.1 % (Toronto / Paris).
- **Selective vs Full:** thời gian đã đo. Tương đương về đầu ra và độ chính xác **chưa kiểm chứng**.
- **Hệ quả cho bài báo:**
  - Giữ khẳng định "module tinh chỉnh cắm vào được, tổng quát trên 6 backbone, chi phí head nhỏ".
  - Bỏ hoặc sửa các khẳng định về lợi ích riêng của LLM, về độ bền, và về việc Selective giữ nguyên độ chính xác.
  - Không khẳng định SOTA.
