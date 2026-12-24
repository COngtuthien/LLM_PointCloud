# Stage 11F - Suy luận single-pass, tương đương Selective Context và benchmark hiệu năng có kiểm soát

**Trạng thái:** `STAGE11F_COMPLETED` · job độ chính xác/kiểm định hoàn tất: có · đơn vị đo thời gian hoàn tất: 116/116 (bị chặn/lỗi: 0) · tạo lúc 2026-12-24T10:56:23+07:00

**Phạm vi.** Stage 11F không huấn luyện mô hình nào, không sửa checkpoint, không gọi LLM/API trả phí. Suy luận single-pass dùng đúng thủ tục coverage inference của baseline (Experiment.infer: khối 16.384 voxel, 4.096 điểm ngẫu nhiên mỗi khối, lan truyền láng giềng gần nhất, trung bình các khối chồng lấn). Mọi logit, đặc trưng, ứng viên, độ bất định và context descriptor của các dòng single-pass được tính lại từ đầu ra single-pass; không dùng lại đặc trưng multipass.

**Lưu ý dịch chuyển phân phối.** Các refinement head đều được huấn luyện trên đặc trưng multipass_r2. Áp dụng chúng lên đặc trưng single-pass là thí nghiệm chuyển giao chỉ-suy-luận (inference-only transfer) và có thể chịu dịch chuyển phân phối. Ngưỡng 0,5, gate 5 %, chuẩn hoá context, knowledge bank LLM và trọng số đều giữ nguyên; không có tham số nào được chỉnh trên held-out.

**Hai họ giao thức được tách riêng:** (i) giao thức Stage 11 với backbone huấn luyện độc lập (seed 42/123/2027, seed head = seed backbone; E3-CPAR và LG-CPAR có cả 3 seed, E1 và E2 chỉ có seed 42 nên n = 1); (ii) giao thức lịch sử: backbone seed 42 cố định, head seed 42/123/2027.

**Đo thời gian có kiểm soát:** checkpoint seed 42, RTX 3090; một phép đo chỉ hợp lệ khi `nvidia-smi pmon` không ghi nhận tiến trình nào khác dùng SM trong suốt phép đo; phép đo bị tranh chấp được loại (giữ trong lịch sử, bảng F05c) và đo lại sau. Không trộn với số đo Stage 11A (đợt đo riêng).

**Trạng thái Stage 11 giữ nguyên:** STAGE11_PARTIAL_COMPLETE với 16 FAIL kiểm định đã được giải thích; kết quả Stage 00-11 không bị ghi lại.

## Kết luận chính

- RQ1. E1 single-pass, warm toàn cảnh held-out (khối cố định 16.384 voxel): Toronto-3D 46.59 ± 0.38 s (2931 ms); Paris-Lille-3D 64.63 ± 0.33 s (4799 ms).
- RQ2. LG-CPAR Full Context single-pass, warm toàn cảnh held-out (khối cố định 16.384 voxel): Toronto-3D 43.88 ± 0.04 s (2720 ms); Paris-Lille-3D 58.36 ± 0.38 s (4611 ms).
- RQ3. LG-CPAR Selective Context single-pass, warm toàn cảnh held-out (khối cố định 16.384 voxel): Toronto-3D 9.34 ± 0.05 s (801 ms); Paris-Lille-3D 12.23 ± 0.06 s (1277 ms).
- RQ4. Selective nhanh hơn Full Context: single-pass Toronto-3D 4.70x; Paris-Lille-3D 4.77x; multipass Toronto-3D 2.16x; Paris-Lille-3D 2.14x. Dự đoán giống hệt nhau.
- RQ5. LG-CPAR Selective so với E1, cùng single-pass: nhanh hơn Toronto-3D 4.99x; Paris-Lille-3D 5.29x. Mức tăng tốc đến từ việc chỉ tính context cho 5 % voxel qua gate, không phải từ prior LLM: với Full Context, LG-CPAR chỉ nhanh hơn E1 Toronto-3D 1.06x; Paris-Lille-3D 1.11x. E2 và Neutral Prior dùng cùng gate và cũng cho dự đoán không đổi với Selective Context, nhưng chưa đo runtime Selective của chúng.
- RQ6. Toronto-3D: LG-CPAR Selective single-pass (9.34 s, mIoU held-out 68.05 %, trung bình 3 seed) nhanh hơn và chính xác hơn: RandLA-Net (10.28 s, 67.94 %, <1 SD), KPConv (16.41 s, 67.95 %, <1 SD); nhanh hơn nhưng kém chính xác hơn: Point Transformer V3 (10.07 s, 72.55 %); chậm hơn nhưng chính xác hơn: PointNet++ (5.91 s, 67.47 %); chậm hơn và kém chính xác hơn: DGCNN (6.69 s, 69.28 %), LitePT (8.15 s, 73.60 %). '<1 SD' nghĩa là chênh lệch mIoU nhỏ hơn SD giữa các seed, tức chưa phải khác biệt rõ ràng về độ chính xác; PointNet++ là backbone ghép cặp, mức tăng theo từng seed xem ở Q3.
- RQ6. Paris-Lille-3D: LG-CPAR Selective single-pass (12.23 s, mIoU held-out 80.52 %, trung bình 3 seed) nhanh hơn và chính xác hơn: RandLA-Net (13.36 s, 74.31 %), KPConv (17.02 s, 70.26 %); nhanh hơn nhưng kém chính xác hơn: không có; chậm hơn nhưng chính xác hơn: PointNet++ (8.00 s, 78.08 %), DGCNN (9.09 s, 72.01 %); chậm hơn và kém chính xác hơn: Point Transformer V3 (11.75 s, 80.88 %, <1 SD), LitePT (9.21 s, 86.49 %). '<1 SD' nghĩa là chênh lệch mIoU nhỏ hơn SD giữa các seed, tức chưa phải khác biệt rõ ràng về độ chính xác; PointNet++ là backbone ghép cặp, mức tăng theo từng seed xem ở Q3.
- RQ7. Thay đổi mIoU held-out khi bỏ multipass (3 seed): LG-CPAR Toronto-3D -1.31 ± 0.26 pp; Paris-Lille-3D -1.98 ± 0.50 pp; E0 Toronto-3D -0.89 ± 0.28 pp; Paris-Lille-3D -2.18 ± 0.80 pp.
- RQ8. Hiệu quả Pareto theo mIoU validation (trung bình 3 seed) và runtime warm, mọi phương pháp: Toronto-3D: PointNet++ MSG = E0 (single-pass), LitePT; Paris-Lille-3D: PointNet++ MSG = E0 (single-pass), LitePT. Trong họ PointNet++: Toronto-3D: PointNet++ MSG = E0 (single-pass), LG-CPAR Selective Context (single-pass), LG-CPAR Selective Context (multipass_r2); Paris-Lille-3D: PointNet++ MSG = E0 (single-pass), LG-CPAR Selective Context (single-pass), E3-CPAR Neutral Prior (multipass_r2), LG-CPAR Selective Context (multipass_r2).
- RQ8 (kết luận). Khi chạy warm, LitePT vừa nhanh hơn vừa chính xác hơn LG-CPAR Selective single-pass trên cả hai dataset và cả hai split, nên là đánh đổi tốt nhất đo được trên tổng thể, với số tham số gấp khoảng 6,4 lần. LG-CPAR Selective single-pass chỉ là lựa chọn cân bằng trong họ refinement PointNet++. Thời gian cold cả tiến trình (gồm khởi động và nạp model), LG-CPAR Selective so với LitePT: Toronto-3D 11.97 s vs 13.67 s; Paris-Lille-3D 15.44 s vs 14.64 s. VRAM đỉnh: Toronto-3D 5.26 GB vs 2.24 GB; Paris-Lille-3D 6.87 GB vs 1.23 GB.
- Giới hạn. Thời gian đo trên một checkpoint (seed 42), một GPU (RTX 3090) và một cảnh held-out mỗi dataset; SD là dao động giữa các lần chạy trong một tiến trình, không phải giữa các seed hay máy. Các phương pháp có cùng phép tính Full Context (E2, Neutral Prior, LG-CPAR Full) lệch nhau tới khoảng 6 % giữa các job, nên không nên diễn giải khác biệt cỡ đó giữa các phương pháp.
- Giới hạn. Chạy cold là khởi động tiến trình mới; page cache của hệ điều hành không bị xoá.

## Trả lời các câu hỏi nghiên cứu

- Q1 Toronto-3D E0: thời gian end-to-end (warm) giảm 78.4 % khi thay multipass bằng single-pass (nhanh hơn 4.63 lần; khối cố định 16.384 voxel: 2.52 lần).
- Q1 Toronto-3D E1 Context Refinement: thời gian end-to-end (warm) giảm 31.7 % khi thay multipass bằng single-pass (nhanh hơn 1.46 lần; khối cố định 16.384 voxel: 1.31 lần).
- Q1 Toronto-3D E2 Uncertainty-Guided: thời gian end-to-end (warm) giảm 31.3 % khi thay multipass bằng single-pass (nhanh hơn 1.45 lần; khối cố định 16.384 voxel: 1.32 lần).
- Q1 Toronto-3D E3-CPAR Neutral Prior: thời gian end-to-end (warm) giảm 34.2 % khi thay multipass bằng single-pass (nhanh hơn 1.52 lần; khối cố định 16.384 voxel: 1.32 lần).
- Q1 Toronto-3D LG-CPAR Full Context: thời gian end-to-end (warm) giảm 32.1 % khi thay multipass bằng single-pass (nhanh hơn 1.47 lần; khối cố định 16.384 voxel: 1.34 lần).
- Q1 Toronto-3D LG-CPAR Selective Context: thời gian end-to-end (warm) giảm 68.8 % khi thay multipass bằng single-pass (nhanh hơn 3.20 lần; khối cố định 16.384 voxel: 2.11 lần).
- Q1 Paris-Lille-3D E0: thời gian end-to-end (warm) giảm 77.6 % khi thay multipass bằng single-pass (nhanh hơn 4.46 lần; khối cố định 16.384 voxel: 2.73 lần).
- Q1 Paris-Lille-3D E1 Context Refinement: thời gian end-to-end (warm) giảm 34.4 % khi thay multipass bằng single-pass (nhanh hơn 1.52 lần; khối cố định 16.384 voxel: 1.41 lần).
- Q1 Paris-Lille-3D E2 Uncertainty-Guided: thời gian end-to-end (warm) giảm 29.8 % khi thay multipass bằng single-pass (nhanh hơn 1.43 lần; khối cố định 16.384 voxel: 1.39 lần).
- Q1 Paris-Lille-3D E3-CPAR Neutral Prior: thời gian end-to-end (warm) giảm 28.5 % khi thay multipass bằng single-pass (nhanh hơn 1.40 lần; khối cố định 16.384 voxel: 1.36 lần).
- Q1 Paris-Lille-3D LG-CPAR Full Context: thời gian end-to-end (warm) giảm 32.6 % khi thay multipass bằng single-pass (nhanh hơn 1.48 lần; khối cố định 16.384 voxel: 1.32 lần).
- Q1 Paris-Lille-3D LG-CPAR Selective Context: thời gian end-to-end (warm) giảm 69.8 % khi thay multipass bằng single-pass (nhanh hơn 3.31 lần; khối cố định 16.384 voxel: 2.30 lần).
- Q2 Toronto-3D heldout E0: mIoU single-pass − multipass = -0.89 ± 0.28 pp trên 3 seed backbone (khoảng -1.06 … -0.56).
- Q2 Toronto-3D heldout E1 Context Refinement: mIoU single-pass − multipass = -1.89 (n=1) pp trên 1 seed backbone (khoảng -1.89 … -1.89).
- Q2 Toronto-3D heldout E2 Uncertainty-Guided: mIoU single-pass − multipass = -1.48 (n=1) pp trên 1 seed backbone (khoảng -1.48 … -1.48).
- Q2 Toronto-3D heldout E3-CPAR Neutral Prior: mIoU single-pass − multipass = -1.41 ± 0.15 pp trên 3 seed backbone (khoảng -1.53 … -1.24).
- Q2 Toronto-3D heldout LG-CPAR Full Context: mIoU single-pass − multipass = -1.31 ± 0.26 pp trên 3 seed backbone (khoảng -1.48 … -1.01).
- Q2 Toronto-3D heldout LG-CPAR Selective Context: mIoU single-pass − multipass = -1.31 ± 0.26 pp trên 3 seed backbone (khoảng -1.48 … -1.01).
- Q2 Toronto-3D validation E0: mIoU single-pass − multipass = +0.08 ± 0.46 pp trên 3 seed backbone (khoảng -0.45 … +0.37).
- Q2 Toronto-3D validation E1 Context Refinement: mIoU single-pass − multipass = -1.12 (n=1) pp trên 1 seed backbone (khoảng -1.12 … -1.12).
- Q2 Toronto-3D validation E2 Uncertainty-Guided: mIoU single-pass − multipass = -0.62 (n=1) pp trên 1 seed backbone (khoảng -0.62 … -0.62).
- Q2 Toronto-3D validation E3-CPAR Neutral Prior: mIoU single-pass − multipass = -0.24 ± 0.38 pp trên 3 seed backbone (khoảng -0.65 … +0.11).
- Q2 Toronto-3D validation LG-CPAR Full Context: mIoU single-pass − multipass = -0.21 ± 0.45 pp trên 3 seed backbone (khoảng -0.73 … +0.13).
- Q2 Toronto-3D validation LG-CPAR Selective Context: mIoU single-pass − multipass = -0.21 ± 0.45 pp trên 3 seed backbone (khoảng -0.73 … +0.13).
- Q2 Paris-Lille-3D heldout E0: mIoU single-pass − multipass = -2.18 ± 0.80 pp trên 3 seed backbone (khoảng -3.09 … -1.59).
- Q2 Paris-Lille-3D heldout E1 Context Refinement: mIoU single-pass − multipass = -1.33 (n=1) pp trên 1 seed backbone (khoảng -1.33 … -1.33).
- Q2 Paris-Lille-3D heldout E2 Uncertainty-Guided: mIoU single-pass − multipass = -1.38 (n=1) pp trên 1 seed backbone (khoảng -1.38 … -1.38).
- Q2 Paris-Lille-3D heldout E3-CPAR Neutral Prior: mIoU single-pass − multipass = -2.12 ± 0.26 pp trên 3 seed backbone (khoảng -2.40 … -1.89).
- Q2 Paris-Lille-3D heldout LG-CPAR Full Context: mIoU single-pass − multipass = -1.98 ± 0.50 pp trên 3 seed backbone (khoảng -2.56 … -1.69).
- Q2 Paris-Lille-3D heldout LG-CPAR Selective Context: mIoU single-pass − multipass = -1.98 ± 0.50 pp trên 3 seed backbone (khoảng -2.56 … -1.69).
- Q2 Paris-Lille-3D validation E0: mIoU single-pass − multipass = -0.79 ± 0.13 pp trên 3 seed backbone (khoảng -0.88 … -0.64).
- Q2 Paris-Lille-3D validation E1 Context Refinement: mIoU single-pass − multipass = -0.50 (n=1) pp trên 1 seed backbone (khoảng -0.50 … -0.50).
- Q2 Paris-Lille-3D validation E2 Uncertainty-Guided: mIoU single-pass − multipass = -0.81 (n=1) pp trên 1 seed backbone (khoảng -0.81 … -0.81).
- Q2 Paris-Lille-3D validation E3-CPAR Neutral Prior: mIoU single-pass − multipass = -0.85 ± 0.27 pp trên 3 seed backbone (khoảng -1.15 … -0.64).
- Q2 Paris-Lille-3D validation LG-CPAR Full Context: mIoU single-pass − multipass = -0.78 ± 0.25 pp trên 3 seed backbone (khoảng -1.06 … -0.56).
- Q2 Paris-Lille-3D validation LG-CPAR Selective Context: mIoU single-pass − multipass = -0.78 ± 0.25 pp trên 3 seed backbone (khoảng -1.06 … -0.56).
- Q3 Toronto-3D validation E3-CPAR Neutral Prior (single-pass): Δ mIoU so với E0 single-pass cùng backbone = +0.29 ± 0.63 pp; dương ở 2/3 seed.
- Q3 Toronto-3D validation LG-CPAR Full Context (single-pass): Δ mIoU so với E0 single-pass cùng backbone = +0.33 ± 0.55 pp; dương ở 3/3 seed.
- Q3 Toronto-3D validation LG-CPAR Selective Context (single-pass): Δ mIoU so với E0 single-pass cùng backbone = +0.33 ± 0.55 pp; dương ở 3/3 seed.
- Q3 Toronto-3D heldout E3-CPAR Neutral Prior (single-pass): Δ mIoU so với E0 single-pass cùng backbone = +0.52 ± 0.26 pp; dương ở 3/3 seed.
- Q3 Toronto-3D heldout LG-CPAR Full Context (single-pass): Δ mIoU so với E0 single-pass cùng backbone = +0.58 ± 0.25 pp; dương ở 3/3 seed.
- Q3 Toronto-3D heldout LG-CPAR Selective Context (single-pass): Δ mIoU so với E0 single-pass cùng backbone = +0.58 ± 0.25 pp; dương ở 3/3 seed.
- Q3 Paris-Lille-3D validation E3-CPAR Neutral Prior (single-pass): Δ mIoU so với E0 single-pass cùng backbone = +1.06 ± 0.33 pp; dương ở 3/3 seed.
- Q3 Paris-Lille-3D validation LG-CPAR Full Context (single-pass): Δ mIoU so với E0 single-pass cùng backbone = +1.10 ± 0.23 pp; dương ở 3/3 seed.
- Q3 Paris-Lille-3D validation LG-CPAR Selective Context (single-pass): Δ mIoU so với E0 single-pass cùng backbone = +1.10 ± 0.23 pp; dương ở 3/3 seed.
- Q3 Paris-Lille-3D heldout E3-CPAR Neutral Prior (single-pass): Δ mIoU so với E0 single-pass cùng backbone = +2.33 ± 1.39 pp; dương ở 3/3 seed.
- Q3 Paris-Lille-3D heldout LG-CPAR Full Context (single-pass): Δ mIoU so với E0 single-pass cùng backbone = +2.44 ± 1.17 pp; dương ở 3/3 seed.
- Q3 Paris-Lille-3D heldout LG-CPAR Selective Context (single-pass): Δ mIoU so với E0 single-pass cùng backbone = +2.44 ± 1.17 pp; dương ở 3/3 seed.
- Q3 (backbone seed 42 cố định, nhiều seed head) Toronto-3D held-out E1 Context Refinement: Δ = +0.12 ± 0.20 pp, dương 2/3.
- Q3 (backbone seed 42 cố định, nhiều seed head) Toronto-3D held-out E2 Uncertainty-Guided: Δ = +0.80 ± 0.09 pp, dương 3/3.
- Q3 (backbone seed 42 cố định, nhiều seed head) Toronto-3D held-out E3-CPAR Neutral Prior: Δ = +0.80 ± 0.00 pp, dương 3/3.
- Q3 (backbone seed 42 cố định, nhiều seed head) Toronto-3D held-out LG-CPAR Full Context: Δ = +0.82 ± 0.06 pp, dương 3/3.
- Q3 (backbone seed 42 cố định, nhiều seed head) Toronto-3D held-out LG-CPAR Selective Context: Δ = +0.82 ± 0.06 pp, dương 3/3.
- Q3 (backbone seed 42 cố định, nhiều seed head) Paris-Lille-3D held-out E1 Context Refinement: Δ = +1.43 ± 0.17 pp, dương 3/3.
- Q3 (backbone seed 42 cố định, nhiều seed head) Paris-Lille-3D held-out E2 Uncertainty-Guided: Δ = +1.33 ± 0.28 pp, dương 3/3.
- Q3 (backbone seed 42 cố định, nhiều seed head) Paris-Lille-3D held-out E3-CPAR Neutral Prior: Δ = +1.43 ± 0.43 pp, dương 3/3.
- Q3 (backbone seed 42 cố định, nhiều seed head) Paris-Lille-3D held-out LG-CPAR Full Context: Δ = +1.44 ± 0.08 pp, dương 3/3.
- Q3 (backbone seed 42 cố định, nhiều seed head) Paris-Lille-3D held-out LG-CPAR Selective Context: Δ = +1.44 ± 0.08 pp, dương 3/3.
- Q4 Selective so với Full Context (LG-CPAR, 40 lần kiểm tra): TƯƠNG ĐƯƠNG (descriptor trùng từng bit, dự đoán trùng hoàn toàn ở mọi lần kiểm tra); danh sách láng giềng trùng: True; context fp16 trùng từng bit: True; voxel khác 0; điểm raw khác 0; |ΔmIoU| lớn nhất 0.000000 pp. Mọi head có gate (E2, E3-CPAR, LG-CPAR): 0 voxel khác.
- Q5 Toronto-3D: LG-CPAR Selective single-pass đạt mIoU held-out (seed 42) 67.83 %; các previous work có mIoU held-out cao hơn (seed 42): DGCNN, RandLA-Net, Point Transformer V3, LitePT. Runtime warm có kiểm soát 9.34 s; previous work nhanh hơn: DGCNN, LitePT; chậm hơn hoặc bằng: RandLA-Net, KPConv, Point Transformer V3.
- Q5 Paris-Lille-3D: LG-CPAR Selective single-pass đạt mIoU held-out (seed 42) 79.82 %; các previous work có mIoU held-out cao hơn (seed 42): Point Transformer V3, LitePT. Runtime warm có kiểm soát 12.23 s; previous work nhanh hơn: DGCNN, Point Transformer V3, LitePT; chậm hơn hoặc bằng: RandLA-Net, KPConv.

## Bảng so sánh cuối cùng

| Method | Parameters | Toronto latency (ms) | Paris latency (ms) | Toronto runtime (s) | Paris runtime (s) | Toronto throughput (M raw points/s) | Paris throughput (M raw points/s) | Toronto peak VRAM (GB) | Paris peak VRAM (GB) | Toronto held-out mIoU (%) | Toronto held-out OA (%) | Paris held-out mIoU (%) | Paris held-out OA (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PointNet++ MSG = E0 (single-pass) | 1882336 | 600.2 ± 6.5 | 978.4 ± 6.4 | 5.91 ± 0.02 | 8.00 ± 0.02 | 1.739 | 2.675 | 0.67 | 0.73 | 67.47 ± 0.90 | 94.63 ± 0.55 | 78.08 ± 1.21 | 98.33 ± 0.05 |
| DGCNN | 981504 | 604.7 ± 4.0 | 1044.5 ± 5.1 | 6.69 ± 0.02 | 9.09 ± 0.02 | 1.538 | 2.355 | 3.19 | 3.25 | 69.28 ± 0.23 | 94.69 ± 0.07 | 72.01 ± 0.56 | 98.00 ± 0.06 |
| RandLA-Net | 4984040 | 2078.7 ± 12.0 | 3958.7 ± 9.7 | 10.28 ± 0.31 | 13.36 ± 0.29 | 1.001 | 1.602 | 1.33 | 1.40 | 67.94 ± 0.44 | 95.08 ± 0.08 | 74.31 ± 1.79 | 98.20 ± 0.15 |
| KPConv | 18341000 | 2973.6 ± 6.7 | 5361.4 ± 13.2 | 16.41 ± 0.05 | 17.02 ± 0.21 | 0.627 | 1.258 | 2.06 | 1.80 | 67.95 ± 1.10 | 94.82 ± 0.34 | 70.26 ± 3.94 | 96.85 ± 0.95 |
| Point Transformer V3 | 46154792 | 656.4 ± 5.6 | 929.1 ± 9.0 | 10.07 ± 0.02 | 11.75 ± 0.01 | 1.021 | 1.822 | 0.81 | 0.77 | 72.55 ± 1.23 | 94.37 ± 0.78 | 80.88 ± 2.34 | 98.37 ± 0.37 |
| LitePT | 12700016 | 536.0 ± 5.4 | 765.5 ± 7.6 | 8.15 ± 0.02 | 9.21 ± 0.03 | 1.262 | 2.325 | 2.24 | 1.23 | 73.60 ± 1.23 | 92.95 ± 0.52 | 86.49 ± 0.06 | 98.86 ± 0.06 |
| E1 Context Refinement (single-pass) | 1991201 | 2930.8 ± 21.9 | 4798.9 ± 26.6 | 46.59 ± 0.38 | 64.63 ± 0.33 | 0.221 | 0.331 | 6.30 | 6.87 | 67.18 (n=1) | 90.75 (n=1) | 79.84 (n=1) | 98.36 (n=1) |
| E2 Uncertainty-Guided (single-pass) | 1991201 | 2729.5 ± 12.0 | 4355.5 ± 20.6 | 44.05 ± 0.18 | 61.04 ± 0.13 | 0.233 | 0.351 | 5.26 | 6.87 | 67.69 (n=1) | 93.30 (n=1) | 79.85 (n=1) | 98.37 (n=1) |
| E3-CPAR Neutral Prior (single-pass) | 1992587 | 2749.9 ± 17.3 | 4410.6 ± 28.3 | 44.13 ± 0.17 | 61.30 ± 0.16 | 0.233 | 0.349 | 5.26 | 6.87 | 67.99 ± 0.87 | 94.25 ± 0.73 | 80.41 ± 1.00 | 98.45 ± 0.08 |
| LG-CPAR Full Context (single-pass) | 1992587 | 2720.3 ± 18.1 | 4611.4 ± 24.2 | 43.88 ± 0.04 | 58.36 ± 0.38 | 0.234 | 0.367 | 5.26 | 6.87 | 68.05 ± 0.91 | 94.29 ± 0.73 | 80.52 ± 0.77 | 98.45 ± 0.08 |
| LG-CPAR Selective Context (single-pass) | 1992587 | 800.6 ± 9.8 | 1277.0 ± 13.0 | 9.34 ± 0.05 | 12.23 ± 0.06 | 1.102 | 1.751 | 5.26 | 6.87 | 68.05 ± 0.91 | 94.29 ± 0.73 | 80.52 ± 0.77 | 98.45 ± 0.08 |
| E0 (multipass_r2) | 1882336 | 1510.4 ± 7.8 | 2669.7 ± 22.7 | 27.38 ± 0.05 | 35.66 ± 0.05 | 0.376 | 0.600 | 4.27 | 5.58 | 68.35 ± 0.62 | 94.83 ± 0.46 | 80.25 ± 0.59 | 98.44 ± 0.08 |
| E1 Context Refinement (multipass_r2) | 1991201 | 3841.2 ± 37.3 | 6745.9 ± 27.0 | 68.17 ± 0.45 | 98.56 ± 0.55 | 0.151 | 0.217 | 6.30 | 6.82 | 69.08 (n=1) | 91.19 (n=1) | 81.18 (n=1) | 98.38 (n=1) |
| E2 Uncertainty-Guided (multipass_r2) | 1991201 | 3616.3 ± 12.3 | 6070.7 ± 22.5 | 64.09 ± 0.24 | 86.99 ± 1.09 | 0.160 | 0.246 | 4.27 | 5.58 | 69.16 (n=1) | 93.70 (n=1) | 81.22 (n=1) | 98.42 (n=1) |
| E3-CPAR Neutral Prior (multipass_r2) | 1992587 | 3619.3 ± 11.8 | 6008.2 ± 31.5 | 67.02 ± 0.22 | 85.70 ± 1.52 | 0.153 | 0.250 | 4.27 | 5.58 | 69.39 ± 0.72 | 94.54 ± 0.66 | 82.53 ± 1.12 | 98.54 ± 0.11 |
| LG-CPAR Full Context (multipass_r2) | 1992587 | 3633.0 ± 13.6 | 6081.9 ± 16.9 | 64.59 ± 0.18 | 86.61 ± 1.33 | 0.159 | 0.247 | 4.27 | 5.58 | 69.36 ± 0.66 | 94.54 ± 0.68 | 82.50 ± 0.86 | 98.53 ± 0.11 |
| LG-CPAR Selective Context (multipass_r2) | 1992587 | 1685.9 ± 8.2 | 2937.1 ± 13.2 | 29.92 ± 0.25 | 40.48 ± 0.06 | 0.344 | 0.529 | 4.27 | 5.58 | 69.36 ± 0.66 | 94.54 ± 0.68 | 82.50 ± 0.86 | 98.53 ± 0.11 |

| dataset | method | compared with | method runtime (s) | reference runtime (s) | speedup warm (x) | runtime change (%) | speedup fixed 16,384 block (x) | speedup cold process (x) |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | LG-CPAR Selective Context (single-pass) | LG-CPAR Full Context (single-pass) | 9.34 | 43.88 | 4.70 | -78.7 | 3.40 | 3.92 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | LG-CPAR Full Context (multipass_r2) | 29.92 | 64.59 | 2.16 | -53.7 | 2.15 | 2.09 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | E1 Context Refinement (single-pass) | 9.34 | 46.59 | 4.99 | -80.0 | 3.66 | 4.16 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | E1 Context Refinement (single-pass) | 43.88 | 46.59 | 1.06 | -5.8 | 1.08 | 1.06 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | E1 Context Refinement (multipass_r2) | 29.92 | 68.17 | 2.28 | -56.1 | 2.28 | 2.25 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | LG-CPAR Selective Context (multipass_r2) | 9.34 | 29.92 | 3.20 | -68.8 | 2.11 | 2.68 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | LG-CPAR Full Context (multipass_r2) | 9.34 | 64.59 | 6.92 | -85.5 | 4.54 | 5.62 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | E0 (multipass_r2) | 9.34 | 27.38 | 2.93 | -65.9 | 1.89 | 2.46 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | PointNet++ MSG = E0 (single-pass) | 9.34 | 5.91 | 0.63 | +57.9 | 0.75 | 0.70 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | DGCNN | 9.34 | 6.69 | 0.72 | +39.7 | 0.76 | 0.76 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | RandLA-Net | 9.34 | 10.28 | 1.10 | -9.2 | 2.60 | 1.09 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | KPConv | 9.34 | 16.41 | 1.76 | -43.1 | 3.71 | 1.65 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | Point Transformer V3 | 9.34 | 10.07 | 1.08 | -7.3 | 0.82 | 1.39 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | LitePT | 9.34 | 8.15 | 0.87 | +14.6 | 0.67 | 1.14 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | LG-CPAR Full Context (single-pass) | 12.23 | 58.36 | 4.77 | -79.0 | 3.61 | 3.81 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | LG-CPAR Full Context (multipass_r2) | 40.48 | 86.61 | 2.14 | -53.3 | 2.07 | 2.05 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | E1 Context Refinement (single-pass) | 12.23 | 64.63 | 5.29 | -81.1 | 3.76 | 4.41 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | E1 Context Refinement (single-pass) | 58.36 | 64.63 | 1.11 | -9.7 | 1.04 | 1.16 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | E1 Context Refinement (multipass_r2) | 40.48 | 98.56 | 2.43 | -58.9 | 2.30 | 2.22 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | LG-CPAR Selective Context (multipass_r2) | 12.23 | 40.48 | 3.31 | -69.8 | 2.30 | 2.70 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | LG-CPAR Full Context (multipass_r2) | 12.23 | 86.61 | 7.08 | -85.9 | 4.76 | 5.53 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | E0 (multipass_r2) | 12.23 | 35.66 | 2.92 | -65.7 | 2.09 | 2.46 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | PointNet++ MSG = E0 (single-pass) | 12.23 | 8.00 | 0.65 | +52.8 | 0.77 | 0.68 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | DGCNN | 12.23 | 9.09 | 0.74 | +34.5 | 0.82 | 0.75 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | RandLA-Net | 12.23 | 13.36 | 1.09 | -8.5 | 3.10 | 1.03 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | KPConv | 12.23 | 17.02 | 1.39 | -28.1 | 4.20 | 1.32 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | Point Transformer V3 | 12.23 | 11.75 | 0.96 | +4.1 | 0.73 | 1.16 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | LitePT | 12.23 | 9.21 | 0.75 | +32.8 | 0.60 | 0.95 |

| dataset | Method | runtime warm (s) | validation mIoU (%) | held-out mIoU (%) | Pareto-efficient, all methods (validation) | Pareto-efficient, all methods (held-out) | Pareto-efficient, PointNet++ family (validation) | Pareto-efficient, PointNet++ family (held-out) |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | PointNet++ MSG = E0 (single-pass) | 5.91 | 76.17 ± 0.87 | 67.47 ± 0.90 | yes | yes | yes | yes |
| Toronto-3D | DGCNN | 6.69 | 75.76 ± 0.20 | 69.28 ± 0.23 | no | yes |  |  |
| Toronto-3D | RandLA-Net | 10.28 | 73.22 ± 1.79 | 67.94 ± 0.44 | no | no |  |  |
| Toronto-3D | KPConv | 16.41 | 74.50 ± 1.58 | 67.95 ± 1.10 | no | no |  |  |
| Toronto-3D | Point Transformer V3 | 10.07 | 78.42 ± 1.51 | 72.55 ± 1.23 | no | no |  |  |
| Toronto-3D | LitePT | 8.15 | 79.71 ± 0.30 | 73.60 ± 1.23 | yes | yes |  |  |
| Toronto-3D | E1 Context Refinement (single-pass) | 46.59 | 76.30 (n=1) | 67.18 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | 44.05 | 77.23 (n=1) | 67.69 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | 44.13 | 76.45 ± 1.01 | 67.99 ± 0.87 | no | no | no | no |
| Toronto-3D | LG-CPAR Full Context (single-pass) | 43.88 | 76.50 ± 1.04 | 68.05 ± 0.91 | no | no | no | no |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | 9.34 | 76.50 ± 1.04 | 68.05 ± 0.91 | no | no | yes | yes |
| Toronto-3D | E0 (multipass_r2) | 27.38 | 76.09 ± 1.03 | 68.35 ± 0.62 | no | no | no | yes |
| Toronto-3D | E1 Context Refinement (multipass_r2) | 68.17 | 77.43 (n=1) | 69.08 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | 64.09 | 77.85 (n=1) | 69.16 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | 67.02 | 76.69 ± 1.36 | 69.39 ± 0.72 | no | no | no | yes |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | 64.59 | 76.71 ± 1.40 | 69.36 ± 0.66 | no | no | no | no |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | 29.92 | 76.71 ± 1.40 | 69.36 ± 0.66 | no | no | yes | yes |
| Paris-Lille-3D | PointNet++ MSG = E0 (single-pass) | 8.00 | 89.74 ± 0.17 | 78.08 ± 1.21 | yes | yes | yes | yes |
| Paris-Lille-3D | DGCNN | 9.09 | 79.58 ± 0.51 | 72.01 ± 0.56 | no | no |  |  |
| Paris-Lille-3D | RandLA-Net | 13.36 | 85.40 ± 1.08 | 74.31 ± 1.79 | no | no |  |  |
| Paris-Lille-3D | KPConv | 17.02 | 82.78 ± 3.78 | 70.26 ± 3.94 | no | no |  |  |
| Paris-Lille-3D | Point Transformer V3 | 11.75 | 91.36 ± 1.39 | 80.88 ± 2.34 | no | no |  |  |
| Paris-Lille-3D | LitePT | 9.21 | 93.54 ± 0.28 | 86.49 ± 0.06 | yes | yes |  |  |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | 64.63 | 90.82 (n=1) | 79.84 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | 61.04 | 90.35 (n=1) | 79.85 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | 61.30 | 90.80 ± 0.20 | 80.41 ± 1.00 | no | no | no | no |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | 58.36 | 90.84 ± 0.13 | 80.52 ± 0.77 | no | no | no | no |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | 12.23 | 90.84 ± 0.13 | 80.52 ± 0.77 | no | no | yes | yes |
| Paris-Lille-3D | E0 (multipass_r2) | 35.66 | 90.52 ± 0.07 | 80.25 ± 0.59 | no | no | no | no |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | 98.56 | 91.32 (n=1) | 81.18 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | 86.99 | 91.16 (n=1) | 81.22 (n=1) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) | not assessed (n<3) |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | 85.70 | 91.65 ± 0.42 | 82.53 ± 1.12 | no | no | yes | yes |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | 86.61 | 91.62 ± 0.39 | 82.50 ± 0.86 | no | no | no | no |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | 40.48 | 91.62 ± 0.39 | 82.50 ± 0.86 | no | no | yes | yes |

## Bảng F01 - Độ chính xác tổng thể

| Method | Group | Inference | Toronto-3D validation mIoU | Toronto-3D validation OA | Toronto-3D n seeds | Toronto-3D heldout mIoU | Toronto-3D heldout OA | Paris-Lille-3D validation mIoU | Paris-Lille-3D validation OA | Paris-Lille-3D n seeds | Paris-Lille-3D heldout mIoU | Paris-Lille-3D heldout OA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PointNet++ MSG | previous work | native single-pass coverage | 76.17 ± 0.87 | 94.41 ± 0.82 | 3 | 67.47 ± 0.90 | 94.63 ± 0.55 | 89.74 ± 0.17 | 98.69 ± 0.08 | 3 | 78.08 ± 1.21 | 98.33 ± 0.05 |
| DGCNN | previous work | native single-pass coverage | 75.76 ± 0.20 | 94.80 ± 0.02 | 3 | 69.28 ± 0.23 | 94.69 ± 0.07 | 79.58 ± 0.51 | 97.89 ± 0.05 | 3 | 72.01 ± 0.56 | 98.00 ± 0.06 |
| RandLA-Net | previous work | native single-pass coverage | 73.22 ± 1.79 | 94.54 ± 0.45 | 3 | 67.94 ± 0.44 | 95.08 ± 0.08 | 85.40 ± 1.08 | 98.47 ± 0.08 | 3 | 74.31 ± 1.79 | 98.20 ± 0.15 |
| KPConv | previous work | native single-pass coverage | 74.50 ± 1.58 | 94.73 ± 0.21 | 3 | 67.95 ± 1.10 | 94.82 ± 0.34 | 82.78 ± 3.78 | 97.13 ± 0.69 | 3 | 70.26 ± 3.94 | 96.85 ± 0.95 |
| Point Transformer V3 | previous work | native single-pass coverage | 78.42 ± 1.51 | 93.79 ± 1.03 | 3 | 72.55 ± 1.23 | 94.37 ± 0.78 | 91.36 ± 1.39 | 98.94 ± 0.20 | 3 | 80.88 ± 2.34 | 98.37 ± 0.37 |
| LitePT | previous work | native single-pass coverage | 79.71 ± 0.30 | 92.81 ± 0.52 | 3 | 73.60 ± 1.23 | 92.95 ± 0.52 | 93.54 ± 0.28 | 99.11 ± 0.09 | 3 | 86.49 ± 0.06 | 98.86 ± 0.06 |
| E0 | PointNet++ refinement family | single-pass | 76.17 ± 0.87 | 94.41 ± 0.82 | 3 | 67.47 ± 0.90 | 94.63 ± 0.55 | 89.74 ± 0.17 | 98.69 ± 0.08 | 3 | 78.08 ± 1.21 | 98.33 ± 0.05 |
| E1 Context Refinement | PointNet++ refinement family | single-pass | 76.30 (n=1) | 90.93 (n=1) | 1 | 67.18 (n=1) | 90.75 (n=1) | 90.82 (n=1) | 98.73 (n=1) | 1 | 79.84 (n=1) | 98.36 (n=1) |
| E2 Uncertainty-Guided | PointNet++ refinement family | single-pass | 77.23 (n=1) | 92.99 (n=1) | 1 | 67.69 (n=1) | 93.30 (n=1) | 90.35 (n=1) | 98.73 (n=1) | 1 | 79.85 (n=1) | 98.37 (n=1) |
| E3-CPAR Neutral Prior | PointNet++ refinement family | single-pass | 76.45 ± 1.01 | 93.97 ± 0.88 | 3 | 67.99 ± 0.87 | 94.25 ± 0.73 | 90.80 ± 0.20 | 98.80 ± 0.09 | 3 | 80.41 ± 1.00 | 98.45 ± 0.08 |
| LG-CPAR Full Context | PointNet++ refinement family | single-pass | 76.50 ± 1.04 | 94.03 ± 0.90 | 3 | 68.05 ± 0.91 | 94.29 ± 0.73 | 90.84 ± 0.13 | 98.79 ± 0.10 | 3 | 80.52 ± 0.77 | 98.45 ± 0.08 |
| LG-CPAR Selective Context | PointNet++ refinement family | single-pass | 76.50 ± 1.04 | 94.03 ± 0.90 | 3 | 68.05 ± 0.91 | 94.29 ± 0.73 | 90.84 ± 0.13 | 98.79 ± 0.10 | 3 | 80.52 ± 0.77 | 98.45 ± 0.08 |
| E0 | PointNet++ refinement family | multipass_r2 | 76.09 ± 1.03 | 94.47 ± 0.63 | 3 | 68.35 ± 0.62 | 94.83 ± 0.46 | 90.52 ± 0.07 | 98.86 ± 0.03 | 3 | 80.25 ± 0.59 | 98.44 ± 0.08 |
| E1 Context Refinement | PointNet++ refinement family | multipass_r2 | 77.43 (n=1) | 91.23 (n=1) | 1 | 69.08 (n=1) | 91.19 (n=1) | 91.32 (n=1) | 98.86 (n=1) | 1 | 81.18 (n=1) | 98.38 (n=1) |
| E2 Uncertainty-Guided | PointNet++ refinement family | multipass_r2 | 77.85 (n=1) | 93.28 (n=1) | 1 | 69.16 (n=1) | 93.70 (n=1) | 91.16 (n=1) | 98.86 (n=1) | 1 | 81.22 (n=1) | 98.42 (n=1) |
| E3-CPAR Neutral Prior | PointNet++ refinement family | multipass_r2 | 76.69 ± 1.36 | 94.14 ± 0.71 | 3 | 69.39 ± 0.72 | 94.54 ± 0.66 | 91.65 ± 0.42 | 98.91 ± 0.07 | 3 | 82.53 ± 1.12 | 98.54 ± 0.11 |
| LG-CPAR Full Context | PointNet++ refinement family | multipass_r2 | 76.71 ± 1.40 | 94.15 ± 0.77 | 3 | 69.36 ± 0.66 | 94.54 ± 0.68 | 91.62 ± 0.39 | 98.90 ± 0.07 | 3 | 82.50 ± 0.86 | 98.53 ± 0.11 |
| LG-CPAR Selective Context | PointNet++ refinement family | multipass_r2 | 76.71 ± 1.40 | 94.15 ± 0.77 | 3 | 69.36 ± 0.66 | 94.54 ± 0.68 | 91.62 ± 0.39 | 98.90 ± 0.07 | 3 | 82.50 ± 0.86 | 98.53 ± 0.11 |

## Độ chính xác single-pass so với multipass (ghép cặp)

| family | dataset | split | Method | n | Single-pass mIoU | Multipass mIoU | Accuracy difference (pp, SP-MP) | Single-pass OA | Multipass OA | OA difference (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| stage11 | Toronto-3D | validation | E0 | 3 | 76.17 ± 0.87 | 76.09 ± 1.03 | +0.08 ± 0.46 | 94.41 ± 0.82 | 94.47 ± 0.63 | -0.06 ± 0.19 |
| stage11 | Toronto-3D | validation | E1 Context Refinement | 1 | 76.30 (n=1) | 77.43 (n=1) | -1.12 (n=1) | 90.93 (n=1) | 91.23 (n=1) | -0.31 (n=1) |
| stage11 | Toronto-3D | validation | E2 Uncertainty-Guided | 1 | 77.23 (n=1) | 77.85 (n=1) | -0.62 (n=1) | 92.99 (n=1) | 93.28 (n=1) | -0.30 (n=1) |
| stage11 | Toronto-3D | validation | E3-CPAR Neutral Prior | 3 | 76.45 ± 1.01 | 76.69 ± 1.36 | -0.24 ± 0.38 | 93.97 ± 0.88 | 94.14 ± 0.71 | -0.17 ± 0.18 |
| stage11 | Toronto-3D | validation | LG-CPAR Full Context | 3 | 76.50 ± 1.04 | 76.71 ± 1.40 | -0.21 ± 0.45 | 94.03 ± 0.90 | 94.15 ± 0.77 | -0.12 ± 0.16 |
| stage11 | Toronto-3D | validation | LG-CPAR Selective Context | 3 | 76.50 ± 1.04 | 76.71 ± 1.40 | -0.21 ± 0.45 | 94.03 ± 0.90 | 94.15 ± 0.77 | -0.12 ± 0.16 |
| stage11 | Toronto-3D | heldout | E0 | 3 | 67.47 ± 0.90 | 68.35 ± 0.62 | -0.89 ± 0.28 | 94.63 ± 0.55 | 94.83 ± 0.46 | -0.20 ± 0.10 |
| stage11 | Toronto-3D | heldout | E1 Context Refinement | 1 | 67.18 (n=1) | 69.08 (n=1) | -1.89 (n=1) | 90.75 (n=1) | 91.19 (n=1) | -0.44 (n=1) |
| stage11 | Toronto-3D | heldout | E2 Uncertainty-Guided | 1 | 67.69 (n=1) | 69.16 (n=1) | -1.48 (n=1) | 93.30 (n=1) | 93.70 (n=1) | -0.40 (n=1) |
| stage11 | Toronto-3D | heldout | E3-CPAR Neutral Prior | 3 | 67.99 ± 0.87 | 69.39 ± 0.72 | -1.41 ± 0.15 | 94.25 ± 0.73 | 94.54 ± 0.66 | -0.28 ± 0.07 |
| stage11 | Toronto-3D | heldout | LG-CPAR Full Context | 3 | 68.05 ± 0.91 | 69.36 ± 0.66 | -1.31 ± 0.26 | 94.29 ± 0.73 | 94.54 ± 0.68 | -0.25 ± 0.06 |
| stage11 | Toronto-3D | heldout | LG-CPAR Selective Context | 3 | 68.05 ± 0.91 | 69.36 ± 0.66 | -1.31 ± 0.26 | 94.29 ± 0.73 | 94.54 ± 0.68 | -0.25 ± 0.06 |
| stage11 | Paris-Lille-3D | validation | E0 | 3 | 89.74 ± 0.17 | 90.52 ± 0.07 | -0.79 ± 0.13 | 98.69 ± 0.08 | 98.86 ± 0.03 | -0.17 ± 0.05 |
| stage11 | Paris-Lille-3D | validation | E1 Context Refinement | 1 | 90.82 (n=1) | 91.32 (n=1) | -0.50 (n=1) | 98.73 (n=1) | 98.86 (n=1) | -0.13 (n=1) |
| stage11 | Paris-Lille-3D | validation | E2 Uncertainty-Guided | 1 | 90.35 (n=1) | 91.16 (n=1) | -0.81 (n=1) | 98.73 (n=1) | 98.86 (n=1) | -0.13 (n=1) |
| stage11 | Paris-Lille-3D | validation | E3-CPAR Neutral Prior | 3 | 90.80 ± 0.20 | 91.65 ± 0.42 | -0.85 ± 0.27 | 98.80 ± 0.09 | 98.91 ± 0.07 | -0.11 ± 0.02 |
| stage11 | Paris-Lille-3D | validation | LG-CPAR Full Context | 3 | 90.84 ± 0.13 | 91.62 ± 0.39 | -0.78 ± 0.25 | 98.79 ± 0.10 | 98.90 ± 0.07 | -0.11 ± 0.03 |
| stage11 | Paris-Lille-3D | validation | LG-CPAR Selective Context | 3 | 90.84 ± 0.13 | 91.62 ± 0.39 | -0.78 ± 0.25 | 98.79 ± 0.10 | 98.90 ± 0.07 | -0.11 ± 0.03 |
| stage11 | Paris-Lille-3D | heldout | E0 | 3 | 78.08 ± 1.21 | 80.25 ± 0.59 | -2.18 ± 0.80 | 98.33 ± 0.05 | 98.44 ± 0.08 | -0.11 ± 0.04 |
| stage11 | Paris-Lille-3D | heldout | E1 Context Refinement | 1 | 79.84 (n=1) | 81.18 (n=1) | -1.33 (n=1) | 98.36 (n=1) | 98.38 (n=1) | -0.02 (n=1) |
| stage11 | Paris-Lille-3D | heldout | E2 Uncertainty-Guided | 1 | 79.85 (n=1) | 81.22 (n=1) | -1.38 (n=1) | 98.37 (n=1) | 98.42 (n=1) | -0.05 (n=1) |
| stage11 | Paris-Lille-3D | heldout | E3-CPAR Neutral Prior | 3 | 80.41 ± 1.00 | 82.53 ± 1.12 | -2.12 ± 0.26 | 98.45 ± 0.08 | 98.54 ± 0.11 | -0.09 ± 0.03 |
| stage11 | Paris-Lille-3D | heldout | LG-CPAR Full Context | 3 | 80.52 ± 0.77 | 82.50 ± 0.86 | -1.98 ± 0.50 | 98.45 ± 0.08 | 98.53 ± 0.11 | -0.08 ± 0.04 |
| stage11 | Paris-Lille-3D | heldout | LG-CPAR Selective Context | 3 | 80.52 ± 0.77 | 82.50 ± 0.86 | -1.98 ± 0.50 | 98.45 ± 0.08 | 98.53 ± 0.11 | -0.08 ± 0.04 |
| historical | Toronto-3D | validation | E0 | 1 | 76.21 (n=1) | 76.66 (n=1) | -0.45 (n=1) | 93.48 (n=1) | 93.77 (n=1) | -0.29 (n=1) |
| historical | Toronto-3D | validation | E1 Context Refinement | 3 | 76.11 ± 0.30 | 77.28 ± 0.14 | -1.17 ± 0.19 | 90.33 ± 0.54 | 90.47 ± 0.70 | -0.14 ± 0.15 |
| historical | Toronto-3D | validation | E2 Uncertainty-Guided | 3 | 77.23 ± 0.10 | 77.88 ± 0.03 | -0.65 ± 0.11 | 93.01 ± 0.09 | 93.31 ± 0.07 | -0.30 ± 0.02 |
| historical | Toronto-3D | validation | E3-CPAR Neutral Prior | 3 | 77.21 ± 0.02 | 77.85 ± 0.01 | -0.64 ± 0.02 | 92.94 ± 0.13 | 93.24 ± 0.20 | -0.30 ± 0.08 |
| historical | Toronto-3D | validation | LG-CPAR Full Context | 3 | 77.17 ± 0.03 | 77.88 ± 0.04 | -0.71 ± 0.06 | 92.97 ± 0.13 | 93.26 ± 0.18 | -0.29 ± 0.05 |
| historical | Toronto-3D | validation | LG-CPAR Selective Context | 3 | 77.17 ± 0.03 | 77.88 ± 0.04 | -0.71 ± 0.06 | 92.97 ± 0.13 | 93.26 ± 0.18 | -0.29 ± 0.05 |
| historical | Toronto-3D | heldout | E0 | 1 | 66.98 (n=1) | 68.05 (n=1) | -1.06 (n=1) | 94.00 (n=1) | 94.30 (n=1) | -0.30 (n=1) |
| historical | Toronto-3D | heldout | E1 Context Refinement | 3 | 67.11 ± 0.20 | 69.11 ± 0.30 | -2.00 ± 0.15 | 90.73 ± 0.09 | 91.14 ± 0.06 | -0.41 ± 0.13 |
| historical | Toronto-3D | heldout | E2 Uncertainty-Guided | 3 | 67.78 ± 0.09 | 69.17 ± 0.08 | -1.38 ± 0.09 | 93.35 ± 0.11 | 93.68 ± 0.07 | -0.33 ± 0.06 |
| historical | Toronto-3D | heldout | E3-CPAR Neutral Prior | 3 | 67.79 ± 0.00 | 69.23 ± 0.06 | -1.44 ± 0.06 | 93.29 ± 0.15 | 93.65 ± 0.14 | -0.35 ± 0.02 |
| historical | Toronto-3D | heldout | LG-CPAR Full Context | 3 | 67.80 ± 0.06 | 69.25 ± 0.09 | -1.45 ± 0.03 | 93.32 ± 0.17 | 93.66 ± 0.16 | -0.34 ± 0.04 |
| historical | Toronto-3D | heldout | LG-CPAR Selective Context | 3 | 67.80 ± 0.06 | 69.25 ± 0.09 | -1.45 ± 0.03 | 93.32 ± 0.17 | 93.66 ± 0.16 | -0.34 ± 0.04 |
| historical | Paris-Lille-3D | validation | E0 | 1 | 89.90 (n=1) | 90.54 (n=1) | -0.64 (n=1) | 98.64 (n=1) | 98.83 (n=1) | -0.19 (n=1) |
| historical | Paris-Lille-3D | validation | E1 Context Refinement | 3 | 90.90 ± 0.07 | 91.33 ± 0.03 | -0.43 ± 0.07 | 98.73 ± 0.01 | 98.86 ± 0.01 | -0.12 ± 0.01 |
| historical | Paris-Lille-3D | validation | E2 Uncertainty-Guided | 3 | 90.57 ± 0.28 | 91.29 ± 0.12 | -0.71 ± 0.25 | 98.74 ± 0.01 | 98.86 ± 0.00 | -0.13 ± 0.01 |
| historical | Paris-Lille-3D | validation | E3-CPAR Neutral Prior | 3 | 90.66 ± 0.11 | 91.34 ± 0.03 | -0.68 ± 0.09 | 98.75 ± 0.01 | 98.87 ± 0.01 | -0.13 ± 0.01 |
| historical | Paris-Lille-3D | validation | LG-CPAR Full Context | 3 | 90.53 ± 0.39 | 91.37 ± 0.13 | -0.83 ± 0.32 | 98.73 ± 0.00 | 98.86 ± 0.01 | -0.13 ± 0.01 |
| historical | Paris-Lille-3D | validation | LG-CPAR Selective Context | 3 | 90.53 ± 0.39 | 91.37 ± 0.13 | -0.83 ± 0.32 | 98.73 ± 0.00 | 98.86 ± 0.01 | -0.13 ± 0.01 |
| historical | Paris-Lille-3D | heldout | E0 | 1 | 78.45 (n=1) | 80.04 (n=1) | -1.59 (n=1) | 98.29 (n=1) | 98.35 (n=1) | -0.07 (n=1) |
| historical | Paris-Lille-3D | heldout | E1 Context Refinement | 3 | 79.88 ± 0.17 | 81.23 ± 0.22 | -1.34 ± 0.05 | 98.39 ± 0.02 | 98.42 ± 0.03 | -0.03 ± 0.01 |
| historical | Paris-Lille-3D | heldout | E2 Uncertainty-Guided | 3 | 79.79 ± 0.28 | 81.39 ± 0.42 | -1.61 ± 0.23 | 98.37 ± 0.01 | 98.41 ± 0.02 | -0.05 ± 0.01 |
| historical | Paris-Lille-3D | heldout | E3-CPAR Neutral Prior | 3 | 79.88 ± 0.43 | 81.50 ± 0.20 | -1.62 ± 0.24 | 98.38 ± 0.02 | 98.44 ± 0.02 | -0.05 ± 0.01 |
| historical | Paris-Lille-3D | heldout | LG-CPAR Full Context | 3 | 79.89 ± 0.08 | 81.60 ± 0.15 | -1.71 ± 0.18 | 98.38 ± 0.02 | 98.42 ± 0.02 | -0.05 ± 0.02 |
| historical | Paris-Lille-3D | heldout | LG-CPAR Selective Context | 3 | 79.89 ± 0.08 | 81.60 ± 0.15 | -1.71 ± 0.18 | 98.38 ± 0.02 | 98.42 ± 0.02 | -0.05 ± 0.02 |

![FigF02_single_vs_multipass_accuracy](figures/FigF02_single_vs_multipass_accuracy.png)

## Mức cải thiện của refinement so với E0 cùng giao thức

| family | dataset | split | protocol | Method | n | delta mIoU vs matched E0 (pp) | positive | negative | min (pp) | max (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| stage11 | Toronto-3D | validation | single-pass | E1 Context Refinement | 1 | +0.09 (n=1) | 1 | 0 | +0.09 | +0.09 |
| stage11 | Toronto-3D | validation | multipass_r2 | E1 Context Refinement | 1 | +0.77 (n=1) | 1 | 0 | +0.77 | +0.77 |
| stage11 | Toronto-3D | validation | single-pass | E2 Uncertainty-Guided | 1 | +1.01 (n=1) | 1 | 0 | +1.01 | +1.01 |
| stage11 | Toronto-3D | validation | multipass_r2 | E2 Uncertainty-Guided | 1 | +1.19 (n=1) | 1 | 0 | +1.19 | +1.19 |
| stage11 | Toronto-3D | validation | single-pass | E3-CPAR Neutral Prior | 3 | +0.29 ± 0.63 | 2 | 1 | -0.17 | +1.00 |
| stage11 | Toronto-3D | validation | multipass_r2 | E3-CPAR Neutral Prior | 3 | +0.60 ± 0.52 | 3 | 0 | +0.30 | +1.20 |
| stage11 | Toronto-3D | validation | single-pass | LG-CPAR Full Context | 3 | +0.33 ± 0.55 | 3 | 0 | +0.01 | +0.97 |
| stage11 | Toronto-3D | validation | multipass_r2 | LG-CPAR Full Context | 3 | +0.63 ± 0.54 | 3 | 0 | +0.27 | +1.25 |
| stage11 | Toronto-3D | validation | single-pass | LG-CPAR Selective Context | 3 | +0.33 ± 0.55 | 3 | 0 | +0.01 | +0.97 |
| stage11 | Toronto-3D | validation | multipass_r2 | LG-CPAR Selective Context | 3 | +0.63 ± 0.54 | 3 | 0 | +0.27 | +1.25 |
| stage11 | Toronto-3D | heldout | single-pass | E1 Context Refinement | 1 | +0.20 (n=1) | 1 | 0 | +0.20 | +0.20 |
| stage11 | Toronto-3D | heldout | multipass_r2 | E1 Context Refinement | 1 | +1.03 (n=1) | 1 | 0 | +1.03 | +1.03 |
| stage11 | Toronto-3D | heldout | single-pass | E2 Uncertainty-Guided | 1 | +0.71 (n=1) | 1 | 0 | +0.71 | +0.71 |
| stage11 | Toronto-3D | heldout | multipass_r2 | E2 Uncertainty-Guided | 1 | +1.12 (n=1) | 1 | 0 | +1.12 | +1.12 |
| stage11 | Toronto-3D | heldout | single-pass | E3-CPAR Neutral Prior | 3 | +0.52 ± 0.26 | 3 | 0 | +0.32 | +0.81 |
| stage11 | Toronto-3D | heldout | multipass_r2 | E3-CPAR Neutral Prior | 3 | +1.04 ± 0.20 | 3 | 0 | +0.81 | +1.20 |
| stage11 | Toronto-3D | heldout | single-pass | LG-CPAR Full Context | 3 | +0.58 ± 0.25 | 3 | 0 | +0.35 | +0.85 |
| stage11 | Toronto-3D | heldout | multipass_r2 | LG-CPAR Full Context | 3 | +1.00 ± 0.21 | 3 | 0 | +0.79 | +1.22 |
| stage11 | Toronto-3D | heldout | single-pass | LG-CPAR Selective Context | 3 | +0.58 ± 0.25 | 3 | 0 | +0.35 | +0.85 |
| stage11 | Toronto-3D | heldout | multipass_r2 | LG-CPAR Selective Context | 3 | +1.00 ± 0.21 | 3 | 0 | +0.79 | +1.22 |
| stage11 | Paris-Lille-3D | validation | single-pass | E1 Context Refinement | 1 | +0.92 (n=1) | 1 | 0 | +0.92 | +0.92 |
| stage11 | Paris-Lille-3D | validation | multipass_r2 | E1 Context Refinement | 1 | +0.78 (n=1) | 1 | 0 | +0.78 | +0.78 |
| stage11 | Paris-Lille-3D | validation | single-pass | E2 Uncertainty-Guided | 1 | +0.45 (n=1) | 1 | 0 | +0.45 | +0.45 |
| stage11 | Paris-Lille-3D | validation | multipass_r2 | E2 Uncertainty-Guided | 1 | +0.62 (n=1) | 1 | 0 | +0.62 | +0.62 |
| stage11 | Paris-Lille-3D | validation | single-pass | E3-CPAR Neutral Prior | 3 | +1.06 ± 0.33 | 3 | 0 | +0.67 | +1.28 |
| stage11 | Paris-Lille-3D | validation | multipass_r2 | E3-CPAR Neutral Prior | 3 | +1.12 ± 0.38 | 3 | 0 | +0.80 | +1.54 |
| stage11 | Paris-Lille-3D | validation | single-pass | LG-CPAR Full Context | 3 | +1.10 ± 0.23 | 3 | 0 | +0.83 | +1.24 |
| stage11 | Paris-Lille-3D | validation | multipass_r2 | LG-CPAR Full Context | 3 | +1.09 ± 0.35 | 3 | 0 | +0.76 | +1.46 |
| stage11 | Paris-Lille-3D | validation | single-pass | LG-CPAR Selective Context | 3 | +1.10 ± 0.23 | 3 | 0 | +0.83 | +1.24 |
| stage11 | Paris-Lille-3D | validation | multipass_r2 | LG-CPAR Selective Context | 3 | +1.09 ± 0.35 | 3 | 0 | +0.76 | +1.46 |
| stage11 | Paris-Lille-3D | heldout | single-pass | E1 Context Refinement | 1 | +1.39 (n=1) | 1 | 0 | +1.39 | +1.39 |
| stage11 | Paris-Lille-3D | heldout | multipass_r2 | E1 Context Refinement | 1 | +1.14 (n=1) | 1 | 0 | +1.14 | +1.14 |
| stage11 | Paris-Lille-3D | heldout | single-pass | E2 Uncertainty-Guided | 1 | +1.39 (n=1) | 1 | 0 | +1.39 | +1.39 |
| stage11 | Paris-Lille-3D | heldout | multipass_r2 | E2 Uncertainty-Guided | 1 | +1.18 (n=1) | 1 | 0 | +1.18 | +1.18 |
| stage11 | Paris-Lille-3D | heldout | single-pass | E3-CPAR Neutral Prior | 3 | +2.33 ± 1.39 | 3 | 0 | +0.94 | +3.72 |
| stage11 | Paris-Lille-3D | heldout | multipass_r2 | E3-CPAR Neutral Prior | 3 | +2.27 ± 0.92 | 3 | 0 | +1.24 | +3.03 |
| stage11 | Paris-Lille-3D | heldout | single-pass | LG-CPAR Full Context | 3 | +2.44 ± 1.17 | 3 | 0 | +1.37 | +3.68 |
| stage11 | Paris-Lille-3D | heldout | multipass_r2 | LG-CPAR Full Context | 3 | +2.25 ± 0.85 | 3 | 0 | +1.47 | +3.15 |
| stage11 | Paris-Lille-3D | heldout | single-pass | LG-CPAR Selective Context | 3 | +2.44 ± 1.17 | 3 | 0 | +1.37 | +3.68 |
| stage11 | Paris-Lille-3D | heldout | multipass_r2 | LG-CPAR Selective Context | 3 | +2.25 ± 0.85 | 3 | 0 | +1.47 | +3.15 |
| historical | Toronto-3D | validation | single-pass | E1 Context Refinement | 3 | -0.10 ± 0.30 | 2 | 1 | -0.45 | +0.09 |
| historical | Toronto-3D | validation | multipass_r2 | E1 Context Refinement | 3 | +0.62 ± 0.14 | 3 | 0 | +0.49 | +0.77 |
| historical | Toronto-3D | validation | single-pass | E2 Uncertainty-Guided | 3 | +1.02 ± 0.10 | 3 | 0 | +0.92 | +1.12 |
| historical | Toronto-3D | validation | multipass_r2 | E2 Uncertainty-Guided | 3 | +1.22 ± 0.03 | 3 | 0 | +1.19 | +1.24 |
| historical | Toronto-3D | validation | single-pass | E3-CPAR Neutral Prior | 3 | +0.99 ± 0.02 | 3 | 0 | +0.97 | +1.02 |
| historical | Toronto-3D | validation | multipass_r2 | E3-CPAR Neutral Prior | 3 | +1.19 ± 0.01 | 3 | 0 | +1.19 | +1.20 |
| historical | Toronto-3D | validation | single-pass | LG-CPAR Full Context | 3 | +0.95 ± 0.03 | 3 | 0 | +0.92 | +0.97 |
| historical | Toronto-3D | validation | multipass_r2 | LG-CPAR Full Context | 3 | +1.22 ± 0.04 | 3 | 0 | +1.17 | +1.25 |
| historical | Toronto-3D | validation | single-pass | LG-CPAR Selective Context | 3 | +0.95 ± 0.03 | 3 | 0 | +0.92 | +0.97 |
| historical | Toronto-3D | validation | multipass_r2 | LG-CPAR Selective Context | 3 | +1.22 ± 0.04 | 3 | 0 | +1.17 | +1.25 |
| historical | Toronto-3D | heldout | single-pass | E1 Context Refinement | 3 | +0.12 ± 0.20 | 2 | 1 | -0.10 | +0.27 |
| historical | Toronto-3D | heldout | multipass_r2 | E1 Context Refinement | 3 | +1.06 ± 0.30 | 3 | 0 | +0.77 | +1.38 |
| historical | Toronto-3D | heldout | single-pass | E2 Uncertainty-Guided | 3 | +0.80 ± 0.09 | 3 | 0 | +0.71 | +0.88 |
| historical | Toronto-3D | heldout | multipass_r2 | E2 Uncertainty-Guided | 3 | +1.12 ± 0.08 | 3 | 0 | +1.04 | +1.20 |
| historical | Toronto-3D | heldout | single-pass | E3-CPAR Neutral Prior | 3 | +0.80 ± 0.00 | 3 | 0 | +0.80 | +0.81 |
| historical | Toronto-3D | heldout | multipass_r2 | E3-CPAR Neutral Prior | 3 | +1.18 ± 0.06 | 3 | 0 | +1.12 | +1.24 |
| historical | Toronto-3D | heldout | single-pass | LG-CPAR Full Context | 3 | +0.82 ± 0.06 | 3 | 0 | +0.76 | +0.86 |
| historical | Toronto-3D | heldout | multipass_r2 | LG-CPAR Full Context | 3 | +1.20 ± 0.09 | 3 | 0 | +1.11 | +1.28 |
| historical | Toronto-3D | heldout | single-pass | LG-CPAR Selective Context | 3 | +0.82 ± 0.06 | 3 | 0 | +0.76 | +0.86 |
| historical | Toronto-3D | heldout | multipass_r2 | LG-CPAR Selective Context | 3 | +1.20 ± 0.09 | 3 | 0 | +1.11 | +1.28 |
| historical | Paris-Lille-3D | validation | single-pass | E1 Context Refinement | 3 | +0.99 ± 0.07 | 3 | 0 | +0.92 | +1.03 |
| historical | Paris-Lille-3D | validation | multipass_r2 | E1 Context Refinement | 3 | +0.79 ± 0.03 | 3 | 0 | +0.76 | +0.82 |
| historical | Paris-Lille-3D | validation | single-pass | E2 Uncertainty-Guided | 3 | +0.67 ± 0.28 | 3 | 0 | +0.45 | +0.98 |
| historical | Paris-Lille-3D | validation | multipass_r2 | E2 Uncertainty-Guided | 3 | +0.75 ± 0.12 | 3 | 0 | +0.62 | +0.85 |
| historical | Paris-Lille-3D | validation | single-pass | E3-CPAR Neutral Prior | 3 | +0.76 ± 0.11 | 3 | 0 | +0.67 | +0.89 |
| historical | Paris-Lille-3D | validation | multipass_r2 | E3-CPAR Neutral Prior | 3 | +0.80 ± 0.03 | 3 | 0 | +0.77 | +0.83 |
| historical | Paris-Lille-3D | validation | single-pass | LG-CPAR Full Context | 3 | +0.63 ± 0.39 | 3 | 0 | +0.18 | +0.87 |
| historical | Paris-Lille-3D | validation | multipass_r2 | LG-CPAR Full Context | 3 | +0.83 ± 0.13 | 3 | 0 | +0.74 | +0.98 |
| historical | Paris-Lille-3D | validation | single-pass | LG-CPAR Selective Context | 3 | +0.63 ± 0.39 | 3 | 0 | +0.18 | +0.87 |
| historical | Paris-Lille-3D | validation | multipass_r2 | LG-CPAR Selective Context | 3 | +0.83 ± 0.13 | 3 | 0 | +0.74 | +0.98 |
| historical | Paris-Lille-3D | heldout | single-pass | E1 Context Refinement | 3 | +1.43 ± 0.17 | 3 | 0 | +1.28 | +1.62 |
| historical | Paris-Lille-3D | heldout | multipass_r2 | E1 Context Refinement | 3 | +1.19 ± 0.22 | 3 | 0 | +1.00 | +1.43 |
| historical | Paris-Lille-3D | heldout | single-pass | E2 Uncertainty-Guided | 3 | +1.33 ± 0.28 | 3 | 0 | +1.03 | +1.58 |
| historical | Paris-Lille-3D | heldout | multipass_r2 | E2 Uncertainty-Guided | 3 | +1.35 ± 0.42 | 3 | 0 | +1.04 | +1.84 |
| historical | Paris-Lille-3D | heldout | single-pass | E3-CPAR Neutral Prior | 3 | +1.43 ± 0.43 | 3 | 0 | +0.94 | +1.70 |
| historical | Paris-Lille-3D | heldout | multipass_r2 | E3-CPAR Neutral Prior | 3 | +1.47 ± 0.20 | 3 | 0 | +1.24 | +1.60 |
| historical | Paris-Lille-3D | heldout | single-pass | LG-CPAR Full Context | 3 | +1.44 ± 0.08 | 3 | 0 | +1.37 | +1.53 |
| historical | Paris-Lille-3D | heldout | multipass_r2 | LG-CPAR Full Context | 3 | +1.56 ± 0.15 | 3 | 0 | +1.47 | +1.74 |
| historical | Paris-Lille-3D | heldout | single-pass | LG-CPAR Selective Context | 3 | +1.44 ± 0.08 | 3 | 0 | +1.37 | +1.53 |
| historical | Paris-Lille-3D | heldout | multipass_r2 | LG-CPAR Selective Context | 3 | +1.56 ± 0.15 | 3 | 0 | +1.47 | +1.74 |

## Bảng F03 - Single-pass so với multipass

| dataset | Method | mIoU difference validation (pp, SP-MP) | OA difference validation (pp) | n seeds validation | mIoU difference heldout (pp, SP-MP) | OA difference heldout (pp) | n seeds heldout | Runtime reduction (%) warm e2e | Speedup (x) warm e2e | Speedup (x) fixed 16,384 block |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E0 | +0.08 ± 0.46 | -0.06 ± 0.19 | 3 | -0.89 ± 0.28 | -0.20 ± 0.10 | 3 | 78.4 | 4.63 | 2.52 |
| Toronto-3D | E1 Context Refinement | -1.12 (n=1) | -0.31 (n=1) | 1 | -1.89 (n=1) | -0.44 (n=1) | 1 | 31.7 | 1.46 | 1.31 |
| Toronto-3D | E2 Uncertainty-Guided | -0.62 (n=1) | -0.30 (n=1) | 1 | -1.48 (n=1) | -0.40 (n=1) | 1 | 31.3 | 1.45 | 1.32 |
| Toronto-3D | E3-CPAR Neutral Prior | -0.24 ± 0.38 | -0.17 ± 0.18 | 3 | -1.41 ± 0.15 | -0.28 ± 0.07 | 3 | 34.2 | 1.52 | 1.32 |
| Toronto-3D | LG-CPAR Full Context | -0.21 ± 0.45 | -0.12 ± 0.16 | 3 | -1.31 ± 0.26 | -0.25 ± 0.06 | 3 | 32.1 | 1.47 | 1.34 |
| Toronto-3D | LG-CPAR Selective Context | -0.21 ± 0.45 | -0.12 ± 0.16 | 3 | -1.31 ± 0.26 | -0.25 ± 0.06 | 3 | 68.8 | 3.20 | 2.11 |
| Paris-Lille-3D | E0 | -0.79 ± 0.13 | -0.17 ± 0.05 | 3 | -2.18 ± 0.80 | -0.11 ± 0.04 | 3 | 77.6 | 4.46 | 2.73 |
| Paris-Lille-3D | E1 Context Refinement | -0.50 (n=1) | -0.13 (n=1) | 1 | -1.33 (n=1) | -0.02 (n=1) | 1 | 34.4 | 1.52 | 1.41 |
| Paris-Lille-3D | E2 Uncertainty-Guided | -0.81 (n=1) | -0.13 (n=1) | 1 | -1.38 (n=1) | -0.05 (n=1) | 1 | 29.8 | 1.43 | 1.39 |
| Paris-Lille-3D | E3-CPAR Neutral Prior | -0.85 ± 0.27 | -0.11 ± 0.02 | 3 | -2.12 ± 0.26 | -0.09 ± 0.03 | 3 | 28.5 | 1.40 | 1.36 |
| Paris-Lille-3D | LG-CPAR Full Context | -0.78 ± 0.25 | -0.11 ± 0.03 | 3 | -1.98 ± 0.50 | -0.08 ± 0.04 | 3 | 32.6 | 1.48 | 1.32 |
| Paris-Lille-3D | LG-CPAR Selective Context | -0.78 ± 0.25 | -0.11 ± 0.03 | 3 | -1.98 ± 0.50 | -0.08 ± 0.04 | 3 | 69.8 | 3.31 | 2.30 |

![FigF01_single_vs_multipass_runtime](figures/FigF01_single_vs_multipass_runtime.png)

## Bảng F04 - Full Context so với Selective Context

| Dataset | Inference protocol | checks (seed x split x LG head) | Descriptor agreement (context fp16 exact fraction, min) | descriptor max |diff| | Prediction agreement (voxel, min) | voxel mismatches (total) | raw-point mismatches (total) | mIoU difference (pp, max |.|) | Runtime reduction (%) warm e2e | Context-stage reduction (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | single-pass | 10 | 1.000000 | 0 | 1.000000 | 0 | 0 | +0.0000 | 78.7 | 92.8 |
| Toronto-3D | multipass_r2 | 10 | 1.000000 | 0 | 1.000000 | 0 | 0 | +0.0000 | 53.7 | 92.8 |
| Paris-Lille-3D | single-pass | 10 | 1.000000 | 0 | 1.000000 | 0 | 0 | +0.0000 | 79.0 | 92.9 |
| Paris-Lille-3D | multipass_r2 | 10 | 1.000000 | 0 | 1.000000 | 0 | 0 | +0.0000 | 53.3 | 92.6 |

![FigF06_full_vs_selective_context](figures/FigF06_full_vs_selective_context.png)

Level-by-level checks (descriptors, neighbour lists, normalisation, modulation weights, logits, decisions, voxel and raw-point labels) are in F13a/F13b; the production in-memory pipeline check is F13c.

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

| dataset | protocol | split | pipeline backbone top-1 mismatches vs cache | pipeline logits max |diff| vs cache | candidates equal | P(SWITCH) max |diff| | KEEP/SWITCH mismatches | final voxel mismatches | raw-point mismatches | mIoU full | mIoU selective | mIoU diff (pp) | context rows full / selective |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | single-pass | validation | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 77.182 | 77.182 | +0.0000 | 1877530 / 93879 |
| Toronto-3D | single-pass | heldout | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 67.832 | 67.832 | +0.0000 | 4255054 / 212753 |
| Toronto-3D | multipass_r2 | validation | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 77.911 | 77.911 | +0.0000 | 1877530 / 93879 |
| Toronto-3D | multipass_r2 | heldout | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 69.267 | 69.267 | +0.0000 | 4255054 / 212753 |
| Paris-Lille-3D | single-pass | validation | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 90.738 | 90.738 | +0.0000 | 4576297 / 228817 |
| Paris-Lille-3D | single-pass | heldout | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 79.818 | 79.818 | +0.0000 | 5558814 / 277941 |
| Paris-Lille-3D | multipass_r2 | validation | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 91.303 | 91.303 | +0.0000 | 4576297 / 228817 |
| Paris-Lille-3D | multipass_r2 | heldout | 0 | 0.0 | True | 0.0 | 0 | 0 | 0 | 81.512 | 81.512 | +0.0000 | 5558814 / 277941 |

## Bảng F02 - Hiệu năng tính toán (đo có kiểm soát)

Timing protocol: seed-42 checkpoints, RTX 3090, exclusive or independently verified uncontended GPU (no foreign SM activity in nvidia-smi pmon during the measurement), CUDA-synchronised boundaries; warm = in-process, loading of the processed voxel files included, model loading excluded. Historical Stage 11A timings (a separate campaign and code path) are NOT mixed in here.

| dataset | Method | Parameters | Latency at matched input (16,384-voxel block + support, ms) | matched input voxels incl. support | End-to-end runtime (warm, s) | n warm | Throughput (raw points/s) | Peak VRAM (GB, torch max allocated) | Peak CPU RAM (GiB, process tree) |
|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | PointNet++ MSG (previous work; = E0 single-pass) | 1882336 | 600.2 ± 6.5 | 241719 | 5.91 ± 0.02 | 5 | 1739170 | 0.67 | 10.75 |
| Toronto-3D | DGCNN | 981504 | 604.7 ± 4.0 | 241719 | 6.69 ± 0.02 | 5 | 1538347 | 3.19 | 10.53 |
| Toronto-3D | RandLA-Net | 4984040 | 2078.7 ± 12.0 | 241719 | 10.28 ± 0.31 | 5 | 1000650 | 1.33 | 13.88 |
| Toronto-3D | KPConv | 18341000 | 2973.6 ± 6.7 | 241719 | 16.41 ± 0.05 | 5 | 626862 | 2.06 | 16.10 |
| Toronto-3D | Point Transformer V3 | 46154792 | 656.4 ± 5.6 | 241719 | 10.07 ± 0.02 | 5 | 1021006 | 0.81 | 10.95 |
| Toronto-3D | LitePT | 12700016 | 536.0 ± 5.4 | 241719 | 8.15 ± 0.02 | 5 | 1262353 | 2.24 | 11.50 |
| Toronto-3D | E0 (single-pass) | 1882336 | 600.2 ± 6.5 | 241719 | 5.91 ± 0.02 | 5 | 1739170 | 0.67 | 10.75 |
| Toronto-3D | E1 Context Refinement (single-pass) | 1991201 | 2930.8 ± 21.9 | 241719 | 46.59 ± 0.38 | 5 | 220727 | 6.30 | 11.02 |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | 1991201 | 2729.5 ± 12.0 | 241719 | 44.05 ± 0.18 | 5 | 233461 | 5.26 | 11.37 |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | 1992587 | 2749.9 ± 17.3 | 241719 | 44.13 ± 0.17 | 5 | 233043 | 5.26 | 11.99 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | 1992587 | 2720.3 ± 18.1 | 241719 | 43.88 ± 0.04 | 5 | 234358 | 5.26 | 11.21 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | 1992587 | 800.6 ± 9.8 | 241719 | 9.34 ± 0.05 | 5 | 1101513 | 5.26 | 11.74 |
| Toronto-3D | E0 (multipass_r2) | 1882336 | 1510.4 ± 7.8 | 241719 | 27.38 ± 0.05 | 5 | 375631 | 4.27 | 9.48 |
| Toronto-3D | E1 Context Refinement (multipass_r2) | 1991201 | 3841.2 ± 37.3 | 241719 | 68.17 ± 0.45 | 5 | 150862 | 6.30 | 9.88 |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | 1991201 | 3616.3 ± 12.3 | 241719 | 64.09 ± 0.24 | 5 | 160467 | 4.27 | 9.78 |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | 1992587 | 3619.3 ± 11.8 | 241719 | 67.02 ± 0.22 | 5 | 153454 | 4.27 | 10.03 |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | 1992587 | 3633.0 ± 13.6 | 241719 | 64.59 ± 0.18 | 5 | 159225 | 4.27 | 10.42 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | 1992587 | 1685.9 ± 8.2 | 241719 | 29.92 ± 0.25 | 5 | 343711 | 4.27 | 10.01 |
| Paris-Lille-3D | PointNet++ MSG (previous work; = E0 single-pass) | 1882465 | 978.4 ± 6.4 | 390987 | 8.00 ± 0.02 | 5 | 2675156 | 0.73 | 11.81 |
| Paris-Lille-3D | DGCNN | 981760 | 1044.5 ± 5.1 | 390987 | 9.09 ± 0.02 | 5 | 2354604 | 3.25 | 11.72 |
| Paris-Lille-3D | RandLA-Net | 4984073 | 3958.7 ± 9.7 | 390987 | 13.36 ± 0.29 | 5 | 1601990 | 1.40 | 15.60 |
| Paris-Lille-3D | KPConv | 18341129 | 5361.4 ± 13.2 | 390987 | 17.02 ± 0.21 | 5 | 1257910 | 1.80 | 16.10 |
| Paris-Lille-3D | Point Transformer V3 | 46154857 | 929.1 ± 9.0 | 390987 | 11.75 ± 0.01 | 5 | 1821661 | 0.77 | 11.54 |
| Paris-Lille-3D | LitePT | 12700089 | 765.5 ± 7.6 | 390987 | 9.21 ± 0.03 | 5 | 2324901 | 1.23 | 11.97 |
| Paris-Lille-3D | E0 (single-pass) | 1882465 | 978.4 ± 6.4 | 390987 | 8.00 ± 0.02 | 5 | 2675156 | 0.73 | 11.81 |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | 1991618 | 4798.9 ± 26.6 | 390987 | 64.63 ± 0.33 | 5 | 331158 | 6.87 | 12.01 |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | 1991618 | 4355.5 ± 20.6 | 390987 | 61.04 ± 0.13 | 5 | 350624 | 6.87 | 12.63 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | 1993004 | 4410.6 ± 28.3 | 390987 | 61.30 ± 0.16 | 5 | 349127 | 6.87 | 12.73 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | 1993004 | 4611.4 ± 24.2 | 390987 | 58.36 ± 0.38 | 5 | 366766 | 6.87 | 12.44 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | 1993004 | 1277.0 ± 13.0 | 390987 | 12.23 ± 0.06 | 5 | 1750554 | 6.87 | 13.26 |
| Paris-Lille-3D | E0 (multipass_r2) | 1882465 | 2669.7 ± 22.7 | 390987 | 35.66 ± 0.05 | 5 | 600147 | 5.58 | 9.90 |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | 1991618 | 6745.9 ± 27.0 | 390987 | 98.56 ± 0.55 | 5 | 217164 | 6.82 | 10.39 |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | 1991618 | 6070.7 ± 22.5 | 390987 | 86.99 ± 1.09 | 5 | 246053 | 5.58 | 10.29 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | 1993004 | 6008.2 ± 31.5 | 390987 | 85.70 ± 1.52 | 5 | 249813 | 5.58 | 10.53 |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | 1993004 | 6081.9 ± 16.9 | 390987 | 86.61 ± 1.33 | 5 | 247173 | 5.58 | 10.78 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | 1993004 | 2937.1 ± 13.2 | 390987 | 40.48 ± 0.06 | 5 | 528683 | 5.58 | 10.95 |

![FigF04_end_to_end_runtime](figures/FigF04_end_to_end_runtime.png)

![FigF03_previous_work_latency](figures/FigF03_previous_work_latency.png)

![FigF05_accuracy_runtime_tradeoff](figures/FigF05_accuracy_runtime_tradeoff.png)

## Phân rã runtime, head-only, forward-only, đầu vào cố định và chạy nguội

| dataset | Method | load_and_preprocess_s | backbone_s | gate_s | context_s | head_s | reconstruct_s | unaccounted_s | total_s | forward calls | forward samples | processed points | raw points |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | PointNet++ MSG | 1.99 | 3.81 | 0.00 | 0.00 | 0.00 | 0.08 | 0.03 | 5.91 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | DGCNN | 1.98 | 4.62 | 0.00 | 0.00 | 0.00 | 0.08 | 0.01 | 6.69 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | RandLA-Net | 2.22 | 7.95 | 0.00 | 0.00 | 0.00 | 0.08 | 0.03 | 10.28 | 47 | 185 | 12124160 | 10283800 |
| Toronto-3D | KPConv | 1.99 | 14.33 | 0.00 | 0.00 | 0.00 | 0.09 | 0.01 | 16.41 | 110 | 655 | 10731520 | 10283800 |
| Toronto-3D | Point Transformer V3 | 2.10 | 7.88 | 0.00 | 0.00 | 0.00 | 0.08 | 0.01 | 10.07 | 87 | 345 | 10302956 | 10283800 |
| Toronto-3D | LitePT | 2.09 | 5.96 | 0.00 | 0.00 | 0.00 | 0.08 | 0.01 | 8.15 | 87 | 345 | 10302956 | 10283800 |
| Toronto-3D | E0 (single-pass) | 1.99 | 3.81 | 0.00 | 0.00 | 0.00 | 0.08 | 0.03 | 5.91 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | E1 Context Refinement (single-pass) | 1.98 | 4.16 | 0.33 | 36.38 | 3.61 | 0.08 | 0.06 | 46.59 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | 1.98 | 4.22 | 0.34 | 36.98 | 0.40 | 0.07 | 0.06 | 44.05 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | 1.98 | 4.20 | 0.33 | 37.07 | 0.41 | 0.08 | 0.06 | 44.13 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | 1.99 | 4.03 | 0.33 | 36.99 | 0.41 | 0.08 | 0.06 | 43.88 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | 1.98 | 3.96 | 0.34 | 2.66 | 0.27 | 0.08 | 0.05 | 9.34 | 41 | 655 | 2682880 | 10283800 |
| Toronto-3D | E0 (multipass_r2) | 1.98 | 25.27 | 0.00 | 0.00 | 0.00 | 0.08 | 0.05 | 27.38 | 328 | 5240 | 21463040 | 10283800 |
| Toronto-3D | E1 Context Refinement (multipass_r2) | 1.99 | 24.76 | 0.39 | 37.22 | 3.68 | 0.08 | 0.06 | 68.17 | 328 | 5240 | 21463040 | 10283800 |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | 1.98 | 24.73 | 0.40 | 36.44 | 0.41 | 0.08 | 0.06 | 64.09 | 328 | 5240 | 21463040 | 10283800 |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | 2.07 | 24.85 | 0.41 | 39.09 | 0.44 | 0.09 | 0.07 | 67.02 | 328 | 5240 | 21463040 | 10283800 |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | 1.98 | 24.51 | 0.39 | 37.16 | 0.42 | 0.08 | 0.06 | 64.59 | 328 | 5240 | 21463040 | 10283800 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | 1.98 | 24.46 | 0.40 | 2.68 | 0.28 | 0.08 | 0.04 | 29.92 | 328 | 5240 | 21463040 | 10283800 |
| Paris-Lille-3D | PointNet++ MSG | 2.56 | 5.24 | 0.00 | 0.00 | 0.00 | 0.16 | 0.03 | 8.00 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | DGCNN | 2.58 | 6.33 | 0.00 | 0.00 | 0.00 | 0.17 | 0.01 | 9.09 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | RandLA-Net | 2.93 | 10.26 | 0.00 | 0.00 | 0.00 | 0.17 | 0.01 | 13.36 | 60 | 240 | 15728640 | 21402421 |
| Paris-Lille-3D | KPConv | 2.57 | 14.26 | 0.00 | 0.00 | 0.00 | 0.17 | 0.01 | 17.02 | 143 | 855 | 14008320 | 21402421 |
| Paris-Lille-3D | Point Transformer V3 | 2.81 | 8.73 | 0.00 | 0.00 | 0.00 | 0.19 | 0.02 | 11.75 | 113 | 450 | 12841820 | 21402421 |
| Paris-Lille-3D | LitePT | 2.70 | 6.32 | 0.00 | 0.00 | 0.00 | 0.17 | 0.01 | 9.21 | 113 | 450 | 12841820 | 21402421 |
| Paris-Lille-3D | E0 (single-pass) | 2.56 | 5.24 | 0.00 | 0.00 | 0.00 | 0.16 | 0.03 | 8.00 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | 2.56 | 5.43 | 0.41 | 49.32 | 6.65 | 0.16 | 0.11 | 64.63 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | 2.66 | 5.39 | 0.43 | 51.77 | 0.49 | 0.18 | 0.12 | 61.04 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | 2.67 | 5.45 | 0.42 | 51.96 | 0.49 | 0.18 | 0.12 | 61.30 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | 2.54 | 5.34 | 0.41 | 49.35 | 0.44 | 0.16 | 0.10 | 58.36 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | 2.56 | 5.23 | 0.41 | 3.50 | 0.31 | 0.16 | 0.06 | 12.23 | 54 | 855 | 3502080 | 21402421 |
| Paris-Lille-3D | E0 (multipass_r2) | 2.57 | 32.87 | 0.00 | 0.00 | 0.00 | 0.16 | 0.06 | 35.66 | 428 | 6840 | 28016640 | 21402421 |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | 2.56 | 32.19 | 0.46 | 56.08 | 7.02 | 0.16 | 0.09 | 98.56 | 428 | 6840 | 28016640 | 21402421 |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | 2.56 | 32.63 | 0.46 | 50.66 | 0.44 | 0.16 | 0.09 | 86.99 | 428 | 6840 | 28016640 | 21402421 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | 2.56 | 32.46 | 0.46 | 49.53 | 0.44 | 0.16 | 0.09 | 85.70 | 428 | 6840 | 28016640 | 21402421 |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | 2.56 | 32.12 | 0.46 | 50.78 | 0.44 | 0.16 | 0.09 | 86.61 | 428 | 6840 | 28016640 | 21402421 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | 2.66 | 32.96 | 0.48 | 3.76 | 0.38 | 0.18 | 0.06 | 40.48 | 428 | 6840 | 28016640 | 21402421 |

![FigF07_runtime_breakdown](figures/FigF07_runtime_breakdown.png)

| dataset | head | candidates | mean ms | std ms | median ms | p95 ms | candidates/s | parameters |
|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | E1 Context Refinement | 1024 | 0.2944 | 0.004 | 0.2929 | 0.3011 | 3477858 | 109153 |
| Paris-Lille-3D | E1 Context Refinement | 4096 | 0.3063 | 0.0065 | 0.3052 | 0.313 | 13373454 | 109153 |
| Paris-Lille-3D | E1 Context Refinement | 16384 | 0.8753 | 0.0019 | 0.8755 | 0.8781 | 18717099 | 109153 |
| Paris-Lille-3D | E1 Context Refinement | 65536 | 3.0646 | 0.0125 | 3.0592 | 3.0936 | 21384895 | 109153 |
| Paris-Lille-3D | E2 Uncertainty-Guided | 1024 | 0.293 | 0.0054 | 0.2924 | 0.3027 | 3494467 | 109153 |
| Paris-Lille-3D | E2 Uncertainty-Guided | 4096 | 0.3022 | 0.0046 | 0.3016 | 0.3105 | 13554727 | 109153 |
| Paris-Lille-3D | E2 Uncertainty-Guided | 16384 | 0.8761 | 0.002 | 0.8755 | 0.8802 | 18700327 | 109153 |
| Paris-Lille-3D | E2 Uncertainty-Guided | 65536 | 3.0612 | 0.0023 | 3.0618 | 3.0648 | 21408501 | 109153 |
| Paris-Lille-3D | E3-CPAR Neutral Prior | 1024 | 0.4672 | 0.0171 | 0.4623 | 0.4859 | 2191861 | 110539 |
| Paris-Lille-3D | E3-CPAR Neutral Prior | 4096 | 0.4699 | 0.012 | 0.469 | 0.4815 | 8716892 | 110539 |
| Paris-Lille-3D | E3-CPAR Neutral Prior | 16384 | 0.9971 | 0.0094 | 0.9953 | 1.0051 | 16432166 | 110539 |
| Paris-Lille-3D | E3-CPAR Neutral Prior | 65536 | 3.3818 | 0.0264 | 3.3674 | 3.4262 | 19378867 | 110539 |
| Paris-Lille-3D | LG-CPAR (Full = Selective head) | 1024 | 0.4616 | 0.0111 | 0.4608 | 0.4754 | 2218443 | 110539 |
| Paris-Lille-3D | LG-CPAR (Full = Selective head) | 4096 | 0.4692 | 0.0396 | 0.4623 | 0.4855 | 8730447 | 110539 |
| Paris-Lille-3D | LG-CPAR (Full = Selective head) | 16384 | 0.997 | 0.0052 | 0.9958 | 1.0089 | 16433854 | 110539 |
| Paris-Lille-3D | LG-CPAR (Full = Selective head) | 65536 | 3.3651 | 0.0049 | 3.3638 | 3.3737 | 19475184 | 110539 |
| Toronto-3D | E1 Context Refinement | 1024 | 0.3241 | 0.1329 | 0.2934 | 0.4167 | 3159142 | 108865 |
| Toronto-3D | E1 Context Refinement | 4096 | 0.3383 | 0.1398 | 0.3021 | 0.509 | 12107759 | 108865 |
| Toronto-3D | E1 Context Refinement | 16384 | 0.8724 | 0.0016 | 0.8724 | 0.8751 | 18779343 | 108865 |
| Toronto-3D | E1 Context Refinement | 65536 | 3.056 | 0.0038 | 3.0556 | 3.0629 | 21445087 | 108865 |
| Toronto-3D | E2 Uncertainty-Guided | 1024 | 0.3021 | 0.0128 | 0.3 | 0.3185 | 3389065 | 108865 |
| Toronto-3D | E2 Uncertainty-Guided | 4096 | 0.301 | 0.0098 | 0.299 | 0.3095 | 13610071 | 108865 |
| Toronto-3D | E2 Uncertainty-Guided | 16384 | 0.8735 | 0.0017 | 0.8735 | 0.8761 | 18756594 | 108865 |
| Toronto-3D | E2 Uncertainty-Guided | 65536 | 3.0674 | 0.0129 | 3.0618 | 3.09 | 21365382 | 108865 |
| Toronto-3D | E3-CPAR Neutral Prior | 1024 | 0.4603 | 0.0167 | 0.4582 | 0.4995 | 2224529 | 110251 |
| Toronto-3D | E3-CPAR Neutral Prior | 4096 | 0.4641 | 0.0133 | 0.4618 | 0.4775 | 8825476 | 110251 |
| Toronto-3D | E3-CPAR Neutral Prior | 16384 | 0.9934 | 0.0044 | 0.9923 | 0.9969 | 16493145 | 110251 |
| Toronto-3D | E3-CPAR Neutral Prior | 65536 | 3.3594 | 0.0067 | 3.3582 | 3.3677 | 19508230 | 110251 |
| Toronto-3D | LG-CPAR (Full = Selective head) | 1024 | 0.4564 | 0.0144 | 0.4552 | 0.4718 | 2243662 | 110251 |
| Toronto-3D | LG-CPAR (Full = Selective head) | 4096 | 0.4658 | 0.0117 | 0.4639 | 0.4742 | 8793786 | 110251 |
| Toronto-3D | LG-CPAR (Full = Selective head) | 16384 | 0.9976 | 0.0167 | 0.9943 | 1.0044 | 16422608 | 110251 |
| Toronto-3D | LG-CPAR (Full = Selective head) | 65536 | 3.3849 | 0.0203 | 3.3853 | 3.4141 | 19361280 | 110251 |

| dataset | backbone | input | status | batch size | input points | processed points | mean ms | std ms | median ms | p95 ms | input points/s | peak alloc MB | parameters |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | PointNet++ MSG | native | OK | 16 | 65536 | 65536 | 66.431 | 0.528 | 66.256 | 66.956 | 986529 | 536 | 1882336 |
| Toronto-3D | PointNet++ MSG | matched_4096 | OK | 1 | 4096 | 4096 | 48.753 | 1.338 | 48.311 | 50.135 | 84015 | 48 | 1882336 |
| Toronto-3D | PointNet++ MSG | matched_16384 | OK | 1 | 16384 | 16384 | 49.411 | 0.681 | 49.296 | 50.655 | 331583 | 144 | 1882336 |
| Toronto-3D | DGCNN | native | OK | 16 | 65536 | 65536 | 89.060 | 0.107 | 89.009 | 89.259 | 735865 | 3117 | 981504 |
| Toronto-3D | DGCNN | matched_4096 | OK | 1 | 4096 | 4096 | 6.245 | 0.066 | 6.257 | 6.332 | 655874 | 206 | 981504 |
| Toronto-3D | DGCNN | matched_16384 | OK | 1 | 16384 | 16384 | 61.743 | 0.103 | 61.737 | 61.907 | 265359 | 3092 | 981504 |
| Toronto-3D | RandLA-Net | native | OK | 4 | 262144 | 262144 | 59.848 | 0.290 | 59.789 | 60.284 | 4380152 | 1206 | 4984040 |
| Toronto-3D | RandLA-Net | matched_4096 | OK | 1 | 4096 | 4096 | 3.560 | 0.239 | 3.507 | 3.947 | 1150675 | 47 | 4984040 |
| Toronto-3D | RandLA-Net | matched_16384 | OK | 1 | 16384 | 16384 | 4.846 | 0.132 | 4.812 | 5.106 | 3380993 | 102 | 4984040 |
| Toronto-3D | KPConv | native | OK | 6 | 98304 | 98304 | 48.177 | 0.251 | 48.137 | 48.603 | 2040492 | 1616 | 18341000 |
| Toronto-3D | KPConv | matched_4096 | OK | 1 | 4096 | 4096 | 7.090 | 1.246 | 6.818 | 7.895 | 577720 | 153 | 18341000 |
| Toronto-3D | KPConv | matched_16384 | OK | 1 | 16384 | 16384 | 10.105 | 0.195 | 10.057 | 10.412 | 1621341 | 336 | 18341000 |
| Toronto-3D | Point Transformer V3 | native | OK | 4 | 131072 | 116328 | 59.713 | 0.995 | 59.938 | 60.997 | 2195025 | 544 | 46154792 |
| Toronto-3D | Point Transformer V3 | matched_4096 | OK | 1 | 4096 | 3965 | 26.745 | 1.283 | 26.568 | 27.655 | 153150 | 213 | 46154792 |
| Toronto-3D | Point Transformer V3 | matched_16384 | OK | 1 | 16384 | 14626 | 28.561 | 7.862 | 27.018 | 28.872 | 573652 | 234 | 46154792 |
| Toronto-3D | LitePT | native | OK | 4 | 131072 | 116328 | 38.701 | 0.678 | 38.839 | 39.674 | 3386812 | 647 | 12700016 |
| Toronto-3D | LitePT | matched_4096 | OK | 1 | 4096 | 3965 | 19.909 | 0.733 | 19.986 | 21.035 | 205731 | 73 | 12700016 |
| Toronto-3D | LitePT | matched_16384 | OK | 1 | 16384 | 14626 | 19.816 | 0.580 | 19.842 | 20.632 | 826800 | 92 | 12700016 |
| Paris-Lille-3D | PointNet++ MSG | native | OK | 16 | 65536 | 65536 | 66.624 | 0.731 | 66.319 | 67.767 | 983670 | 536 | 1882465 |
| Paris-Lille-3D | PointNet++ MSG | matched_4096 | OK | 1 | 4096 | 4096 | 48.445 | 1.032 | 48.225 | 50.077 | 84549 | 48 | 1882465 |
| Paris-Lille-3D | PointNet++ MSG | matched_16384 | OK | 1 | 16384 | 16384 | 50.184 | 2.804 | 49.396 | 53.251 | 326475 | 144 | 1882465 |
| Paris-Lille-3D | DGCNN | native | OK | 16 | 65536 | 65536 | 89.209 | 0.039 | 89.209 | 89.258 | 734633 | 3117 | 981760 |
| Paris-Lille-3D | DGCNN | matched_4096 | OK | 1 | 4096 | 4096 | 6.238 | 0.053 | 6.220 | 6.305 | 656655 | 206 | 981760 |
| Paris-Lille-3D | DGCNN | matched_16384 | OK | 1 | 16384 | 16384 | 61.857 | 0.112 | 61.878 | 61.980 | 264870 | 3092 | 981760 |
| Paris-Lille-3D | RandLA-Net | native | OK | 4 | 262144 | 262144 | 59.818 | 0.269 | 59.797 | 60.326 | 4382378 | 1206 | 4984073 |
| Paris-Lille-3D | RandLA-Net | matched_4096 | OK | 1 | 4096 | 4096 | 3.580 | 0.265 | 3.484 | 4.247 | 1144043 | 47 | 4984073 |
| Paris-Lille-3D | RandLA-Net | matched_16384 | OK | 1 | 16384 | 16384 | 4.802 | 0.010 | 4.800 | 4.817 | 3411993 | 102 | 4984073 |
| Paris-Lille-3D | KPConv | native | OK | 6 | 98304 | 98304 | 58.307 | 0.403 | 58.178 | 59.265 | 1685961 | 1626 | 18341129 |
| Paris-Lille-3D | KPConv | matched_4096 | OK | 1 | 4096 | 4096 | 6.692 | 0.234 | 6.689 | 7.115 | 612031 | 154 | 18341129 |
| Paris-Lille-3D | KPConv | matched_16384 | OK | 1 | 16384 | 16384 | 10.521 | 0.210 | 10.392 | 10.900 | 1557222 | 337 | 18341129 |
| Paris-Lille-3D | Point Transformer V3 | native | OK | 4 | 131072 | 115469 | 64.427 | 1.412 | 64.089 | 66.082 | 2034430 | 546 | 46154857 |
| Paris-Lille-3D | Point Transformer V3 | matched_4096 | OK | 1 | 4096 | 3977 | 26.915 | 1.234 | 26.905 | 29.269 | 152181 | 213 | 46154857 |
| Paris-Lille-3D | Point Transformer V3 | matched_16384 | OK | 1 | 16384 | 14779 | 28.891 | 8.149 | 27.222 | 29.351 | 567089 | 234 | 46154857 |
| Paris-Lille-3D | LitePT | native | OK | 4 | 131072 | 115469 | 42.925 | 0.439 | 42.988 | 43.588 | 3053504 | 720 | 12700089 |
| Paris-Lille-3D | LitePT | matched_4096 | OK | 1 | 4096 | 3977 | 19.980 | 0.669 | 20.070 | 20.980 | 205003 | 73 | 12700089 |
| Paris-Lille-3D | LitePT | matched_16384 | OK | 1 | 16384 | 14779 | 20.508 | 1.667 | 20.169 | 24.414 | 798902 | 94 | 12700089 |

| dataset | Method | target voxels | input voxels incl. support | mean ms | std ms | median ms | p95 ms | preprocess ms | backbone ms | gate ms | context ms | head ms | reconstruct ms | forward calls | forward samples | processed points | candidates | peak alloc MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | DGCNN | 4096 | 196444 | 549.1 | 5.1 | 548.6 | 557.8 | 85.3 | 463.2 | 0.00 | 0.0 | 0.00 | 0.015 | 3 | 33 | 135168 | 0 | 3126 |
| Toronto-3D | DGCNN | 16384 | 241719 | 604.7 | 4.0 | 603.9 | 612.1 | 95.1 | 508.8 | 0.00 | 0.0 | 0.00 | 0.031 | 3 | 36 | 147456 | 0 | 3128 |
| Toronto-3D | DGCNN | 65536 | 287664 | 681.3 | 2.1 | 681.2 | 685.4 | 108.8 | 569.7 | 0.00 | 0.0 | 0.00 | 0.101 | 3 | 41 | 167936 | 0 | 3130 |
| Toronto-3D | RandLA-Net | 4096 | 196444 | 2134.0 | 8.1 | 2135.9 | 2142.7 | 89.8 | 2043.3 | 0.00 | 0.0 | 0.00 | 0.016 | 2 | 8 | 524288 | 0 | 1220 |
| Toronto-3D | RandLA-Net | 16384 | 241719 | 2078.7 | 12.0 | 2078.1 | 2095.4 | 91.2 | 1985.0 | 0.00 | 0.0 | 0.00 | 0.041 | 2 | 8 | 524288 | 0 | 1223 |
| Toronto-3D | RandLA-Net | 65536 | 287664 | 3026.6 | 15.2 | 3028.0 | 3052.6 | 127.3 | 2896.1 | 0.00 | 0.0 | 0.00 | 0.111 | 3 | 12 | 786432 | 0 | 1224 |
| Toronto-3D | KPConv | 4096 | 196444 | 3604.6 | 7.5 | 3604.1 | 3617.8 | 84.9 | 3519.0 | 0.00 | 0.0 | 0.00 | 0.013 | 6 | 33 | 540672 | 0 | 1661 |
| Toronto-3D | KPConv | 16384 | 241719 | 2973.6 | 6.7 | 2973.5 | 2985.3 | 94.9 | 2877.9 | 0.00 | 0.0 | 0.00 | 0.028 | 6 | 36 | 589824 | 0 | 1631 |
| Toronto-3D | KPConv | 65536 | 287664 | 3633.5 | 17.5 | 3631.6 | 3653.3 | 108.9 | 3523.6 | 0.00 | 0.0 | 0.00 | 0.082 | 7 | 41 | 671744 | 0 | 1641 |
| Toronto-3D | Point Transformer V3 | 4096 | 196444 | 582.0 | 8.0 | 580.4 | 586.9 | 87.6 | 492.5 | 0.00 | 0.0 | 0.00 | 0.015 | 4 | 16 | 488052 | 0 | 592 |
| Toronto-3D | Point Transformer V3 | 16384 | 241719 | 656.4 | 5.6 | 657.1 | 664.0 | 106.1 | 548.3 | 0.00 | 0.0 | 0.00 | 0.031 | 6 | 21 | 610246 | 0 | 567 |
| Toronto-3D | Point Transformer V3 | 65536 | 287664 | 736.5 | 5.5 | 736.3 | 741.6 | 120.4 | 613.0 | 0.00 | 0.0 | 0.00 | 0.102 | 6 | 22 | 646514 | 0 | 577 |
| Toronto-3D | LitePT | 4096 | 196444 | 480.5 | 6.1 | 480.1 | 491.2 | 87.5 | 391.1 | 0.00 | 0.0 | 0.00 | 0.017 | 4 | 16 | 488052 | 0 | 1347 |
| Toronto-3D | LitePT | 16384 | 241719 | 536.0 | 5.4 | 537.5 | 542.6 | 106.4 | 426.9 | 0.00 | 0.0 | 0.00 | 0.033 | 6 | 21 | 610246 | 0 | 732 |
| Toronto-3D | LitePT | 65536 | 287664 | 625.1 | 3.9 | 624.2 | 631.4 | 118.7 | 503.8 | 0.00 | 0.0 | 0.00 | 0.094 | 6 | 22 | 646514 | 0 | 941 |
| Toronto-3D | E0 (single-pass) | 4096 | 196444 | 555.6 | 4.3 | 554.9 | 563.4 | 85.9 | 468.5 | 0.00 | 0.0 | 0.00 | 0.015 | 3 | 33 | 135168 | 0 | 546 |
| Toronto-3D | E0 (single-pass) | 16384 | 241719 | 600.2 | 6.5 | 600.0 | 611.3 | 95.6 | 502.8 | 0.00 | 0.0 | 0.00 | 0.031 | 3 | 36 | 147456 | 0 | 547 |
| Toronto-3D | E0 (single-pass) | 65536 | 287664 | 644.6 | 5.6 | 643.8 | 656.6 | 108.9 | 532.4 | 0.00 | 0.0 | 0.00 | 0.103 | 3 | 41 | 167936 | 0 | 548 |
| Toronto-3D | E1 Context Refinement (single-pass) | 4096 | 196444 | 2482.6 | 24.3 | 2476.7 | 2541.6 | 84.9 | 507.5 | 11.28 | 1707.9 | 167.81 | 0.018 | 3 | 33 | 135168 | 196444 | 1031 |
| Toronto-3D | E1 Context Refinement (single-pass) | 16384 | 241719 | 2930.8 | 21.9 | 2927.9 | 2964.9 | 95.1 | 539.5 | 13.11 | 2063.9 | 215.56 | 0.037 | 3 | 36 | 147456 | 241719 | 1265 |
| Toronto-3D | E1 Context Refinement (single-pass) | 65536 | 287664 | 3399.7 | 16.5 | 3403.3 | 3422.0 | 109.3 | 577.2 | 15.75 | 2463.4 | 228.13 | 0.108 | 3 | 41 | 167936 | 287664 | 1502 |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | 4096 | 196444 | 2319.0 | 12.7 | 2318.0 | 2337.9 | 84.9 | 506.9 | 11.22 | 1697.1 | 15.71 | 0.014 | 3 | 33 | 135168 | 9823 | 674 |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | 16384 | 241719 | 2729.5 | 12.0 | 2726.8 | 2746.0 | 94.3 | 542.1 | 13.16 | 2056.6 | 19.52 | 0.035 | 3 | 36 | 147456 | 12086 | 698 |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | 65536 | 287664 | 3179.3 | 13.9 | 3179.2 | 3198.7 | 109.0 | 578.3 | 15.62 | 2449.2 | 21.89 | 0.098 | 3 | 41 | 167936 | 14384 | 721 |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | 4096 | 196444 | 2318.4 | 10.7 | 2319.6 | 2335.3 | 84.5 | 508.8 | 11.25 | 1695.0 | 15.73 | 0.015 | 3 | 33 | 135168 | 9823 | 674 |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | 16384 | 241719 | 2749.9 | 17.3 | 2747.7 | 2778.5 | 94.4 | 538.7 | 13.24 | 2080.0 | 19.84 | 0.033 | 3 | 36 | 147456 | 12086 | 698 |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | 65536 | 287664 | 3184.5 | 12.6 | 3183.6 | 3202.3 | 108.2 | 582.7 | 15.74 | 2449.7 | 22.05 | 0.105 | 3 | 41 | 167936 | 14384 | 721 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | 4096 | 196444 | 2322.5 | 11.7 | 2322.8 | 2335.1 | 84.8 | 509.8 | 11.22 | 1697.9 | 15.95 | 0.016 | 3 | 33 | 135168 | 9823 | 674 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | 16384 | 241719 | 2720.3 | 18.1 | 2717.3 | 2753.3 | 94.8 | 539.1 | 13.17 | 2049.9 | 19.56 | 0.033 | 3 | 36 | 147456 | 12086 | 697 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | 65536 | 287664 | 3187.2 | 17.0 | 3185.7 | 3216.6 | 108.4 | 583.7 | 15.78 | 2451.0 | 22.42 | 0.104 | 3 | 41 | 167936 | 14384 | 721 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | 4096 | 196444 | 721.9 | 5.5 | 721.8 | 730.7 | 85.9 | 490.6 | 11.40 | 113.1 | 16.83 | 0.018 | 3 | 33 | 135168 | 9823 | 674 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | 16384 | 241719 | 800.6 | 9.8 | 797.7 | 817.0 | 95.1 | 525.1 | 13.14 | 141.6 | 21.07 | 0.032 | 3 | 36 | 147456 | 12086 | 698 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | 65536 | 287664 | 899.7 | 12.6 | 899.7 | 917.5 | 109.5 | 574.9 | 15.76 | 170.4 | 24.48 | 0.182 | 3 | 41 | 167936 | 14384 | 721 |
| Toronto-3D | E0 (multipass_r2) | 4096 | 196444 | 1402.3 | 9.2 | 1399.7 | 1419.1 | 84.6 | 1315.5 | 0.00 | 0.0 | 0.00 | 0.016 | 17 | 264 | 1081344 | 0 | 690 |
| Toronto-3D | E0 (multipass_r2) | 16384 | 241719 | 1510.4 | 7.8 | 1507.8 | 1522.2 | 94.4 | 1413.1 | 0.00 | 0.0 | 0.00 | 0.032 | 18 | 288 | 1179648 | 0 | 714 |
| Toronto-3D | E0 (multipass_r2) | 65536 | 287664 | 1751.6 | 12.7 | 1746.5 | 1778.8 | 108.9 | 1637.8 | 0.00 | 0.0 | 0.00 | 0.113 | 21 | 328 | 1343488 | 0 | 738 |
| Toronto-3D | E1 Context Refinement (multipass_r2) | 4096 | 196444 | 3285.0 | 17.8 | 3282.8 | 3312.8 | 85.1 | 1340.9 | 13.12 | 1673.2 | 170.17 | 0.017 | 17 | 264 | 1081344 | 196444 | 1032 |
| Toronto-3D | E1 Context Refinement (multipass_r2) | 16384 | 241719 | 3841.2 | 37.3 | 3844.5 | 3899.4 | 95.2 | 1443.2 | 15.82 | 2081.8 | 201.85 | 0.037 | 18 | 288 | 1179648 | 241719 | 1267 |
| Toronto-3D | E1 Context Refinement (multipass_r2) | 65536 | 287664 | 4438.7 | 17.4 | 4436.9 | 4471.3 | 109.1 | 1658.5 | 19.38 | 2416.2 | 230.28 | 0.101 | 21 | 328 | 1343488 | 287664 | 1503 |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | 4096 | 196444 | 3130.4 | 10.8 | 3128.9 | 3147.0 | 84.6 | 1317.5 | 13.14 | 1697.4 | 15.49 | 0.016 | 17 | 264 | 1081344 | 9823 | 691 |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | 16384 | 241719 | 3616.3 | 12.3 | 3615.3 | 3638.9 | 94.2 | 1428.2 | 15.93 | 2055.3 | 19.44 | 0.035 | 18 | 288 | 1179648 | 12086 | 715 |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | 65536 | 287664 | 4252.9 | 15.1 | 4250.5 | 4278.6 | 108.6 | 1649.6 | 19.38 | 2448.3 | 21.89 | 0.116 | 21 | 328 | 1343488 | 14384 | 738 |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | 4096 | 196444 | 3136.6 | 16.9 | 3133.1 | 3166.3 | 85.5 | 1321.8 | 13.26 | 1697.4 | 16.08 | 0.016 | 17 | 264 | 1081344 | 9823 | 691 |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | 16384 | 241719 | 3619.3 | 11.8 | 3621.5 | 3634.1 | 95.0 | 1432.3 | 15.81 | 2053.6 | 19.66 | 0.035 | 18 | 288 | 1179648 | 12086 | 715 |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | 65536 | 287664 | 4256.5 | 15.4 | 4256.9 | 4278.9 | 109.1 | 1649.8 | 19.25 | 2450.7 | 22.58 | 0.107 | 21 | 328 | 1343488 | 14384 | 738 |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | 4096 | 196444 | 3133.7 | 11.0 | 3131.4 | 3153.1 | 85.0 | 1319.2 | 13.20 | 1698.0 | 15.93 | 0.015 | 17 | 264 | 1081344 | 9823 | 691 |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | 16384 | 241719 | 3633.0 | 13.6 | 3631.9 | 3653.9 | 94.8 | 1430.2 | 15.80 | 2069.1 | 19.98 | 0.035 | 18 | 288 | 1179648 | 12086 | 715 |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | 65536 | 287664 | 4268.8 | 15.6 | 4269.7 | 4292.5 | 109.2 | 1652.3 | 19.27 | 2460.5 | 22.47 | 0.131 | 21 | 328 | 1343488 | 14384 | 738 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | 4096 | 196444 | 1537.3 | 5.8 | 1536.2 | 1548.6 | 85.7 | 1306.2 | 13.28 | 111.3 | 17.22 | 0.017 | 17 | 264 | 1081344 | 9823 | 691 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | 16384 | 241719 | 1685.9 | 8.2 | 1684.5 | 1699.5 | 94.8 | 1409.5 | 15.90 | 140.7 | 20.80 | 0.036 | 18 | 288 | 1179648 | 12086 | 715 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | 65536 | 287664 | 1957.2 | 13.2 | 1952.9 | 1975.9 | 109.4 | 1631.5 | 19.39 | 168.2 | 24.11 | 0.110 | 21 | 328 | 1343488 | 14384 | 738 |
| Paris-Lille-3D | DGCNN | 4096 | 228786 | 630.3 | 2.7 | 629.9 | 635.0 | 96.7 | 531.4 | 0.00 | 0.0 | 0.00 | 0.019 | 3 | 38 | 155648 | 0 | 3129 |
| Paris-Lille-3D | DGCNN | 16384 | 390987 | 1044.5 | 5.1 | 1044.8 | 1053.4 | 161.5 | 880.8 | 0.00 | 0.0 | 0.00 | 0.032 | 4 | 63 | 258048 | 0 | 3135 |
| Paris-Lille-3D | DGCNN | 65536 | 378123 | 1011.9 | 3.5 | 1012.1 | 1017.5 | 155.1 | 854.9 | 0.00 | 0.0 | 0.00 | 0.084 | 4 | 59 | 241664 | 0 | 3135 |
| Paris-Lille-3D | RandLA-Net | 4096 | 228786 | 2458.5 | 7.9 | 2459.1 | 2468.9 | 106.7 | 2350.4 | 0.00 | 0.0 | 0.00 | 0.016 | 3 | 10 | 655360 | 0 | 1223 |
| Paris-Lille-3D | RandLA-Net | 16384 | 390987 | 3958.7 | 9.7 | 3957.5 | 3974.3 | 183.1 | 3773.1 | 0.00 | 0.0 | 0.00 | 0.033 | 4 | 16 | 1048576 | 0 | 1231 |
| Paris-Lille-3D | RandLA-Net | 65536 | 378123 | 3736.1 | 15.5 | 3735.5 | 3758.6 | 160.2 | 3573.5 | 0.00 | 0.0 | 0.00 | 0.091 | 4 | 14 | 917504 | 0 | 1231 |
| Paris-Lille-3D | KPConv | 4096 | 228786 | 3318.0 | 9.0 | 3319.0 | 3330.4 | 97.6 | 3219.5 | 0.00 | 0.0 | 0.00 | 0.015 | 7 | 38 | 622592 | 0 | 1625 |
| Paris-Lille-3D | KPConv | 16384 | 390987 | 5361.4 | 13.2 | 5359.9 | 5385.1 | 165.6 | 5192.3 | 0.00 | 0.0 | 0.00 | 0.042 | 11 | 63 | 1032192 | 0 | 1631 |
| Paris-Lille-3D | KPConv | 65536 | 378123 | 6106.4 | 49.7 | 6100.4 | 6170.6 | 154.7 | 5950.6 | 0.00 | 0.0 | 0.00 | 0.084 | 10 | 59 | 966656 | 0 | 1652 |
| Paris-Lille-3D | Point Transformer V3 | 4096 | 228786 | 582.4 | 8.0 | 580.2 | 591.7 | 99.4 | 481.1 | 0.00 | 0.0 | 0.00 | 0.014 | 5 | 19 | 535077 | 0 | 550 |
| Paris-Lille-3D | Point Transformer V3 | 16384 | 390987 | 929.1 | 9.0 | 925.0 | 942.1 | 164.0 | 760.7 | 0.00 | 0.0 | 0.00 | 0.034 | 8 | 30 | 838725 | 0 | 558 |
| Paris-Lille-3D | Point Transformer V3 | 65536 | 378123 | 1057.0 | 5.4 | 1055.7 | 1067.5 | 164.1 | 888.2 | 0.00 | 0.0 | 0.00 | 0.100 | 8 | 30 | 884491 | 0 | 591 |
| Paris-Lille-3D | LitePT | 4096 | 228786 | 492.2 | 4.8 | 492.2 | 499.0 | 98.9 | 391.2 | 0.00 | 0.0 | 0.00 | 0.016 | 5 | 19 | 535077 | 0 | 717 |
| Paris-Lille-3D | LitePT | 16384 | 390987 | 765.5 | 7.6 | 763.9 | 776.6 | 163.2 | 599.7 | 0.00 | 0.0 | 0.00 | 0.029 | 8 | 30 | 838725 | 0 | 723 |
| Paris-Lille-3D | LitePT | 65536 | 378123 | 908.6 | 6.5 | 907.8 | 918.3 | 163.0 | 742.6 | 0.00 | 0.0 | 0.00 | 0.086 | 8 | 30 | 884491 | 0 | 1267 |
| Paris-Lille-3D | E0 (single-pass) | 4096 | 228786 | 602.6 | 4.8 | 601.5 | 610.1 | 96.6 | 503.9 | 0.00 | 0.0 | 0.00 | 0.017 | 3 | 38 | 155648 | 0 | 547 |
| Paris-Lille-3D | E0 (single-pass) | 16384 | 390987 | 978.4 | 6.4 | 977.3 | 990.6 | 162.7 | 812.3 | 0.00 | 0.0 | 0.00 | 0.035 | 4 | 63 | 258048 | 0 | 554 |
| Paris-Lille-3D | E0 (single-pass) | 65536 | 378123 | 949.3 | 7.4 | 949.2 | 960.1 | 155.4 | 790.7 | 0.00 | 0.0 | 0.00 | 0.100 | 4 | 59 | 241664 | 0 | 553 |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | 4096 | 228786 | 2879.8 | 29.8 | 2878.4 | 2915.4 | 96.3 | 550.4 | 12.69 | 1939.2 | 277.81 | 0.017 | 3 | 38 | 155648 | 228786 | 1202 |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | 16384 | 390987 | 4798.9 | 26.6 | 4793.6 | 4844.8 | 162.5 | 844.9 | 22.04 | 3302.6 | 459.02 | 0.040 | 4 | 63 | 258048 | 390987 | 2041 |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | 65536 | 378123 | 4662.8 | 29.7 | 4659.1 | 4716.0 | 155.7 | 840.9 | 21.94 | 3245.5 | 391.95 | 0.107 | 4 | 59 | 241664 | 378123 | 1974 |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | 4096 | 228786 | 2604.3 | 12.7 | 2606.9 | 2619.6 | 96.7 | 553.0 | 12.63 | 1924.5 | 14.18 | 0.017 | 3 | 38 | 155648 | 11440 | 692 |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | 16384 | 390987 | 4355.5 | 20.6 | 4352.7 | 4387.8 | 163.5 | 848.7 | 22.00 | 3290.6 | 22.90 | 0.038 | 4 | 63 | 258048 | 19550 | 778 |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | 65536 | 378123 | 4286.6 | 18.2 | 4287.0 | 4317.0 | 155.5 | 843.0 | 21.89 | 3237.6 | 21.28 | 0.106 | 4 | 59 | 241664 | 18907 | 770 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | 4096 | 228786 | 2606.9 | 18.4 | 2609.2 | 2633.4 | 96.6 | 551.2 | 12.65 | 1928.2 | 14.67 | 0.016 | 3 | 38 | 155648 | 11440 | 692 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | 16384 | 390987 | 4410.6 | 28.3 | 4403.0 | 4457.8 | 162.7 | 849.3 | 22.13 | 3345.9 | 22.82 | 0.040 | 4 | 63 | 258048 | 19550 | 778 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | 65536 | 378123 | 4349.8 | 32.7 | 4344.8 | 4403.6 | 155.1 | 840.6 | 21.96 | 3304.1 | 21.46 | 0.107 | 4 | 59 | 241664 | 18907 | 770 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | 4096 | 228786 | 2751.1 | 8.0 | 2751.0 | 2763.4 | 97.9 | 559.9 | 12.93 | 2059.6 | 16.76 | 0.017 | 3 | 38 | 155648 | 11440 | 692 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | 16384 | 390987 | 4611.4 | 24.2 | 4607.9 | 4647.9 | 166.7 | 862.1 | 22.55 | 3525.4 | 26.29 | 0.045 | 4 | 63 | 258048 | 19550 | 778 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | 65536 | 378123 | 4535.2 | 26.9 | 4536.0 | 4571.7 | 158.4 | 861.3 | 22.34 | 3459.4 | 25.24 | 0.121 | 4 | 59 | 241664 | 18907 | 770 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | 4096 | 228786 | 800.2 | 9.5 | 799.4 | 815.6 | 97.2 | 539.4 | 12.83 | 130.7 | 15.48 | 0.018 | 3 | 38 | 155648 | 11440 | 692 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | 16384 | 390987 | 1277.0 | 13.0 | 1274.7 | 1298.9 | 163.0 | 833.7 | 22.07 | 228.2 | 23.59 | 0.041 | 4 | 63 | 258048 | 19550 | 778 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | 65536 | 378123 | 1238.5 | 9.1 | 1236.4 | 1248.1 | 155.4 | 811.6 | 22.23 | 222.1 | 21.28 | 0.106 | 4 | 59 | 241664 | 18907 | 770 |
| Paris-Lille-3D | E0 (multipass_r2) | 4096 | 228786 | 1590.1 | 12.6 | 1584.5 | 1611.9 | 96.5 | 1490.6 | 0.00 | 0.0 | 0.00 | 0.016 | 19 | 304 | 1245184 | 0 | 709 |
| Paris-Lille-3D | E0 (multipass_r2) | 16384 | 390987 | 2669.7 | 22.7 | 2660.7 | 2714.9 | 162.8 | 2500.9 | 0.00 | 0.0 | 0.00 | 0.039 | 32 | 504 | 2064384 | 0 | 794 |
| Paris-Lille-3D | E0 (multipass_r2) | 65536 | 378123 | 2502.3 | 12.5 | 2498.6 | 2527.1 | 155.3 | 2341.1 | 0.00 | 0.0 | 0.00 | 0.134 | 30 | 472 | 1933312 | 0 | 787 |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | 4096 | 228786 | 3994.6 | 19.1 | 3993.1 | 4022.7 | 98.1 | 1538.9 | 14.65 | 2055.1 | 284.37 | 0.021 | 19 | 304 | 1245184 | 228786 | 1204 |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | 16384 | 390987 | 6745.9 | 27.0 | 6750.6 | 6789.2 | 165.7 | 2552.3 | 25.40 | 3513.2 | 481.79 | 0.054 | 32 | 504 | 2064384 | 390987 | 2042 |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | 65536 | 378123 | 6298.7 | 38.5 | 6290.6 | 6370.6 | 153.8 | 2371.6 | 25.35 | 3348.4 | 392.29 | 0.118 | 30 | 472 | 1933312 | 378123 | 1976 |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | 4096 | 228786 | 3600.1 | 17.0 | 3599.8 | 3626.3 | 96.5 | 1508.6 | 14.53 | 1962.7 | 14.80 | 0.015 | 19 | 304 | 1245184 | 11440 | 709 |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | 16384 | 390987 | 6070.7 | 22.5 | 6070.4 | 6111.1 | 164.2 | 2510.5 | 25.24 | 3341.9 | 22.92 | 0.039 | 32 | 504 | 2064384 | 19550 | 794 |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | 65536 | 378123 | 5840.7 | 29.6 | 5840.9 | 5890.1 | 156.2 | 2357.0 | 25.22 | 3275.0 | 21.03 | 0.114 | 30 | 472 | 1933312 | 18907 | 787 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | 4096 | 228786 | 3565.2 | 13.8 | 3564.1 | 3587.0 | 96.6 | 1505.7 | 14.45 | 1930.9 | 14.76 | 0.016 | 19 | 304 | 1245184 | 11440 | 709 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | 16384 | 390987 | 6008.2 | 31.5 | 6004.1 | 6056.0 | 162.8 | 2497.7 | 25.00 | 3293.0 | 23.71 | 0.040 | 32 | 504 | 2064384 | 19550 | 794 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | 65536 | 378123 | 5791.6 | 33.7 | 5794.1 | 5833.0 | 155.6 | 2354.6 | 25.35 | 3228.0 | 21.62 | 0.115 | 30 | 472 | 1933312 | 18907 | 787 |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | 4096 | 228786 | 3601.9 | 15.3 | 3603.3 | 3623.7 | 97.0 | 1515.3 | 14.43 | 1957.2 | 14.98 | 0.016 | 19 | 304 | 1245184 | 11440 | 709 |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | 16384 | 390987 | 6081.9 | 16.9 | 6080.1 | 6106.6 | 163.2 | 2515.9 | 25.19 | 3347.4 | 24.12 | 0.039 | 32 | 504 | 2064384 | 19550 | 794 |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | 65536 | 378123 | 5853.5 | 27.8 | 5853.1 | 5894.0 | 155.7 | 2358.7 | 25.20 | 3285.4 | 21.98 | 0.112 | 30 | 472 | 1933312 | 18907 | 787 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | 4096 | 228786 | 1755.0 | 9.6 | 1753.4 | 1768.8 | 97.1 | 1486.7 | 14.47 | 136.4 | 15.96 | 0.019 | 19 | 304 | 1245184 | 11440 | 709 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | 16384 | 390987 | 2937.1 | 13.2 | 2934.0 | 2963.7 | 162.0 | 2483.0 | 24.97 | 235.4 | 25.64 | 0.042 | 32 | 504 | 2064384 | 19550 | 794 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | 65536 | 378123 | 2774.7 | 19.7 | 2769.7 | 2817.7 | 154.8 | 2341.2 | 25.30 | 225.0 | 23.69 | 0.108 | 30 | 472 | 1933312 | 18907 | 788 |

| dataset | Method | n | process wall s | imports+startup s | CUDA init s | model load s | pipeline total s | peak CPU RAM GiB |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | DGCNN | 3 | 9.12 ± 0.08 | 0.72 | 0.40 | 0.42 | 6.95 | 5.70 |
| Toronto-3D | RandLA-Net | 3 | 13.03 ± 0.42 | 0.69 | 0.37 | 0.55 | 10.74 | 8.32 |
| Toronto-3D | KPConv | 3 | 19.76 ± 0.07 | 0.69 | 0.38 | 0.86 | 16.95 | 10.61 |
| Toronto-3D | Point Transformer V3 | 3 | 16.60 ± 0.10 | 0.69 | 0.39 | 3.98 | 10.87 | 6.95 |
| Toronto-3D | LitePT | 3 | 13.67 ± 0.05 | 0.69 | 0.37 | 3.24 | 8.70 | 6.63 |
| Toronto-3D | E0 (single-pass) | 3 | 8.35 ± 0.20 | 0.69 | 0.39 | 0.47 | 6.15 | 5.86 |
| Toronto-3D | E1 Context Refinement (single-pass) | 3 | 49.82 ± 0.03 | 0.69 | 0.41 | 0.47 | 47.61 | 6.35 |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | 3 | 46.36 ± 0.07 | 0.69 | 0.38 | 0.47 | 44.20 | 6.30 |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | 3 | 47.24 ± 1.27 | 0.69 | 0.39 | 0.48 | 45.03 | 6.37 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | 3 | 46.92 ± 1.50 | 0.70 | 0.39 | 0.48 | 44.70 | 6.18 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | 3 | 11.97 ± 0.40 | 0.69 | 0.39 | 0.47 | 9.75 | 5.88 |
| Toronto-3D | E0 (multipass_r2) | 3 | 29.38 ± 0.06 | 0.69 | 0.39 | 0.46 | 27.22 | 5.71 |
| Toronto-3D | E1 Context Refinement (multipass_r2) | 3 | 72.12 ± 1.57 | 0.69 | 0.38 | 0.47 | 69.95 | 6.11 |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | 3 | 68.61 ± 1.93 | 0.69 | 0.39 | 0.48 | 66.41 | 6.30 |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | 3 | 66.91 ± 0.05 | 0.68 | 0.39 | 0.47 | 64.75 | 6.29 |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | 3 | 67.23 ± 0.17 | 0.68 | 0.39 | 0.47 | 65.07 | 6.37 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | 3 | 32.10 ± 0.26 | 0.68 | 0.38 | 0.47 | 29.94 | 5.71 |
| Paris-Lille-3D | DGCNN | 3 | 11.53 ± 0.03 | 0.69 | 0.39 | 0.42 | 9.29 | 6.20 |
| Paris-Lille-3D | RandLA-Net | 3 | 15.90 ± 0.21 | 0.69 | 0.38 | 0.54 | 13.49 | 9.06 |
| Paris-Lille-3D | KPConv | 3 | 20.35 ± 0.58 | 0.69 | 0.39 | 0.87 | 17.46 | 10.51 |
| Paris-Lille-3D | Point Transformer V3 | 3 | 17.87 ± 0.12 | 0.69 | 0.41 | 4.04 | 11.95 | 7.63 |
| Paris-Lille-3D | LitePT | 3 | 14.64 ± 0.01 | 0.69 | 0.38 | 3.24 | 9.54 | 7.10 |
| Paris-Lille-3D | E0 (single-pass) | 3 | 10.57 ± 0.22 | 0.69 | 0.38 | 0.47 | 8.26 | 6.35 |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | 3 | 68.18 ± 2.80 | 1.17 | 0.40 | 0.69 | 65.16 | 7.87 |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | 3 | 60.47 ± 1.48 | 0.69 | 0.39 | 0.48 | 58.12 | 7.66 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | 3 | 59.13 ± 0.17 | 0.69 | 0.39 | 0.46 | 56.83 | 7.23 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | 3 | 58.91 ± 0.21 | 0.69 | 0.41 | 0.47 | 56.58 | 7.30 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | 3 | 15.44 ± 0.40 | 0.79 | 0.41 | 0.51 | 12.91 | 6.36 |
| Paris-Lille-3D | E0 (multipass_r2) | 3 | 37.95 ± 0.41 | 0.68 | 0.39 | 0.46 | 35.63 | 6.41 |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | 3 | 92.42 ± 1.03 | 0.70 | 0.39 | 0.47 | 90.10 | 7.85 |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | 3 | 85.19 ± 0.06 | 0.68 | 0.39 | 0.52 | 82.84 | 7.92 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | 3 | 85.48 ± 0.26 | 0.69 | 0.38 | 0.47 | 83.18 | 7.96 |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | 3 | 85.42 ± 0.28 | 0.68 | 0.38 | 0.47 | 83.14 | 7.92 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | 3 | 41.65 ± 0.05 | 0.68 | 0.39 | 0.47 | 39.35 | 6.33 |

| dataset | Method | measure | n | mean s | SD s | median s | P95 s | min s | max s |
|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | PointNet++ MSG = E0 (single-pass) | warm: end-to-end | 5 | 5.913 | 0.023 | 5.917 | 5.934 | 5.877 | 5.935 |
| Toronto-3D | PointNet++ MSG = E0 (single-pass) | cold: pipeline | 3 | 6.151 | 0.110 | 6.094 | 6.260 | 6.082 | 6.278 |
| Toronto-3D | PointNet++ MSG = E0 (single-pass) | cold: whole process | 3 | 8.352 | 0.202 | 8.246 | 8.551 | 8.224 | 8.585 |
| Toronto-3D | DGCNN | warm: end-to-end | 5 | 6.685 | 0.023 | 6.681 | 6.715 | 6.662 | 6.722 |
| Toronto-3D | DGCNN | cold: pipeline | 3 | 6.948 | 0.013 | 6.951 | 6.958 | 6.934 | 6.959 |
| Toronto-3D | DGCNN | cold: whole process | 3 | 9.116 | 0.079 | 9.086 | 9.194 | 9.057 | 9.206 |
| Toronto-3D | RandLA-Net | warm: end-to-end | 5 | 10.285 | 0.309 | 10.315 | 10.600 | 9.822 | 10.631 |
| Toronto-3D | RandLA-Net | cold: pipeline | 3 | 10.740 | 0.400 | 10.926 | 11.005 | 10.281 | 11.013 |
| Toronto-3D | RandLA-Net | cold: whole process | 3 | 13.031 | 0.415 | 13.224 | 13.306 | 12.555 | 13.315 |
| Toronto-3D | KPConv | warm: end-to-end | 5 | 16.405 | 0.045 | 16.402 | 16.460 | 16.349 | 16.468 |
| Toronto-3D | KPConv | cold: pipeline | 3 | 16.955 | 0.066 | 16.979 | 17.002 | 16.880 | 17.005 |
| Toronto-3D | KPConv | cold: whole process | 3 | 19.763 | 0.073 | 19.772 | 19.826 | 19.686 | 19.832 |
| Toronto-3D | Point Transformer V3 | warm: end-to-end | 5 | 10.072 | 0.024 | 10.063 | 10.100 | 10.050 | 10.102 |
| Toronto-3D | Point Transformer V3 | cold: pipeline | 3 | 10.867 | 0.117 | 10.801 | 10.982 | 10.799 | 11.002 |
| Toronto-3D | Point Transformer V3 | cold: whole process | 3 | 16.604 | 0.098 | 16.657 | 16.663 | 16.491 | 16.663 |
| Toronto-3D | LitePT | warm: end-to-end | 5 | 8.147 | 0.019 | 8.142 | 8.170 | 8.127 | 8.174 |
| Toronto-3D | LitePT | cold: pipeline | 3 | 8.702 | 0.081 | 8.739 | 8.754 | 8.609 | 8.756 |
| Toronto-3D | LitePT | cold: whole process | 3 | 13.666 | 0.054 | 13.697 | 13.698 | 13.604 | 13.698 |
| Toronto-3D | E1 Context Refinement (single-pass) | warm: end-to-end | 5 | 46.593 | 0.384 | 46.497 | 47.089 | 46.249 | 47.168 |
| Toronto-3D | E1 Context Refinement (single-pass) | cold: pipeline | 3 | 47.614 | 0.094 | 47.667 | 47.669 | 47.506 | 47.670 |
| Toronto-3D | E1 Context Refinement (single-pass) | cold: whole process | 3 | 49.819 | 0.026 | 49.821 | 49.841 | 49.792 | 49.843 |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | warm: end-to-end | 5 | 44.050 | 0.175 | 44.018 | 44.264 | 43.889 | 44.289 |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | cold: pipeline | 3 | 44.203 | 0.071 | 44.197 | 44.269 | 44.135 | 44.277 |
| Toronto-3D | E2 Uncertainty-Guided (single-pass) | cold: whole process | 3 | 46.363 | 0.073 | 46.384 | 46.420 | 46.282 | 46.424 |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | warm: end-to-end | 5 | 44.129 | 0.174 | 44.133 | 44.294 | 43.851 | 44.309 |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | cold: pipeline | 3 | 45.035 | 1.223 | 44.333 | 46.235 | 44.324 | 46.447 |
| Toronto-3D | E3-CPAR Neutral Prior (single-pass) | cold: whole process | 3 | 47.244 | 1.270 | 46.516 | 48.491 | 46.505 | 48.710 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | warm: end-to-end | 5 | 43.881 | 0.040 | 43.889 | 43.924 | 43.825 | 43.932 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | cold: pipeline | 3 | 44.703 | 1.452 | 43.883 | 46.129 | 43.846 | 46.379 |
| Toronto-3D | LG-CPAR Full Context (single-pass) | cold: whole process | 3 | 46.923 | 1.496 | 46.074 | 48.393 | 46.045 | 48.651 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | warm: end-to-end | 5 | 9.336 | 0.046 | 9.334 | 9.391 | 9.275 | 9.404 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | cold: pipeline | 3 | 9.750 | 0.343 | 9.602 | 10.088 | 9.505 | 10.142 |
| Toronto-3D | LG-CPAR Selective Context (single-pass) | cold: whole process | 3 | 11.965 | 0.401 | 11.788 | 12.361 | 11.684 | 12.425 |
| Toronto-3D | E0 (multipass_r2) | warm: end-to-end | 5 | 27.377 | 0.052 | 27.356 | 27.440 | 27.318 | 27.447 |
| Toronto-3D | E0 (multipass_r2) | cold: pipeline | 3 | 27.220 | 0.057 | 27.249 | 27.256 | 27.154 | 27.257 |
| Toronto-3D | E0 (multipass_r2) | cold: whole process | 3 | 29.382 | 0.065 | 29.394 | 29.436 | 29.312 | 29.440 |
| Toronto-3D | E1 Context Refinement (multipass_r2) | warm: end-to-end | 5 | 68.169 | 0.451 | 68.081 | 68.747 | 67.643 | 68.886 |
| Toronto-3D | E1 Context Refinement (multipass_r2) | cold: pipeline | 3 | 69.953 | 1.565 | 70.110 | 71.301 | 68.315 | 71.433 |
| Toronto-3D | E1 Context Refinement (multipass_r2) | cold: whole process | 3 | 72.116 | 1.569 | 72.259 | 73.474 | 70.480 | 73.609 |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | warm: end-to-end | 5 | 64.087 | 0.237 | 64.165 | 64.276 | 63.682 | 64.303 |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | cold: pipeline | 3 | 66.408 | 1.863 | 66.128 | 68.169 | 64.702 | 68.396 |
| Toronto-3D | E2 Uncertainty-Guided (multipass_r2) | cold: whole process | 3 | 68.613 | 1.926 | 68.275 | 70.445 | 66.879 | 70.686 |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | warm: end-to-end | 5 | 67.016 | 0.219 | 67.013 | 67.298 | 66.779 | 67.364 |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | cold: pipeline | 3 | 64.747 | 0.054 | 64.721 | 64.800 | 64.711 | 64.809 |
| Toronto-3D | E3-CPAR Neutral Prior (multipass_r2) | cold: whole process | 3 | 66.914 | 0.047 | 66.889 | 66.961 | 66.884 | 66.968 |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | warm: end-to-end | 5 | 64.587 | 0.176 | 64.500 | 64.779 | 64.391 | 64.783 |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | cold: pipeline | 3 | 65.067 | 0.172 | 65.155 | 65.174 | 64.869 | 65.176 |
| Toronto-3D | LG-CPAR Full Context (multipass_r2) | cold: whole process | 3 | 67.229 | 0.171 | 67.317 | 67.337 | 67.032 | 67.339 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | warm: end-to-end | 5 | 29.922 | 0.248 | 29.818 | 30.227 | 29.693 | 30.256 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | cold: pipeline | 3 | 29.941 | 0.241 | 30.055 | 30.098 | 29.664 | 30.103 |
| Toronto-3D | LG-CPAR Selective Context (multipass_r2) | cold: whole process | 3 | 32.101 | 0.257 | 32.216 | 32.273 | 31.807 | 32.280 |
| Paris-Lille-3D | PointNet++ MSG = E0 (single-pass) | warm: end-to-end | 5 | 8.000 | 0.016 | 8.002 | 8.017 | 7.976 | 8.019 |
| Paris-Lille-3D | PointNet++ MSG = E0 (single-pass) | cold: pipeline | 3 | 8.256 | 0.158 | 8.174 | 8.411 | 8.155 | 8.438 |
| Paris-Lille-3D | PointNet++ MSG = E0 (single-pass) | cold: whole process | 3 | 10.572 | 0.225 | 10.444 | 10.793 | 10.439 | 10.831 |
| Paris-Lille-3D | DGCNN | warm: end-to-end | 5 | 9.090 | 0.019 | 9.088 | 9.113 | 9.072 | 9.117 |
| Paris-Lille-3D | DGCNN | cold: pipeline | 3 | 9.292 | 0.022 | 9.282 | 9.314 | 9.275 | 9.317 |
| Paris-Lille-3D | DGCNN | cold: whole process | 3 | 11.534 | 0.031 | 11.542 | 11.558 | 11.499 | 11.560 |
| Paris-Lille-3D | RandLA-Net | warm: end-to-end | 5 | 13.365 | 0.290 | 13.270 | 13.752 | 13.082 | 13.851 |
| Paris-Lille-3D | RandLA-Net | cold: pipeline | 3 | 13.488 | 0.211 | 13.521 | 13.665 | 13.263 | 13.682 |
| Paris-Lille-3D | RandLA-Net | cold: whole process | 3 | 15.903 | 0.208 | 15.932 | 16.079 | 15.682 | 16.095 |
| Paris-Lille-3D | KPConv | warm: end-to-end | 5 | 17.016 | 0.206 | 17.043 | 17.244 | 16.748 | 17.271 |
| Paris-Lille-3D | KPConv | cold: pipeline | 3 | 17.459 | 0.484 | 17.188 | 17.934 | 17.171 | 18.017 |
| Paris-Lille-3D | KPConv | cold: whole process | 3 | 20.354 | 0.577 | 20.026 | 20.921 | 20.017 | 21.020 |
| Paris-Lille-3D | Point Transformer V3 | warm: end-to-end | 5 | 11.749 | 0.013 | 11.745 | 11.766 | 11.740 | 11.771 |
| Paris-Lille-3D | Point Transformer V3 | cold: pipeline | 3 | 11.955 | 0.040 | 11.973 | 11.982 | 11.909 | 11.983 |
| Paris-Lille-3D | Point Transformer V3 | cold: whole process | 3 | 17.869 | 0.116 | 17.936 | 17.936 | 17.734 | 17.936 |
| Paris-Lille-3D | LitePT | warm: end-to-end | 5 | 9.206 | 0.033 | 9.195 | 9.251 | 9.176 | 9.260 |
| Paris-Lille-3D | LitePT | cold: pipeline | 3 | 9.537 | 0.012 | 9.542 | 9.544 | 9.523 | 9.545 |
| Paris-Lille-3D | LitePT | cold: whole process | 3 | 14.639 | 0.015 | 14.634 | 14.654 | 14.628 | 14.656 |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | warm: end-to-end | 5 | 64.630 | 0.327 | 64.683 | 65.001 | 64.252 | 65.048 |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | cold: pipeline | 3 | 65.160 | 3.120 | 63.696 | 68.238 | 63.040 | 68.743 |
| Paris-Lille-3D | E1 Context Refinement (single-pass) | cold: whole process | 3 | 68.181 | 2.805 | 68.091 | 70.736 | 65.422 | 71.030 |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | warm: end-to-end | 5 | 61.041 | 0.128 | 61.034 | 61.196 | 60.876 | 61.228 |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | cold: pipeline | 3 | 58.122 | 1.407 | 57.448 | 59.509 | 57.178 | 59.739 |
| Paris-Lille-3D | E2 Uncertainty-Guided (single-pass) | cold: whole process | 3 | 60.467 | 1.485 | 59.741 | 61.932 | 59.485 | 62.175 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | warm: end-to-end | 5 | 61.303 | 0.156 | 61.277 | 61.487 | 61.090 | 61.519 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | cold: pipeline | 3 | 56.835 | 0.174 | 56.812 | 56.998 | 56.674 | 57.019 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (single-pass) | cold: whole process | 3 | 59.131 | 0.173 | 59.111 | 59.293 | 58.969 | 59.314 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | warm: end-to-end | 5 | 58.356 | 0.380 | 58.421 | 58.809 | 57.983 | 58.887 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | cold: pipeline | 3 | 56.581 | 0.242 | 56.612 | 56.787 | 56.325 | 56.806 |
| Paris-Lille-3D | LG-CPAR Full Context (single-pass) | cold: whole process | 3 | 58.909 | 0.212 | 58.917 | 59.096 | 58.693 | 59.116 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | warm: end-to-end | 5 | 12.226 | 0.064 | 12.210 | 12.312 | 12.166 | 12.334 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | cold: pipeline | 3 | 12.912 | 0.345 | 12.745 | 13.252 | 12.682 | 13.308 |
| Paris-Lille-3D | LG-CPAR Selective Context (single-pass) | cold: whole process | 3 | 15.444 | 0.401 | 15.374 | 15.825 | 15.082 | 15.875 |
| Paris-Lille-3D | E0 (multipass_r2) | warm: end-to-end | 5 | 35.662 | 0.054 | 35.645 | 35.727 | 35.606 | 35.732 |
| Paris-Lille-3D | E0 (multipass_r2) | cold: pipeline | 3 | 35.626 | 0.371 | 35.831 | 35.849 | 35.198 | 35.850 |
| Paris-Lille-3D | E0 (multipass_r2) | cold: whole process | 3 | 37.953 | 0.410 | 38.147 | 38.221 | 37.481 | 38.229 |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | warm: end-to-end | 5 | 98.557 | 0.550 | 98.390 | 99.299 | 98.082 | 99.505 |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | cold: pipeline | 3 | 90.103 | 1.052 | 89.602 | 91.141 | 89.396 | 91.312 |
| Paris-Lille-3D | E1 Context Refinement (multipass_r2) | cold: whole process | 3 | 92.416 | 1.029 | 91.928 | 93.431 | 91.721 | 93.598 |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | warm: end-to-end | 5 | 86.994 | 1.087 | 87.240 | 87.851 | 85.128 | 87.935 |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | cold: pipeline | 3 | 82.845 | 0.075 | 82.844 | 82.913 | 82.770 | 82.920 |
| Paris-Lille-3D | E2 Uncertainty-Guided (multipass_r2) | cold: whole process | 3 | 85.190 | 0.057 | 85.214 | 85.230 | 85.126 | 85.231 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | warm: end-to-end | 5 | 85.696 | 1.524 | 86.145 | 86.740 | 83.030 | 86.790 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | cold: pipeline | 3 | 83.182 | 0.265 | 83.218 | 83.406 | 82.900 | 83.427 |
| Paris-Lille-3D | E3-CPAR Neutral Prior (multipass_r2) | cold: whole process | 3 | 85.481 | 0.256 | 85.530 | 85.691 | 85.205 | 85.709 |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | warm: end-to-end | 5 | 86.605 | 1.333 | 86.010 | 88.316 | 85.392 | 88.542 |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | cold: pipeline | 3 | 83.135 | 0.282 | 83.274 | 83.316 | 82.811 | 83.320 |
| Paris-Lille-3D | LG-CPAR Full Context (multipass_r2) | cold: whole process | 3 | 85.420 | 0.276 | 85.563 | 85.592 | 85.102 | 85.595 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | warm: end-to-end | 5 | 40.483 | 0.057 | 40.481 | 40.542 | 40.398 | 40.550 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | cold: pipeline | 3 | 39.354 | 0.046 | 39.332 | 39.399 | 39.323 | 39.407 |
| Paris-Lille-3D | LG-CPAR Selective Context (multipass_r2) | cold: whole process | 3 | 41.650 | 0.046 | 41.625 | 41.695 | 41.622 | 41.703 |

## Kiểm định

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

| dataset | backbone_seed | method | head_seed | split | Stage 11F mIoU | historical mIoU | abs diff | exact (<1e-9) | source |
|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | 42 | E0 |  | validation | 0.7665899486482488 | 0.7665899486482488 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E1 | 42 | validation | 0.7742597052012936 | 0.7742597052012936 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E1 | 123 | validation | 0.7727509337367423 | 0.7727509337367423 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E1 | 2027 | validation | 0.7714629846288685 | 0.7714629846288685 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E2 | 42 | validation | 0.7784834041181893 | 0.7784834041181893 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E2 | 123 | validation | 0.7790139359816239 | 0.7790139359816239 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E2 | 2027 | validation | 0.7789403371601646 | 0.7789403371601646 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E3_CPAR | 42 | validation | 0.7785919356937935 | 0.7785919356937935 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E3_CPAR | 123 | validation | 0.7784623850636094 | 0.7784623850636094 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E3_CPAR | 2027 | validation | 0.778497280291695 | 0.778497280291695 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | LG_FULL | 42 | validation | 0.7791108722849525 | 0.7791108722849525 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | LG_FULL | 123 | validation | 0.7788981628861074 | 0.7788981628861074 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | LG_FULL | 2027 | validation | 0.7783250765981615 | 0.7783250765981615 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E0 |  | heldout | 0.680477254819613 | 0.680477254819613 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E1 | 42 | heldout | 0.6907717428844228 | 0.6907717428844228 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E1 | 123 | heldout | 0.6881766282359343 | 0.6881766282359343 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E1 | 2027 | heldout | 0.6942533927125496 | 0.6942533927125496 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E2 | 42 | heldout | 0.6916421437500728 | 0.6916421437500728 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E2 | 123 | heldout | 0.6924878421338266 | 0.6924878421338266 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E2 | 2027 | heldout | 0.6908961899080808 | 0.6908961899080808 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E3_CPAR | 42 | heldout | 0.6924373495681748 | 0.6924373495681748 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E3_CPAR | 123 | heldout | 0.6928346629579403 | 0.6928346629579403 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | E3_CPAR | 2027 | heldout | 0.6916454236047052 | 0.6916454236047052 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | LG_FULL | 42 | heldout | 0.6926704073319792 | 0.6926704073319792 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | LG_FULL | 123 | heldout | 0.6932675838597548 | 0.6932675838597548 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 42 | LG_FULL | 2027 | heldout | 0.691586115278163 | 0.691586115278163 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Toronto-3D | 123 | E0 |  | validation | 0.7670325277109704 | 0.7670325277109704 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 123 | LG_FULL | 123 | validation | 0.770634582909765 | 0.770634582909765 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 123 | E3_CPAR | 123 | validation | 0.7700762544625868 | 0.7700762544625868 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 123 | E0 |  | heldout | 0.6906668394496126 | 0.6906668394496126 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 123 | LG_FULL | 123 | heldout | 0.7005434374535096 | 0.7005434374535096 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 123 | E3_CPAR | 123 | heldout | 0.7017845505335896 | 0.7017845505335896 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 2027 | E0 |  | validation | 0.7489960878770581 | 0.7489960878770581 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 2027 | LG_FULL | 2027 | validation | 0.7516961071844098 | 0.7516961071844098 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 2027 | E3_CPAR | 2027 | validation | 0.7519786196297827 | 0.7519786196297827 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 2027 | E0 |  | heldout | 0.6795029151325066 | 0.6795029151325066 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 2027 | LG_FULL | 2027 | heldout | 0.6874412662450236 | 0.6874412662450236 | 0.0 | True | Stage 11 HEVAL |
| Toronto-3D | 2027 | E3_CPAR | 2027 | heldout | 0.6875976825942137 | 0.6875976825942137 | 0.0 | True | Stage 11 HEVAL |
| Paris-Lille-3D | 42 | E0 |  | validation | 0.9053975020637854 | 0.9053975020637854 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E1 | 42 | validation | 0.913169464901449 | 0.913169464901449 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E1 | 123 | validation | 0.9135807481382547 | 0.9135807481382547 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E1 | 2027 | validation | 0.9130150306844974 | 0.9130150306844974 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E2 | 42 | validation | 0.9115641851247402 | 0.9115641851247402 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E2 | 123 | validation | 0.9138992089068846 | 0.9138992089068846 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E2 | 2027 | validation | 0.913151990735015 | 0.913151990735015 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E3_CPAR | 42 | validation | 0.9133847457594116 | 0.9133847457594116 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E3_CPAR | 123 | validation | 0.9131154149257582 | 0.9131154149257582 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E3_CPAR | 2027 | validation | 0.9136672715475075 | 0.9136672715475075 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | LG_FULL | 42 | validation | 0.913030600298187 | 0.913030600298187 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | LG_FULL | 123 | validation | 0.9127977473786112 | 0.9127977473786112 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | LG_FULL | 2027 | validation | 0.9152340855838396 | 0.9152340855838396 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E0 |  | heldout | 0.8003785526625876 | 0.8003785526625876 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E1 | 42 | heldout | 0.8117618551913526 | 0.8117618551913526 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E1 | 123 | heldout | 0.8103635519448456 | 0.8103635519448456 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E1 | 2027 | heldout | 0.8146318451682704 | 0.8146318451682704 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E2 | 42 | heldout | 0.8122205647369777 | 0.8122205647369777 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E2 | 123 | heldout | 0.8107767586870502 | 0.8107767586870502 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E2 | 2027 | heldout | 0.8187525703977637 | 0.8187525703977637 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E3_CPAR | 42 | heldout | 0.8128008696015905 | 0.8128008696015905 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
| Paris-Lille-3D | 42 | E3_CPAR | 123 | heldout | 0.8164024281087786 | 0.8164024281087786 | 0.0 | True | Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best) |
