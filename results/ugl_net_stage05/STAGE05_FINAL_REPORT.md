# Giai đoạn 05 — Báo cáo cuối UGL-Net E1 / E2 (chỉ tập validation)

Tạo tự động bởi `src/ugl_net/analysis.py` lúc 2026-12-12T16:24:30+07:00. 12/12 lần chạy hoàn tất.

Phạm vi: E1 (nhánh Cấu trúc + Ngữ cảnh) và E2 (+ cổng bất định chọn lọc) trên PointNet++ MSG đã huấn luyện trước và được đóng băng (seed 42, giao thức multipass_r2). Ba seed huấn luyện module tinh chỉnh (42, 123, 2027) với MỘT backbone cố định: dao động giữa các seed chỉ phản ánh module tinh chỉnh, không phải ba backbone huấn luyện độc lập. Không dùng tập held-out, không gọi LLM, không huấn luyện E3.

## Kết quả chính (validation, độ phân giải đầy đủ, trung bình ± độ lệch chuẩn mẫu)

**U04_E0_E1_E2_comparison** — Full-resolution validation

       dataset         model E0_mIoU            mIoU     dmIoU_pp  E0_OA              OA       dOA_pp seeds_improving_mIoU
    Toronto-3D            E1  0.7666 0.7728 ± 0.0014 +0.62 ± 0.14 0.9377 0.9047 ± 0.0070 -3.30 ± 0.70                  3/3
    Toronto-3D E1 + gate 5 %  0.7666 0.7774 ± 0.0010 +1.08 ± 0.10 0.9377 0.9300 ± 0.0006 -0.77 ± 0.06                  3/3
    Toronto-3D      E2 (5 %)  0.7666 0.7788 ± 0.0003 +1.22 ± 0.03 0.9377 0.9331 ± 0.0007 -0.46 ± 0.07                  3/3
Paris-Lille-3D            E1  0.9054 0.9133 ± 0.0003 +0.79 ± 0.03 0.9883 0.9886 ± 0.0001 +0.02 ± 0.01                  3/3
Paris-Lille-3D E1 + gate 5 %  0.9054 0.9137 ± 0.0002 +0.83 ± 0.02 0.9883 0.9886 ± 0.0001 +0.03 ± 0.01                  3/3
Paris-Lille-3D      E2 (5 %)  0.9054 0.9129 ± 0.0012 +0.75 ± 0.12 0.9883 0.9886 ± 0.0000 +0.03 ± 0.00                  3/3


## Trả lời các câu hỏi khoa học

### Toronto-3D

1. **E1 so với E0**: ΔmIoU +0.62 ± 0.14 pp, ΔOA -3.30 ± 0.70 pp — có — cải thiện nhất quán ở 3/3 seed. LƯU Ý: OA giảm (-3.30 pp), số điểm sửa ròng -131679 — mIoU tăng nhờ recall lớp hiếm nhưng làm sai nhiều điểm đúng hơn.
2. **E2 (5 %) so với E0**: ΔmIoU +1.22 ± 0.03 pp, ΔOA -0.46 ± 0.07 pp — có — cải thiện nhất quán ở 3/3 seed. LƯU Ý: OA giảm (-0.46 pp), số điểm sửa ròng -18320 — mIoU tăng nhờ recall lớp hiếm nhưng làm sai nhiều điểm đúng hơn.
3. **E2 so với E1** (ghép cặp theo seed, 5 %): +0.60 ± 0.16 pp — có — cải thiện nhất quán ở 3/3 seed.
4. **Riêng cổng suy luận** (E1+cổng 5 % − E1): +0.45 ± 0.23 pp; hiệu ứng thêm của việc huấn luyện trên điểm bất định (E2 − E1+cổng): +0.14 ± 0.07 pp.
5. **Lớp được lợi nhiều nhất** (E2 5 %, ΔIoU pp trung bình): Road_marking +6.86, Fence +1.42, Building +0.89
6. **Lớp suy giảm nhiều nhất**: Car -0.92, Road -0.91, Natural +0.78
7. **Lỗi E0 được sửa** (điểm gốc, trung bình seed, E2 5 %): 43512 / 248341 lỗi E0 (ECR 17.52 %).
8. **Điểm đúng bị làm sai**: 61832 (HCR 1.6541 %); ròng -18320 điểm.
9. **Ngân sách tốt nhất** (mIoU trung bình validation, E2): 0.10 — 0.02: 0.7721, 0.05: 0.7788, 0.10: 0.7811; ngân sách khuyến nghị chọn trên validation.
10. **Độ ổn định giữa seed**: SD mIoU E1 0.00140, E2 (5 %) 0.00029. Ba seed cho biết độ tái lập, không chứng minh ý nghĩa thống kê.
11. **Thông tin vượt xác suất gốc**: AUROC (SWITCH vs KEEP, trong vùng chọn 5 %) của head 0.6125 so với điểm chỉ dùng xác suất (p_top2) 0.5852. Chưa tách riêng đóng góp của nhánh cấu trúc và nhánh ngữ cảnh (không chạy ablation trong giai đoạn này).
12. **Chi phí tính toán**: 108865 tham số huấn luyện; end-to-end trên validation 40.4 s (U08/U09).
13. **E2 làm đối chứng không-LLM cho E3**: cùng mô hình học trò, cùng ngân sách và trạng thái khởi tạo; ΔmIoU +1.22 ± 0.03 pp so với E0.
14. **Lỗi phù hợp cho suy luận ngôn ngữ** (cặp nhầm lẫn còn lại trong vùng chọn 5 %): Road->Road_marking (28.2 %), Road_marking->Road (3.5 %), Road->Car (2.9 %), Fence->Building (1.5 %), Natural->Building (1.3 %)
15. **Khó về bản chất với chỉ XYZ**: lỗi nằm ngoài top-2 chiếm 8.0 % lỗi E0; Road↔Road_marking phụ thuộc màu/cường độ, không tách được bằng hình học.
16. **Dư địa cho giáo viên LLM**: lỗi top-2 còn chưa sửa trong vùng 5 % = 14.03 % lỗi E0; oracle top-2 ở 5 % (CẬN TRÊN LÝ THUYẾT, không phải kết quả LLM): mIoU 0.8155.

### Paris-Lille-3D

1. **E1 so với E0**: ΔmIoU +0.79 ± 0.03 pp, ΔOA +0.02 ± 0.01 pp — có — cải thiện nhất quán ở 3/3 seed.
2. **E2 (5 %) so với E0**: ΔmIoU +0.75 ± 0.12 pp, ΔOA +0.03 ± 0.00 pp — có — cải thiện nhất quán ở 3/3 seed.
3. **E2 so với E1** (ghép cặp theo seed, 5 %): -0.04 ± 0.11 pp — không — trung bình âm (2/3 seed dương).
4. **Riêng cổng suy luận** (E1+cổng 5 % − E1): +0.05 ± 0.01 pp; hiệu ứng thêm của việc huấn luyện trên điểm bất định (E2 − E1+cổng): -0.08 ± 0.11 pp.
5. **Lớp được lợi nhiều nhất** (E2 5 %, ΔIoU pp trung bình): Trash_can +3.38, Bollard +2.18, Pedestrian +0.99
6. **Lớp suy giảm nhiều nhất**: Barrier -0.83, Building -0.07, Natural +0.05
7. **Lỗi E0 được sửa** (điểm gốc, trung bình seed, E2 5 %): 34400 / 161545 lỗi E0 (ECR 21.29 %).
8. **Điểm đúng bị làm sai**: 30094 (HCR 0.2200 %); ròng 4306 điểm.
9. **Ngân sách tốt nhất** (mIoU trung bình validation, E2): 0.05 — 0.02: 0.9126, 0.05: 0.9129, 0.10: 0.9127; ngân sách khuyến nghị chọn trên validation.
10. **Độ ổn định giữa seed**: SD mIoU E1 0.00029, E2 (5 %) 0.00119. Ba seed cho biết độ tái lập, không chứng minh ý nghĩa thống kê.
11. **Thông tin vượt xác suất gốc**: AUROC (SWITCH vs KEEP, trong vùng chọn 5 %) của head 0.6842 so với điểm chỉ dùng xác suất (p_top2) 0.6782. Chưa tách riêng đóng góp của nhánh cấu trúc và nhánh ngữ cảnh (không chạy ablation trong giai đoạn này).
12. **Chi phí tính toán**: 109153 tham số huấn luyện; end-to-end trên validation 76.3 s (U08/U09).
13. **E2 làm đối chứng không-LLM cho E3**: cùng mô hình học trò, cùng ngân sách và trạng thái khởi tạo; ΔmIoU +0.75 ± 0.12 pp so với E0.
14. **Lỗi phù hợp cho suy luận ngôn ngữ** (cặp nhầm lẫn còn lại trong vùng chọn 5 %): Barrier->Building (19.1 %), Natural->Barrier (8.8 %), Building->Natural (4.9 %), Building->Ground (4.9 %), Natural->Ground (4.0 %)
15. **Khó về bản chất với chỉ XYZ**: lỗi nằm ngoài top-2 chiếm 11.1 % lỗi E0.
16. **Dư địa cho giáo viên LLM**: lỗi top-2 còn chưa sửa trong vùng 5 % = 38.49 % lỗi E0; oracle top-2 ở 5 % (CẬN TRÊN LÝ THUYẾT, không phải kết quả LLM): mIoU 0.9467.

## Hạn chế

- Một backbone duy nhất (seed 42); các seed chỉ thay đổi module tinh chỉnh.
- Module tinh chỉnh học từ dự đoán in-sample của backbone trên tập train (tỉ lệ lỗi thấp hơn validation).
- Giám sát ở mức voxel (nhãn đa số); đánh giá ở mức điểm gốc.
- Chưa có ablation tách nhánh cấu trúc và ngữ cảnh; đặc trưng ngữ cảnh được thiết kế thủ công.
- Ngưỡng quyết định cố định 0.5; ba seed không đủ cho kiểm định thống kê.
- Chỉ dùng validation; so sánh held-out E0–E3 để sau khi giao thức hoàn chỉnh được đóng băng.
