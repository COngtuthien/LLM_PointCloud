# Báo cáo cuối Stage 05B — Hiệu chỉnh refinement, chẩn đoán lỗi và mức sẵn sàng cho LLM teacher

Trạng thái: **STAGE05B_COMPLETED_WITH_LIMITATIONS**  ·  tạo lúc 2026-12-12T21:26:07+07:00

Phân tích hậu kiểm trên 12 checkpoint Stage 05 có sẵn, dùng cache đặc trưng validation. Không huấn luyện, không sửa checkpoint, không suy luận trên held-out, không E3, không gọi LLM/API. Tập hiệu chỉnh (calibration) và tập đánh giá chẩn đoán (assessment) là hai phần không gian của chính tập validation đã dùng để chọn checkpoint, nên đây là bằng chứng trên dữ liệu phát triển, không phải kiểm định độc lập.

## Tóm tắt thực thi
- 12 checkpoint refinement + 2 backbone đóng băng; hash không đổi trước/sau.
- Tái lập Stage 05: sai khác tối đa mIoU 0.0e+00, OA 0.0e+00.
- Tổng số lần đánh giá (cấu hình × seed × tập con): 2022.

## Toronto-3D

Quy tắc định trước chọn **ngân sách 2 %, ngưỡng 0.30** (PRIMARY; 1/45 cấu hình thỏa điều kiện chính trên tập hiệu chỉnh). Hiệu chỉnh: ΔmIoU +0.003 ± 0.031 pp, ΔOA +0.008 pp; đánh giá chẩn đoán: ΔmIoU +1.02 ± 0.05 pp, ΔOA -0.002 pp; toàn bộ validation (mô tả): ΔmIoU +0.53 pp, ΔOA -0.022 pp. **Lưu ý:** mức cải thiện trên tập hiệu chỉnh nhỏ hơn dung sai đã định trước (0.05 pp) — về thực chất là không có bằng chứng cải thiện; cấu hình này được chọn chỉ vì là cấu hình duy nhất thỏa điều kiện hình thức. **Trên tập đánh giá chẩn đoán, cấu hình không thỏa đầy đủ cả hai điều kiện (mIoU > E0 và OA ≥ E0).**

**Tập đánh giá chẩn đoán:**

| Method | mIoU (mean ± SD) | OA (mean ± SD) | ΔmIoU (pp) | ΔOA (pp) | Corrected | Corrupted | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.7569 | 0.9256 | +0.00 | +0.000 | 0 | 0 | +0 |
| E1 | 0.7889 ± 0.0034 | 0.8965 ± 0.0106 | +3.20 | -2.907 | 35,619 | 73,818 | -38,199 |
| E1 + gate 5 % | 0.7817 ± 0.0014 | 0.9211 ± 0.0002 | +2.48 | -0.454 | 18,557 | 24,520 | -5,964 |
| E2 original (5 %, 0.50) | 0.7830 ± 0.0007 | 0.9226 ± 0.0007 | +2.61 | -0.303 | 18,814 | 22,798 | -3,984 |
| E2 calibrated (2 %, 0.30) | 0.7671 ± 0.0005 | 0.9256 ± 0.0003 | +1.02 | -0.002 | 8,535 | 8,565 | -30 |

**Toàn bộ validation (chỉ mô tả):**

| Method | mIoU (mean ± SD) | OA (mean ± SD) | ΔmIoU (pp) | ΔOA (pp) | Corrected | Corrupted | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.7666 | 0.9377 | +0.00 | +0.000 | 0 | 0 | +0 |
| E1 | 0.7728 ± 0.0014 | 0.9047 ± 0.0070 | +0.62 | -3.303 | 86,704 | 218,384 | -131,679 |
| E1 + gate 5 % | 0.7774 ± 0.0010 | 0.9300 ± 0.0006 | +1.08 | -0.767 | 39,820 | 70,379 | -30,558 |
| E2 original (5 %, 0.50) | 0.7788 ± 0.0003 | 0.9331 ± 0.0007 | +1.22 | -0.460 | 43,512 | 61,832 | -18,320 |
| E2 calibrated (2 %, 0.30) | 0.7719 ± 0.0001 | 0.9375 ± 0.0001 | +0.53 | -0.022 | 23,032 | 23,898 | -866 |

## Paris-Lille-3D

Quy tắc định trước chọn **ngân sách 2 %, ngưỡng 0.75** (PRIMARY; 10/45 cấu hình thỏa điều kiện chính trên tập hiệu chỉnh). Hiệu chỉnh: ΔmIoU +0.632 ± 0.040 pp, ΔOA +0.009 pp; đánh giá chẩn đoán: ΔmIoU +0.68 ± 0.09 pp, ΔOA +0.072 pp; toàn bộ validation (mô tả): ΔmIoU +0.70 pp, ΔOA +0.042 pp.

**Tập đánh giá chẩn đoán:**

| Method | mIoU (mean ± SD) | OA (mean ± SD) | ΔmIoU (pp) | ΔOA (pp) | Corrected | Corrupted | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.8605 | 0.9887 | +0.00 | +0.000 | 0 | 0 | +0 |
| E1 | 0.8674 ± 0.0007 | 0.9899 ± 0.0003 | +0.69 | +0.116 | 15,413 | 8,475 | +6,938 |
| E1 + gate 5 % | 0.8685 ± 0.0004 | 0.9899 ± 0.0003 | +0.80 | +0.116 | 15,059 | 8,096 | +6,963 |
| E2 original (5 %, 0.50) | 0.8669 ± 0.0017 | 0.9899 ± 0.0000 | +0.65 | +0.115 | 15,658 | 8,736 | +6,923 |
| E2 calibrated (2 %, 0.75) | 0.8673 ± 0.0009 | 0.9895 ± 0.0001 | +0.68 | +0.072 | 8,093 | 3,783 | +4,310 |

**Toàn bộ validation (chỉ mô tả):**

| Method | mIoU (mean ± SD) | OA (mean ± SD) | ΔmIoU (pp) | ΔOA (pp) | Corrected | Corrupted | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.9054 | 0.9883 | +0.00 | +0.000 | 0 | 0 | +0 |
| E1 | 0.9133 ± 0.0003 | 0.9886 ± 0.0001 | +0.79 | +0.023 | 33,540 | 30,293 | +3,247 |
| E1 + gate 5 % | 0.9137 ± 0.0002 | 0.9886 ± 0.0001 | +0.83 | +0.026 | 32,736 | 29,102 | +3,634 |
| E2 original (5 %, 0.50) | 0.9129 ± 0.0012 | 0.9886 ± 0.0000 | +0.75 | +0.031 | 34,400 | 30,094 | +4,306 |
| E2 calibrated (2 %, 0.75) | 0.9124 ± 0.0006 | 0.9887 ± 0.0000 | +0.70 | +0.042 | 19,046 | 13,259 | +5,787 |

## Chẩn đoán chính
- **Road_marking (Toronto-3D):** IoU Road_marking của E0 chỉ 0.045; E2 gốc nâng lên 0.113 (recall 0.06 → 0.20, precision 0.21) nhưng làm sai 51,310 điểm Road để khôi phục 17,301 điểm Road_marking. Road_marking chiếm 70 % mức tăng mIoU; trung bình 7 lớp (bỏ Road_marking, chỉ để chẩn đoán) tăng +0.42 pp so với +1.22 pp của mIoU 8 lớp chính thức.
- **Đối chứng chỉ dùng xác suất:** trong cổng 5 %, AUROC (switch có lợi vs có hại) của head E2 là 0.636 (Toronto) / 0.748 (Paris), cao hơn tín hiệu xác suất tốt nhất 0.601 / 0.672. Với cùng số điểm được chuyển nhãn, quy tắc chỉ dùng xác suất làm mIoU giảm hoặc gần như không đổi, còn E2 làm mIoU tăng. Trên toàn bộ voxel, margin xác suất vẫn phát hiện lỗi tốt hơn (vì vậy nó được dùng làm cổng).
- **Mất cân bằng lớp:** với trọng số lớp w(Road) = 0.669, w(Road_marking) = 3.335, ngưỡng 0.5 của head BCE có trọng số tương ứng việc chuyển khi P(Road_marking) ≳ 0.17, khớp với precision 0.25 quan sát được khi chuyển sang Road_marking.
- **Dịch chuyển phân phối train → validation:** dự đoán trên train là in-sample; tỉ lệ lỗi voxel 4.5 % → 6.1 % (Toronto) và 0.65 % → 1.77 % (Paris); lớp hiếm chênh lệch lớn hơn nhiều.
- **Oracle (cận trên lý thuyết):** THEORETICAL UPPER BOUND — NOT ACTUAL LLM PERFORMANCE. Cổng 5 %, voxel oracle: Toronto-3D +4.89 pp so với E0, +3.67 pp so với E2 gốc; Paris-Lille-3D +4.13 pp so với E0, +3.38 pp so với E2 gốc.

## Trả lời các câu hỏi khoa học (bản tiếng Anh đầy đủ trong STAGE05B_FINAL_REPORT_EN.md)

1. **Can a more conservative SWITCH threshold improve Toronto-3D OA?** Yes, but only by giving up mIoU. At the 5 % gate, full-split ΔOA goes from -0.610 pp (t = 0.30) to +0.184 pp (t = 0.99) and first reaches ≥ 0 at t = 0.90, while ΔmIoU falls from +1.21 to +0.56 pp. On the calibration subset every 5 % setting loses mIoU (best -0.34 pp). Picking a point from full-split results would be post-hoc selection and was not done.
2. **Can E2 improve mIoU while maintaining E0 OA?** Paris-Lille-3D: yes — the calibrated setting gives +0.68 pp mIoU and +0.072 pp OA on the assessment subset (the original E2 also keeps OA ≥ E0 there). Toronto-3D: the only setting meeting both conditions on calibration is 2 %/0.30 with a negligible +0.003 pp gain; on assessment it gives +1.02 pp mIoU with -0.002 pp OA (≈ E0, formally slightly below).
3. **Optimal justified operating point per dataset (pre-declared rule)?** Toronto-3D: 2 % gate, threshold 0.30 (PRIMARY); Paris-Lille-3D: 2 % gate, threshold 0.75 (PRIMARY).
4. **Does it remain effective on the diagnostic assessment subset?** Paris-Lille-3D: yes (mIoU and OA both above E0). Toronto-3D: mIoU yes (+1.02 pp), OA -0.002 pp — reported as a (marginal) failure of the OA condition. The calibration and assessment subsets disagree strongly on Toronto-3D.
5. **Improvement after excluding Road_marking (diagnostic 7-class mean)?** Full validation: E2 original +1.22 pp (8-class) vs +0.42 pp (7-class); E2 calibrated +0.53 vs +0.33 pp. Road_marking accounts for 70 % of the original E2 mIoU gain (assessment: 52 %). The official 8-class mIoU remains the reported metric.
6. **Does E2 outperform probability-only decision rules?** Inside the gate, yes: higher AUROC/AUPRC on all three targets and, at the same number of switches, a larger mIoU gain than the probability-only rules (details and the Toronto-3D net-correction caveat in PROBABILITY_ONLY_CONTROL_REPORT.md; C11, C11b, BF10). Over all voxels the probability margin is the better error detector, which is why it is used as the gate.
7. **Class pairs with the largest remaining recoverable errors?** Toronto-3D: Road_marking->Road (18,746), Road->Road_marking (7,316), Car->Road (3,564); Paris-Lille-3D: Building->Barrier (18,723), Barrier->Natural (8,110), Ground->Building (5,948) (raw points inside the 5 % gate left unswitched by E2).
8. **Class pairs producing the most harmful corrections?** Toronto-3D: Road->Road_marking (51,310), Road->Car (3,475), Fence->Building (1,936); Paris-Lille-3D: Barrier->Building (10,625), Natural->Barrier (4,948), Ground->Building (2,966).
9. **Theoretical improvement remaining for E3?** Toronto-3D: 5 % voxel oracle +4.89 pp vs E0, +3.67 pp vs original E2, +4.36 pp vs calibrated E2; Paris-Lille-3D: 5 % voxel oracle +4.13 pp vs E0, +3.38 pp vs original E2, +3.43 pp vs calibrated E2 (full validation). THEORETICAL UPPER BOUND — NOT ACTUAL LLM PERFORMANCE.
10. **Is the training cache representative of validation errors?** No — predictions are in-sample: voxel error rate train vs validation 4.5 % vs 6.1 % (Toronto-3D) and 0.65 % vs 1.77 % (Paris-Lille-3D), with much larger gaps for rare classes. Geometry descriptors shift little.
11. **Which examples should Gemini receive in the pilot?** The label-free natural sample from pilot-assessment tiles (stratified by directed pair, one anchor per 5 m cell), emphasising pairs with large recoverable error and geometric separability, plus the separate label-balanced diagnostic subset; prompt-development anchors only for prompt design.
12. **Which examples should be deprioritised?** Road ↔ Road_marking (paint is invisible to XYZ), points whose label lies outside the top-2 (unrecoverable by a Top-2 decision), and very rare pairs (Bollard, Trash_can, Pedestrian) whose few examples cannot support conclusions.
13. **Is E2 strong enough to be a fair E3 control?** Yes as a control: it is reproducible (exact reproduction; seed SD of mIoU at its operating point 0.03 pp on Toronto-3D and 0.12 pp on Paris-Lille-3D), it beats probability-only rules at equal switch counts, and it is matched to E3 in every element except supervision. Its Toronto-3D gain is narrow (Road_marking-driven, OA cost), which E3 must be judged against honestly.
14. **Unresolved blockers before using the Gemini API?** Yes: dataset permission for external processing (both datasets: EXTERNAL_API_PERMISSION_NOT_YET_VERIFIED), provider terms/price/model availability, explicit authorisation of Stage 06, and the in-sample training cache.

## Khuyến nghị
- Giữ E2 gốc (5 %, 0.50) làm đối chứng cùng chính sách quyết định cho E3, và E2 đã hiệu chỉnh làm tham chiếu thứ hai (thận trọng về OA); không thay thế giao thức gốc.
- Bước nhỏ nhất tiếp theo: làm rõ quyền xử lý dữ liệu bên ngoài (cả hai bộ dữ liệu: EXTERNAL_API_PERMISSION_NOT_YET_VERIFIED) và quyết định có chạy thí nghiệm backbone out-of-sample nhỏ hay không, trước Stage 06. Stage 06 chưa được khởi động.
