# Stage 06D — báo cáo cuối

Trạng thái cuối: **STAGE06D_COMPLETED_TEACHER_DIRECTION_REJECTED**.

Đây là đánh giá NGOÀI MẪU ĐỐI VỚI ĐẦU TINH CHỈNH (refinement head); backbone PointNet++ đóng băng đã được huấn luyện trên toàn bộ tập train gốc (kể cả vùng pilot), nên không phải đánh giá ngoài mẫu hoàn toàn của hệ thống.

## A. Đối soát số liệu lịch sử

Different denominators: Stage 06 'candidate disambiguation accuracy' excludes answered anchors whose ground truth lies outside the Top-2 (where any KEEP/SWITCH is wrong); Stage 06C counts them as wrong. Abstentions are excluded in both; sample role identical (natural pilot). No implementation error.

Two different quantities: the raw gap compares E2 accuracy on the in-sample pilot with re-weighted validation voxels; the inflation estimate subtracts the population difficulty shift visible in E0 (E0_pilot - E0_val), i.e. a difference-in-differences. Both are computed correctly; the 06C reports should label which one is used. Neither is evidence that GPT outperforms E2 outside the refinement-head training population.

Cần đính chính (erratum): False.

## B. Phân vùng không gian

| dataset | tile_m | buffer_m | pilot_tiles | pilot_blocks_20m | buffer_blocks_touched | training_blocks | pilot_voxels | buffer_voxels | original_pool | crossfit_pool | excluded_pool | crossfit_share | k32_radius_q999_m | max_class_weight_change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | 40.0000 | 5.0000 | 34 | 104 | 116 | 292 | 1552835 | 319439 | 913244 | 734789 | 178455 | 0.8046 | 3.1366 | 0.6350 |
| Paris-Lille-3D | 40.0000 | 5.0000 | 13 | 30 | 64 | 197 | 3366772 | 2026831 | 2286866 | 1747644 | 539222 | 0.7642 | 1.1240 | 1.1310 |


Kiểm toán rò rỉ nhãn đạt: True.

## C. Huấn luyện E2-CrossFit

| Bộ dữ liệu | Epoch | Số cập nhật | mIoU E2 lịch sử | mIoU CrossFit |
|---|---|---|---|---|
| Toronto-3D | 50 | 25,000 | 77.85 % | 77.59 % |
| Paris-Lille-3D | 50 | 25,000 | 91.16 % | 91.23 % |

## D. Pilot GPT cuối cùng

| Chỉ số | Toronto | Paris |
|---|---|---|
| Số mẫu chính | 120 | 120 |
| Phản hồi hợp lệ | 120/120 (100.0 %) | 120/120 (100.0 %) |
| Tỷ lệ từ chối trả lời | 67/120 (55.8 %) | 15/120 (12.5 %) |
| Độ chính xác E0 | 79/120 (65.8 %) | 111/120 (92.5 %) |
| Độ chính xác E2 lịch sử (trong mẫu) | 110/120 (91.7 %) | 114/120 (95.0 %) |
| Độ chính xác E2-CrossFit | 90/120 (75.0 %) | 113/120 (94.2 %) |
| Độ chính xác GPT trực tiếp | 85/120 (70.8 %) | 113/120 (94.2 %) |
| GPT khớp mẫu (đã trả lời) | 92.5 % (n=53) | 94.3 % (n=105) |
| Matched Độ chính xác E2-CrossFit (answered) | 90.6 % (n=53) | 94.3 % (n=105) |
| Độ chính xác Hybrid-0 | 91/120 (75.8 %) | 113/120 (94.2 %) |
| Đối chứng không-LLM | 91/120 (75.8 %) | 113/120 (94.2 %) |
| B (GPT right / E2-CrossFit wrong) | 3 | 2 |
| C (GPT wrong / E2-CrossFit right) | 2 | 2 |
| Lợi ích bổ sung ròng B - C | 1 | 0 |
| Hybrid-0 - E2-CrossFit, 95 % block CI | +0.8 pp [-1.9, +4.0] (48 blocks) | +0.0 pp [-3.1, +3.4] (24 blocks) |

## E. Tiêu chí chấp nhận

**Toronto-3D: FAIL** — C01_valid_rate: PASS; C02_B: FAIL; C03_B_minus_C: FAIL; C04_C_over_B: FAIL; C05_hybrid_gain_pp: FAIL; C06_ci_low_pp: FAIL; C07_net_vs_control: FAIL; C08_matched_answered_gap_pp: PASS; C09_B_per_request: FAIL; C10_B_pairs: PASS; C11_comparator_quality: PASS; C12_stage_cost: PASS

**Paris-Lille-3D: FAIL** — C01_valid_rate: PASS; C02_B: FAIL; C03_B_minus_C: FAIL; C04_C_over_B: FAIL; C05_hybrid_gain_pp: FAIL; C06_ci_low_pp: FAIL; C07_net_vs_control: FAIL; C08_matched_answered_gap_pp: PASS; C09_B_per_request: FAIL; C10_B_pairs: FAIL; C11_comparator_quality: PASS; C12_stage_cost: PASS

## F. Tài chính

Lịch sử 0.4757 USD; Stage 06D 0.1951 USD; lũy kế 0.6708 USD; còn giữ chỗ 0.0000 USD; ngân sách an toàn còn lại 3.6292 USD.

## G. Quyết định nghiên cứu

Kết cục C: Stop the current LLM teacher direction.

## H. Hạn chế

* Backbone đã thấy vùng pilot khi huấn luyện; chỉ đầu tinh chỉnh là ngoài mẫu.
* 120 neo/bộ dữ liệu, một seed E2-CrossFit: số đếm chính xác, ngưỡng thực dụng chứ không phải kiểm định ý nghĩa.
* Mẫu chính lấy một neo cho mỗi ô 5 m, nên phân bố cặp lớp có trọng số theo ô.

## Sai lệch thủ tục (đã ghi nhận)

* Protocol commit order: FROZEN_STAGE06D_PROTOCOL.json was frozen and committed in a private git repository on the server (commit 26b21b69) before the first paid request; the commit in the Windows research repository (318d6e0) was made about one minute after the Toronto primary batch was submitted, before any response was read. The file is byte-identical (same sha256).
* S05 smoke step failed once on restart (an already-completed smoke run did not reload data); the wrapper was fixed before training and before the protocol was frozen; the frozen code hashes include the fix.
* Toronto E2-CrossFit: the validation-selected checkpoint is epoch 1 (flat validation curve, within 0.2 pp over 50 epochs); used as frozen, not retuned. The final-budget checkpoint is kept separately.
* Primary anchors are one per 5 m cell, so the directed-pair mix is cell-weighted rather than voxel-weighted (T06).

## I. Tệp kết quả

results/ugl_net_stage06d/ (báo cáo, bảng T01–T16, hình F01–F08, giao thức đóng băng); dữ liệu riêng tư ở outputs/ugl_net/stage06d/ trên ổ HDD máy chủ.
