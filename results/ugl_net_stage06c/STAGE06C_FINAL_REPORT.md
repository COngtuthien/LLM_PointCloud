# Stage 06C — Phân tích tính bổ trợ của teacher và khả thi của chưng cất (báo cáo cuối, VI)

> **PHÂN TÍCH THĂM DÒ, HẬU KIỂM** trên 497 phản hồi GPT-6.1 Terra thật của Stage 06. Quyết định lịch sử (teacher BỊ
> LOẠI trên cả hai bộ dữ liệu, tiêu chí 4) được giữ nguyên. Không gọi API, không huấn luyện, không dùng dữ liệu held-out;
> chi phí API phát sinh USD 0,00.

**Khuyến nghị: `RECOMMEND_ADDITIONAL_EVIDENCE_REQUIRED`** · **Trạng thái: `STAGE06C_COMPLETED_WITH_LIMITATIONS`**

## A. Tóm tắt thực thi
* Số phản hồi: 497 (Toronto-3D: 30 prompt-dev / 170 natural / 50 balanced; Paris-Lille-3D: 30 / 167 / 50),
  nối theo sample_id; xác minh nguồn gốc (ID nhà cung cấp thật, loại phản hồi mock); điểm E2 tính lại trên CPU khớp tuyệt đối.
* Toàn vẹn: 14 checkpoint không đổi (True); file phản hồi teacher không đổi
  (True); không import module openai. Thời gian chạy 25.1 s (CPU).
* Chi phí API phát sinh: **USD 0,00**.

## B. Kết quả bổ trợ chính (quần thể natural, trung bình 3 seed)
| Chỉ số | Toronto-3D | Paris-Lille-3D |
|---|---|---|
| GPT đúng / E2 sai (B) | 1.33 | 1.67 |
| GPT sai / E2 đúng (C) | 10.67 | 5.00 |
| Độ chính xác E2 trên tập GPT trả lời (khớp mẫu) | 83.8 % | 92.3 % |
| Độ chính xác GPT trên cùng tập | 71.8 % | 89.4 % |
| GPT − E2 (KTC 95 % bootstrap theo ô) | -12.0 pp [-20.5, -4.3] | -2.9 pp [-7.4, 0.9] |
| Hybrid dự phòng E2 (Hybrid-0) | 68.8 % (E2: 74.3 %) | 85.8 % (E2: 87.8 %) |
| Lợi ích bổ trợ ròng B − C | -9.33 | -3.33 |
| Oracle bổ trợ (KHÔNG triển khai được) | 75.1 % (+0.78 pp) | 88.8 % (+1.00 pp) |
| Lạm phát in-sample của E2 (hiệu-của-hiệu) | ≈ 18.5 pp | ≈ 5.6 pp |

**Phát hiện quan trọng:** cả 497 anchor đều nằm trong tập huấn luyện 10 % của chính E2 — E2 được đánh giá trên nhãn nó
đã học (AUROC chuyển lớp 0.999 / 1.000). Trên voxel validation cùng phân bố (cặp × tứ phân vị margin),
E2 chỉ đạt 52.4 % / 78.3 % thay vì 74.3 % / 87.8 %. Vì vậy mọi so sánh GPT–E2 trên pilot đều thiên
lệch có lợi cho E2. Đây là đặc điểm thiết kế pilot lịch sử, không làm thay đổi quyết định lịch sử.

## C. Điểm mềm của teacher
* Đa dạng: 41 / 39 giá trị khác nhau, bão hòa một phần.
* Biến thiên trong nhóm (dataset, cặp, nhãn): trung bình nhóm giải thích η² = 0.70 / 0.80;
  SD còn lại 0.205 / 0.141.
* Quan hệ với E2: phần dư trong nhóm không liên quan đến lỗi của E2 (Spearman -0.06 /
  -0.16); trên Paris chủ yếu bám theo margin của backbone (ρ = 0.33).
* Tiềm năng vượt label smoothing: chưa có bằng chứng đo được. Điểm là số tự báo cáo, không phải logit; không huấn luyện
  mô hình hiệu chuẩn nào.

## D. Mã bằng chứng (evidence codes)
* Phổ biến nhất: RELATIVE_HEIGHT, NEIGHBOR_SUPPORT (≈ 60–75 % phản hồi) — thẻ suy luận chung.
* PLANAR_SURFACE, VERTICAL_STRUCTURE, ELONGATED_STRUCTURE, MODEL_CONFIDENCE phần lớn lặp lại đặc trưng số trong payload
  (AUROC ≥ 0,75); CONFLICTING_EVIDENCE / INSUFFICIENT_GEOMETRY gần như mã hóa việc từ chối trả lời.
* Liên hệ với sửa lỗi bổ trợ: chỉ có 1 / 1 trường hợp B (natural, E2 đa số) — không ước lượng được.
  Số mã có tín hiệu theo bộ: Toronto-3D 1, Paris-Lille-3D 0 (tiêu chí C cần ≥ 2).
* Mã là thẻ do GPT tự chọn, không phải thuộc tính đã kiểm chứng.

## E. Khuyến nghị theo cặp lớp
* Hứa hẹn: **không có** (quá ít trường hợp B).
* Có hại (n ≥ 10, ròng < 0): Paris-Lille-3D Ground->Natural, Toronto-3D Natural->Building, Toronto-3D Fence->Building.
* Thiếu đại diện: phần lớn các cặp (n < 10).
* Thiếu bằng chứng hình học: Road↔Road_marking (luôn từ chối; XYZ-only không tách được, không thể "tái tạo" cường độ/màu).

## F. Thiết kế E3 khuyến nghị
**Hoãn (stop/defer)** — không chọn B0, B+ hay C ở thời điểm này. B+ chỉ được xem xét lại nếu một pilot mới **ngoài mẫu
huấn luyện của E2** cho thấy B − C ≥ 3, Hybrid-0 vượt E2 và vượt đối chứng không-LLM. Hướng LLM được **trì hoãn chứ
chưa bị bác bỏ**: câu hỏi duy nhất còn mở là GPT có bổ trợ E2 ở nơi E2 chưa học thuộc nhãn hay không.

## G. Thí nghiệm mới đề xuất (chưa được phép, chưa gửi gì)
* Mỗi bộ: 30 prompt-dev (chỉ khi đổi prompt), **120 near-pool ngoài mẫu (quần thể chính)**, 90 natural trong pool (ước
  lượng sản lượng cache); loại toàn bộ 497 anchor cũ và ô 5 m của chúng, validation, held-out. Inventory đã đóng băng
  cục bộ (private, trên HDD remote).
* Tiêu chí chấp nhận đề xuất (không áp dụng hồi tố): hợp lệ ≥ 98 %; B − C ≥ 3; B ≥ 6; C/B ≤ 0,5; Hybrid-0 − E2 ≥ +2 pp
  (cận dưới ≥ −1 pp); vượt đối chứng xác-suất-thuần cùng số lần override ≥ 2 anchor; GPT − E2 trên tập trả lời ≥ −2 pp;
  sản lượng B ≥ 0,05/yêu cầu; B từ ≥ 3 cặp, không cặp nào > 50 %; chi phí ≤ USD 0,60.
* Sinh teacher: chỉ khi pilot đạt + ủy quyền mới. Đối chứng: cùng lựa chọn mẫu, trọng số, mật độ, ngân sách tối ưu với
  nhãn không-LLM. Huấn luyện dự kiến (nếu đạt): 12 E3 + 12 đối chứng.
* Chi phí pilot ước tính ≈ USD 0.46 (+0,25 dự phòng).

## H. Tài chính
* Đã chi (lịch sử): USD 0,4757 cho 499 yêu cầu. Phát sinh Stage 06C: **USD 0**.
* Ngân sách an toàn còn lại (theo ledger ứng dụng): ≈ USD 3,82.
* Phân bổ đề xuất: pilot ≈ 0.46 + 0,25 dự phòng; sinh teacher 0 cho tới khi pilot đạt; dự trữ không đụng tới USD 1,00.
  Với ngân sách khả dụng, chính sách B chỉ cho ≈ 17 mục tiêu bổ trợ theo sản lượng hiện tại.

## I. Giới hạn
* **Kết quả xác nhận lịch sử**: teacher bị loại (không thay đổi, không diễn giải lại).
* **Phân tích thăm dò mới**: tái sử dụng cùng 497 phản hồi; ngưỡng/hybrid chưa được kiểm định.
* **Xác nhận độc lập tương lai**: cần pilot mới + ủy quyền mới.
* **Oracle lý thuyết**: cận trên dùng nhãn thật, không phải hiệu năng triển khai; khác với oracle Top-2 voxel trước đây.
* **Hiệu năng đo thực**: chỉ là độ chính xác ở mức anchor; không suy ra mIoU toàn cảnh.

## J. Tệp đầu ra
`results/ugl_net_stage06c/`: 12 báo cáo .md, STAGE06C_SUMMARY.json, RECOMMENDED_NEXT_EXPERIMENT.json, `tables/` (P01–P16,
CSV/MD/TeX + STAGE06C_TABLES.xlsx), `figures/` (F01–F11, PNG/PDF), `manifests/`. Dữ liệu mức mẫu chỉ nằm trên HDD remote
(`outputs/ugl_net/stage06c/`). Quyết định tiếp theo thuộc về người dùng: có ủy quyền pilot ngoài mẫu hay dừng.
