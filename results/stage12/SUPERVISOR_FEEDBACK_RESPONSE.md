# Phản hồi góp ý của giảng viên - Stage 12

Trạng thái: STAGE12_COMPLETED. Số liệu chính là held-out, trung bình ba seed; ký hiệu ± là SD mẫu. Quy tắc kết luận được đặt trước khi huấn luyện (EXPERIMENT_PLAN.md).

## 1. Tính mới của LG-CPAR

- **Trạng thái:** Hoàn thành phần thực nghiệm; phần so sánh với công trình liên quan chưa làm trong Stage 12
- **Kết quả thực tế:** Theo quy tắc đặt trước, trên held-out: H1 Toronto-3D: được hỗ trợ; H1 Paris-Lille-3D: được hỗ trợ; H2 Toronto-3D: chưa kết luận được; H2 Paris-Lille-3D: chưa kết luận được; H3 Toronto-3D: không được hỗ trợ; H3 Paris-Lille-3D: không được hỗ trợ; H4 Toronto-3D: chưa kết luận được; H4 Paris-Lille-3D: chưa kết luận được; H5 Toronto-3D: được hỗ trợ; H5 Paris-Lille-3D: không được hỗ trợ; H6 Toronto-3D: được hỗ trợ; H6 Paris-Lille-3D: được hỗ trợ.
- **Bằng chứng:** tables/HYPOTHESES.csv, ABLATION_RESULTS.csv
- **Kết luận khoa học:** Ablation cho biết thành phần nào có tác dụng, không chứng minh tính mới. Điểm khác biệt có thể mô tả: tinh chỉnh chọn lọc Top-1/Top-2 sau một backbone đóng băng, với trọng số ngữ cảnh theo cặp lớp và prior LLM chỉ sinh một lần (không gọi LLM khi suy luận).
- **Hạn chế còn lại:** Chưa rà soát tài liệu liên quan có hệ thống để khẳng định 'đầu tiên'.
- **Đề xuất đưa vào paper:** Mô tả khác biệt về cơ chế; tránh từ 'first' và 'novel' nếu chưa có trích dẫn đối chiếu.

## 2. Component-wise ablation

- **Trạng thái:** Đã hoàn thành
- **Kết quả thực tế:** Khi loại bỏ các thành phần sau, mIoU held-out giảm và khoảng t 95 % nằm hoàn toàn dưới 0: Toronto-3D: w/o Context Branch; Paris-Lille-3D: w/o Context Branch. Với các thành phần còn lại, khoảng này chứa 0, nên ba seed chưa đủ để tách tác động của chúng khỏi mức không có tác động. Mức tăng của Full so với bản không có nhánh ngữ cảnh: Toronto-3D +0.43 pp (t95 [+0.36, +0.49]); Paris-Lille-3D +2.04 pp (t95 [+0.52, +3.56]). H1 (A3 so với backbone): Toronto-3D: được hỗ trợ (+1.034 pp); Paris-Lille-3D: được hỗ trợ (+2.085 pp). Phần đóng góp của hình học: Toronto-3D +0.18 pp (t95 [-0.02, +0.38]); Paris-Lille-3D +0.40 pp (t95 [-0.28, +1.08]). Phần đóng góp của ngữ nghĩa lân cận: Toronto-3D +0.03 pp (t95 [-0.12, +0.18]); Paris-Lille-3D +0.35 pp (t95 [-0.33, +1.04]). (Dương = thành phần có ích.) H2 (bản không prior so với bản không re-weighting): Toronto-3D: chưa kết luận được (+0.005 pp); Paris-Lille-3D: chưa kết luận được (+0.187 pp). Full so với bản không có điều biến học được: Toronto-3D +0.04 pp (t95 [-0.19, +0.27]); Paris-Lille-3D -0.30 pp (t95 [-1.00, +0.40]).
- **Bằng chứng:** ABLATION_RESULTS.csv, ABLATION_PER_SEED.csv, figures/Fig12_01_*
- **Kết luận khoa học:** H1 (tinh chỉnh theo ngữ cảnh so với backbone): Toronto-3D: được hỗ trợ; Paris-Lille-3D: được hỗ trợ. H2 (điều biến theo cặp lớp): Toronto-3D: chưa kết luận được; Paris-Lille-3D: chưa kết luận được.
- **Hạn chế còn lại:** Ba seed nên khoảng tin cậy rộng.
- **Đề xuất đưa vào paper:** Bảng ablation held-out trong bài chính.

## 3. Đóng góp độc lập của LLM

- **Trạng thái:** Đã hoàn thành
- **Kết quả thực tế:** H3 (Full so với cùng kiến trúc không prior): Toronto-3D: không được hỗ trợ (-0.039 pp); Paris-Lille-3D: không được hỗ trợ (-0.026 pp). Để so sánh: huấn luyện lại Full với cùng seed đã làm mIoU held-out thay đổi tới 0.25 pp. H4: Toronto-3D: chưa kết luận được (+0.094 pp); Paris-Lille-3D: chưa kết luận được (+0.042 pp). Chỉ thử một hoán vị cố định.
- **Bằng chứng:** LLM_CONTRIBUTION_ANALYSIS.md, tables/RETRAINING_NOISE.csv
- **Kết luận khoa học:** Các đối chứng không chứng minh được đóng góp độc lập, nhất quán của prior LLM. Không nên khẳng định LLM làm tăng độ chính xác.
- **Hạn chế còn lại:** Chỉ một hoán vị xáo trộn, một prior bank, một mức gamma khi so sánh chính.
- **Đề xuất đưa vào paper:** Trình bày prior LLM như một lựa chọn thiết kế được kiểm chứng bằng đối chứng, kèm kết quả đối chứng.

## 4. Top-2 Coverage

- **Trạng thái:** Đã hoàn thành
- **Kết quả thực tế:** Độ phủ: Toronto-3D 99.39 %; Paris-Lille-3D 99.61 %. Toronto-3D: 11.7 % lỗi của backbone nằm ngoài Top-2, và còn 3.93 pp mIoU tới voxel oracle trong vùng gate; Paris-Lille-3D: 24.9 % lỗi của backbone nằm ngoài Top-2, và còn 6.59 pp mIoU tới voxel oracle trong vùng gate.
- **Bằng chứng:** TOP2_REFINEMENT_METRICS.csv, CLASSWISE_ANALYSIS.csv
- **Kết luận khoa học:** Độ phủ toàn cục cao không có nghĩa là mọi lỗi sửa được: phải xem độ phủ trên các điểm sai.
- **Hạn chế còn lại:** Độ phủ phụ thuộc backbone.
- **Đề xuất đưa vào paper:** Nêu cả độ phủ toàn cục và độ phủ trên điểm sai.

## 5. Correction Rate

- **Trạng thái:** Đã hoàn thành
- **Kết quả thực tế:** Số điểm gốc trung bình mỗi seed: Toronto-3D 53,634; Paris-Lille-3D 68,859. Correction Rate: Toronto-3D 10.20 %; Paris-Lille-3D 20.89 %.
- **Bằng chứng:** TOP2_REFINEMENT_METRICS.csv, PREDICTION_TRANSITIONS.csv
- **Kết luận khoa học:** Phần lớn lỗi của backbone vẫn còn sau tinh chỉnh.
- **Hạn chế còn lại:** Mẫu số là mọi lỗi của backbone, kể cả lỗi ngoài vùng gate.
- **Đề xuất đưa vào paper:** Báo cáo cùng Regression Rate, không báo riêng.

## 6. Regression Rate

- **Trạng thái:** Đã hoàn thành
- **Kết quả thực tế:** Số điểm gốc trung bình mỗi seed: Toronto-3D 81,763; Paris-Lille-3D 50,266. Regression Rate: Toronto-3D 0.86 %; Paris-Lille-3D 0.24 %. Net: Toronto-3D -28,130; Paris-Lille-3D 18,593.
- **Bằng chứng:** TOP2_REFINEMENT_METRICS.csv, figures/Fig12_06_*
- **Kết luận khoa học:** H5 (gating giảm lỗi mới so với tinh chỉnh toàn bộ): Toronto-3D: được hỗ trợ; Paris-Lille-3D: không được hỗ trợ.
- **Hạn chế còn lại:** Tỉ lệ nhỏ nhưng mẫu số rất lớn, nên phải kèm số điểm.
- **Đề xuất đưa vào paper:** Đưa corrected, introduced và net vào một bảng.

## 7. Giới hạn của Top-2 refinement

- **Trạng thái:** Đã hoàn thành
- **Kết quả thực tế:** Độ phủ: Toronto-3D 99.39 %; Paris-Lille-3D 99.61 %. Toronto-3D: 11.7 % lỗi của backbone nằm ngoài Top-2, và còn 3.93 pp mIoU tới voxel oracle trong vùng gate; Paris-Lille-3D: 24.9 % lỗi của backbone nằm ngoài Top-2, và còn 6.59 pp mIoU tới voxel oracle trong vùng gate.
- **Bằng chứng:** TOP2_ORACLE_ANALYSIS.csv, figures/Fig12_07_*
- **Kết luận khoa học:** Lỗi có nhãn đúng ngoài Top-2 hoặc ngoài vùng gate không thể sửa bằng phương pháp này.
- **Hạn chế còn lại:** Oracle dùng nhãn thật, chỉ là cận phân tích.
- **Đề xuất đưa vào paper:** Một câu về headroom trong phần thảo luận.

## 8. Độ nhạy alpha, gamma, beta

- **Trạng thái:** Đã hoàn thành
- **Kết quả thực tế:** Biên độ mIoU validation trung bình: alpha Toronto-3D 0.05 pp; Paris-Lille-3D 0.09 pp; gamma Toronto-3D 0.03 pp; Paris-Lille-3D 0.05 pp; beta (0,01 đến 0,20) Toronto-3D 0.93 pp; Paris-Lille-3D 0.43 pp. H6: Toronto-3D: được hỗ trợ; Paris-Lille-3D: được hỗ trợ.
- **Bằng chứng:** SENSITIVITY_ALPHA/GAMMA/BETA.csv, figures/Fig12_02_*
- **Kết luận khoa học:** H6: Toronto-3D: được hỗ trợ; Paris-Lille-3D: được hỗ trợ. Giá trị mặc định không được chọn lại theo các đường cong này.
- **Hạn chế còn lại:** Quét từng tham số một, không quét kết hợp.
- **Đề xuất đưa vào paper:** Hình beta trong bài chính; alpha và gamma ở phần phụ lục.

## 9. Phân tích theo lớp

- **Trạng thái:** Đã hoàn thành
- **Kết quả thực tế:** ΔIoU so với E0 (pp): Toronto-3D: Road_marking +3.62, Utility_line +2.10, Pole +1.46; Paris-Lille-3D: Bollard +10.81, Pedestrian +5.40, Trash_can +4.65. Thấp nhất hoặc âm: Toronto-3D: Car -1.10, Road -0.62; Paris-Lille-3D: Pole -2.24, Car +0.09. Tổn thất net lớn nhất, điểm gốc mỗi seed: Toronto-3D: Road→Road_marking -38,887, Road→Car -5,391, Natural→Car -1,083; Paris-Lille-3D: Natural→Pole -5,273, Natural→Ground -4,061, Building→Natural -2,269.
- **Bằng chứng:** CLASSWISE_ANALYSIS.csv, figures/Fig12_03_*, Fig12_08_*
- **Kết luận khoa học:** Full so với E0: Toronto-3D ΔmIoU +1.00 / ΔOA -0.28 pp; Paris-Lille-3D ΔmIoU +2.25 / ΔOA +0.09 pp. mIoU cho mọi lớp trọng số bằng nhau còn OA tính theo số điểm, nên lợi ích ở lớp hiếm có thể đi kèm mất nhiều điểm ở lớp lớn.
- **Hạn chế còn lại:** Bảng có E1 chỉ dùng backbone seed 42.
- **Đề xuất đưa vào paper:** Biểu đồ ΔIoU cho một bộ dữ liệu, nêu cả lớp giảm.

## 10. Confusion matrix

- **Trạng thái:** Đã hoàn thành
- **Kết quả thực tế:** Ma trận của E0, E1, w/o LLM Prior, Full và ba ma trận hiệu, validation và held-out.
- **Bằng chứng:** figures/Fig12_04_*, Fig12_05_*, tables/confusion/*.csv
- **Kết luận khoa học:** Tổn thất net lớn nhất, điểm gốc mỗi seed: Toronto-3D: Road→Road_marking -38,887, Road→Car -5,391, Natural→Car -1,083; Paris-Lille-3D: Natural→Pole -5,273, Natural→Ground -4,061, Building→Natural -2,269.
- **Hạn chế còn lại:** Cộng ba head seed trên một backbone.
- **Đề xuất đưa vào paper:** Một hình ma trận hiệu Full − E0.

## 11. Ví dụ point cloud định tính

- **Trạng thái:** Đã hoàn thành
- **Kết quả thực tế:** Mỗi bộ dữ liệu bốn vùng: success, regression, ambiguous, failure; chọn bằng quy tắc cố định, không chọn bằng mắt.
- **Bằng chứng:** results/stage12/qualitative (riêng tư), LIMITATIONS_AND_FAILURE_CASES.md
- **Kết luận khoa học:** Có cả vùng LG-CPAR làm kết quả xấu đi.
- **Hạn chế còn lại:** Ảnh chứa hình học của dataset nên không đưa lên GitHub; kiểm tra giấy phép trước khi in.
- **Đề xuất đưa vào paper:** Một success và một regression.

## 12. Training configuration

- **Trạng thái:** Đã hoàn thành
- **Kết quả thực tế:** Ghi từ config và checkpoint.
- **Bằng chứng:** TRAINING_CONFIGURATION.md, tables/HEAD_TRAINING_RUNS.csv
- **Kết luận khoa học:** Mọi biến thể dùng cùng dữ liệu, optimizer và luật dừng.
- **Hạn chế còn lại:** Head tái sử dụng chạy với trần 50 epoch nhưng đã thoả luật dừng; một ngoại lệ được huấn luyện tiếp.
- **Đề xuất đưa vào paper:** Một đoạn thiết lập ngắn.

## 13. Dataset split

- **Trạng thái:** Đã hoàn thành
- **Kết quả thực tế:** Train, validation và held-out theo scene hoặc khối không gian.
- **Bằng chứng:** DATASET_SPLITS.md
- **Kết luận khoa học:** Chọn checkpoint chỉ bằng validation.
- **Hạn chế còn lại:** Held-out đã được xem ở các stage trước; tập test chính thức của Paris-Lille-3D không có nhãn.
- **Đề xuất đưa vào paper:** Nêu rõ scene held-out.

## 14. LLM prompt và relevance prior

- **Trạng thái:** Đã hoàn thành
- **Kết quả thực tế:** Prompt, bank đầy đủ, chuẩn hoá và heatmap lấy từ hồ sơ lịch sử; không gọi API mới.
- **Bằng chứng:** LLM_PROMPT.md, LLM_PRIOR_BANK.json, prior_bank/
- **Kết luận khoa học:** Prior đối xứng theo cặp lớp, không phân biệt thứ tự Top-1/Top-2.
- **Hạn chế còn lại:** Mục nào không xác minh được ghi UNVERIFIED.
- **Đề xuất đưa vào paper:** Trích nhiệm vụ và thang 0-4 trong bài; bank ở phụ lục.
