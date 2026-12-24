# Stage 12 - Ablation, độ nhạy và phân tích lỗi của LG-CPAR

## Trạng thái và câu trả lời chính

Trạng thái: STAGE12_COMPLETED. Job: {'COMPLETED': 106}. Kết quả held-out là bằng chứng chính; các scene held-out đã được dùng ở Stage 08 đến 11F.

### 1. Thành phần nào thực sự có đóng góp?

Khi loại bỏ các thành phần sau, mIoU held-out giảm và khoảng t 95 % nằm hoàn toàn dưới 0: Toronto-3D: w/o Context Branch; Paris-Lille-3D: w/o Context Branch. Với các thành phần còn lại, khoảng này chứa 0, nên ba seed chưa đủ để tách tác động của chúng khỏi mức không có tác động.

### 2. Biểu diễn ngữ cảnh có hiệu quả không?

Mức tăng của Full so với bản không có nhánh ngữ cảnh: Toronto-3D +0.43 pp (t95 [+0.36, +0.49]); Paris-Lille-3D +2.04 pp (t95 [+0.52, +3.56]). H1 (A3 so với backbone): Toronto-3D: được hỗ trợ (+1.034 pp); Paris-Lille-3D: được hỗ trợ (+2.085 pp).

### 3. Ngữ cảnh hình học hay ngữ nghĩa đóng góp nhiều hơn?

Phần đóng góp của hình học: Toronto-3D +0.18 pp (t95 [-0.02, +0.38]); Paris-Lille-3D +0.40 pp (t95 [-0.28, +1.08]). Phần đóng góp của ngữ nghĩa lân cận: Toronto-3D +0.03 pp (t95 [-0.12, +0.18]); Paris-Lille-3D +0.35 pp (t95 [-0.33, +1.04]). (Dương = thành phần có ích.)

### 4. Điều biến theo cặp lớp có giúp ích không?

H2 (bản không prior so với bản không re-weighting): Toronto-3D: chưa kết luận được (+0.005 pp); Paris-Lille-3D: chưa kết luận được (+0.187 pp). Full so với bản không có điều biến học được: Toronto-3D +0.04 pp (t95 [-0.19, +0.27]); Paris-Lille-3D -0.30 pp (t95 [-1.00, +0.40]).

### 5. LLM prior có lợi ích độc lập không?

H3 (Full so với cùng kiến trúc không prior): Toronto-3D: không được hỗ trợ (-0.039 pp); Paris-Lille-3D: không được hỗ trợ (-0.026 pp). Để so sánh: huấn luyện lại Full với cùng seed đã làm mIoU held-out thay đổi tới 0.25 pp.

### 6. Prior đúng có tốt hơn prior bị xáo trộn không?

H4: Toronto-3D: chưa kết luận được (+0.094 pp); Paris-Lille-3D: chưa kết luận được (+0.042 pp). Chỉ thử một hoán vị cố định.

### 7. Độ nhạy với alpha, gamma, beta

Biên độ mIoU validation trung bình: alpha Toronto-3D 0.05 pp; Paris-Lille-3D 0.09 pp; gamma Toronto-3D 0.03 pp; Paris-Lille-3D 0.05 pp; beta (0,01 đến 0,20) Toronto-3D 0.93 pp; Paris-Lille-3D 0.43 pp. H6: Toronto-3D: được hỗ trợ; Paris-Lille-3D: được hỗ trợ.

### 8. Top-2 Coverage giới hạn phương pháp đến đâu?

Độ phủ: Toronto-3D 99.39 %; Paris-Lille-3D 99.61 %. Toronto-3D: 11.7 % lỗi của backbone nằm ngoài Top-2, và còn 3.93 pp mIoU tới voxel oracle trong vùng gate; Paris-Lille-3D: 24.9 % lỗi của backbone nằm ngoài Top-2, và còn 6.59 pp mIoU tới voxel oracle trong vùng gate.

### 9. Bao nhiêu lỗi được sửa?

Số điểm gốc trung bình mỗi seed: Toronto-3D 53,634; Paris-Lille-3D 68,859. Correction Rate: Toronto-3D 10.20 %; Paris-Lille-3D 20.89 %.

### 10. Bao nhiêu lỗi mới phát sinh?

Số điểm gốc trung bình mỗi seed: Toronto-3D 81,763; Paris-Lille-3D 50,266. Regression Rate: Toronto-3D 0.86 %; Paris-Lille-3D 0.24 %. Net: Toronto-3D -28,130; Paris-Lille-3D 18,593.

### 11. Lớp nào hưởng lợi nhiều nhất?

ΔIoU so với E0 (pp): Toronto-3D: Road_marking +3.62, Utility_line +2.10, Pole +1.46; Paris-Lille-3D: Bollard +10.81, Pedestrian +5.40, Trash_can +4.65. Thấp nhất hoặc âm: Toronto-3D: Car -1.10, Road -0.62; Paris-Lille-3D: Pole -2.24, Car +0.09.

### 12. Cặp lớp nào gây thất bại?

Tổn thất net lớn nhất, điểm gốc mỗi seed: Toronto-3D: Road→Road_marking -38,887, Road→Car -5,391, Natural→Car -1,083; Paris-Lille-3D: Natural→Pole -5,273, Natural→Ground -4,061, Building→Natural -2,269.

### 13. Đánh đổi mIoU và OA

Full so với E0: Toronto-3D ΔmIoU +1.00 / ΔOA -0.28 pp; Paris-Lille-3D ΔmIoU +2.25 / ΔOA +0.09 pp. mIoU cho mọi lớp trọng số bằng nhau còn OA tính theo số điểm, nên lợi ích ở lớp hiếm có thể đi kèm mất nhiều điểm ở lớp lớn.

### 14. Bằng chứng nào củng cố đóng góp của bài báo?

Theo quy tắc đặt trước, trên held-out: H1 Toronto-3D: được hỗ trợ; H1 Paris-Lille-3D: được hỗ trợ; H2 Toronto-3D: chưa kết luận được; H2 Paris-Lille-3D: chưa kết luận được; H3 Toronto-3D: không được hỗ trợ; H3 Paris-Lille-3D: không được hỗ trợ; H4 Toronto-3D: chưa kết luận được; H4 Paris-Lille-3D: chưa kết luận được; H5 Toronto-3D: được hỗ trợ; H5 Paris-Lille-3D: không được hỗ trợ; H6 Toronto-3D: được hỗ trợ; H6 Paris-Lille-3D: được hỗ trợ.

### 15. Hạn chế cần ghi trong bài báo

Chỉ có ba seed; một họ backbone; mỗi bộ dữ liệu một scene held-out và đã được xem ở các stage trước; chỉ một hoán vị prior; E1 chỉ có trên backbone seed 42; các điểm tương quan không gian nên bootstrap theo ô chỉ có giá trị có điều kiện trên các mô hình đã huấn luyện.

## Ký hiệu và thiết kế

log w = alpha (tanh a - mean tanh a) + gamma P. alpha = 0,35 là hệ số điều biến học được theo cặp lớp, gamma = 0,30 là hệ số prior LLM đóng băng, beta = 0,05 là tỉ lệ voxel margin thấp nhất được tinh chỉnh trong mỗi scene. Chỉ đổi nhãn khi P(SWITCH) > 0,5.

Với mỗi seed, mọi biến thể dùng chung một checkpoint backbone đóng băng và cache multipass_r2. A5 và beta chỉ suy luận; các thay đổi khác đều huấn luyện lại. A3 trùng hoàn toàn với module E2 cũ.

| id | variant | alpha | gamma | context | prior |
|---|---|---|---|---|---|
| A0 | LG-CPAR Full | 0.350 | 0.300 | full | llm |
| A1 | w/o LLM Prior | 0.350 | 0.000 | full | neutral |
| A2 | w/o Adaptive Modulation | 0.000 | 0.300 | full | llm |
| A3 | w/o Re-weighting | 0.000 | 0.000 | full | llm |
| A4 | w/o Context Branch | 0.000 | 0.000 | none | llm |
| A5 | w/o Selective Refinement | 0.350 | 0.300 | full | llm |
| A6 | w/o Geometric Context | 0.350 | 0.300 | no_geometry | llm |
| A7 | w/o Neighborhood Semantic Context | 0.350 | 0.300 | no_semantic | llm |
| A8 | Shuffled Prior | 0.350 | 0.300 | full | llm_shuffled |

## Ablation thành phần

Trung bình ± SD mẫu của ba seed. t95 dùng ba hiệu số theo cặp; tile95 lấy mẫu lại các ô 25 m, có điều kiện trên các mô hình đã huấn luyện.

| Dataset | Variant | mIoU | OA | mAcc | Macro-F1 | ΔmIoU vs Full | ΔmIoU t95 | ΔmIoU tile95 | Head params (trainable) | Obtained by |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E0 - Backbone | 68.35 ± 0.62 | 94.83 ± 0.46 | 76.22 ± 1.55 | 74.89 ± 0.72 | -1.00 ± 0.21 | [-1.53, -0.47] | [-1.43, -0.64] | 0 (0) | - |
| Toronto-3D | LG-CPAR Full | 69.36 ± 0.66 | 94.54 ± 0.68 | 76.76 ± 1.46 | 76.18 ± 0.89 | - | - | - | 110251 (110251) | trained |
| Toronto-3D | w/o LLM Prior | 69.39 ± 0.72 | 94.54 ± 0.66 | 76.78 ± 1.40 | 76.22 ± 0.93 | 0.04 ± 0.08 | [-0.15, +0.23] | [-0.05, +0.12] | 110251 (110251) | trained |
| Toronto-3D | w/o Adaptive Modulation | 69.32 ± 0.74 | 94.51 ± 0.84 | 76.71 ± 1.56 | 76.11 ± 0.99 | -0.04 ± 0.09 | [-0.27, +0.19] | [-0.12, +0.05] | 108865 (108865) | trained |
| Toronto-3D | w/o Re-weighting | 69.39 ± 0.64 | 94.56 ± 0.75 | 76.78 ± 1.39 | 76.24 ± 0.80 | 0.03 ± 0.13 | [-0.28, +0.35] | [-0.08, +0.14] | 108865 (108865) | trained |
| Toronto-3D | w/o Context Branch | 68.93 ± 0.69 | 94.39 ± 0.72 | 76.55 ± 1.34 | 75.84 ± 0.86 | -0.43 ± 0.03 | [-0.49, -0.36] | [-0.65, -0.26] | 75265 (75265) | trained |
| Toronto-3D | w/o Selective Refinement | 67.26 ± 1.85 | 90.77 ± 0.76 | 76.54 ± 1.90 | 75.62 ± 1.62 | -2.09 ± 1.20 | [-5.07, +0.88] | [-2.94, -1.22] | 110251 (110251) | inference only |
| Toronto-3D | w/o Geometric Context | 69.17 ± 0.60 | 94.35 ± 0.85 | 76.89 ± 1.54 | 76.07 ± 0.86 | -0.18 ± 0.08 | [-0.38, +0.02] | [-0.35, -0.04] | 105643 (105643) | trained |
| Toronto-3D | w/o Neighborhood Semantic Context | 69.33 ± 0.72 | 94.46 ± 0.83 | 76.74 ± 1.76 | 76.13 ± 1.11 | -0.03 ± 0.06 | [-0.18, +0.12] | [-0.21, +0.12] | 106923 (106923) | trained |
| Toronto-3D | Shuffled Prior | 69.26 ± 0.54 | 94.48 ± 0.80 | 76.70 ± 1.44 | 76.06 ± 0.80 | -0.09 ± 0.13 | [-0.42, +0.23] | [-0.20, +0.01] | 110251 (110251) | trained |
| Paris-Lille-3D | E0 - Backbone | 80.25 ± 0.59 | 98.44 ± 0.08 | 92.36 ± 0.17 | 87.51 ± 0.37 | -2.25 ± 0.85 | [-4.35, -0.14] | [-2.82, -1.60] | 0 (0) | - |
| Paris-Lille-3D | LG-CPAR Full | 82.50 ± 0.86 | 98.53 ± 0.11 | 91.36 ± 0.66 | 88.86 ± 0.59 | - | - | - | 110539 (110539) | trained |
| Paris-Lille-3D | w/o LLM Prior | 82.53 ± 1.12 | 98.54 ± 0.11 | 91.30 ± 0.16 | 88.90 ± 0.78 | 0.03 ± 0.36 | [-0.86, +0.92] | [-0.15, +0.50] | 110539 (110539) | trained |
| Paris-Lille-3D | w/o Adaptive Modulation | 82.80 ± 1.10 | 98.57 ± 0.10 | 91.44 ± 0.37 | 89.13 ± 0.76 | 0.30 ± 0.28 | [-0.40, +1.00] | [+0.10, +0.66] | 109153 (109153) | trained |
| Paris-Lille-3D | w/o Re-weighting | 82.34 ± 1.04 | 98.54 ± 0.10 | 91.22 ± 0.75 | 88.80 ± 0.69 | -0.16 ± 0.36 | [-1.06, +0.73] | [-0.37, +0.09] | 109153 (109153) | trained |
| Paris-Lille-3D | w/o Context Branch | 80.46 ± 1.03 | 98.41 ± 0.10 | 91.70 ± 0.81 | 87.57 ± 0.68 | -2.04 ± 0.61 | [-3.56, -0.52] | [-2.60, -1.67] | 75297 (75297) | trained |
| Paris-Lille-3D | w/o Selective Refinement | 82.38 ± 0.99 | 98.52 ± 0.12 | 91.15 ± 0.80 | 88.77 ± 0.67 | -0.12 ± 0.13 | [-0.45, +0.20] | [-0.23, -0.05] | 110539 (110539) | inference only |
| Paris-Lille-3D | w/o Geometric Context | 82.10 ± 0.59 | 98.49 ± 0.07 | 91.27 ± 0.20 | 88.71 ± 0.35 | -0.40 ± 0.27 | [-1.08, +0.28] | [-1.26, +0.06] | 105931 (105931) | trained |
| Paris-Lille-3D | w/o Neighborhood Semantic Context | 82.15 ± 0.99 | 98.52 ± 0.10 | 91.00 ± 0.08 | 88.66 ± 0.70 | -0.35 ± 0.28 | [-1.04, +0.33] | [-1.15, +0.12] | 106955 (106955) | trained |
| Paris-Lille-3D | Shuffled Prior | 82.46 ± 0.57 | 98.55 ± 0.08 | 91.47 ± 0.52 | 88.87 ± 0.37 | -0.04 ± 0.32 | [-0.84, +0.76] | [-0.20, +0.47] | 110539 (110539) | trained |

| Dataset | Variant | mIoU | OA | mAcc | Macro-F1 | ΔmIoU vs Full | ΔmIoU t95 | ΔmIoU tile95 | Head params (trainable) | Obtained by |
|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | E0 - Backbone | 76.09 ± 1.03 | 94.47 ± 0.63 | 81.85 ± 1.28 | 81.26 ± 1.02 | -0.63 ± 0.54 | [-1.98, +0.72] | [-1.15, -0.23] | 0 (0) | - |
| Toronto-3D | LG-CPAR Full | 76.71 ± 1.40 | 94.15 ± 0.77 | 82.33 ± 1.76 | 82.09 ± 1.65 | - | - | - | 110251 (110251) | trained |
| Toronto-3D | w/o LLM Prior | 76.69 ± 1.36 | 94.14 ± 0.71 | 82.30 ± 1.72 | 82.08 ± 1.64 | -0.03 ± 0.05 | [-0.14, +0.09] | [-0.11, +0.07] | 110251 (110251) | trained |
| Toronto-3D | w/o Adaptive Modulation | 76.75 ± 1.36 | 94.14 ± 0.85 | 82.39 ± 1.87 | 82.13 ± 1.69 | 0.04 ± 0.04 | [-0.07, +0.15] | [-0.04, +0.13] | 108865 (108865) | trained |
| Toronto-3D | w/o Re-weighting | 76.65 ± 1.38 | 94.14 ± 0.78 | 82.30 ± 1.79 | 82.03 ± 1.67 | -0.07 ± 0.04 | [-0.16, +0.03] | [-0.12, -0.01] | 108865 (108865) | trained |
| Toronto-3D | w/o Context Branch | 76.15 ± 1.50 | 93.93 ± 0.75 | 82.14 ± 1.74 | 81.72 ± 1.66 | -0.57 ± 0.11 | [-0.83, -0.30] | [-0.85, -0.38] | 75265 (75265) | trained |
| Toronto-3D | w/o Selective Refinement | 74.50 ± 1.12 | 89.89 ± 0.21 | 82.81 ± 1.06 | 81.91 ± 0.68 | -2.22 ± 1.55 | [-6.06, +1.63] | [-3.04, -1.27] | 110251 (110251) | inference only |
| Toronto-3D | w/o Geometric Context | 76.41 ± 1.55 | 93.96 ± 0.81 | 82.28 ± 1.90 | 81.92 ± 1.72 | -0.30 ± 0.15 | [-0.68, +0.07] | [-0.59, -0.05] | 105643 (105643) | trained |
| Toronto-3D | w/o Neighborhood Semantic Context | 76.56 ± 1.28 | 94.04 ± 0.80 | 82.36 ± 1.92 | 82.03 ± 1.70 | -0.16 ± 0.29 | [-0.87, +0.56] | [-0.28, -0.06] | 106923 (106923) | trained |
| Toronto-3D | Shuffled Prior | 76.73 ± 1.32 | 94.14 ± 0.84 | 82.43 ± 1.84 | 82.13 ± 1.68 | 0.01 ± 0.10 | [-0.23, +0.26] | [-0.08, +0.13] | 110251 (110251) | trained |
| Paris-Lille-3D | E0 - Backbone | 90.52 ± 0.07 | 98.86 ± 0.03 | 94.53 ± 0.39 | 94.81 ± 0.05 | -1.09 ± 0.35 | [-1.97, -0.22] | [-1.70, -0.37] | 0 (0) | - |
| Paris-Lille-3D | LG-CPAR Full | 91.62 ± 0.39 | 98.90 ± 0.07 | 93.86 ± 0.41 | 95.44 ± 0.24 | - | - | - | 110539 (110539) | trained |
| Paris-Lille-3D | w/o LLM Prior | 91.65 ± 0.42 | 98.91 ± 0.07 | 93.84 ± 0.35 | 95.46 ± 0.26 | 0.03 ± 0.04 | [-0.08, +0.14] | [-0.14, +0.18] | 110539 (110539) | trained |
| Paris-Lille-3D | w/o Adaptive Modulation | 91.57 ± 0.44 | 98.90 ± 0.07 | 93.76 ± 0.32 | 95.42 ± 0.27 | -0.05 ± 0.06 | [-0.19, +0.09] | [-0.20, +0.11] | 109153 (109153) | trained |
| Paris-Lille-3D | w/o Re-weighting | 91.57 ± 0.45 | 98.91 ± 0.06 | 93.85 ± 0.43 | 95.42 ± 0.28 | -0.05 ± 0.09 | [-0.26, +0.17] | [-0.22, +0.12] | 109153 (109153) | trained |
| Paris-Lille-3D | w/o Context Branch | 90.52 ± 0.60 | 98.82 ± 0.09 | 93.93 ± 0.48 | 94.79 ± 0.38 | -1.10 ± 0.23 | [-1.67, -0.53] | [-1.45, -0.70] | 75297 (75297) | trained |
| Paris-Lille-3D | w/o Selective Refinement | 91.55 ± 0.38 | 98.89 ± 0.06 | 93.76 ± 0.40 | 95.40 ± 0.24 | -0.07 ± 0.01 | [-0.10, -0.04] | [-0.16, -0.00] | 110539 (110539) | inference only |
| Paris-Lille-3D | w/o Geometric Context | 91.04 ± 0.61 | 98.86 ± 0.08 | 93.62 ± 0.52 | 95.11 ± 0.38 | -0.58 ± 0.23 | [-1.14, -0.01] | [-0.75, -0.30] | 105931 (105931) | trained |
| Paris-Lille-3D | w/o Neighborhood Semantic Context | 91.29 ± 0.34 | 98.86 ± 0.07 | 93.61 ± 0.33 | 95.26 ± 0.20 | -0.32 ± 0.12 | [-0.63, -0.02] | [-0.70, +0.11] | 106955 (106955) | trained |
| Paris-Lille-3D | Shuffled Prior | 91.61 ± 0.41 | 98.90 ± 0.06 | 93.90 ± 0.35 | 95.44 ± 0.26 | -0.01 ± 0.05 | [-0.12, +0.11] | [-0.15, +0.09] | 110539 (110539) | trained |

![Fig12_01_ablation_heldout](figures/Fig12_01_ablation_heldout.png)

![Fig12_01_ablation_validation](figures/Fig12_01_ablation_validation.png)

## Giả thuyết

Quy tắc được cố định trước khi huấn luyện (EXPERIMENT_PLAN.md). Bảng đầu là held-out, bảng sau là validation. Hiệu ứng là ΔmIoU, riêng H5 là chênh lệch tỉ lệ điểm bị làm sai (A5 trừ A0).

| H | Comparison | Dataset | seeds 42 / 123 / 2027 | mean effect (pp) | t95 | tile95 | ΔOA (pp) | Verdict |
|---|---|---|---|---|---|---|---|---|
| H1 | A3 - E0 | Toronto-3D | +1.116 / +1.046 / +0.940 | +1.034 | [+0.814, +1.255] | [+0.639, +1.454] | -0.266 | SUPPORTED |
| H2 | A1 - A3 | Toronto-3D | +0.080 / +0.065 / -0.131 | +0.005 | [-0.287, +0.297] | [-0.121, +0.112] | -0.024 | INCONCLUSIVE |
| H3 | A0 - A1 | Toronto-3D | +0.023 / -0.124 / -0.016 | -0.039 | [-0.229, +0.151] | [-0.119, +0.051] | +0.009 | UNSUPPORTED |
| H4 | A0 - A8 | Toronto-3D | +0.139 / +0.198 / -0.053 | +0.094 | [-0.231, +0.420] | [-0.014, +0.205] | +0.067 | INCONCLUSIVE |
| H5 | A5 - A0 introduced errors (% of points) | Toronto-3D | +3.612 / +6.177 / +4.187 | +4.659 | [+1.315, +8.003] | - | - | SUPPORTED |
| H6 | range over grid: alpha 0.067, gamma 0.153 pp | Toronto-3D | - | N/A | - | - | N/A | SUPPORTED |
| H1 | A3 - E0 | Paris-Lille-3D | +1.184 / +2.714 / +2.358 | +2.085 | [+0.097, +4.074] | [+1.436, +2.736] | +0.102 | SUPPORTED |
| H2 | A1 - A3 | Paris-Lille-3D | +0.058 / +0.314 / +0.189 | +0.187 | [-0.131, +0.505] | [-0.015, +0.635] | -0.000 | INCONCLUSIVE |
| H3 | A0 - A1 | Paris-Lille-3D | +0.232 / +0.126 / -0.435 | -0.026 | [-0.915, +0.864] | [-0.496, +0.153] | -0.014 | UNSUPPORTED |
| H4 | A0 - A8 | Paris-Lille-3D | -0.297 / +0.081 / +0.342 | +0.042 | [-0.757, +0.840] | [-0.468, +0.204] | -0.018 | INCONCLUSIVE |
| H5 | A5 - A0 introduced errors (% of points) | Paris-Lille-3D | +0.027 / +0.023 / +0.010 | +0.020 | [-0.002, +0.041] | - | - | UNSUPPORTED |
| H6 | range over grid: alpha 0.427, gamma 0.197 pp | Paris-Lille-3D | - | N/A | - | - | N/A | SUPPORTED |

| H | Comparison | Dataset | seeds 42 / 123 / 2027 | mean effect (pp) | t95 | tile95 | ΔOA (pp) | Verdict |
|---|---|---|---|---|---|---|---|---|
| H1 | A3 - E0 | Toronto-3D | +1.189 / +0.254 / +0.243 | +0.562 | [-0.787, +1.911] | [+0.185, +1.089] | -0.331 | INCONCLUSIVE |
| H2 | A1 - A3 | Toronto-3D | +0.011 / +0.050 / +0.055 | +0.039 | [-0.022, +0.099] | [-0.027, +0.117] | +0.002 | UNSUPPORTED |
| H3 | A0 - A1 | Toronto-3D | +0.052 / +0.056 / -0.028 | +0.026 | [-0.091, +0.144] | [-0.069, +0.111] | +0.007 | INCONCLUSIVE |
| H4 | A0 - A8 | Toronto-3D | +0.012 / +0.072 / -0.121 | -0.012 | [-0.257, +0.232] | [-0.132, +0.083] | +0.012 | UNSUPPORTED |
| H5 | A5 - A0 introduced errors (% of points) | Toronto-3D | +4.565 / +6.327 / +5.354 | +5.415 | [+3.223, +7.608] | - | - | SUPPORTED |
| H6 | range over grid: alpha 0.052, gamma 0.027 pp | Toronto-3D | - | N/A | - | - | N/A | SUPPORTED |
| H1 | A3 - E0 | Paris-Lille-3D | +0.617 / +1.462 / +1.062 | +1.047 | [-0.004, +2.097] | [+0.297, +1.661] | +0.049 | INCONCLUSIVE |
| H2 | A1 - A3 | Paris-Lille-3D | +0.182 / +0.075 / -0.023 | +0.078 | [-0.177, +0.333] | [-0.115, +0.230] | +0.001 | INCONCLUSIVE |
| H3 | A0 - A1 | Paris-Lille-3D | -0.035 / -0.072 / +0.015 | -0.031 | [-0.139, +0.077] | [-0.181, +0.137] | -0.003 | UNSUPPORTED |
| H4 | A0 - A8 | Paris-Lille-3D | +0.058 / -0.003 / -0.034 | +0.007 | [-0.109, +0.123] | [-0.095, +0.147] | +0.003 | INCONCLUSIVE |
| H5 | A5 - A0 introduced errors (% of points) | Paris-Lille-3D | +0.015 / +0.036 / +0.013 | +0.021 | [-0.011, +0.054] | - | - | UNSUPPORTED |
| H6 | range over grid: alpha 0.091, gamma 0.054 pp | Paris-Lille-3D | - | N/A | - | - | N/A | SUPPORTED |

## Độ nhạy siêu tham số

Phân tích chính trên validation. Không chọn giá trị nào từ các đường cong này.

| Dataset | alpha | mIoU | OA | Correction Rate | Regression Rate | selected voxels (%) | switched voxels (%) | corrected | introduced |
|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | 0.000 | 76.75 ± 1.36 | 94.14 ± 0.85 | 11.641 ± 5.840 | 1.062 ± 0.661 | 5.00 ± 0.00 | 1.99 ± 0.30 | 26578 | 39880 |
| Toronto-3D | 0.150 | 76.70 ± 1.32 | 94.17 ± 0.72 | 11.558 ± 5.006 | 1.018 ± 0.466 | 5.00 ± 0.00 | 2.01 ± 0.18 | 26273 | 38249 |
| Toronto-3D | 0.350 | 76.71 ± 1.40 | 94.15 ± 0.77 | 10.740 ± 4.890 | 0.992 ± 0.505 | 5.00 ± 0.00 | 1.89 ± 0.21 | 24442 | 37259 |
| Toronto-3D | 0.550 | 76.73 ± 1.35 | 94.13 ± 0.82 | 11.135 ± 5.570 | 1.041 ± 0.610 | 5.00 ± 0.00 | 1.97 ± 0.31 | 25409 | 39108 |
| Toronto-3D | 0.750 | 76.70 ± 1.39 | 94.16 ± 0.82 | 11.614 ± 5.403 | 1.029 ± 0.599 | 5.00 ± 0.00 | 2.03 ± 0.25 | 26452 | 38664 |
| Paris-Lille-3D | 0.000 | 91.57 ± 0.44 | 98.90 ± 0.07 | 21.765 ± 3.694 | 0.208 ± 0.039 | 5.00 ± 0.00 | 0.91 ± 0.13 | 34327 | 28460 |
| Paris-Lille-3D | 0.150 | 91.59 ± 0.33 | 98.90 ± 0.07 | 22.839 ± 1.570 | 0.220 ± 0.029 | 5.00 ± 0.00 | 0.97 ± 0.01 | 36084 | 30052 |
| Paris-Lille-3D | 0.350 | 91.62 ± 0.39 | 98.90 ± 0.07 | 23.678 ± 2.661 | 0.226 ± 0.013 | 5.00 ± 0.00 | 1.00 ± 0.07 | 37378 | 30891 |
| Paris-Lille-3D | 0.550 | 91.66 ± 0.40 | 98.93 ± 0.08 | 21.695 ± 2.798 | 0.179 ± 0.029 | 5.00 ± 0.00 | 0.87 ± 0.09 | 34249 | 24423 |
| Paris-Lille-3D | 0.750 | 91.64 ± 0.47 | 98.91 ± 0.07 | 22.565 ± 3.600 | 0.207 ± 0.033 | 5.00 ± 0.00 | 0.94 ± 0.15 | 35597 | 28358 |

![Fig12_02_sensitivity_alpha_validation](figures/Fig12_02_sensitivity_alpha_validation.png)

![Fig12_02_sensitivity_alpha_heldout](figures/Fig12_02_sensitivity_alpha_heldout.png)

| Dataset | gamma | mIoU | OA | Correction Rate | Regression Rate | selected voxels (%) | switched voxels (%) | corrected | introduced |
|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | 0.000 | 76.69 ± 1.36 | 94.14 ± 0.71 | 10.965 ± 5.345 | 1.014 ± 0.474 | 5.00 ± 0.00 | 1.94 ± 0.18 | 25011 | 38124 |
| Toronto-3D | 0.150 | 76.69 ± 1.39 | 94.13 ± 0.74 | 10.982 ± 5.367 | 1.032 ± 0.511 | 5.00 ± 0.00 | 1.98 ± 0.35 | 25076 | 38779 |
| Toronto-3D | 0.300 | 76.71 ± 1.40 | 94.15 ± 0.77 | 10.740 ± 4.890 | 0.992 ± 0.505 | 5.00 ± 0.00 | 1.89 ± 0.21 | 24442 | 37259 |
| Toronto-3D | 0.450 | 76.71 ± 1.34 | 94.12 ± 0.84 | 11.179 ± 5.541 | 1.051 ± 0.634 | 5.00 ± 0.00 | 2.00 ± 0.32 | 25502 | 39493 |
| Toronto-3D | 0.600 | 76.72 ± 1.39 | 94.10 ± 0.80 | 11.018 ± 5.795 | 1.064 ± 0.575 | 5.00 ± 0.00 | 1.96 ± 0.29 | 25156 | 39971 |
| Paris-Lille-3D | 0.000 | 91.65 ± 0.42 | 98.91 ± 0.07 | 21.962 ± 3.523 | 0.203 ± 0.039 | 5.00 ± 0.00 | 0.90 ± 0.12 | 34642 | 27720 |
| Paris-Lille-3D | 0.150 | 91.63 ± 0.40 | 98.91 ± 0.07 | 22.560 ± 1.255 | 0.209 ± 0.045 | 5.00 ± 0.00 | 0.93 ± 0.12 | 35672 | 28644 |
| Paris-Lille-3D | 0.300 | 91.62 ± 0.39 | 98.90 ± 0.07 | 23.678 ± 2.661 | 0.226 ± 0.013 | 5.00 ± 0.00 | 1.00 ± 0.07 | 37378 | 30891 |
| Paris-Lille-3D | 0.450 | 91.62 ± 0.36 | 98.91 ± 0.07 | 22.891 ± 3.484 | 0.212 ± 0.024 | 5.00 ± 0.00 | 0.95 ± 0.10 | 36108 | 29029 |
| Paris-Lille-3D | 0.600 | 91.59 ± 0.41 | 98.90 ± 0.05 | 22.347 ± 3.092 | 0.215 ± 0.021 | 5.00 ± 0.00 | 0.95 ± 0.12 | 35279 | 29438 |

![Fig12_02_sensitivity_gamma_validation](figures/Fig12_02_sensitivity_gamma_validation.png)

![Fig12_02_sensitivity_gamma_heldout](figures/Fig12_02_sensitivity_gamma_heldout.png)

| Dataset | beta | mIoU | OA | Correction Rate | Regression Rate | selected voxels (%) | switched voxels (%) | corrected | introduced |
|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | 0.000 | 76.09 ± 1.03 | 94.47 ± 0.63 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0 | 0 |
| Toronto-3D | 0.010 | 76.28 ± 1.15 | 94.48 ± 0.67 | 2.860 ± 0.636 | 0.155 ± 0.082 | 1.00 ± 0.00 | 0.46 ± 0.01 | 6370 | 5840 |
| Toronto-3D | 0.030 | 76.55 ± 1.31 | 94.38 ± 0.72 | 7.284 ± 2.573 | 0.537 ± 0.274 | 3.00 ± 0.00 | 1.26 ± 0.09 | 16427 | 20159 |
| Toronto-3D | 0.050 | 76.71 ± 1.40 | 94.15 ± 0.77 | 10.740 ± 4.890 | 0.992 ± 0.505 | 5.00 ± 0.00 | 1.89 ± 0.21 | 24442 | 37259 |
| Toronto-3D | 0.100 | 77.07 ± 1.29 | 93.36 ± 0.86 | 18.625 ± 8.903 | 2.307 ± 0.903 | 10.00 ± 0.00 | 3.11 ± 0.47 | 42491 | 86716 |
| Toronto-3D | 0.150 | 77.21 ± 1.16 | 92.49 ± 0.62 | 24.721 ± 8.637 | 3.583 ± 0.663 | 15.00 ± 0.00 | 4.03 ± 0.42 | 55796 | 134841 |
| Toronto-3D | 0.200 | 77.15 ± 0.99 | 91.75 ± 0.22 | 28.163 ± 6.886 | 4.553 ± 0.340 | 20.00 ± 0.00 | 4.67 ± 0.22 | 63054 | 171459 |
| Paris-Lille-3D | 0.000 | 90.52 ± 0.07 | 98.86 ± 0.03 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0 | 0 |
| Paris-Lille-3D | 0.010 | 91.23 ± 0.20 | 98.90 ± 0.05 | 11.536 ± 1.169 | 0.086 ± 0.009 | 1.00 ± 0.00 | 0.43 ± 0.01 | 18216 | 11700 |
| Paris-Lille-3D | 0.030 | 91.66 ± 0.40 | 98.92 ± 0.07 | 21.263 ± 2.380 | 0.186 ± 0.016 | 3.00 ± 0.00 | 0.86 ± 0.04 | 33565 | 25511 |
| Paris-Lille-3D | 0.050 | 91.62 ± 0.39 | 98.90 ± 0.07 | 23.678 ± 2.661 | 0.226 ± 0.013 | 5.00 ± 0.00 | 1.00 ± 0.07 | 37378 | 30891 |
| Paris-Lille-3D | 0.100 | 91.56 ± 0.38 | 98.89 ± 0.06 | 24.272 ± 2.739 | 0.243 ± 0.007 | 10.00 ± 0.00 | 1.06 ± 0.08 | 38316 | 33194 |
| Paris-Lille-3D | 0.150 | 91.55 ± 0.38 | 98.89 ± 0.06 | 24.290 ± 2.747 | 0.244 ± 0.007 | 15.00 ± 0.00 | 1.06 ± 0.09 | 38343 | 33312 |
| Paris-Lille-3D | 0.200 | 91.55 ± 0.38 | 98.89 ± 0.06 | 24.290 ± 2.747 | 0.244 ± 0.007 | 20.00 ± 0.00 | 1.06 ± 0.09 | 38344 | 33334 |

![Fig12_02_sensitivity_beta_validation](figures/Fig12_02_sensitivity_beta_validation.png)

![Fig12_02_sensitivity_beta_heldout](figures/Fig12_02_sensitivity_beta_heldout.png)

## Phân tích lỗi Top-2

| Dataset | Variant | Top-2 Coverage | Correction Rate | Regression Rate | corrected | introduced | net corrected |
|---|---|---|---|---|---|---|---|
| Toronto-3D | LG-CPAR Full | 99.39 ± 0.13 | 10.20 ± 3.04 | 0.86 ± 0.46 | 53634 | 81763 | -28130 |
| Toronto-3D | w/o LLM Prior | 99.39 ± 0.13 | 10.35 ± 3.24 | 0.88 ± 0.46 | 54490 | 83497 | -29007 |
| Toronto-3D | w/o Adaptive Modulation | 99.39 ± 0.13 | 10.40 ± 3.77 | 0.92 ± 0.68 | 54875 | 86553 | -31678 |
| Toronto-3D | w/o Re-weighting | 99.39 ± 0.13 | 10.46 ± 3.44 | 0.86 ± 0.56 | 55118 | 81731 | -26613 |
| Toronto-3D | w/o Context Branch | 99.39 ± 0.13 | 9.24 ± 3.10 | 0.98 ± 0.50 | 48721 | 92552 | -43831 |
| Toronto-3D | w/o Selective Refinement | 99.39 ± 0.13 | 27.31 ± 4.56 | 5.77 ± 1.11 | 141541 | 547044 | -405504 |
| Toronto-3D | w/o Geometric Context | 99.39 ± 0.13 | 9.60 ± 2.63 | 1.03 ± 0.61 | 50396 | 97556 | -47160 |
| Toronto-3D | w/o Neighborhood Semantic Context | 99.39 ± 0.13 | 9.77 ± 3.46 | 0.94 ± 0.65 | 51552 | 88458 | -36906 |
| Toronto-3D | Shuffled Prior | 99.39 ± 0.13 | 10.66 ± 3.76 | 0.96 ± 0.63 | 56212 | 91073 | -34861 |
| Paris-Lille-3D | LG-CPAR Full | 99.61 ± 0.02 | 20.89 ± 2.61 | 0.24 ± 0.04 | 68859 | 50266 | 18593 |
| Paris-Lille-3D | w/o LLM Prior | 99.61 ± 0.02 | 19.76 ± 2.73 | 0.21 ± 0.01 | 65032 | 43484 | 21547 |
| Paris-Lille-3D | w/o Adaptive Modulation | 99.61 ± 0.02 | 20.79 ± 3.43 | 0.20 ± 0.03 | 68369 | 42085 | 26284 |
| Paris-Lille-3D | w/o Re-weighting | 99.61 ± 0.02 | 21.30 ± 1.12 | 0.23 ± 0.05 | 70340 | 48780 | 21560 |
| Paris-Lille-3D | w/o Context Branch | 99.61 ± 0.02 | 11.71 ± 4.41 | 0.22 ± 0.09 | 38486 | 45126 | -6640 |
| Paris-Lille-3D | w/o Selective Refinement | 99.61 ± 0.02 | 21.37 ± 2.61 | 0.26 ± 0.05 | 70427 | 54457 | 15970 |
| Paris-Lille-3D | w/o Geometric Context | 99.61 ± 0.02 | 19.20 ± 2.76 | 0.25 ± 0.05 | 63227 | 52282 | 10945 |
| Paris-Lille-3D | w/o Neighborhood Semantic Context | 99.61 ± 0.02 | 17.79 ± 2.72 | 0.20 ± 0.00 | 58558 | 41972 | 16586 |
| Paris-Lille-3D | Shuffled Prior | 99.61 ± 0.02 | 19.86 ± 2.05 | 0.21 ± 0.01 | 65456 | 43078 | 22378 |

| Dataset | Scope | E0 mIoU | LG-CPAR mIoU | Voxel oracle mIoU | Raw-point oracle mIoU (not attainable) | Headroom left (pp) | Voxel oracle OA | Errors outside Top-2 / E0 errors (%) |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | gate 5 % | 68.35 ± 0.62 | 69.36 ± 0.66 | 73.29 ± 0.35 | 73.39 ± 0.29 | 3.93 ± 0.60 | 95.86 ± 0.04 | 3.5 |
| Toronto-3D | all voxels | 68.35 ± 0.62 | 69.36 ± 0.66 | 90.78 ± 1.12 | 92.11 ± 1.14 | 21.43 ± 1.11 | 99.09 ± 0.13 | 11.7 |
| Paris-Lille-3D | gate 5 % | 80.25 ± 0.59 | 82.50 ± 0.86 | 89.09 ± 0.65 | 89.96 ± 0.69 | 6.59 ± 0.77 | 99.24 ± 0.05 | 15.4 |
| Paris-Lille-3D | all voxels | 80.25 ± 0.59 | 82.50 ± 0.86 | 91.68 ± 0.54 | 92.76 ± 0.55 | 9.18 ± 1.05 | 99.52 ± 0.02 | 24.9 |

Oracle dùng nhãn thật nên chỉ là cận phân tích, không phải kết quả. Raw-point oracle không thể đạt được bởi mô hình cho mỗi voxel một nhãn.

![Fig12_06_transitions_heldout](figures/Fig12_06_transitions_heldout.png)

![Fig12_07_oracle_heldout](figures/Fig12_07_oracle_heldout.png)

## Lớp và cặp lớp

![Fig12_03_class_IoU_Toronto_heldout](figures/Fig12_03_class_IoU_Toronto_heldout.png)

![Fig12_03_class_delta_IoU_Toronto_heldout](figures/Fig12_03_class_delta_IoU_Toronto_heldout.png)

![Fig12_03_class_IoU_Paris_heldout](figures/Fig12_03_class_IoU_Paris_heldout.png)

![Fig12_03_class_delta_IoU_Paris_heldout](figures/Fig12_03_class_delta_IoU_Paris_heldout.png)

![Fig12_08_pairs_heldout](figures/Fig12_08_pairs_heldout.png)

| dataset | Top-1 | Top-2 | gated raw points (sum) | gated Top-2 Coverage | corrected (sum) | introduced (sum) | net (sum) | seeds with net > 0 |
|---|---|---|---|---|---|---|---|---|
| Toronto-3D | Road | Road_marking | 496603 | 99.998 | 55071 | 171731 | -116660 | 0 |
| Toronto-3D | Road | Car | 41188 | 95.504 | 1706 | 17879 | -16173 | 0 |
| Toronto-3D | Road_marking | Road | 83500 | 100.000 | 15720 | 5245 | 10475 | 3 |
| Toronto-3D | Building | Natural | 56438 | 85.745 | 15616 | 6262 | 9354 | 3 |
| Toronto-3D | Pole | Natural | 20633 | 93.632 | 10926 | 2397 | 8529 | 3 |
| Toronto-3D | Fence | Building | 20811 | 89.909 | 9930 | 1950 | 7980 | 3 |
| Toronto-3D | Utility_line | Natural | 7219 | 87.214 | 4785 | 169.000 | 4616 | 3 |
| Toronto-3D | Natural | Building | 113639 | 91.934 | 12455 | 8264 | 4191 | 3 |
| Paris-Lille-3D | Ground | Natural | 301356 | 99.356 | 38128 | 15393 | 22735 | 3 |
| Paris-Lille-3D | Barrier | Building | 91788 | 91.297 | 27348 | 5816 | 21532 | 3 |
| Paris-Lille-3D | Natural | Pole | 86283 | 98.522 | 479.000 | 16298 | -15819 | 0 |
| Paris-Lille-3D | Pole | Natural | 62282 | 97.103 | 18621 | 6414 | 12207 | 3 |
| Paris-Lille-3D | Natural | Ground | 161563 | 97.602 | 7041 | 19224 | -12183 | 0 |
| Paris-Lille-3D | Trash_can | Building | 19886 | 96.963 | 11226 | 1625 | 9601 | 3 |
| Paris-Lille-3D | Trash_can | Ground | 31650 | 80.477 | 12310 | 3134 | 9176 | 3 |
| Paris-Lille-3D | Ground | Building | 166088 | 98.954 | 21617 | 13481 | 8136 | 3 |

Có mô tả ngữ cảnh đơn lẻ nào tách được hai ứng viên trong vùng gate không? 0,5 = không tách được. Các giá trị AUROC này mô tả tương quan, không phải nguyên nhân.

| dataset | split | Top-1 | Top-2 | seeds | voxels (mean) | share needing a switch (%) | best geometric AUROC | geometric descriptor (first seed) | best semantic AUROC | semantic descriptor (first seed) | backbone_margin (inverted) AUROC | LG-CPAR Full score AUROC | w/o LLM Prior score AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | held-out | Ground | Natural | 3 | 35105.3 | 51.335 | 0.714 | col2_z_above_min | 0.636 | s16_support_top1 | 0.649 | 0.637 | 0.621 |
| Paris-Lille-3D | held-out | Ground | Building | 3 | 27128.3 | 23.039 | 0.637 | g16_z_above_min | 0.665 | s16_support_top1 | 0.704 | 0.771 | 0.756 |
| Paris-Lille-3D | held-out | Building | Barrier | 3 | 23967 | 5.632 | 0.929 | col2_z_below_max | 0.836 | s32_support_top2 | 0.760 | 0.691 | 0.611 |
| Paris-Lille-3D | held-out | Natural | Ground | 3 | 20269.3 | 17.478 | 0.730 | col2_z_below_max | 0.674 | s16_agree_top2 | 0.569 | 0.693 | 0.713 |
| Paris-Lille-3D | held-out | Building | Ground | 3 | 17749 | 20.291 | 0.758 | g32_z_above_min | 0.677 | s16_support_top1 | 0.737 | 0.791 | 0.799 |
| Paris-Lille-3D | held-out | Barrier | Building | 1 | 12943 | 73.685 | 0.935 | col2_z_below_max | 0.775 | s16_meanprob_Natural | 0.653 | 0.675 | 0.744 |
| Paris-Lille-3D | held-out | Building | Natural | 2 | 11987.5 | 10.146 | 0.774 | g32_log_mean_dist | 0.821 | s16_meanprob_Pole | 0.507 | 0.556 | 0.515 |
| Toronto-3D | held-out | Road | Road_marking | 3 | 36127.7 | 14.962 | 0.676 | g16_verticality | 0.649 | s16_support_top2 | 0.547 | 0.621 | 0.598 |
| Toronto-3D | held-out | Natural | Building | 3 | 33287.3 | 21.465 | 0.789 | g32_scattering | 0.763 | s32_support_top2 | 0.637 | 0.862 | 0.851 |
| Toronto-3D | held-out | Road_marking | Road | 1 | 20034 | 75.412 | 0.624 | col2_log_count | 0.612 | s16_meanprob_Pole | 0.526 | 0.627 | 0.626 |
| Toronto-3D | held-out | Building | Natural | 3 | 14901.7 | 45.805 | 0.759 | g32_curvature_change | 0.787 | s32_agree_top1 | 0.629 | 0.830 | 0.834 |
| Toronto-3D | held-out | Road | Car | 2 | 11294.5 | 10.795 | 0.708 | g32_z_above_min | 0.681 | s32_agree_top2 | 0.585 | 0.478 | 0.446 |
| Toronto-3D | held-out | Fence | Building | 1 | 7910 | 82.642 | 0.709 | col5_z_above_min | 0.819 | s32_meanprob_Car | 0.536 | 0.767 | 0.785 |
| Toronto-3D | held-out | Building | Fence | 3 | 7689.7 | 17.437 | 0.657 | col5_z_above_min | 0.779 | s32_support_top1 | 0.534 | 0.634 | 0.578 |
| Toronto-3D | held-out | Road | Building | 1 | 6664 | 37.305 | 0.590 | g32_log_ext3 | 0.624 | s16_support_top2 | 0.546 | 0.590 | 0.652 |
| Toronto-3D | held-out | Car | Road | 1 | 6143 | 79.798 | 0.703 | g16_z_above_min | 0.567 | s32_meanprob_Road_marking | 0.560 | 0.518 | 0.551 |

## Ma trận nhầm lẫn

Cộng số đếm của ba head seed trên backbone seed 42 rồi chuẩn hoá theo hàng. Đây là nhóm duy nhất có E1. CSV từng seed nằm trong tables/confusion.

![Fig12_04_confusion_Toronto3D_heldout](figures/Fig12_04_confusion_Toronto3D_heldout.png)

![Fig12_04_confusion_Toronto3D_validation](figures/Fig12_04_confusion_Toronto3D_validation.png)

![Fig12_04_confusion_ParisLille3D_heldout](figures/Fig12_04_confusion_ParisLille3D_heldout.png)

![Fig12_04_confusion_ParisLille3D_validation](figures/Fig12_04_confusion_ParisLille3D_validation.png)

![Fig12_05_confusion_delta_Toronto3D_heldout](figures/Fig12_05_confusion_delta_Toronto3D_heldout.png)

![Fig12_05_confusion_delta_Toronto3D_validation](figures/Fig12_05_confusion_delta_Toronto3D_validation.png)

![Fig12_05_confusion_delta_ParisLille3D_heldout](figures/Fig12_05_confusion_delta_ParisLille3D_heldout.png)

![Fig12_05_confusion_delta_ParisLille3D_validation](figures/Fig12_05_confusion_delta_ParisLille3D_validation.png)

## So sánh với E1 trên backbone cố định

SD tính theo head seed chứ không theo backbone; không so sánh với SD của ba backbone độc lập.

| dataset | split | method | mIoU mean | mIoU SD (head seeds) | OA mean | OA SD (head seeds) | mAcc mean | mAcc SD (head seeds) | Macro-F1 mean | Macro-F1 SD (head seeds) | ΔmIoU vs E0 | ΔOA vs E0 | net corrected mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | validation | E0 - Backbone | 76.66 | 0.00 | 93.77 | 0.00 | 83.21 | 0.00 | 82.18 | 0.00 | 0.00 | 0.00 | 0.00 |
| Toronto-3D | validation | E1 - Context Refinement (Without LLM) | 77.28 | 0.14 | 90.47 | 0.70 | 85.75 | 0.17 | 83.94 | 0.12 | 0.62 | -3.30 | -131679.3 |
| Toronto-3D | validation | E2 - Uncertainty-Guided | 77.88 | 0.03 | 93.31 | 0.07 | 84.35 | 0.07 | 83.89 | 0.04 | 1.22 | -0.46 | -18320 |
| Toronto-3D | validation | LG-CPAR w/o LLM Prior | 77.85 | 0.01 | 93.24 | 0.20 | 84.41 | 0.17 | 83.89 | 0.04 | 1.19 | -0.53 | -21184.3 |
| Toronto-3D | validation | LG-CPAR Full | 77.88 | 0.04 | 93.26 | 0.18 | 84.41 | 0.22 | 83.89 | 0.09 | 1.22 | -0.51 | -20371.7 |
| Toronto-3D | held-out | E0 - Backbone | 68.05 | 0.00 | 94.30 | 0.00 | 77.87 | 0.00 | 75.25 | 0.00 | 0.00 | 0.00 | 0.00 |
| Toronto-3D | held-out | E1 - Context Refinement (Without LLM) | 69.11 | 0.30 | 91.14 | 0.06 | 79.20 | 0.66 | 77.10 | 0.45 | 1.06 | -3.16 | -315300 |
| Toronto-3D | held-out | E2 - Uncertainty-Guided | 69.17 | 0.08 | 93.68 | 0.07 | 78.26 | 0.19 | 76.70 | 0.13 | 1.12 | -0.62 | -61879.3 |
| Toronto-3D | held-out | LG-CPAR w/o LLM Prior | 69.23 | 0.06 | 93.65 | 0.14 | 78.45 | 0.21 | 76.82 | 0.11 | 1.18 | -0.65 | -65178.7 |
| Toronto-3D | held-out | LG-CPAR Full | 69.25 | 0.09 | 93.66 | 0.16 | 78.46 | 0.26 | 76.82 | 0.15 | 1.20 | -0.64 | -63459.7 |
| Paris-Lille-3D | validation | E0 - Backbone | 90.54 | 0.00 | 98.83 | 0.00 | 94.25 | 0.00 | 94.81 | 0.00 | 0.00 | 0.00 | 0.00 |
| Paris-Lille-3D | validation | E1 - Context Refinement (Without LLM) | 91.33 | 0.03 | 98.86 | 0.01 | 93.57 | 0.07 | 95.26 | 0.02 | 0.79 | 0.02 | 3246.7 |
| Paris-Lille-3D | validation | E2 - Uncertainty-Guided | 91.29 | 0.12 | 98.86 | 0.00 | 93.42 | 0.10 | 95.24 | 0.07 | 0.75 | 0.03 | 4306.3 |
| Paris-Lille-3D | validation | LG-CPAR w/o LLM Prior | 91.34 | 0.03 | 98.87 | 0.01 | 93.57 | 0.09 | 95.27 | 0.02 | 0.80 | 0.04 | 5852.7 |
| Paris-Lille-3D | validation | LG-CPAR Full | 91.37 | 0.13 | 98.86 | 0.01 | 93.40 | 0.12 | 95.29 | 0.09 | 0.83 | 0.03 | 4025.7 |
| Paris-Lille-3D | held-out | E0 - Backbone | 80.04 | 0.00 | 98.35 | 0.00 | 92.46 | 0.00 | 87.32 | 0.00 | 0.00 | 0.00 | 0.00 |
| Paris-Lille-3D | held-out | E1 - Context Refinement (Without LLM) | 81.23 | 0.22 | 98.42 | 0.03 | 90.93 | 0.20 | 88.00 | 0.11 | 1.19 | 0.06 | 13089.7 |
| Paris-Lille-3D | held-out | E2 - Uncertainty-Guided | 81.39 | 0.42 | 98.41 | 0.02 | 90.75 | 0.31 | 88.11 | 0.30 | 1.35 | 0.06 | 12663.3 |
| Paris-Lille-3D | held-out | LG-CPAR w/o LLM Prior | 81.50 | 0.20 | 98.44 | 0.02 | 91.08 | 0.16 | 88.20 | 0.15 | 1.47 | 0.08 | 17118 |
| Paris-Lille-3D | held-out | LG-CPAR Full | 81.60 | 0.15 | 98.42 | 0.02 | 90.67 | 0.30 | 88.22 | 0.10 | 1.56 | 0.07 | 14581.3 |

## Nhiễu khi huấn luyện lại

A0 được huấn luyện lại với seed 42 bằng mã Stage 12. Chênh lệch nhỏ hơn mức này không thể quy cho một thành phần.

| dataset | split | seed | A0 mIoU | retrained A0 mIoU | difference (pp) | OA difference (pp) |
|---|---|---|---|---|---|---|
| Toronto-3D | validation | 42 | 77.911 | 77.916 | 0.005 | -0.145 |
| Toronto-3D | held-out | 42 | 69.267 | 69.198 | -0.069 | -0.261 |
| Paris-Lille-3D | validation | 42 | 91.303 | 91.288 | -0.015 | 0.007 |
| Paris-Lille-3D | held-out | 42 | 81.512 | 81.260 | -0.252 | -0.022 |

## Prompt và prior bank

Xem LLM_PROMPT.md và LLM_PRIOR_BANK.json. Prior đối xứng: không phân biệt thứ tự Top-1 / Top-2.

![LLM_prior_Toronto3D](prior_bank/LLM_prior_Toronto3D.png)

![LLM_prior_ParisLille3D](prior_bank/LLM_prior_ParisLille3D.png)

## RECOMMENDED PAPER REVISION (khuyến nghị sửa bài báo)

| claim / phát biểu | Toronto-3D | Paris-Lille-3D | khuyến nghị |
|---|---|---|---|
| context refinement improves the backbone / tinh chỉnh theo ngữ cảnh cải thiện backbone | SUPPORTED | SUPPORTED | có thể khẳng định cho cả hai bộ dữ liệu |
| class-pair modulation adds accuracy / điều biến theo cặp lớp tăng độ chính xác | INCONCLUSIVE | INCONCLUSIVE | không khẳng định; chỉ báo cáo chênh lệch đo được |
| the LLM prior adds accuracy / LLM prior tăng độ chính xác | UNSUPPORTED | UNSUPPORTED | không khẳng định; chỉ báo cáo chênh lệch đo được |
| the correct prior beats a shuffled one / prior đúng tốt hơn prior xáo trộn | INCONCLUSIVE | INCONCLUSIVE | không khẳng định; chỉ báo cáo chênh lệch đo được |
| gating reduces newly introduced errors / gating giảm lỗi mới phát sinh | SUPPORTED | UNSUPPORTED | chỉ khẳng định cho Toronto-3D |
| accuracy is stable over the tested grids / độ chính xác ổn định trên các lưới đã thử | SUPPORTED | SUPPORTED | có thể khẳng định cho cả hai bộ dữ liệu |

- Bài chính: bảng ablation (held-out, PAPER_READY_TABLES.tex), một hình beta, một hình hiệu ma trận nhầm lẫn, một ví dụ thành công và một ví dụ regression.
- Đoạn thiết lập: alpha, gamma, beta, training pool, seed và luật dừng lấy từ TRAINING_CONFIGURATION.md.
- Prompt: trích nhiệm vụ và thang điểm trong bài; đặt prompt đầy đủ và bank ở phần supplementary.
- Supplementary: đường cong alpha và gamma, bảng từng seed, cặp lớp, oracle, bảng validation.
- Gọi E1 là 'E1 - Context Refinement (Without LLM)'; dùng 'LG-CPAR w/o LLM Prior' cho đối chứng chặt.
- Nêu rõ các scene held-out đã được xem ở các stage trước.
- Không tuyên bố tính mới chỉ dựa vào ablation.
