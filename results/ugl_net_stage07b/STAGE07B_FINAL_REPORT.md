# Stage 07B — Dynamic LG-CPAR: báo cáo cuối (tiếng Việt)

**Trạng thái cuối: `STAGE07B_COMPLETED_NO_IMPROVEMENT`** — kết quả theo luật đã đóng băng: **D (không cải thiện có ý
nghĩa)**; phương pháp được chọn: **E2** (giữ nguyên); sẵn sàng đánh giá cuối: NOT_RECOMMENDED_WITHOUT_FURTHER_EVIDENCE.

Chỉ dùng tập validation (các cảnh held-out chưa từng được đánh giá). Không có request API nào (chi phí Stage 07B
USD 0.00). Các ngưỡng là luật sàng lọc thực dụng, đóng băng trước khi train (FROZEN_STAGE07B_PROTOCOL.json, sha256
`a29a6ec8f347b38299ca4e96b103c8353161b2c041c62d792d54b4c81e9d8f65`, commit riêng f3fab688), không phải kiểm định ý
nghĩa thống kê. Bootstrap theo khối không gian 20 m chỉ phản ánh bất định không gian, không phản ánh biến thiên seed.

## A. Triển khai
* Dynamic CPAR được chèn giữa bước chuẩn hoá context của E2 và nhánh context (giữ nguyên) của E2. Điều kiện
  `u = [context x đã z-score | e1(top1) | e2(top2)]` → encoder (D+32 → 64 → 32, SiLU) → mod head `a(u)` (khởi tạo
  0) và gate `g(u) = σ(·)` (khởi tạo 0.5). `log w = 0.35·centre(g ⊙ tanh a) + 0.30·centre(g ⊙ P[c1,c2])`,
  `w = exp(log w)`; các cột confidence được bảo vệ giữ trọng số 1 (nhưng vẫn là đầu vào điều kiện).
* Ba biến thể chỉ khác nhau ở prior buffer đóng băng P (dùng lại ngân hàng tri thức Stage 07R, đã kiểm lại hash):
  E5-Dynamic (neutral), E6-Dynamic-Rule (rule), E6-Dynamic-LG (GPT). Loss, class weights, dữ liệu, sampler giống E2.
* Tham số: +9.076 (Toronto, 117.941 so với 108.865; +8,3 %) và +9.204 (Paris, 118.357 so với 109.153; +8,4 %);
  giống hệt nhau giữa ba biến thể. Trọng số khởi tạo chung == `initial.pth` của E2 lịch sử cho cả 18 mô hình; E5 lúc
  khởi tạo tái tạo chính xác E2 (max |Δ logit| = 0). Gate 0.5 làm cường độ prior ban đầu bằng một nửa CPAR tĩnh
  (tỷ lệ đo được 0,50 cho Rule và GPT trên cả hai dataset).
* Kiểm chứng: 158 kiểm tra kiến trúc, 166/166 test (26 test mới của Stage 07B), GPU smoke 6/6, resume checkpoint
  OK, dry-run đường code phân tích trên checkpoint smoke trước khi đóng băng OK (không dùng cho bất kỳ lựa chọn nào).

## B. Danh mục
18/18 run chính hoàn tất (3 biến thể × 2 dataset × seed 42/123/2027), controller chạy tách rời trong tmux
`<TMUX_SESSION>` (S00–S14 đều OK). Đầu ra: 20 bảng (CSV/MD/TeX + xlsx), 13 hình (PNG 300 dpi + PDF),
9 báo cáo chuyên đề, COMPARISONS.json, STAGE07B_SUMMARY.json, EXPERIMENT_REGISTRY.json, các mục mới trong notebook
03/04 (bản cũ lưu ở `notebooks/archive/*_pre_stage07b.ipynb`).

## C. So sánh validation khớp điều kiện — Bảng A (checkpoint tốt nhất ≤ 50 epoch; mean ± SD trên 3 seed)

| Phương pháp | Toronto mIoU | Toronto OA | Paris mIoU | Paris OA |
|---|---|---|---|---|
| E0 (backbone đóng băng) | 76,66 | 93,77 | 90,54 | 98,83 |
| E1 | 77,28 | 90,47 | 91,33 | 98,86 |
| E2 (được chọn) | 77,88 ± 0,03 | 93,31 | 91,29 ± 0,12 | 98,86 |
| E3-CPAR (tĩnh, neutral) | 77,85 ± 0,01 | 93,24 | 91,34 ± 0,03 | 98,87 |
| E4-Rule (tĩnh) | 77,85 ± 0,01 | 93,15 | 91,32 ± 0,00 | 98,86 |
| E4-LG (tĩnh) | 77,88 ± 0,04 | 93,26 | 91,37 ± 0,13 | 98,86 |
| **E5-Dynamic** | 77,85 ± 0,02 | 93,23 | 91,28 ± 0,06 | 98,86 |
| **E6-Dynamic-Rule** | 77,91 ± 0,04 | 93,41 | 91,30 ± 0,06 | 98,86 |
| **E6-Dynamic-LG** | 77,85 ± 0,02 | 93,26 | 91,30 ± 0,04 | 98,86 |

Δ mIoU so với E2 (pp): Toronto E5 −0,04, E6-Rule +0,02, E6-LG −0,03; Paris E5 −0,01, E6-Rule +0,01, E6-LG +0,01.
Bảng B (adaptive, best.pth) trùng hoàn toàn Bảng A cho cả 18 run (không có best epoch nào sau 50).

## D. Huấn luyện adaptive
17/18 run dừng sớm ở epoch 50 (25.000 update); Paris E6-Dynamic-Rule seed 2027 chạy tới epoch 61 (30.500 update,
best epoch 50). 0 run chạm epoch 100, 0 lần mở rộng quá 100 → Bảng A ≡ Bảng B. Best epoch nằm trong 1–50 (vài run rất
sớm: 1, 3, 3, 4), tức mIoU validation gần như phẳng sau vài epoch. Mỗi run ≈ 4,6 phút (tổng ≈ 1,6 giờ GPU). LR cuối
8,6e-4 (7,96e-4 cho run 61 epoch); cosine horizon 200, không reset LR. Lưu ý: checkpoint best theo mọi cải thiện
ngặt, còn bộ đếm early stopping chỉ reset khi tăng ≥ 0,001 (controller lịch sử), nên best epoch muộn (vd 45) vẫn có
thể dừng ở 50.

## E. Các so sánh khoa học (Bảng A, ghép cặp theo seed; mean pp, W/T/L với tie 0,05 pp, CI bootstrap khối 95 %)

| So sánh | Toronto | Paris |
|---|---|---|
| A: E5-Dyn − E2 | −0,036, 0/2/1, [−0,104, +0,015] | −0,011, 1/1/1, [−0,133, +0,119] |
| B: E5-Dyn − E3-CPAR | −0,006, 0/3/0 | −0,063, 0/1/2 |
| B: E6-Dyn-Rule − E4-Rule | +0,060, 1/2/0 | −0,025, 0/2/1 |
| B: E6-Dyn-LG − E4-LG | −0,025, 0/3/0 | −0,073, 0/2/1 |
| C: E6-Dyn-Rule − E5-Dyn | +0,060, 1/2/0, [+0,017, +0,108] | +0,019, 0/3/0 |
| D: E6-Dyn-LG − E5-Dyn | +0,007, 0/3/0 | +0,019, 2/0/1 |
| **E: E6-Dyn-LG − E6-Dyn-Rule (chính)** | **−0,053**, 0/2/1, [−0,116, +0,020] | **+0,001**, 1/1/1, [−0,143, +0,150] |

Không biến thể nào đạt mức "có ý nghĩa" so với E2 (≥ +0,50 pp, OA ≥ −0,20 pp, ≥ 2/3 seed dương, không lớp nào
< −1 pp) trên bất kỳ dataset nào; LG không "promising" trên dataset nào (cần ≥ +0,10 pp so với cả Dyn và Dyn-Rule).
Prior ngôn ngữ (GPT) không cho lợi thế so với prior luật xác định; trên Toronto prior luật còn nhỉnh hơn một chút.
Chênh lệch Dynamic so với tĩnh ≤ 0,07 pp về độ lớn và không tách được tác động thích nghi theo mẫu khỏi ≈ 9k tham
số thêm.

## F. Phân tích lỗi
* Số điểm thô được sửa ròng (trung bình seed): Toronto E2 −18.320, E5 −21.586, E6-Rule −14.366, E6-LG −20.510;
  Paris E2 +4.306, E5 +3.438, E6-Rule +4.328, E6-LG +4.004. Trên Toronto, việc switch vẫn gây hại ròng ở mọi phương
  pháp; E6-Rule ít switch có hại nhất (56.137 so với 61.832 của E2) nhưng không chuyển thành mIoU tăng có ý nghĩa.
* Toronto mIoU 7 lớp (bỏ Road_marking): E2 87,39, E5 87,35, E6-Rule 87,43, E6-LG 87,37. IoU Road_marking ≈ 11,2–11,3 %
  ở mọi biến thể Dynamic (E2 11,33); không biến thể nào thay đổi nhầm lẫn Road/Road_marking.
* Điểm vận hành phụ (Toronto 2 %/0,30, Paris 2 %/0,75): các biến thể Dynamic nằm trong ±0,03 pp mIoU so với E2.
* ΔIoU theo lớp xấu nhất (trung bình) so với E2: −0,12 đến −0,33 pp (trong giới hạn 1 pp).

## G. Hành vi Dynamic (mô tả; không phải bằng chứng nhân quả)
* Gate dịch từ 0,5 lên trung bình 0,75–0,96; 27–81 % giá trị gate bão hoà (< 0,05 hoặc > 0,95), chủ yếu về 1.
* Thích nghi theo mẫu có thật nhưng thứ yếu: 19–44 % phương sai log-weight nằm trong cùng cặp ứng viên; SD trong
  cặp 0,08–0,16 so với SD giữa các cặp 0,15–0,26.
* Thành phần học được lấn át thành phần prior hiệu dụng (|learned| ≈ 0,16–0,26 so với |prior| ≈ 0,06–0,10 trong log w).
* Gate và biên bất định (margin Top-1/Top-2): Spearman ρ −0,19 đến −0,44 (gate lớn hơn khi margin nhỏ). Gate trung
  bình gần như bằng nhau giữa voxel E2 đúng và sai (vd 0,90 so với 0,89) — gate không tách riêng được lỗi của E2.
* Can thiệp chỉ ở inference trên E6-Dyn-LG: Toronto neutral +0,05, rule +0,08 pp (nhưng OA −0,23 pp và mất ≈ 9k điểm
  sửa ròng), GPT xáo trộn −0,04, GPT chỉnh độ lớn theo rule +0,003, gate=0,5 −0,03, gate=1 −0,08 pp; Paris neutral
  −0,12, rule −0,05, GPT xáo trộn −0,17, gate=0,5 −0,08, gate=1 −0,04 pp. Mô hình đã train phụ thuộc vào prior mà nó
  được train cùng (Paris), nhưng train với prior GPT không tốt hơn train với prior rule hay neutral (mục E).

## H. Hiệu năng tính toán (RTX 3090, dùng chung)
Head refinement (cache) trên toàn bộ validation: Toronto 0,081 s (E2) → 0,095 s (+17 %); Paris 0,199 s → 0,234 s
(+18 %); ≈ 19,6–19,8 triệu voxel/s. Inference end-to-end bị chi phối bởi trích đặc trưng backbone (≈ 40 s Toronto,
≈ 76 s Paris) nên phụ phí < 0,1 %. Train 5,4–5,5 s/epoch so với 4,6 (E2); VRAM đỉnh +0,17 GB. Prior buffer 2,5 KB
(Toronto) / 3,2 KB (Paris); inference offline không cần OpenAI SDK, key hay mạng (kiểm tra đạt).

## I. Tài chính
Tổng chi lịch sử USD 0,9196; chi thêm trong Stage 07B **USD 0,00** (không request, không đọc key); reservation còn
treo 0,00; ngân sách ứng dụng an toàn còn lại **USD 3,3804** (theo ledger phía ứng dụng, không phải số dư đã xác minh
với nhà cung cấp). Hash file ledger không đổi (S14).

## J. Hạn chế
Chỉ validation; 3 seed; ngưỡng thực dụng, không kiểm định ý nghĩa; bootstrap chỉ phản ánh biến thiên không gian;
nhiều checkpoint tốt nhất đến từ epoch rất sớm nên nhiễu chọn checkpoint cùng bậc với chênh lệch giữa các phương
pháp; Dynamic so với tĩnh lẫn lộn giữa thích nghi theo mẫu và dung lượng thêm; thống kê gate mang tính mô tả và chỉ
dùng ground truth cho chẩn đoán cục bộ; can thiệp chỉ ở inference; ngân hàng GPT và rule là tri thức chung về cặp
lớp từ Stage 07R (không sinh tri thức mới); thay đổi sau khi hoàn tất chỉ giới hạn ở trình bày báo cáo (tiêu đề
bảng, bố cục hình, một ghi chú giải thích) — không đổi phân tích, ngưỡng hay quyết định.

## K. Khuyến nghị
Giữ **E2**. Theo luật đã đóng băng, hướng điều biến bằng prior ngữ nghĩa theo cặp lớp — cả tĩnh (Stage 07R) lẫn
thích nghi theo mẫu (Stage 07B), với prior neutral, rule hay GPT — không cho cải thiện có ý nghĩa và không cho lợi
thế của LLM; không khuyến nghị tiếp tục hướng này. Stage 08 không được chạy.
Phương án thay thế (chỉ là khuyến nghị, **chưa triển khai**, cần chủ nghiên cứu cho phép): nhắm vào lỗi đo được lớn
nhất — switch gây hại ròng trên Toronto-3D (E2 −18.320 điểm thô ròng) — bằng chính sách chấp nhận switch có nhận
biết lỗi (vd ngưỡng switch hoặc cơ chế bỏ phiếu trắng theo từng cặp ứng viên, hiệu chỉnh trên dự đoán cross-fit
E2 sẵn có), đánh giá với cùng kỷ luật giao thức đóng băng.

## L. Trạng thái thực thi
`STAGE07B_COMPLETED_NO_IMPROVEMENT`. S00–S14 OK; 18/18 run; toàn vẹn không đổi (checkpoint lịch sử, file, Knowledge
Bank, ledger); không còn tiến trình controller nào chạy; phiên tmux để ở shell rảnh. Code và giao thức đóng băng đã
commit cục bộ (nhánh research/ugl-net-stage05, chưa push); checkpoint và mảng mức mẫu vẫn riêng tư trên HDD máy chủ.
