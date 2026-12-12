# Báo cáo tổng kết Previous Work: Baseline đã kiểm chứng và phân tích mơ hồ ngữ nghĩa cho hướng suy luận dẫn dắt bởi bất định

*Ngày: 2026-12-12. Thư mục gốc trên server: `<REMOTE_PROJECT_ROOT>`; bản cục bộ: `<LOCAL_PROJECT_ROOT>`.
Notebook chính: `notebooks/02_Previous_Work_Results.ipynb` (đã chạy xong). Báo cáo chi tiết (tiếng Anh): `results/EXPERIMENT_VERIFICATION_REPORT.md`,
`results/BASELINE_ARCHITECTURE_REVIEW.md`, `results/UNCERTAINTY_ANALYSIS_REPORT.md`, internal planning notes (not published), `results/PREVIOUS_WORK_FINAL_REPORT_EN.md`.*

**Quy ước đọc:**

* *Validation* là các cửa sổ validation cục bộ, tách biệt không gian. Đây là tập dùng để chọn mô hình và cho mọi quyết định nghiên cứu.
* *Held-out* là Toronto-3D L002 và Paris-Lille-3D Lille2. Đây là đánh giá cục bộ, chỉ để báo cáo: **không phải điểm benchmark chính thức** và không dùng cho bất kỳ quyết định nào.
* Mọi chỉ số tính ở độ phân giải điểm gốc (full resolution), trừ khi ghi khác.
* Chỉ có một seed (42), nên không khẳng định ý nghĩa thống kê.
* Kết quả oracle là **THEORETICAL UPPER BOUND — NOT ACTUAL LLM PERFORMANCE**.

## 1. Thiết lập thí nghiệm và giao thức
* **Mô hình:** bốn mô hình tái hiện gần đúng (approximate re-implementation) bằng PyTorch thuần, huấn luyện từ đầu:
  * RandLA-Net, 4,98 M tham số;
  * PointNet++ MSG, 1,88 M;
  * DGCNN, 0,98 M;
  * KPConv rigid, 18,34 M.
* **Dữ liệu:**
  * Toronto-3D: 8 lớp; train pool L001/L003/L004; held-out L002.
  * Paris-Lille-3D coarse: 9 lớp; train pool Lille1_1/Lille1_2/Paris; held-out Lille2. Tập test chính thức không có nhãn và không được đánh giá.
* **Giao thức đóng băng**, giống nhau cho cả 8 run:
  * Đầu vào và dữ liệu: chỉ XYZ, voxel 0,06 m.
  * Tập validation: cửa sổ 15 % mỗi scene kèm vùng đệm 5 m.
  * Hàm mất mát: CE trọng số 1/√f, tính chỉ từ tập train.
  * Augmentation: xoay, co giãn, lật, nhiễu.
  * Lịch huấn luyện: 500 bước/epoch.
  * Early stopping: tối thiểu 50 / tối đa 100 epoch, patience 20.
  * Gia hạn: tới 200 epoch nếu epoch tốt nhất nằm trong 10 epoch cuối.
  * Độ chính xác số: bf16.
* **Phần cứng và phần mềm:** RTX 3090 dùng chung; PyTorch 2.4.1 + CUDA 12.1.
* **Kiểm chứng giao thức:**
  * Khoảng cách train–validation nhỏ nhất ≥ 5,00 m.
  * Trọng số lớp chỉ tính từ tập train.
  * Trần do voxel hóa: OA 0,996 / 0,999.

## 2. Kiểm chứng thí nghiệm
Cả 8 run đều **COMPLETED** và vượt qua mọi bước kiểm tra:

* Artifact đầy đủ; hash cấu hình khớp.
* Phát lại độc lập luật dừng (early stopping / gia hạn) cho đúng mọi epoch dừng.
* Checkpoint nạp ở chế độ strict, mọi tensor hữu hạn.
* Suy luận lại bằng `best.pth` tái tạo đúng điểm tốt nhất đã ghi (sai khác < 1e-9).
* Ma trận nhầm lẫn full-resolution tính lại độc lập (code riêng và scikit-learn) **trùng khớp hoàn toàn** với file đã lưu.
* Logits FP16 khớp argmax trên ≥ 99,99 % điểm.

| Run | Epochs | Best epoch | Best val mIoU (voxel) | Val mIoU (full) | Thời gian train | Lý do dừng |
|---|---|---|---|---|---|---|
| Toronto3D/RandLANet | 60 | 40 | 0,7370 | 0,7501 | 2,17 h | early stop |
| Toronto3D/PointNet2_MSG | 80 | 60 | 0,7410 | 0,7621 | 1,20 h | early stop |
| Toronto3D/DGCNN | 117 | 115 | 0,7432 | 0,7554 | 2,68 h | gia hạn rồi early stop |
| Toronto3D/KPConv | 66 | 46 | 0,7159 | 0,7292 | 1,66 h | early stop |
| ParisLille3D/RandLANet | 93 | 73 | 0,8380 | 0,8567 | 3,72 h | early stop |
| ParisLille3D/PointNet2_MSG | 100 | 82 | 0,8837 | 0,8990 | 1,75 h | max epoch |
| ParisLille3D/DGCNN | 100 | 100 | 0,7824 | 0,7915 | 2,56 h | max epoch (có thể chưa hội tụ hẳn) |
| ParisLille3D/KPConv | 65 | 45 | 0,8001 | 0,8229 | 1,49 h | early stop |

**Giải thích giá trị oracle mapping 1,000/0,991 và 1,000/0,998:**

* RandLA-Net và KPConv dự đoán mọi điểm trong patch (N = M), nên oracle mapping đạt 1,000.
* PointNet++ và DGCNN chỉ dự đoán 4.096/16.384 điểm của block; phần còn lại được lan truyền theo láng giềng gần nhất.
* Trên toàn bộ validation, điều này giới hạn full-res mIoU của hai mô hình này ở 0,955 (Toronto-3D) / 0,981 (Paris-Lille-3D).

Đây là đặc tính của giao thức, không phải lỗi.

**Đánh giá kiến trúc** (`BASELINE_ARCHITECTURE_REVIEW.md`):

* RandLA-Net, PointNet++ MSG và DGCNN: **ACCEPTABLE_APPROXIMATE_REIMPLEMENTATION**.
* KPConv: **ACCEPTABLE_WITH_LIMITATIONS**:
  * cap 40 láng giềng cắt 10–23 % lân cận ở tầng sâu;
  * patch dạng k-NN thay vì hình cầu;
  * quá trình huấn luyện dao động mạnh.

## 3. Kết quả định lượng
### 3.1 Validation (bảng T05)
| Dataset | Model | OA | mIoU | mAcc | F1 |
|---|---|---|---|---|---|
| Toronto-3D | RandLA-Net | 0,950 | 0,750 | 0,806 | 0,801 |
| Toronto-3D | PointNet++ MSG | 0,935 | **0,762** | 0,831 | 0,820 |
| Toronto-3D | DGCNN | 0,948 | 0,755 | 0,814 | 0,808 |
| Toronto-3D | KPConv | 0,945 | 0,729 | 0,782 | 0,790 |
| Paris-Lille-3D | RandLA-Net | 0,986 | 0,857 | 0,927 | 0,918 |
| Paris-Lille-3D | PointNet++ MSG | 0,986 | **0,899** | 0,942 | 0,944 |
| Paris-Lille-3D | DGCNN | 0,979 | 0,792 | 0,897 | 0,874 |
| Paris-Lille-3D | KPConv | 0,966 | 0,823 | 0,903 | 0,899 |

### 3.2 Held-out, chỉ để báo cáo (bảng T06)
| Dataset | DGCNN | RandLA-Net | KPConv | PointNet++ MSG |
|---|---|---|---|---|
| Toronto-3D L002 (mIoU) | 0,693 | 0,684 | 0,674 | 0,670 |
| Paris-Lille-3D Lille2 (mIoU) | 0,715 | 0,735 | 0,705 | **0,785** |

* Thứ hạng trên Toronto-3D đảo so với validation. Điều này cho thấy khoảng cách 3,3 pp giữa các mô hình trên Toronto-3D không đủ tin cậy với một seed.
* Từ validation sang held-out, mIoU giảm 5,5–9 pp (Toronto-3D) và 7–12 pp (Paris-Lille-3D).

### 3.3 Theo lớp
* **Toronto-3D:**
  * Road_marking gần như không học được từ XYZ: IoU validation 0,00–0,05, IoU train ≤ 0,17. Vạch sơn chỉ khác mặt đường ở cường độ phản xạ / màu.
  * Road ↔ Road_marking chiếm 59–64 % tổng số lỗi.
  * Fence là lớp khó tiếp theo (0,51–0,63).
* **Paris-Lille-3D:**
  * Các lớp khó nhất: Bollard (0,58–0,72), Barrier (0,63–0,77), Trash can (0,52–0,87).
  * Các cặp nhầm chính: Barrier ↔ Building, Barrier ↔ Natural, Building ↔ Ground, Building ↔ Natural.

## 4. Mơ hồ Top-k, bất định và hiệu chỉnh xác suất
* **Top-k:**
  * Top-2 accuracy ≥ 0,989 ở mọi run.
  * Khi top-1 sai, lớp đúng đứng hạng 2 ở 86–91 % trường hợp (Toronto-3D) và 66–87 % (Paris-Lille-3D).
  * Lớp đúng nằm trong top-3 ở 95–97 % và 88–97 % trường hợp.
  * Vật thể nhỏ khó khôi phục: chỉ 17–37 % lỗi Bollard và 21–48 % lỗi Pedestrian có lớp đúng trong top-2.
* **Phát hiện lỗi bằng bất định:**
  * AUROC 0,77–0,85 trên Toronto-3D và 0,96–0,98 trên Paris-Lille-3D.
  * Ba thước đo confidence / margin / entropy chênh nhau ≤ 0,013, nên chọn **top-2 margin** làm tín hiệu kích hoạt mặc định.
  * 12–61 % lỗi có độ tin cậy p ≥ 0,9; không cơ chế dựa trên bất định nào chạm tới được các lỗi này.
* **Hiệu chỉnh xác suất (calibration):**
  * Các mô hình trên Paris-Lille-3D và KPConv trên Toronto-3D đã hiệu chỉnh tốt (ECE ≤ 0,01).
  * RandLA-Net, PointNet++ và DGCNN trên Toronto-3D **thiếu tự tin** (ECE ≈ 0,07).
  * Temperature T ≈ 0,7, khớp trên nửa đầu và đánh giá trên nửa sau tách biệt không gian của validation, đưa ECE về ≈ 0,03.
* **Ngân sách chọn điểm:** tỷ lệ lỗi bắt được bởi các điểm bất định nhất (chọn ngẫu nhiên chỉ bắt được 5 % / 10 %):

  | Ngân sách | Paris-Lille-3D | Toronto-3D |
  |---|---|---|
  | 5 % | 65–86 % | 24–31 % |
  | 10 % | 86–97 % | 37–49 % |

## 5. Oracle refinement — THEORETICAL UPPER BOUND, NOT ACTUAL LLM PERFORMANCE
* **Top-2 chọn lọc, ngân sách margin 10 %:**

  | Dataset | ΔmIoU | ΔOA | ΔmIoU nếu loại Road_marking |
  |---|---|---|---|
  | Toronto-3D | +7,4…+8,7 pp | +1,5…+3,0 pp | +3,3…+7,4 pp |
  | Paris-Lille-3D | +6,3…+13,1 pp | +1,1…+1,9 pp | — |
  | Chọn ngẫu nhiên 10 % | +0,6…+2,1 pp | — | — |

* **Top-3 chọn lọc, 10 %:** +8,1…+10,2 pp (Toronto-3D) và +8,3…+17,0 pp (Paris-Lille-3D).
* **Oracle toàn cục:** +20,5…+22,2 pp trên Toronto-3D, phần lớn nhờ Road_marking; +6,5…+13,6 pp trên Paris-Lille-3D.
* **Mô phỏng bộ suy luận không hoàn hảo (giả định):**
  * Chỉ có lợi khi tỷ lệ chọn đúng s vượt ≈ 0,55–0,7 (Toronto-3D) và ≈ 0,85–0,95 (Paris-Lille-3D).
  * Áp dụng toàn cục gây hại ngay cả khi s = 0,9.

## 6. Phân tích cấu trúc và không gian của lỗi
* **Gom cụm:** lỗi tập trung theo không gian, mạnh hơn ngẫu nhiên 13–39 lần; vùng bất định tập trung 8–9 lần.
* **Biên lớp:** 2,3–4,6 % voxel nằm trên biên lớp nhưng chứa 10–37 % số lỗi.
* **Mật độ và độ cao:** vùng thưa nhất có tỷ lệ lỗi gấp 2–5 lần vùng dày nhất; dải cao 0,3–3 m (xe, hàng rào, đồ đường phố) khó nhất.
* **Descriptor hình học:**
  * Các descriptor không dùng nhãn (verticality, l3, độ cao tương đối) chỉ tách các cặp nhầm ở mức vừa phải (AUC 0,59–0,77), thường thấp hơn chính xác suất của mô hình (0,80–0,94 trên Paris-Lille-3D).
  * Ngoại lệ: Road/Car (verticality 0,90).
  * Road/Road_marking không tách được bằng hình học.
* **Suy luận theo vùng:**
  * Gom vùng bất định giảm số yêu cầu suy luận 10–107 lần.
  * Nhưng gán **một** nhãn cho cả vùng chỉ giữ 44–64 % lợi ích oracle trên Toronto-3D và **gây hại** cho 3/4 mô hình trên Paris-Lille-3D.
  * Vì vậy vùng nên là đơn vị ngữ cảnh / gom yêu cầu; quyết định nên ở mức tiểu vùng hoặc điểm.

## 7. Hiệu năng tính toán
| Mô hình | Thời gian train | GPU đỉnh | Thông lượng forward |
|---|---|---|---|
| PointNet++ MSG | 1,2–1,8 h | 1,5 GB | 0,96 M điểm/s |
| DGCNN | 2,6–2,7 h | 5,4 GB | 0,72 M điểm/s (chậm nhất) |
| KPConv | 1,5–1,7 h | 3,7–5,9 GB | 1,5–2,0 M điểm/s |
| RandLA-Net | 2,2–3,7 h | 4,9 GB | 4,4 M điểm/s (nhanh nhất) |

* KPConv lớn nhất (checkpoint 147 MB).
* Suy luận toàn bộ validation mất 2–13 s.

## 8. Kết luận và hướng đi
* **Structural Branch (tạm thời):** đề xuất **PointNet++ MSG**. Mô hình này dẫn đầu về:
  * mIoU validation;
  * IoU vật thể nhỏ;
  * độ phủ top-2/top-3 của lỗi (chỉ 3 % lỗi nằm ngoài top-3);
  * AUROC trên Toronto-3D;
  * chi phí huấn luyện.

  Điều kiện: phải bổ sung suy luận phủ nhiều lượt (multi-pass) để mọi điểm có phân phối gốc. **RandLA-Net** là phương án dự phòng có khả năng mở rộng tốt.
* **Đánh giá khả thi:** **PROMISING_BUT_REQUIRES_FURTHER_EVIDENCE**.
  * Mơ hồ là có thật, chủ yếu là lựa chọn nhị phân, và trên Paris-Lille-3D được bất định khoanh vùng hiệu quả.
  * Tuy nhiên, mơ hồ chính của Toronto-3D không khôi phục được từ hình học, và bộ suy luận phải rất chính xác.
  * Chưa có bằng chứng LLM vượt các bộ tinh chỉnh không dùng LLM.
* **Giai đoạn tiếp theo:**
  * Xây benchmark "phân định top-2 chọn lọc" với các baseline mạnh không dùng LLM: ngưỡng + temperature, luật hình học, làm trơn CRF/k-NN, head tinh chỉnh nhỏ học được. So sánh ở cùng ngân sách.
  * Sau đó mới thử nghiệm suy luận có giới hạn, đo độ chính xác theo từng cặp lớp so với đường hòa vốn.
  * Chi tiết: internal planning notes (not published).

## 9. Hạn chế khoa học
* Chỉ một seed.
* Mô hình là tái hiện gần đúng, chỉ dùng XYZ, nên không so sánh ngang hàng với kết quả công bố có RGB / cường độ.
* Validation và held-out là tập cục bộ, không phải test server chính thức.
* Suy luận chỉ một lượt phủ; pipeline dense bị giới hạn bởi bước lan truyền.
* DGCNN trên Paris-Lille-3D có thể chưa huấn luyện đủ; KPConv dao động mạnh.
* Mức tiếp xúc dữ liệu giữa các mô hình chênh khoảng 4 lần.
* Oracle là cận trên lý tưởng; mô phỏng dựa trên tỷ lệ thành công giả định.

## 10. Hình và bảng quan trọng
* **Bảng:** `results/tables/T01–T19` (CSV/MD/TeX), workbook `results/Previous_Work_Results.xlsx`.
* **Hình:** `results/figures/` (PNG 300 DPI + PDF), danh mục trong `FIGURE_MANIFEST.json`.
  * B1: hiệu năng validation.
  * D1: ma trận nhầm lẫn.
  * E2: phục hồi top-k có điều kiện.
  * E4: reliability diagram.
  * F1: tỷ lệ bắt lỗi.
  * F3: oracle theo ngân sách.
  * F6: mô phỏng tỷ lệ thành công.
  * G3: lỗi theo cấu trúc.
  * H2: độ chính xác – hiệu năng.
