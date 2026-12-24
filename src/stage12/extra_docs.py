"""Supervisor response, paper advice and FINAL_VERIFICATION.md. Numbers and verdicts come from the tables at build time."""
from __future__ import annotations

import shutil

from src.stage12.common import RES
from src.stage12.tables import md_table


def block(n, title, done, result, evidence, concl, limits, paper):
    return [f"## {n}. {title}", "", f"- **Trạng thái:** {done}", f"- **Kết quả thực tế:** {result}", f"- **Bằng chứng:** {evidence}",
            f"- **Kết luận khoa học:** {concl}", f"- **Hạn chế còn lại:** {limits}", f"- **Đề xuất đưa vào paper:** {paper}", ""]


def supervisor(S, T, st):
    from src.stage12.report import DSL, VI, answers
    a = {q[0].split(".")[0]: q[3] for q in answers(S, T)}
    full = len(a) >= 15
    A = lambda k: a.get(str(k), "Chưa đủ kết quả.")  # noqa: E731
    V = {(r["hypothesis"], r["dataset"]): r["verdict"] for r in T["hyp"] if r["split"] == "held-out"}
    v = lambda h: "; ".join(f"{d}: {VI[V.get((h, d), 'PENDING')]}" for d in DSL)  # noqa: E731
    ok = "Đã hoàn thành" if full else "Chưa hoàn thành (còn job chưa xong)"
    llm = [V.get((h, d), "PENDING") for h in ("H3", "H4") for d in DSL]
    llmc = ("Chưa đủ kết quả." if "PENDING" in llm else "Cả hai đối chứng đều ủng hộ đóng góp riêng của prior LLM." if all(x == "SUPPORTED" for x in llm)
            else "Các đối chứng không chứng minh được đóng góp độc lập, nhất quán của prior LLM. Không nên khẳng định LLM làm tăng độ chính xác.")
    L = ["# Phản hồi góp ý của giảng viên - Stage 12", "", f"Trạng thái: {st['status']}. Số liệu chính là held-out, trung bình ba seed; ký hiệu ± là SD mẫu. "
         "Quy tắc kết luận được đặt trước khi huấn luyện (EXPERIMENT_PLAN.md).", ""]
    L += block(1, "Tính mới của LG-CPAR", "Hoàn thành phần thực nghiệm; phần so sánh với công trình liên quan chưa làm trong Stage 12", A(14),
               "tables/HYPOTHESES.csv, ABLATION_RESULTS.csv", "Ablation cho biết thành phần nào có tác dụng, không chứng minh tính mới. Điểm khác biệt có thể mô tả: "
               "tinh chỉnh chọn lọc Top-1/Top-2 sau một backbone đóng băng, với trọng số ngữ cảnh theo cặp lớp và prior LLM chỉ sinh một lần (không gọi LLM khi suy luận).",
               "Chưa rà soát tài liệu liên quan có hệ thống để khẳng định 'đầu tiên'.", "Mô tả khác biệt về cơ chế; tránh từ 'first' và 'novel' nếu chưa có trích dẫn đối chiếu.")
    L += block(2, "Component-wise ablation", ok, A(1) + " " + A(2) + " " + A(3) + " " + A(4), "ABLATION_RESULTS.csv, ABLATION_PER_SEED.csv, figures/Fig12_01_*",
               f"H1 (tinh chỉnh theo ngữ cảnh so với backbone): {v('H1')}. H2 (điều biến theo cặp lớp): {v('H2')}.", "Ba seed nên khoảng tin cậy rộng.", "Bảng ablation held-out trong bài chính.")
    L += block(3, "Đóng góp độc lập của LLM", ok, A(5) + " " + A(6), "LLM_CONTRIBUTION_ANALYSIS.md, tables/RETRAINING_NOISE.csv", llmc,
               "Chỉ một hoán vị xáo trộn, một prior bank, một mức gamma khi so sánh chính.", "Trình bày prior LLM như một lựa chọn thiết kế được kiểm chứng bằng đối chứng, kèm kết quả đối chứng.")
    L += block(4, "Top-2 Coverage", ok, A(8), "TOP2_REFINEMENT_METRICS.csv, CLASSWISE_ANALYSIS.csv", "Độ phủ toàn cục cao không có nghĩa là mọi lỗi sửa được: phải xem độ phủ trên các điểm sai.",
               "Độ phủ phụ thuộc backbone.", "Nêu cả độ phủ toàn cục và độ phủ trên điểm sai.")
    L += block(5, "Correction Rate", ok, A(9), "TOP2_REFINEMENT_METRICS.csv, PREDICTION_TRANSITIONS.csv", "Phần lớn lỗi của backbone vẫn còn sau tinh chỉnh." if full else "-", "Mẫu số là mọi lỗi của backbone, kể cả lỗi ngoài vùng gate.", "Báo cáo cùng Regression Rate, không báo riêng.")
    L += block(6, "Regression Rate", ok, A(10), "TOP2_REFINEMENT_METRICS.csv, figures/Fig12_06_*", f"H5 (gating giảm lỗi mới so với tinh chỉnh toàn bộ): {v('H5')}.",
               "Tỉ lệ nhỏ nhưng mẫu số rất lớn, nên phải kèm số điểm.", "Đưa corrected, introduced và net vào một bảng.")
    L += block(7, "Giới hạn của Top-2 refinement", ok, A(8), "TOP2_ORACLE_ANALYSIS.csv, figures/Fig12_07_*", "Lỗi có nhãn đúng ngoài Top-2 hoặc ngoài vùng gate không thể sửa bằng phương pháp này.",
               "Oracle dùng nhãn thật, chỉ là cận phân tích.", "Một câu về headroom trong phần thảo luận.")
    L += block(8, "Độ nhạy alpha, gamma, beta", ok, A(7), "SENSITIVITY_ALPHA/GAMMA/BETA.csv, figures/Fig12_02_*", f"H6: {v('H6')}. Giá trị mặc định không được chọn lại theo các đường cong này.",
               "Quét từng tham số một, không quét kết hợp.", "Hình beta trong bài chính; alpha và gamma ở phần phụ lục.")
    L += block(9, "Phân tích theo lớp", ok, A(11) + " " + A(12), "CLASSWISE_ANALYSIS.csv, figures/Fig12_03_*, Fig12_08_*", A(13), "Bảng có E1 chỉ dùng backbone seed 42.", "Biểu đồ ΔIoU cho một bộ dữ liệu, nêu cả lớp giảm.")
    L += block(10, "Confusion matrix", ok, "Ma trận của E0, E1, w/o LLM Prior, Full và ba ma trận hiệu, validation và held-out.", "figures/Fig12_04_*, Fig12_05_*, tables/confusion/*.csv",
               A(12), "Cộng ba head seed trên một backbone.", "Một hình ma trận hiệu Full − E0.")
    L += block(11, "Ví dụ point cloud định tính", "Đã hoàn thành" if any((RES / "qualitative").glob("*_regions.json")) else "Chưa hoàn thành",
               "Mỗi bộ dữ liệu bốn vùng: success, regression, ambiguous, failure; chọn bằng quy tắc cố định, không chọn bằng mắt.", "results/stage12/qualitative (riêng tư), LIMITATIONS_AND_FAILURE_CASES.md",
               "Có cả vùng LG-CPAR làm kết quả xấu đi.", "Ảnh chứa hình học của dataset nên không đưa lên GitHub; kiểm tra giấy phép trước khi in.", "Một success và một regression.")
    L += block(12, "Training configuration", "Đã hoàn thành", "Ghi từ config và checkpoint.", "TRAINING_CONFIGURATION.md, tables/HEAD_TRAINING_RUNS.csv", "Mọi biến thể dùng cùng dữ liệu, optimizer và luật dừng.",
               "Head tái sử dụng chạy với trần 50 epoch nhưng đã thoả luật dừng; một ngoại lệ được huấn luyện tiếp.", "Một đoạn thiết lập ngắn.")
    L += block(13, "Dataset split", "Đã hoàn thành", "Train, validation và held-out theo scene hoặc khối không gian.", "DATASET_SPLITS.md", "Chọn checkpoint chỉ bằng validation.",
               "Held-out đã được xem ở các stage trước; tập test chính thức của Paris-Lille-3D không có nhãn.", "Nêu rõ scene held-out.")
    L += block(14, "LLM prompt và relevance prior", "Đã hoàn thành", "Prompt, bank đầy đủ, chuẩn hoá và heatmap lấy từ hồ sơ lịch sử; không gọi API mới.", "LLM_PROMPT.md, LLM_PRIOR_BANK.json, prior_bank/",
               "Prior đối xứng theo cặp lớp, không phân biệt thứ tự Top-1/Top-2.", "Mục nào không xác minh được ghi UNVERIFIED.", "Trích nhiệm vụ và thang 0-4 trong bài; bank ở phụ lục.")
    (RES / "SUPERVISOR_FEEDBACK_RESPONSE.md").write_text("\n".join(L), encoding="utf-8")


def paper(T):
    from src.stage12.report import revision, t_hyp
    R = [{"Phát biểu": r["claim / phát biểu"].split(" / ")[1], **{k: r[k] for k in r if k in ("Toronto-3D", "Paris-Lille-3D")}, "Khuyến nghị": r["khuyến nghị"]} for r in revision(T)]
    sel = [("Bài chính", "Bảng ablation held-out: E0, Full và tám biến thể; mIoU, OA, ΔmIoU", "PAPER_READY_TABLES.tex (abl-*)", "0,35 trang"),
           ("Bài chính", "Bảng corrected / introduced / net, Correction Rate, Regression Rate, Top-2 Coverage (chỉ E0-Full, w/o LLM Prior, w/o Selective)", "PAPER_READY_TABLES.tex (ref-*)", "0,2 trang"),
           ("Bài chính", "Đường cong beta: mIoU, OA và hai tỉ lệ", "figures/Fig12_02_sensitivity_beta_validation", "0,25 trang"),
           ("Bài chính", "ΔIoU theo lớp hoặc ma trận hiệu Full − E0 (chọn một)", "figures/Fig12_03_class_delta_* hoặc Fig12_05_*", "0,25 trang"),
           ("Bài chính", "Một vùng success và một vùng regression", "qualitative/ (kiểm tra giấy phép)", "0,3 trang"),
           ("Bài chính", "Đoạn thiết lập: split, seed, optimizer, luật dừng, alpha, gamma, beta", "TRAINING_CONFIGURATION.md, DATASET_SPLITS.md", "0,15 trang"),
           ("Phụ lục", "Đường cong alpha và gamma, bảng từng seed, validation, cặp lớp, oracle", "SENSITIVITY_*.csv, ABLATION_PER_SEED.csv, TOP2_ORACLE_ANALYSIS.csv", "-"),
           ("Phụ lục", "Prompt đầy đủ, prior bank và heatmap", "LLM_PROMPT.md, LLM_PRIOR_BANK.json, prior_bank/", "-")]
    L = ["# Khuyến nghị sửa bài báo (6 trang IEEE conference)", "", "Diện tích là ước lượng để lập kế hoạch, chưa dàn trang thử.", "",
         md_table([{"Vị trí": a, "Nội dung": b, "Nguồn": c, "Diện tích (ước lượng)": d} for a, b, c, d in sel]), "",
         "## Phát biểu nào dùng được", "", md_table(R), "", "Số liệu đứng sau các kết luận (held-out):", "", md_table(t_hyp(T)), "",
         "## Cách viết", "", "- Báo cáo mIoU và OA cùng nhau; nếu OA giảm thì nói rõ trong phần kết quả, không để ở phụ lục.",
         "- Ghi 'ba seed, trung bình ± SD mẫu' ở mọi bảng. Không so SD của ba backbone với SD của ba head seed.",
         "- Phân biệt biến thể huấn luyện lại (A1-A4, A6-A8) với biến thể chỉ suy luận (A5, beta).",
         "- Gọi E1 là 'Context Refinement (Without LLM)'. Đối chứng chặt cho LLM là 'LG-CPAR w/o LLM Prior', không phải E1.",
         "- Nêu trong phần hạn chế: held-out đã được xem ở các stage trước; một scene held-out cho mỗi bộ dữ liệu.", "- Không gọi oracle là kết quả đạt được.", ""]
    (RES / "PAPER_REVISION_RECOMMENDATIONS.md").write_text("\n".join(L), encoding="utf-8")


def build(S, T, st):
    supervisor(S, T, st)
    paper(T)
    if (RES / "audits/VERIFICATION.md").exists():
        shutil.copy2(RES / "audits/VERIFICATION.md", RES / "FINAL_VERIFICATION.md")
