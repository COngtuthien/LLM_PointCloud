"""Vietnamese Stage 11F report (STAGE11F_FINAL_REPORT.md). Every number comes from results/stage11f/tables."""
from __future__ import annotations

from src.stage11f.common import RES

VI_TITLES = {
    "Key answers and final comparison": "Bảng so sánh cuối cùng",
    "Status and scope": "Trạng thái và phạm vi",
    "Table F01 - overall accuracy": "Bảng F01 - Độ chính xác tổng thể",
    "Single-pass vs multipass accuracy (matched)": "Độ chính xác single-pass so với multipass (ghép cặp)",
    "Refinement relative to the matching reference": "Mức cải thiện của refinement so với E0 cùng giao thức",
    "Table F03 - single-pass versus multipass (accuracy and runtime)": "Bảng F03 - Single-pass so với multipass",
    "Table F04 - Full Context versus Selective Context": "Bảng F04 - Full Context so với Selective Context",
    "Table F02 - computational efficiency (controlled)": "Bảng F02 - Hiệu năng tính toán (đo có kiểm soát)",
    "Runtime components, head-only, forward-only, fixed-input and cold runs":
        "Phân rã runtime, head-only, forward-only, đầu vào cố định và chạy nguội",
    "Verification": "Kiểm định",
    "Research questions (computed statements)": "Câu hỏi nghiên cứu (kết luận tính từ số liệu)",
}

INTRO = [
    "**Phạm vi.** Stage 11F không huấn luyện mô hình nào, không sửa checkpoint, không gọi LLM/API trả phí. "
    "Suy luận single-pass dùng đúng thủ tục coverage inference của baseline (Experiment.infer: khối 16.384 voxel, "
    "4.096 điểm ngẫu nhiên mỗi khối, lan truyền láng giềng gần nhất, trung bình các khối chồng lấn). Mọi logit, "
    "đặc trưng, ứng viên, độ bất định và context descriptor của các dòng single-pass được tính lại từ đầu ra "
    "single-pass; không dùng lại đặc trưng multipass.",
    "**Lưu ý dịch chuyển phân phối.** Các refinement head đều được huấn luyện trên đặc trưng multipass_r2. Áp dụng "
    "chúng lên đặc trưng single-pass là thí nghiệm chuyển giao chỉ-suy-luận (inference-only transfer) và có thể "
    "chịu dịch chuyển phân phối. Ngưỡng 0,5, gate 5 %, chuẩn hoá context, knowledge bank LLM và trọng số đều giữ "
    "nguyên; không có tham số nào được chỉnh trên held-out.",
    "**Hai họ giao thức được tách riêng:** (i) giao thức Stage 11 với backbone huấn luyện độc lập (seed 42/123/2027, "
    "seed head = seed backbone; E3-CPAR và LG-CPAR có cả 3 seed, E1 và E2 chỉ có seed 42 nên n = 1); (ii) giao thức "
    "lịch sử: backbone seed 42 cố định, head seed 42/123/2027.",
    "**Đo thời gian có kiểm soát:** checkpoint seed 42, RTX 3090; một phép đo chỉ hợp lệ khi `nvidia-smi pmon` không "
    "ghi nhận tiến trình nào khác dùng SM trong suốt phép đo; phép đo bị tranh chấp được loại (giữ trong lịch sử, "
    "bảng F05c) và đo lại sau. Không trộn với số đo Stage 11A (đợt đo riêng).",
    "**Trạng thái Stage 11 giữ nguyên:** STAGE11_PARTIAL_COMPLETE với 16 FAIL kiểm định đã được giải thích; kết quả "
    "Stage 00-11 không bị ghi lại.",
]


def write_vi(sec, vi_rq, S, rows, A, V, TT, F04):
    from src.stage11f.report import md_table
    L = ["# Stage 11F - Suy luận single-pass, tương đương Selective Context và benchmark hiệu năng có kiểm soát", "",
         f"**Trạng thái:** `{S['status']}` · job độ chính xác/kiểm định hoàn tất: "
         f"{'có' if S['accuracy_and_verification_jobs_complete'] else 'chưa'} · đơn vị đo thời gian hoàn tất: "
         f"{S['timing_units_completed']}/{S['timing_units_total']} (bị chặn/lỗi: {S['timing_units_blocked_or_failed']}) "
         f"· tạo lúc {S['generated']}", ""] + [x + "\n" for x in INTRO]
    L += ["## Kết luận chính", ""] + [f"- {x}" for x in TT.get("_key_vi", [])] + [""]
    L += ["## Trả lời các câu hỏi nghiên cứu", ""] + [f"- {x}" for x in vi_rq] + [""]
    for t, blocks in sec:
        if t in ("Status and scope", "Research questions (computed statements)"):
            continue
        L += [f"## {VI_TITLES.get(t, t)}", ""]
        for k, b in blocks:
            if k == "table":
                L += [md_table(b), ""]
            elif k == "fig":
                L += [f"![{b}](figures/{b}.png)", ""]
            elif k == "p":
                L += [b, ""]
    (RES / "STAGE11F_FINAL_REPORT.md").write_text("\n".join(L), encoding="utf-8")
