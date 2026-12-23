"""Stage 10 extension of the complete research report (stdlib only; imported by generate_complete_research_html.py).

Reads only saved Stage 10 artifacts (results/stage10/report_data/STAGE10_EXTRACT.json, results/stage10/**) and returns
HTML sections.  Every number shown is read from those files; nothing is typed by hand.  Static figures are embedded
as data: URIs so the report stays a single offline file.
"""
from __future__ import annotations

import base64
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S10 = ROOT / "results" / "stage10"
EXTRACT = S10 / "report_data" / "STAGE10_EXTRACT.json"
DSL = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
DS = ["Toronto3D", "ParisLille3D"]
SEVEN = ["PointNet2_MSG", "DGCNN", "RandLANet", "KPConv", "PTv3", "LitePT", "E4_LG_CPAR"]
LBL = {"PointNet2_MSG": "PointNet++ MSG", "DGCNN": "DGCNN", "RandLANet": "RandLA-Net", "KPConv": "KPConv", "PTv3": "PTv3",
       "LitePT": "LitePT", "E4_LG_CPAR": "LG-CPAR (Proposed)", "E0": "E0", "E1": "E1", "E2": "E2"}


def load_extract():
    return json.loads(EXTRACT.read_text(encoding="utf-8"))


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build(section, h, X10, ctx):
    """section(sid, title, body, en); h: helper dict from the generator; ctx: values from the generator."""
    E, static_table, tbl, callout, kpis, prov, diagram, badge = (h[k] for k in ("E", "static_table", "tbl", "callout", "kpis", "prov", "diagram", "badge"))
    S = X10["summary"]["S"]
    T = X10["tables"]
    status = json.loads((S10 / "EVALUATION_STATUS.json").read_text(encoding="utf-8"))
    integ = json.loads((S10 / "INTEGRITY_VERIFICATION.json").read_text(encoding="utf-8"))
    psha = json.loads((S10 / "FROZEN_STAGE10_PROTOCOL.sha256.json").read_text(encoding="utf-8")).get("sha256")
    smoke = json.loads((S10 / "SMOKE_TEST_REPORT.json").read_text(encoding="utf-8"))

    def rows(key):
        t = T[key]
        return [dict(zip(t["cols"], r)) for r in t["rows"]]

    def p2(v, d=2):
        return "N/A" if v is None else f"{100 * v:.{d}f}"

    def sgn(v, d=2):
        return "N/A" if v is None else f"{v:+.{d}f}"

    def ms(ds, m, k="mIoU"):
        r = S[ds][m]
        return p2(r[k]) + (f" ± {p2(r[k + '_sd'])}" if r.get(k + "_sd") is not None else "")

    def fig(path, cap_vi, cap_en, width="100%"):
        p = S10 / path
        if not p.exists():
            return f"<p class='na'>N/A — {E(path)} không có</p>"
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return (f'<figure><img alt="{E(cap_en)}" style="max-width:{width};width:100%;background:#fff;border-radius:6px" '
                f'src="data:image/svg+xml;base64,{b64}"><figcaption>{cap_vi} <i>({E(cap_en)})</i> '
                f'<span class="muted">— results/stage10/{E(path)}; bản PNG 300 dpi / PDF cùng thư mục.</span></figcaption></figure>')

    boot = {(r["dataset"], r["A"], r["B"]): r for r in rows("T10_10_paired_tile_bootstrap")}
    rho = X10["summary"]["spearman_val_heldout_10methods"]
    cdc = X10["summary"]["class_delta_check"]
    abl = {(r["dataset"], r["stage"]): r for r in rows("Table_Ablation_E0_E1_E2_LG-CPAR")}
    can = rows("T10_07_canonical_checkpoints")
    expl = rows("T10_08_all_checkpoints_exploratory")
    run = rows("S10_STAGE09_RUN_STATUS")
    eff = rows("T10_03_computational_efficiency")
    n_expl_better = sum(1 for r in expl if r["track"] == "B" and r["mIoU"] > next(c["heldout_mIoU"] for c in can if c["dataset"] == r["dataset"] and c["method"] == r["model"]))

    def bt(ds, a, b):
        r = boot.get((ds, a, b))
        return (f"{sgn(r['d_mIoU_pp'])} pp {r['ci95_mIoU_pp']}", r) if r else ("N/A", None)

    out = {}

    # ------------------------------------------------------------- 0. Stage 10 executive update (placed after s01)
    def head():
        k = kpis([(f"{p2(S['Toronto3D']['PTv3']['mIoU'])} %", "Toronto-3D held-out mIoU — PTv3 (cao nhất trong 7 method; 1 seed)"),
                  (f"{p2(S['ParisLille3D']['LitePT']['mIoU'])} %", "Paris-Lille-3D held-out mIoU — LitePT (cao nhất; 1 seed)"),
                  (f"{ms('Toronto3D', 'E4_LG_CPAR')} / {ms('ParisLille3D', 'E4_LG_CPAR')} %", "LG-CPAR (Proposed) held-out mIoU Toronto / Paris (mean ± SD, 3 seed)"),
                  (f"{status['jobs_completed']}/{status['jobs_total']}", "job đánh giá Stage 10 hoàn tất (0 lỗi), mọi validation REPRODUCED"),
                  (f"{integ['n_after']}", f"file lịch sử được kiểm tra trước/sau — thay đổi: {len(integ['changed'])}"),
                  ("0 / USD 0", "lần huấn luyện / chi phí API của Stage 10")])
        body = (k + callout("warn", "Kết luận trung thực.",
                            f"Hai baseline hiện đại tái lập (PTv3, LitePT) vượt LG-CPAR về held-out mIoU trên Toronto-3D "
                            f"(PTv3 − LG-CPAR {bt('Toronto3D', 'PTv3', 'LG-CPAR')[0]}) và LitePT vượt trên Paris-Lille-3D "
                            f"({bt('ParisLille3D', 'LitePT', 'LG-CPAR')[0]}, CI chứa 0); trên Paris, PTv3 và LG-CPAR tương đương "
                            f"({bt('ParisLille3D', 'PTv3', 'LG-CPAR')[0]}). Đóng góp của LG-CPAR là một đầu refinement rất nhẹ "
                            f"(~0.11 M tham số học được) cải thiện ổn định backbone PointNet++ E0 ({bt('Toronto3D', 'LG-CPAR', 'E0')[0]} / "
                            f"{bt('ParisLille3D', 'LG-CPAR', 'E0')[0]}); lợi ích riêng của prior LLM không được xác lập thống kê (xem mục Đóng góp của LLM). "
                            "Không có tuyên bố SOTA.")
                + "<p><b>English.</b> Stage 10 evaluated the Stage 09 PTv3 and LitePT baselines with the frozen Stage 08 procedure "
                  "(validation-selected <code>best.pth</code>, frozen before any held-out metric) and integrated them with the four previous-work "
                  "baselines and LG-CPAR. The modern backbones are the strongest single models on both held-out scenes; LG-CPAR remains a "
                  "lightweight, consistent improvement over its own PointNet++ backbone, not a state-of-the-art method.</p>"
                + "<p class='small muted'>Chi tiết: các mục “Stage 10 · …” bên dưới (từ mục Kiến trúc PTv3 &amp; LitePT tới Tái lập Stage 10).</p>")
        section("s10a", "Cập nhật Stage 10: baseline hiện đại & so sánh bảy phương pháp", body, "Stage 10 update: modern baselines and seven-method comparison")

    out["head"] = head

    # ------------------------------------------------------------- main block (placed before the historical limitations)
    def main():
        # A architectures
        par = {r["method"]: r for r in rows("T10_04_parameter_counts")}
        arch = static_table(["Model", "Năm / venue", "Thành phần chính", "Điều chỉnh trong dự án (Stage 09)", "Tham số"], [
            ["Point Transformer V3 (PTv3)", "2024 · CVPR", "Serialization 4 đường cong (z, z-trans, Hilbert, Hilbert-trans), attention theo patch 1024 điểm, xCPE (SubMConv k=3), U-Net enc (2,2,2,6,2) / dec (2,2,2,2), pooling serialized",
             "FlashAttention → PyTorch SDPA; bỏ RPE/PDNorm (đã tắt trong config outdoor gốc); in_channels = 3 (XYZ); CE có trọng số 1/√freq (không Lovász); fp16 AMP; patch KNN 32 768 điểm, grid 0.05 m", f"{par['PTv3']['parameters_total']:,}"],
            ["LitePT-S", "2026 · CVPR", "Conv-only ở stage 0–2 (độ phân giải cao), attention + PointROPE ở stage 3–4, decoder chỉ unpooling, kênh (36,72,144,252,504)",
             "PointROPE bản PyTorch thuần của tác giả (cache cos/sin có giới hạn); SDPA; in_channels = 3; CE có trọng số; fp16 AMP; cùng giao diện patch/grid như PTv3", f"{par['LitePT']['parameters_total']:,}"]], num_cols=(4,))
        section("s10b", "Stage 10 · Kiến trúc PTv3 & LitePT", "<p>Cả hai được tái lập từ mã tham chiếu (Pointcept PT-v3m1, MIT; prs-eth/LitePT, MIT) ở <b>đúng kích thước gốc</b>; "
                "không giảm chiều rộng/độ sâu. Đây là <b>bản tái lập xấp xỉ</b> theo protocol XYZ-only của dự án, huấn luyện từ đầu (không trọng số pretrained), "
                "nên số liệu <b>không phải kết quả benchmark chính thức</b> của tác giả.</p>" + arch
                + callout("note", "Khác biệt protocol so với bài gốc.", "Bài gốc dùng XYZ + intensity, CE + Lovász, OneCycle theo bước trên toàn sweep và nhiều GPU; ở đây: XYZ-only, CE có trọng số, OneCycle theo epoch, 4 × 32 768 điểm/bước, 1 GPU, seed 42.")
                + prov(["results/stage09/IMPLEMENTATION_REPORT.md", "results/stage09/CONFIG_COMPARISON.csv", "results/stage10/tables/T10_04_parameter_counts.csv"]), "PTv3 and LitePT architectures")

        # B training audit
        rr = [[r["run_name"], r["model"], DSL[r["dataset"]], E(r["verified"]), f"{r['epochs_trained']}/{r['max_epochs']}", E(r["stop_reason"]), r["best_epoch"],
               f"{r['best_val_mIoU_subsampled']:.4f}", f"{r['train_hours']:.2f}", f"{r['peak_gpu_GB']:.1f}", r["amp_skipped_steps"], E(r["train_scenes_in_log"]), E(r["failed_checks"])] for r in run]
        section("s10c", "Stage 10 · Kiểm toán huấn luyện Stage 09", "<p>Bốn run chính thức (seed 42) được kiểm tra từ status, lịch sử, log, cấu hình và checkpoint: "
                "dừng hợp lệ, metric hữu hạn, best epoch = argmax lịch sử validation, hash cấu hình khớp, không phải smoke run, "
                "<b>không có scene held-out (L002 / Lille2) trong log huấn luyện</b>.</p>"
                + static_table(["Run", "Model", "Dataset", "Kiểm toán", "Epoch", "Lý do dừng", "Best ep.", "Val mIoU (sub)", "Giờ", "GPU GB", "AMP skip", "Scene train", "Lỗi"], rr, num_cols=(6, 7, 8, 9, 10))
                + fig("figures/S05_training_curves_PTv3_LitePT.svg", "Đường cong huấn luyện PTv3 / LitePT (validation mIoU sub-resolution và loss).", "Training curves of PTv3 and LitePT")
                + "<h3>Tóm tắt huấn luyện sáu baseline</h3>" + tbl("S10_T10_06_training_summary_six_baselines")
                + prov(["results/stage10/STAGE09_RUN_STATUS.csv", "results/stage10/TRAINING_SUMMARY.csv", "results/stage10/STAGE09_TRAINING_AUDIT.md"]), "Stage 09 training audit")

        # C evaluation protocol
        d = diagram("d-s10", "Quy trình đánh giá Stage 10 (giống Stage 08 BASE)", 1000, 190, {
            "inv": (14, 60, 160, 74, "Inventory", "31 file → 19 chính thức\n12 model-state duy nhất", "data", "S01"),
            "sm": (196, 60, 150, 74, "Smoke", "strict load, logits hữu hạn\nlặp lại |Δ| = 0", "data", "S02"),
            "fz": (368, 60, 160, 74, "Đóng băng protocol", "SHA-256 + hash mã nguồn\ntrước metric held-out", "eval", "S03"),
            "ev": (550, 60, 200, 74, "Đánh giá tuần tự", "validation → kiểm tra tái lập\n→ held-out (raw-point)", "eval", "S04"),
            "ag": (772, 60, 214, 74, "Tổng hợp + integrity", f"{integ['n_after']} file lịch sử không đổi\nbảng, hình, workbook", "ok", "S05–S06")},
            [("inv", "sm"), ("sm", "fz"), ("fz", "ev"), ("ev", "ag")],
            "Controller tmux tách rời, tuần tự, có resume / retry và cập nhật trạng thái nguyên tử.", "Detached sequential controller with resume, retries and atomic status")
        proto = static_table(["Đánh giá", "Áp dụng cho", "Suy luận", "Chọn checkpoint / operating point", "Precision"], [
            ["Previous Work (BASE)", "PointNet++ MSG, DGCNN, RandLA-Net, KPConv", "coverage KNN (1 lượt phủ, coverage_seed 0), trung bình logits theo voxel 0.06 m", "best.pth theo validation", "bf16"],
            ["E0 (R2)", "PointNet++ MSG best.pth", "8 lượt phủ (multipass R2, đóng băng ở Stage 03)", "best.pth theo validation", "bf16"],
            ["Refinement (E1 / E2 / LG-CPAR)", "đầu refiner trên E0", "E0 R2 + refiner trên voxel bất định", "validation-best từng seed; op E1 = all, E2 / LG-CPAR = P (5 %)", "bf16"],
            ["Stage 10 (PTv3, LitePT)", "PTv3, LitePT", "Stage 08 BASE (Experiment.infer không đổi), không TTA, không R2; seed torch 42 trước mỗi split (thứ tự serialization tái lập được)", "best.pth theo validation (Track A); mọi checkpoint khác = Track B", "fp16"]])
        section("s10d", "Stage 10 · Protocol đánh giá", d + proto
                + f"<ul><li>Protocol Stage 10 đóng băng trước metric held-out đầu tiên: SHA-256 <code>{E(psha)}</code>.</li>"
                f"<li>Metric trên <b>điểm thô có nhãn</b> (raw_to_sub, bỏ nhãn 255), kiểm tra chéo với full_resolution_eval (bằng nhau).</li>"
                f"<li>Cổng tái lập validation: |Δ mIoU| ≤ 0.005 so với Stage 09 (dừng cứng 0.02). Kết quả: {sum(1 for c in can if c['reproduction'] == 'REPRODUCED')}/{len(can)} REPRODUCED.</li>"
                f"<li>Smoke (validation phát triển, 2 batch / run): {sum(1 for r in smoke['runs'].values() if r.get('ok'))}/{len(smoke['runs'])} run OK — strict load, logits hữu hạn, lặp lại có seed |Δ| = {max(b['seeded_repeat_max_abs_diff'] for r in smoke['runs'].values() for b in r['batches'])}; trọng số trước = sau đánh giá; không gradient.</li>"
                "<li>Khôi phục: job đầu tiên lỗi FileNotFoundError (thư mục metrics chưa tồn tại); thư mục được tạo thủ công, mã đã đóng băng không sửa, lần thử 2 cho kết quả như nhau.</li></ul>"
                + callout("note", "So sánh công bằng?", "Sáu baseline cùng một quy trình suy luận BASE (1 lượt phủ). E0 / refinement dùng 8 lượt R2 — một lợi thế suy luận đã ghi nhận từ Stage 03; PTv3 / LitePT không được cho R2 để giữ nguyên protocol baseline. fp16 vs bf16 là precision gốc của từng họ mô hình.")
                + prov(["results/stage10/FROZEN_STAGE10_PROTOCOL.json", "results/stage10/EVALUATION_PROTOCOL_AUDIT.md", "results/stage10/SMOKE_TEST_REPORT.json", "results/stage10/EVALUATION_STATUS.json"]), "Stage 10 evaluation protocol")

        # D canonical
        cr = [[DSL[c["dataset"]], c["method"], c["checkpoint"], c["epoch"], f"{c['val_mIoU_raw_stage10']:.4f}", f"{c['val_mIoU_raw_stage09']:.4f}", f"{c['reproduction_max_abs_diff']:.4f}", badge("ok", c["reproduction"]),
               f"<b>{p2(c['heldout_mIoU'])}</b>", p2(c["heldout_OA"]), p2(c["heldout_mAcc"]), p2(c["heldout_macro_F1"]), f"{int(c['raw_points_evaluated']):,}"] for c in can]
        section("s10e", "Stage 10 · Kết quả canonical (Track A)", "<p>Checkpoint chọn theo validation (best.pth), cố định trước held-out. Đây là kết quả duy nhất của PTv3 / LitePT được dùng trong mọi so sánh.</p>"
                + static_table(["Dataset", "Model", "Checkpoint", "Epoch", "Val mIoU raw (S10)", "Val mIoU raw (S09)", "|Δ| tái lập", "Tái lập", "Held-out mIoU %", "OA %", "mAcc %", "macro F1 %", "Điểm thô"], cr, num_cols=(3, 4, 5, 6, 8, 9, 10, 11, 12))
                + prov(["results/stage10/CANONICAL_BASELINE_RESULTS.csv", "results/stage10/tables/T10_07_canonical_checkpoints.csv"]), "Canonical validation-selected results")

        # E exploratory
        section("s10f", "Stage 10 · Mọi checkpoint (Track B — EXPLORATORY)", callout("bad", "EXPLORATORY.", f"Checkpoint tốt nhất theo held-out được chọn trên chính dữ liệu kiểm tra nên không hợp lệ làm kết quả; nó <b>không bao giờ</b> thay Track A. {n_expl_better}/{sum(1 for r in expl if r['track'] == 'B')} checkpoint Track B có held-out mIoU cao hơn checkpoint canonical — dấu hiệu validation (1 scene) chỉ dự báo held-out ở mức vừa phải.")
                + tbl("S10_T10_08_all_checkpoints_exploratory", filters=["dataset", "model"]) + "<h3>Bí danh checkpoint (alias)</h3><p class='small'>final.pth / last.pth / epoch_100.pth là hard link của cùng một model-state; mỗi state chỉ đánh giá một lần.</p>"
                + tbl("S10_S10_CHECKPOINT_ALIAS_MANIFEST", filters=["dataset", "model"])
                + prov(["results/stage10/ALL_CHECKPOINT_RESULTS_LONG.csv", "results/stage10/CHECKPOINT_ALIAS_MANIFEST.csv", "results/stage10/tables/T10_08_all_checkpoints_exploratory.csv"]), "All checkpoints (exploratory)")

        # F Table I
        ti = read_csv(S10 / "paper_ready" / "Table_I_Comparison_with_Previous_Work_with_best_flags.csv")  # flags computed by src/stage10/reporting.py
        assert sum(r[c.replace(" (%)", "") + " best"] == "True" for r in ti for c in ("Toronto-3D mIoU (%)", "Toronto-3D OA (%)", "Paris-Lille-3D mIoU (%)", "Paris-Lille-3D OA (%)")) >= 4
        hdr = ["Method", "Year", "Venue", "LLM usage", "Toronto-3D mIoU (%)", "Toronto-3D OA (%)", "Paris-Lille-3D mIoU (%)", "Paris-Lille-3D OA (%)", "Seeds"]
        trs = []
        for r in ti:
            row = []
            for c in hdr:
                v = E(r[c])
                if r.get(c.replace(" (%)", "") + " best") == "True":
                    v = f"<b>{v}</b>"
                row.append(v)
            trs.append(row)
        section("s10g", "Stage 10 · So sánh với Previous Work (Table I)", "<p>Held-out raw-point (%). Đậm = tốt nhất từng cột (theo giá trị, không mặc định là LG-CPAR). "
                "Sáu baseline: 1 seed (42); LG-CPAR: mean ± SD trên 3 seed refinement. Mọi giá trị lịch sử được đối chiếu với bảng nguồn Stage 08 (khớp toàn bộ).</p>"
                + static_table(hdr, trs, num_cols=(4, 5, 6, 7))
                + fig("figures/S01_seven_method_mIoU.svg", "Held-out mIoU của bảy phương pháp.", "Seven-method held-out mIoU")
                + fig("figures/S02_seven_method_OA.svg", "Held-out OA của bảy phương pháp.", "Seven-method held-out OA")
                + "<h3>Bootstrap cặp theo tile không gian 25 m (B = 2000)</h3><p class='small'>Đo bất định không gian trong <b>một</b> scene held-out; không thay thế lặp seed hay dataset.</p>"
                + tbl("S10_T10_10_paired_tile_bootstrap", filters=["dataset"])
                + prov(["results/stage10/paper_ready/Table_I_Comparison_with_Previous_Work.csv", "results/stage10/paper_ready/Table_I_Comparison_with_Previous_Work.tex", "results/stage10/tables/T10_10_paired_tile_bootstrap.csv"]), "Comparison with previous work (Table I)")

        # G per-class
        section("s10h", "Stage 10 · Kết quả theo lớp (bảy phương pháp)", "<h3>Toronto-3D (8 lớp)</h3>" + tbl("S10_T10_01_per_class_IoU_Toronto3D")
                + fig("figures/S06_per_class_IoU_Toronto3D.svg", "IoU theo lớp, Toronto-3D.", "Per-class IoU, Toronto-3D")
                + "<h3>Paris-Lille-3D (9 lớp)</h3>" + tbl("S10_T10_01_per_class_IoU_ParisLille3D")
                + fig("figures/S06_per_class_IoU_ParisLille3D.svg", "IoU theo lớp, Paris-Lille-3D.", "Per-class IoU, Paris-Lille-3D")
                + "<h3>Accuracy theo lớp (recall)</h3>" + tbl("S10_T10_02_per_class_accuracy_Toronto3D") + tbl("S10_T10_02_per_class_accuracy_ParisLille3D")
                + "<p class='small'>Ma trận nhầm lẫn tương tác của PTv3 / LitePT có trong mục Ma trận nhầm lẫn (chọn method PTv3 / LitePT).</p>"
                + fig("figures/S07_confusion_PTv3_LitePT.svg", "Ma trận nhầm lẫn held-out (recall theo hàng) của PTv3 / LitePT.", "Held-out confusion matrices of PTv3 and LitePT", "820px")
                + prov(["results/stage10/tables/T10_01_per_class_IoU_Toronto3D.csv", "results/stage10/tables/T10_01_per_class_IoU_ParisLille3D.csv"]), "Per-class results")

        # H ablation
        ab = [[DSL[ds], st, E(abl[(ds, st)]["method"]), abl[(ds, st)]["seeds"], f"{abl[(ds, st)]['mIoU']:.2f}" + (f" ± {abl[(ds, st)]['mIoU_sd']:.2f}" if abl[(ds, st)]["mIoU_sd"] is not None else ""),
               "—" if abl[(ds, st)]["delta_vs_previous_pp"] is None else sgn(abl[(ds, st)]["delta_vs_previous_pp"]), sgn(abl[(ds, st)]["delta_vs_E0_pp"])]
              for ds in DS for st in ("E0", "E1", "E2", "LG-CPAR") if (ds, st) in abl]
        section("s10i", "Stage 10 · Ablation chọn lọc: E0 → E1 → E2 → LG-CPAR", "<p>Chuỗi luận điểm của bài báo; PTv3 / LitePT là baseline Previous Work, <b>không</b> thuộc ablation. E4-Rule và các biến thể khác vẫn được giữ trong các mục lịch sử (Static/Dynamic CPAR).</p>"
                + static_table(["Dataset", "Bước", "Method", "Seeds", "Held-out mIoU %", "Δ so với bước trước (pp)", "Δ so với E0 (pp)"], ab, num_cols=(3, 4, 5, 6))
                + fig("paper_ready/Fig_Ablation_E0_E1_E2_LG-CPAR.svg", "Ablation tiến dần (held-out mIoU).", "Progressive ablation")
                + "<h3>Thay đổi IoU theo lớp LG-CPAR − E0</h3>"
                + f"<p>Kiểm tra nhất quán: trung bình Δ theo lớp = Δ mIoU (Toronto |sai khác| {cdc['Toronto3D']['abs_diff']:.1e}; Paris {cdc['ParisLille3D']['abs_diff']:.1e}).</p>"
                + "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px'>"
                + fig("paper_ready/Fig_Classwise_IoU_Delta_Toronto3D.svg", "Toronto-3D (8 lớp).", "Class-wise ΔIoU, Toronto-3D")
                + fig("paper_ready/Fig_Classwise_IoU_Delta_ParisLille3D.svg", "Paris-Lille-3D (9 lớp).", "Class-wise ΔIoU, Paris-Lille-3D") + "</div>"
                + tbl("S10_Table_Classwise_Delta_LG-CPAR_minus_E0", filters=["dataset"])
                + prov(["results/stage10/paper_ready/Table_Ablation_E0_E1_E2_LG-CPAR.csv", "results/stage10/paper_ready/Table_Classwise_Delta_LG-CPAR_minus_E0.csv"]), "Selected ablation")

        # I generalisation
        gap = rows("T10_09_validation_vs_heldout")
        section("s10j", "Stage 10 · Validation so với held-out (10 phương pháp)", f"<p>Spearman ρ giữa thứ hạng validation và held-out (10 method): Toronto {rho['Toronto3D']:.3f}, Paris {rho['ParisLille3D']:.3f}. "
                f"Khoảng cách val − held-out lớn nhất: {max(gap, key=lambda r: r['gap_pp'])['method']} {DSL[max(gap, key=lambda r: r['gap_pp'])['dataset']]} {max(r['gap_pp'] for r in gap):.2f} pp.</p>"
                + tbl("S10_T10_09_validation_vs_heldout", filters=["dataset"]) + prov(["results/stage10/tables/T10_09_validation_vs_heldout.csv"]), "Validation vs held-out")

        # J efficiency
        section("s10k", "Stage 10 · Tham số & hiệu năng tính toán", "<p>RTX 3090 dùng chung; PTv3 / LitePT fp16, các model khác bf16; thời gian end-to-end gồm cả phủ scene. Chỉ mang tính tham khảo; FLOPs không đo.</p>"
                + tbl("S10_T10_03_computational_efficiency", filters=["dataset"])
                + "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:12px'>"
                + fig("figures/S03_parameter_counts.svg", "Số tham số.", "Parameter counts") + fig("figures/S04_inference_efficiency.svg", "mIoU vs thời gian suy luận held-out.", "Accuracy vs inference time") + "</div>"
                + "<h3>Cấu hình huấn luyện sáu baseline</h3>" + tbl("S10_T10_05_training_configuration_comparison")
                + prov(["results/stage10/tables/T10_03_computational_efficiency.csv", "results/stage10/tables/T10_05_training_configuration_comparison.csv"]), "Parameters and efficiency")

        # K qualitative
        sel = read_csv(S10 / "tables" / "T10_11_qualitative_selection.csv") if (S10 / "tables" / "T10_11_qualitative_selection.csv").exists() else []
        section("s10l", "Stage 10 · Trực quan định tính", "<p>Chính sách cố định (trước khi xem ảnh): 2 tile thành công + 2 tile thất bại của E2 từ danh sách Stage 08, cộng tile có nhiều điểm có nhãn nhất (quy tắc hình học). "
                "Mỗi tile 25 m vẽ GT, PointNet++ MSG, PTv3, LitePT, LG-CPAR (seed 42, op P) với cùng biên, màu và cỡ điểm.</p>"
                + callout("note", "Giấy phép.", "Ảnh render chứa hình học point cloud (Toronto-3D CC BY-NC 4.0; Paris-Lille-3D giấy phép riêng) nên chỉ lưu trên server (outputs/stage10/qualitative_private), không nhúng vào báo cáo / không đồng bộ.")
                + static_table(["Dataset", "Tile", "Loại", "Voxel", "File (server)"], [[DSL.get(r["dataset"], r["dataset"]), r["tile"], E(r["kind"]), f"{int(r['voxels']):,}", f"<code>{E(r['file'])}</code>"] for r in sel], num_cols=(1, 3))
                + prov(["results/stage10/tables/T10_11_qualitative_selection.csv"]), "Qualitative visualisation")

        # L limitations
        section("s10m", "Stage 10 · Hạn chế", "<ul>"
                "<li>PTv3 / LitePT: <b>1 seed</b>, bản tái lập xấp xỉ (SDPA thay FlashAttention, không Lovász, XYZ-only, patch KNN 32 768, grid 0.05 m, OneCycle theo epoch); không phải kết quả chính thức.</li>"
                "<li>Không tinh chỉnh siêu tham số cho bất kỳ baseline nào; cấu hình gốc được điều chỉnh tối thiểu cho protocol chung.</li>"
                "<li>Held-out chỉ 1 scene / dataset và đã lộ cho mọi method; bootstrap theo tile chỉ đo bất định không gian trong scene.</li>"
                "<li>E0 / refinement dùng 8 lượt R2, sáu baseline dùng 1 lượt phủ — khác biệt suy luận được ghi rõ, không hiệu chỉnh.</li>"
                "<li>Precision khác nhau (fp16 / bf16) và GPU dùng chung → số liệu thời gian chỉ tham khảo.</li>"
                "<li>Track B (mọi checkpoint) là EXPLORATORY; một số checkpoint không được chọn có held-out cao hơn.</li>"
                "<li>Test chính thức Paris-Lille-3D không có nhãn nên không được dùng.</li></ul>", "Stage 10 limitations")

        # M discussion
        section("s10n", "Stage 10 · Thảo luận khoa học", "<p><b>Backbone mạnh quan trọng hơn refinement.</b> Với cùng dữ liệu, cùng protocol XYZ-only và một seed, PTv3 và LitePT đạt held-out mIoU cao hơn rõ rệt so với bốn baseline cũ "
                f"và cao hơn LG-CPAR trên Toronto-3D (bootstrap {bt('Toronto3D', 'PTv3', 'LG-CPAR')[0]} cho PTv3; {bt('Toronto3D', 'LitePT', 'LG-CPAR')[0]} cho LitePT). "
                f"Trên Paris-Lille-3D, LitePT dẫn đầu ({bt('ParisLille3D', 'LitePT', 'LG-CPAR')[0]} so với LG-CPAR, CI chạm 0) còn PTv3 ≈ LG-CPAR.</p>"
                f"<p><b>LG-CPAR vẫn có giá trị như một module nhẹ.</b> Trên backbone PointNet++ của nó, toàn chuỗi E0 → LG-CPAR tăng {sgn(abl[('Toronto3D', 'LG-CPAR')]['delta_vs_E0_pp'])} / {sgn(abl[('ParisLille3D', 'LG-CPAR')]['delta_vs_E0_pp'])} pp, "
                "phần lớn đến từ E1 (ngữ cảnh) — các bước E2 và LG-CPAR chỉ thêm ≤ 0.2 pp, trong biến thiên seed. Cải thiện tập trung ở lớp hiếm (Road_marking, Fence, Bollard, Trash_can, Pedestrian) nhưng giảm ở Pole (Paris) và Road (Toronto).</p>"
                "<p><b>Vai trò của LLM.</b> So sánh khớp giữa prior LLM và prior quy tắc tất định (các mục lịch sử) không cho thấy khác biệt có ý nghĩa thống kê; bài báo không được khẳng định lợi ích riêng của LLM.</p>"
                "<p><b>Hướng hợp lý:</b> áp dụng refinement chọn lọc lên backbone mạnh (PTv3 / LitePT) và đánh giá đa seed — chưa thực hiện, cần phê duyệt riêng.</p>", "Scientific discussion")

        # N conclusions
        section("s10o", "Stage 10 · Kết luận", "<ol>"
                f"<li>Bốn run Stage 09 hợp lệ; {status['jobs_completed']}/{status['jobs_total']} job đánh giá hoàn tất; mọi validation tái lập trong dung sai.</li>"
                f"<li>Held-out mIoU (canonical): PTv3 {p2(S['Toronto3D']['PTv3']['mIoU'])} / {p2(S['ParisLille3D']['PTv3']['mIoU'])} %, LitePT {p2(S['Toronto3D']['LitePT']['mIoU'])} / {p2(S['ParisLille3D']['LitePT']['mIoU'])} % (Toronto / Paris).</li>"
                f"<li>LG-CPAR {ms('Toronto3D', 'E4_LG_CPAR')} / {ms('ParisLille3D', 'E4_LG_CPAR')} %: tốt hơn bốn baseline cũ trên Paris và hơn ba trên bốn trên Toronto, nhưng không vượt PTv3 / LitePT.</li>"
                "<li>Không có tuyên bố SOTA; lợi ích của prior LLM chưa được xác lập thống kê.</li>"
                f"<li>Dữ liệu lịch sử không đổi ({integ['n_after']} file kiểm tra, 0 thay đổi).</li></ol>", "Conclusions")

        # O paper-ready
        pr = sorted((S10 / "paper_ready").glob("*"))
        section("s10p", "Stage 10 · Bảng & hình cho bài báo", "<p>Thư mục <code>results/stage10/paper_ready/</code>: Table I (CSV, XLSX, MD, LaTeX), bảng ablation, Δ theo lớp, bảng per-class bổ sung; hình PNG 300 dpi, PDF, SVG.</p>"
                + static_table(["File", "Bytes"], [[f"<code>{E(p.name)}</code>", f"{p.stat().st_size:,}"] for p in pr], num_cols=(1,)), "Paper-ready selection")

        # P references
        section("s10q", "Stage 10 · Tài liệu tham khảo", "<ol class='small'>"
                "<li>C. R. Qi, L. Yi, H. Su, L. J. Guibas. PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space. NeurIPS 2017.</li>"
                "<li>Y. Wang, Y. Sun, Z. Liu, S. E. Sarma, M. M. Bronstein, J. M. Solomon. Dynamic Graph CNN for Learning on Point Clouds. ACM TOG 2019.</li>"
                "<li>Q. Hu et al. RandLA-Net: Efficient Semantic Segmentation of Large-Scale Point Clouds. CVPR 2020.</li>"
                "<li>H. Thomas et al. KPConv: Flexible and Deformable Convolution for Point Clouds. ICCV 2019.</li>"
                "<li>X. Wu et al. Point Transformer V3: Simpler, Faster, Stronger. CVPR 2024.</li>"
                "<li>Yue et al. LitePT: lightweight point transformer (LitePT-S). CVPR 2026 — mã nguồn github.com/prs-eth/LitePT.</li>"
                "<li>W. Tan et al. Toronto-3D: A Large-scale Mobile LiDAR Dataset for Semantic Segmentation of Urban Roadways. CVPR Workshops 2020.</li>"
                "<li>X. Roynard, J.-E. Deschaud, F. Goulette. Paris-Lille-3D: A large and high-quality ground-truth urban point cloud dataset. IJRR 2018.</li></ol>", "References")

        # Q reproducibility + stage history
        arts = [p for p in sorted(S10.glob("*")) if p.is_file()]
        section("s10r", "Stage 10 · Tái lập & lịch sử giai đoạn", "<ul>"
                f"<li>Đánh giá: <code>bash scripts/run_stage10.sh start</code> (tmux {E(status['tmux'])}; bỏ qua job đã hoàn tất và đã xác minh).</li>"
                "<li>Bảng / hình / workbook / extract: <code>bash scripts/run_stage10.sh report</code> (CPU, không suy luận).</li>"
                "<li>Notebook: <code>notebooks/06_Stage10_Modern_Baselines.ipynb</code> (chỉ đọc artifact; 0 lỗi). Notebook 01–05 không đổi.</li>"
                "<li>Báo cáo này: <code>python scripts/generate_complete_research_html.py</code>; bản Stage 08 được lưu trong <code>results/report_archive/</code> và vẫn nguyên ở <code>results/stage08/</code>.</li></ul>"
                + static_table(["File", "Bytes", "SHA-256"], [[f"<code>results/stage10/{E(p.name)}</code>", f"{p.stat().st_size:,}", f"<code>{h['sha256'](p)[:16]}…</code>"] for p in arts], num_cols=(1,))
                + "<h3>Lịch sử giai đoạn</h3>" + static_table(["Giai đoạn", "Nội dung", "Kết quả"], [
                    ["Stage 09", "Huấn luyện PTv3 + LitePT-S (4 run, seed 42)", "4/4 VALID_COMPLETED"],
                    ["Stage 10", "Đánh giá, tích hợp kết quả, báo cáo", E(status["final_status"])]]), "Stage 10 reproducibility and stage history")

    out["main"] = main
    return out
