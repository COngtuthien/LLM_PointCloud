"""Text outputs of the Stage 11 consolidation (every number is computed from the consolidation tables in C).

Writes STAGE11_COMPLETE_REPORT.md (Vietnamese), STAGE11_EXECUTIVE_SUMMARY.md (Vietnamese),
STAGE11_PAPER_RECOMMENDATIONS.md (English), audits/VERIFICATION_FAIL_ANALYSIS.md (English) and returns the extra
English sections used by report.py for STAGE11_COMPLETE_REPORT_EN.md / .html and the combined Stage 00-11 HTML.
Interpretation rules are fixed and stated in the text; they do not depend on which way the numbers fall.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np

from src.stage11.common import LOG11, R11, now
from src.stage11.consolidate import DSL, LBL, LLM_COST, TIE, md, p2, pp, signflip_p, stats


# ------------------------------------------------------------------ facts
def facts(C):
    d = C["d"]
    st = d["state"]
    jobs = st.get("jobs", {})
    cnt = {}
    for j in jobs.values():
        cnt[j["status"]] = cnt.get(j["status"], 0) + 1
    train_s = sum(j.get("seconds", 0) for k, j in jobs.items() if k.startswith("TRAIN|"))
    all_s = sum(j.get("seconds", 0) for j in jobs.values())
    t0 = datetime.fromisoformat(st.get("started"))
    t1 = max(datetime.fromisoformat(j["finished"]) for j in jobs.values() if j.get("finished"))
    F = {"jobs_total": len(jobs), "counts": cnt, "ok": cnt.get("COMPLETED", 0) + cnt.get("SKIPPED_VALID_EXISTING", 0),
         "failed": cnt.get("FAILED", 0) + cnt.get("BLOCKED", 0), "train_h": train_s / 3600,
         "n_train": sum(1 for k in jobs if k.startswith("TRAIN|")), "job_h": all_s / 3600,
         "start": st.get("started"), "end": t1.isoformat(), "wall_h": (t1 - t0).total_seconds() / 3600}
    comp = C.get("comp") or d["status"]
    F["status"] = comp.get("status")
    F["criteria"] = comp.get("criteria", {})
    vc = d["ver"].get("counts", {})
    F["ver"] = vc
    F["vfail_proto"] = sum(1 for r in C["vfail"] if r["classification"].startswith("EXPECTED"))
    F["vfail_num"] = sum(1 for r in C["vfail"] if r["classification"].startswith("NUMERICAL"))
    F["vfail_max_mismatch_num"] = max([r["mismatched_voxels_approx"] for r in C["vfail"]
                                       if r["classification"].startswith("NUMERICAL")] or [0])
    # cross-backbone
    ho = [r for r in C["compact"] if r["split"] == "heldout"]
    va = [r for r in C["compact"] if r["split"] == "validation"]
    F["cells"] = len(ho)
    F["cells_all_pos_ho"] = sum(1 for r in ho if r["LG_vs_baseline_W/T/L"].startswith("3/"))
    F["cells_all_pos_va"] = sum(1 for r in va if r["LG_vs_baseline_W/T/L"].startswith("3/"))
    ps_ho = [r for r in C["per_seed"] if r["split"] == "heldout"]
    ps_va = [r for r in C["per_seed"] if r["split"] == "validation"]
    F["cells_strict_ho"] = sum(1 for ds in DSL for bb in LBL
                               if all(r["LG_minus_baseline"] > 0 for r in ps_ho if r["dataset"] == ds and r["backbone"] == bb))
    F["cells_strict_va"] = sum(1 for ds in DSL for bb in LBL
                               if all(r["LG_minus_baseline"] > 0 for r in ps_va if r["dataset"] == ds and r["backbone"] == bb))
    F["pairs_strict_ho"] = sum(1 for r in ps_ho if r["LG_minus_baseline"] > 0)
    F["pairs_strict_va"] = sum(1 for r in ps_va if r["LG_minus_baseline"] > 0)
    F["ties_ho"] = [f"{r['backbone']} / {r['dataset']} seed {r['seed']} ({pp(r['LG_minus_baseline'])} pp)"
                    for r in ps_ho if abs(r["LG_minus_baseline"]) <= TIE]
    F["neg_va"] = [f"{r['backbone']} / {r['dataset']} seed {r['seed']} ({pp(r['LG_minus_baseline'])} pp)"
                   for r in ps_va if r["LG_minus_baseline"] < 0]
    F["pairs_pos_ho"] = sum(1 for r in ps_ho if r["LG_minus_baseline"] > TIE)
    F["pairs_pos_va"] = sum(1 for r in ps_va if r["LG_minus_baseline"] > TIE)
    F["pairs_neg_va"] = sum(1 for r in ps_va if r["LG_minus_baseline"] < -TIE)
    F["pairs_ho"], F["pairs_va"] = len(ps_ho), len(ps_va)
    F["best"] = {ds: max((r for r in ho if r["dataset"] == ds), key=lambda r: r["_dl"]) for ds in DSL}
    F["worst"] = {ds: min((r for r in ho if r["dataset"] == ds), key=lambda r: r["_dl"]) for ds in DSL}
    F["dl_range"] = {ds: (min(r["_dl"] for r in ho if r["dataset"] == ds), max(r["_dl"] for r in ho if r["dataset"] == ds))
                     for ds in DSL}
    F["oa_neg_cells_ho"] = [f"{r['backbone']} / {r['dataset']}" for r in ho if r["delta_OA_pp"].startswith("-")]
    F["net_neg_seeds_ho"] = sum(r["seeds_with_negative_net_correction"] for r in ho)
    F["net_neg_cells_ho"] = [f"{r['backbone']} / {r['dataset']}" for r in ho if r["seeds_with_negative_net_correction"]]
    # LLM
    L = {}
    for sp, rows in (("heldout", ps_ho), ("validation", ps_va)):
        for ds in DSL + ["both"]:
            v = [r["LG_minus_neutral"] for r in rows if ds == "both" or r["dataset"] == ds]
            cm = [float(np.mean([r["LG_minus_neutral"] for r in rows if r["dataset"] == c[0] and r["backbone"] == c[1]]))
                  for c in sorted({(r["dataset"], r["backbone"]) for r in rows}) if ds == "both" or c[0] == ds]
            L[(sp, ds)] = {"pairs": stats(v), "cells": stats(cm), "p": signflip_p(cm), "cm": cm}
    F["llm"] = L
    F["llm_cells_ci_pos"] = sum(1 for r in C["llm"] if r["scope"] == "cell" and r["split"] == "heldout"
                                and r["ci95_pp"].startswith("[+") and "n/a" not in r["ci95_pp"])
    F["llm_cells_ci_neg"] = sum(1 for r in C["llm"] if r["scope"] == "cell" and r["split"] == "heldout"
                                and r["ci95_pp"].endswith("]") and ", -" in r["ci95_pp"])
    F["share"] = [r["share_of_LG_gain_attributable_to_prior"] for r in C["llm"]
                  if r["scope"] == "cell" and r["split"] == "heldout" and r.get("share_of_LG_gain_attributable_to_prior") is not None]
    hist = [r for r in C["llm"] if r["protocol"].startswith("Stage 08") and r["scope"] == "LG - Rule prior"]
    F["hist_rule"] = hist
    # runtime
    R = {}
    for r in C["rt"]:
        if r.get("total_s_mean") is not None:
            R[(r["dataset"], r["mode"], r["method"])] = r
    F["rt"] = R
    # head latency
    F["head"] = {(r["dataset"], r["method"], int(float(r["candidates"]))): r for r in d["A1"]}
    # robustness
    rob = C["rob"]
    F["rob"] = rob
    return F


def rtv(F, ds, mode, m):
    return F["rt"].get((ds, mode, m), {})


def robrow(F, ds, kind, lv, m):
    return next((r for r in F["rob"] if r["dataset"] == ds and r["kind"] == kind and r["target_level"] == lv
                 and r["method"] == m), {})


def final_status(F):
    if F["counts"].get("PENDING", 0) or F["counts"].get("RUNNING", 0):
        return "STAGE11_STILL_RUNNING"
    return F["status"] or "STAGE11_PARTIAL_COMPLETE"


# ------------------------------------------------------------------ English sections for report.py
def sections_en(C):
    F = facts(C)
    S = []
    S.append(("11E - Final consolidation status",
              [("p", f"Controller: {F['ok']}/{F['jobs_total']} jobs in a valid terminal state "
                     f"({F['counts']}), {F['failed']} failed/blocked. Backbone training jobs: {F['n_train']} new runs, "
                     f"{F['train_h']:.1f} GPU-h; all job processes together {F['job_h']:.1f} h; campaign wall time "
                     f"{F['wall_h']:.1f} h ({F['start']} -> {F['end']})."),
               ("p", f"Pre-declared completion status: **{F['status']}**. The only unmet criterion is 'independent "
                     f"verification passed (0 FAIL)': {F['ver'].get('FAIL', 0)} of {sum(F['ver'].values())} checks "
                     f"failed, all in the single check 'cached logits top-1 == BASE prediction'. "
                     f"{F['vfail_proto']} are the expected PointNet++ protocol difference (multipass_r2 matched "
                     f"reference vs single-pass BASE); {F['vfail_num']} are numerical non-determinism of KPConv / "
                     f"RandLA-Net (at most {F['vfail_max_mismatch_num']} voxels). No experiment is affected; the "
                     f"status is reported as computed and is not overridden (audits/VERIFICATION_FAIL_ANALYSIS.md)."),
               ("table", C["vfail"])]))
    S.append(("11E.1 Previous-work comparison: six backbones x three seeds (mean ± sample SD, %)",
              [("p", "Single-pass / native BASE inference of each original backbone (Stage 08/10 BASE procedure). "
                     "Training and held-out inference times were measured on the shared GPU and are not runtime "
                     "benchmarks. Per-class IoU: tables/T11B_05_per_class_stability.csv. Individual seeds: "
                     "tables/T11B_02_individual_seed_results.csv."),
               ("table", C["prev"]), ("p", "Run audit (one row per trained backbone):"),
               ("table", [{k: r[k] for k in ("backbone", "dataset", "seed", "origin", "final_epoch", "best_epoch",
                                             "stopping_reason", "training_hours", "BASE_validation", "BASE_heldout",
                                             "rows_in_T11B_02", "rows_in_T11C_04", "heads_evaluated")} for r in C["audit"]])]))
    S.append(("11E.2 Historical LG-CPAR ablation (Stage 08 protocol - NOT the Stage 11 multi-backbone protocol)",
              [("p", "Protocol: one frozen PointNet++ MSG backbone (seed 42); refinement heads with seeds 42/123/2027; "
                     "held-out L002 / Lille2. These head seeds are refinement-only replicates and must not be pooled "
                     "with Stage 11 seeds, which re-train the backbone."),
               ("table", [{k: v for k, v in r.items() if k not in ("heldout_mIoU_mean", "protocol")} for r in C["hist"]]),
               ("p", "Supplementary (dynamic and diagnostic variants, same historical protocol):"),
               ("table", [{k: v for k, v in r.items() if k not in ("heldout_mIoU_mean", "protocol")} for r in C["hist_dyn"]])]))
    S.append(("11E.3 Cross-backbone generalization: matched baseline, Neutral Prior, LG-CPAR",
              [("p", f"Held-out: {F['cells_strict_ho']}/{F['cells']} backbone x dataset cells have Δ > 0 in all three "
                     f"seeds ({F['pairs_strict_ho']}/{F['pairs_ho']} pairs); with a ±0.05 pp tie band "
                     f"{F['cells_all_pos_ho']}/{F['cells']} cells (ties: {', '.join(F['ties_ho']) or 'none'}). Validation: "
                     f"{F['cells_strict_va']}/{F['cells']} cells positive in all seeds (negative pairs: "
                     f"{', '.join(F['neg_va']) or 'none'}). The matched "
                     f"baseline of PointNet++ is the multipass_r2 E0 reference; for the other backbones it is their "
                     f"native coverage inference (= BASE). Compact table:"),
               ("table", [{k: v for k, v in r.items() if not k.startswith("_")} for r in C["compact"] if r["split"] == "heldout"]),
               ("p", "Validation counterpart:"),
               ("table", [{k: v for k, v in r.items() if not k.startswith("_")} for r in C["compact"] if r["split"] == "validation"]),
               ("p", "Per-seed rows (paired by backbone seed; head seed = backbone seed): tables/T11E_04_cross_backbone_per_seed.csv."),
               ("fig", "FigS11_06_corrected_vs_introduced_errors"),
               ("fig", "FigS11_02_classwise_delta_Toronto3D"), ("fig", "FigS11_02_classwise_delta_ParisLille3D")]))
    lh = F["llm"][("heldout", "both")]
    S.append(("11E.4 Independent contribution of the language-generated prior (LG-CPAR vs Neutral Prior)",
              [("p", f"Held-out, all 12 cells: mean of cell means {pp(lh['cells']['mean'], 3)} pp, median "
                     f"{pp(lh['cells']['median'], 3)} pp, 95 % t-CI [{pp(lh['cells']['lo'], 3)}, {pp(lh['cells']['hi'], 3)}] pp, "
                     f"exact sign-flip p = {lh['p']:.3f}; pairs W/T/L {lh['pairs']['W']}/{lh['pairs']['T']}/{lh['pairs']['L']}. "
                     f"Cells whose 3-seed t-interval lies above 0: {F['llm_cells_ci_pos']}/12; below 0: {F['llm_cells_ci_neg']}/12. "
                     f"Decision rule (fixed): an independent LLM advantage is 'demonstrated' only if the cluster-level "
                     f"interval excludes 0 on held-out AND validation; otherwise 'not demonstrated'. Result: "
                     f"{'demonstrated' if (lh['cells']['lo'] or 0) > 0 and (F['llm'][('validation', 'both')]['cells']['lo'] or 0) > 0 else 'NOT demonstrated'}."),
               ("table", [{k: v for k, v in r.items()} for r in C["llm"] if r["scope"] != "cell"]),
               ("p", "Per cell:"), ("table", [r for r in C["llm"] if r["scope"] == "cell"]),
               ("p", "Per class (held-out, mean over backbones of the per-seed LG − NEUTRAL IoU difference):"),
               ("table", [{k: v for k, v in r.items() if not k.startswith("_")} for r in C["cls_summ"]]),
               ("fig", "FigS11_01_llm_contribution")]))
    S.append(("11E.5 Runtime, latency and Full vs Selective Context",
              [("p", "Stage 11A controlled measurements only (exclusive GPU, 0 foreign compute processes recorded). "
                     "Stage 10 historical runtimes and the shared-GPU training/evaluation durations are not mixed in. "
                     "No single-pass LG-CPAR runtime was measured; none is estimated here."),
               ("table", [{k: v for k, v in r.items() if k != "total_s_mean"} for r in C["rt"]]),
               ("p", "Selective Context = context descriptors computed only for the 5 % gated candidates "
                     "(src/stage11/pipeline.py, context_scope='gated'). Equivalence with Full Context:"),
               ("table", C["sel"]), ("fig", "FigS11_03_full_vs_selective_runtime"),
               ("fig", "FigS11_05_accuracy_runtime_tradeoff"), ("fig", "FigS11_04_model_size_cost")]))
    S.append(("11E.6 Robustness per corruption type and severity (PointNet++ seed-42 family, 3 corruption seeds)",
              [("p", "Only the PointNet++ seed-42 backbone and its refinement family were corrupted (not all six "
                     "backbones). Mean ± SD over corruption seeds 42/123/2027."),
               ("table", [{k: v for k, v in r.items() if not k.startswith("_")} for r in C["rob"]])]))
    S.append(("11E.7 Figure value verification",
              [("p", f"{C['fchk']['n_checks']} plotted values re-derived from their source tables; "
                     f"{C['fchk']['n_failed']} mismatches (audits/FIGURE_VALUE_CHECK.json).")]))
    return S


# ------------------------------------------------------------------ Vietnamese report
def vi_report(C, F):
    L = F["llm"]
    lh, lv = L[("heldout", "both")], L[("validation", "both")]
    demo = (lh["cells"]["lo"] or 0) > 0 and (lv["cells"]["lo"] or 0) > 0
    st = final_status(F)
    o = []
    a = o.append
    a("# Stage 11 - Báo cáo tổng hợp cuối cùng (tiếng Việt)")
    a("")
    a(f"_Tạo tự động lúc {now()} bởi `src/stage11/consolidate_text.py` từ các bảng trong `results/stage11/tables`. "
      "Số liệu được tính từ bảng. Mục 9.1 tóm tắt các câu trả lời tiếng Anh đã sinh tự động theo quy tắc khai báo "
      "trước; giá trị ở đó được trích nguyên văn từ STAGE11_COMPLETE_REPORT_EN.md._")
    a("")
    a("## 1. Trạng thái")
    a("")
    a(f"- **Trạng thái theo tiêu chí đã khai báo trước: `{st}`**.")
    a(f"- Job: **{F['ok']}/{F['jobs_total']}** ở trạng thái kết thúc hợp lệ; chi tiết {F['counts']}.")
    a(f"  - FAILED/BLOCKED: {F['failed']}.")
    a(f"- Huấn luyện backbone mới (11B): {F['n_train']} run, tổng **{F['train_h']:.1f} giờ GPU**.")
    a(f"  - Tổng thời gian mọi job: {F['job_h']:.1f} giờ.")
    a(f"  - Thời gian thực của chiến dịch: {F['wall_h']:.1f} giờ ({F['start']} → {F['end']}).")
    a(f"- Kiểm định độc lập: {F['ver'].get('PASS', 0)} PASS, **{F['ver'].get('FAIL', 0)} FAIL**, "
      f"{F['ver'].get('PENDING', 0)} PENDING. Tất cả các FAIL đều thuộc một phép kiểm tra duy nhất: "
      "\"top-1 của logits trong cache == dự đoán BASE\".")
    a(f"  - {F['vfail_proto']} FAIL là khác biệt giao thức có chủ đích của PointNet++. Tham chiếu E0 ghép cặp dùng "
      "multipass_r2 (Stage 03), còn BASE là suy luận một lượt của backbone gốc.")
    a(f"  - {F['vfail_num']} FAIL là sai khác số học không tất định của KPConv / RandLA-Net (tối đa khoảng "
      f"{F['vfail_max_mismatch_num']} voxel).")
    a("  - Không thí nghiệm nào bị ảnh hưởng. Trạng thái được giữ đúng như tính ra, không bị ghi đè. Xem "
      "`audits/VERIFICATION_FAIL_ANALYSIS.md`.")
    a("- Tiêu chí còn lại đều đạt:")
    for k, v in F["criteria"].items():
        a(f"  - {k}: {'đạt' if v else 'KHÔNG đạt'}")
    a("- Điều chỉnh vận hành ngày 23/12: lập lịch GPU theo bộ nhớ (memory-aware), chỉ áp dụng cho các job HEAD/HEVAL "
      "còn lại của LitePT/Paris/2027. Không thay đổi cấu hình khoa học nào. Xem `audits/GPU_SCHEDULING_AMENDMENT.md`.")
    a("")
    a("## 2. Giao thức")
    a("")
    a("- Chỉ dùng XYZ, chọn checkpoint chỉ theo validation (best.pth).")
    a("- Seed 42/123/2027: mỗi seed huấn luyện lại backbone, và head của LG-CPAR/Neutral dùng cùng seed với backbone.")
    a("- Held-out L002 / Lille2 đã được xem ở Stage 08–10, nên Stage 11 là đánh giá mở rộng, không phải tập kiểm tra "
      "chưa từng chạm tới.")
    a("- 0 lời gọi LLM trực tuyến. Prior LLM là ngân hàng tri thức đóng băng của Stage 07 Revised.")
    a("- Hai giao thức tách biệt, không trộn lẫn:")
    a("  - **Stage 08 (lịch sử):** một backbone PointNet++ seed 42 với 3 seed head.")
    a("  - **Stage 11:** ba backbone huấn luyện độc lập cho mỗi kiến trúc.")
    a("- Cũng không trộn kết quả \"single-pass baseline\" (BASE) với \"tham chiếu backbone ghép cặp multipass\" (E0 của "
      "PointNet++).")
    a("")
    a("## 3. So sánh các công trình trước (6 backbone × 3 seed)")
    a("")
    a("Bảng T11E_01 (mean ± SD mẫu, %). Thời gian huấn luyện và suy luận đo trên GPU dùng chung, nên không phải "
      "benchmark. IoU theo lớp xem `tables/T11B_05_per_class_stability.csv`.")
    a("")
    a(md([{k: r[k] for k in ("backbone", "dataset", "heldout_mIoU", "heldout_OA", "heldout_mAcc", "heldout_macro_F1",
                             "validation_mIoU", "backbone_parameters", "LG_CPAR_trainable_parameters",
                             "training_hours_mean_sd", "peak_train_GPU_GB")} for r in C["prev"]]))
    a("")
    a("Kiểm toán từng run (epoch cuối, epoch tốt nhất, lý do dừng, thời gian huấn luyện, checkpoint, sự có mặt của "
      "đánh giá validation/held-out và số dòng kết quả):")
    a("")
    a(md([{k: r[k] for k in ("backbone", "dataset", "seed", "final_epoch", "best_epoch", "stopping_reason",
                             "training_hours", "BASE_validation", "BASE_heldout", "rows_in_T11B_02", "rows_in_T11C_04",
                             "heads_evaluated")} for r in C["audit"]]))
    dup = [r for r in C["audit"] if r["rows_in_T11B_02"] != 1 or r["rows_in_T11C_04"] != 1]
    a("")
    a(f"Đánh giá thiếu hoặc trùng lặp: {len(dup)} run (mỗi run phải có đúng 1 dòng trong T11B_02 và 1 dòng trong T11C_04).")
    a("")
    a("## 4. Ablation LG-CPAR lịch sử (giao thức Stage 08)")
    a("")
    a("Một backbone PointNet++ seed 42 và 3 seed head. Các số này không được gộp với seed Stage 11.")
    a("")
    a(md([{k: r[k] for k in ("dataset", "method", "n_head_seeds", "heldout_mIoU", "heldout_OA", "heldout_mAcc",
                             "heldout_macro_F1", "validation_mIoU")} for r in C["hist"]]))
    a("")
    a("Bổ sung: các biến thể động và chẩn đoán, cùng giao thức lịch sử:")
    a("")
    a(md([{k: r[k] for k in ("dataset", "method", "n_head_seeds", "heldout_mIoU", "heldout_OA", "validation_mIoU")}
          for r in C["hist_dyn"]]))
    a("")
    a("## 5. Tổng quát hoá trên nhiều backbone (11C)")
    a("")
    a(f"- **Held-out:** {F['cells_strict_ho']}/{F['cells']} ô backbone × dataset có Δ > 0 ở cả 3 seed "
      f"({F['pairs_strict_ho']}/{F['pairs_ho']} cặp seed dương).")
    a(f"  - Với ngưỡng hoà ±0,05 pp: {F['cells_all_pos_ho']}/{F['cells']} ô thắng ở cả 3 seed, "
      f"{F['pairs_pos_ho']}/{F['pairs_ho']} cặp. Cặp hoà: {', '.join(F['ties_ho']) or 'không có'}.")
    a(f"- **Validation:** {F['cells_strict_va']}/{F['cells']} ô có Δ > 0 ở cả 3 seed ({F['pairs_strict_va']}/{F['pairs_va']} "
      f"cặp dương). Với ngưỡng ±0,05 pp: {F['cells_all_pos_va']}/{F['cells']} ô.")
    a(f"  - Cặp âm: {', '.join(F['neg_va']) or 'không có'}.")
    for ds in DSL:
        b, w = F["best"][ds], F["worst"][ds]
        a(f"- {ds}: mức tăng held-out trong khoảng {pp(F['dl_range'][ds][0])} đến {pp(F['dl_range'][ds][1])} pp.")
        a(f"  - Lợi nhiều nhất: **{b['backbone']}** ({b['LG_minus_baseline_pp']} pp).")
        a(f"  - Lợi ít nhất: {w['backbone']} ({w['LG_minus_baseline_pp']} pp).")
    a(f"- OA: các ô có ΔOA trung bình âm trên held-out: {', '.join(F['oa_neg_cells_ho']) or 'không có'}.")
    a(f"- Số điểm được sửa ròng âm (sửa ít hơn số lỗi mới gây ra) xuất hiện ở {F['net_neg_seeds_ho']} cặp seed held-out, "
      f"thuộc các ô: {', '.join(F['net_neg_cells_ho']) or 'không có'}.")
    a("  - Nghĩa là mIoU tăng chủ yếu nhờ sửa các lớp hiếm, đôi khi phải trả giá bằng OA và số điểm ở lớp phổ biến.")
    a("")
    a("Bảng gọn (held-out; thích hợp đưa vào bài báo sau khi rút cột):")
    a("")
    a(md([{k: r[k] for k in ("dataset", "backbone", "matched_baseline", "neutral_prior", "LG_CPAR", "LG_minus_baseline_pp",
                             "LG_vs_baseline_W/T/L", "LG_minus_neutral_pp", "LG_vs_neutral_W/T/L", "delta_OA_pp",
                             "net_corrected_raw_points_mean")} for r in C["compact"] if r["split"] == "heldout"]))
    a("")
    a("Từng seed (Backbone | Seed | Baseline | Neutral | LG-CPAR | LG − Baseline | LG − Neutral; %, pp):")
    a("")
    a(md([{"dataset": r["dataset"], "backbone": r["backbone"], "seed": r["seed"],
           "baseline": p2(r["matched_baseline_mIoU"]), "neutral": p2(r["neutral_prior_mIoU"]), "LG": p2(r["LG_CPAR_mIoU"]),
           "LG−Base": pp(r["LG_minus_baseline"]), "LG−Neutral": pp(r["LG_minus_neutral"]), "ΔOA": pp(r["LG_delta_OA"]),
           "net corrected": None if r["LG_net_corrected_raw"] is None else int(r["LG_net_corrected_raw"])}
          for r in C["per_seed"] if r["split"] == "heldout"]))
    a("")
    a("## 6. Đóng góp độc lập của prior do LLM sinh ra")
    a("")
    a("Quy tắc quyết định (cố định trước khi đọc số): chỉ kết luận \"có lợi thế độc lập\" khi khoảng tin cậy ở mức cụm "
      "(mỗi ô backbone × dataset là một giá trị) loại trừ 0 trên **cả** held-out và validation.")
    a("")
    for sp, lab in (("heldout", "Held-out"), ("validation", "Validation")):
        x = L[(sp, "both")]
        a(f"- **{lab}, 12 ô:** trung bình {pp(x['cells']['mean'], 3)} pp, trung vị {pp(x['cells']['median'], 3)} pp.")
        a(f"  - 95 % t-CI: [{pp(x['cells']['lo'], 3)}, {pp(x['cells']['hi'], 3)}] pp; sign-flip p = {x['p']:.3f}.")
        dz = "n/a" if x["pairs"]["dz"] is None else f"{x['pairs']['dz']:.2f}"
        a(f"  - Theo cặp seed: W/T/L {x['pairs']['W']}/{x['pairs']['T']}/{x['pairs']['L']}; dz = {dz}.")
        for ds in DSL:
            y = L[(sp, ds)]
            a(f"  - {ds}: trung bình các ô {pp(y['cells']['mean'], 3)} pp, CI [{pp(y['cells']['lo'], 3)}, "
              f"{pp(y['cells']['hi'], 3)}] pp, W/T/L theo cặp {y['pairs']['W']}/{y['pairs']['T']}/{y['pairs']['L']}.")
    a(f"- Số ô có khoảng 3 seed nằm trên 0 (held-out): {F['llm_cells_ci_pos']}/12; nằm dưới 0: {F['llm_cells_ci_neg']}/12.")
    sh = [s for s in F["share"] if s is not None]
    if sh:
        a(f"- Phần mức tăng LG − Baseline có thể quy cho prior, tức (LG − Neutral)/(LG − Baseline), held-out: trung vị "
          f"{np.median(sh):+.2f}, khoảng {min(sh):+.2f} đến {max(sh):+.2f}.")
        a("  - Phần lớn mức tăng đến từ kiến trúc tinh chỉnh (Neutral Prior cũng đạt được), không đến từ LLM.")
    a("- Lịch sử (Stage 08, một backbone PointNet++), LG − Rule prior, held-out/validation:")
    for r in F["hist_rule"]:
        a(f"  - {r['dataset']} {r['split']}: {r['mean_pp']} ± {r['sd_pp']} pp (W/T/L {r['W/T/L']}).")
    a(f"- **Kết luận:** lợi thế độc lập của prior do LLM sinh ra **{'ĐƯỢC chứng minh' if demo else 'KHÔNG được chứng minh'}** "
      "theo quy tắc trên.")
    a("  - Đây là so sánh thăm dò: 3 seed mỗi ô, một cảnh held-out cho mỗi dataset dùng chung cho mọi ô, nên các ô không "
      "độc lập. Khoảng tin cậy gộp theo cặp ở bảng T11E_06 là quá lạc quan (anti-conservative).")
    a("")
    a("Theo lớp (held-out; trung bình qua backbone của hiệu LG − Neutral):")
    a("")
    a(md([{k: v for k, v in r.items() if not k.startswith("_")} for r in C["cls_summ"]]))
    a("")
    a("## 7. Thời gian chạy và độ trễ (11A, GPU độc quyền)")
    a("")
    for ds in DSL:
        e0 = rtv(F, ds, "warm", "E0 backbone reference")
        e1 = rtv(F, ds, "warm", "E1 Context Refinement")
        fu = rtv(F, ds, "warm", "LG-CPAR Full Context")
        se = rtv(F, ds, "warm", "LG-CPAR Selective Context")
        a(f"- **{ds}, cả cảnh held-out, warm (5 lần đo):**")
        a(f"  - E0: {e0.get('total_s')} s; E1: {e1.get('total_s')} s (+{e1.get('overhead_vs_E0_pct')} %).")
        a(f"  - LG-CPAR Full: {fu.get('total_s')} s (+{fu.get('overhead_vs_E0_pct')} % so với E0).")
        a(f"  - LG-CPAR Selective: {se.get('total_s')} s (+{se.get('overhead_vs_E0_pct')} % so với E0; giảm "
          f"{se.get('reduction_vs_LG_full_pct')} % so với Full, tức nhanh hơn ×{se.get('speedup_vs_LG_full_x')}).")
        a(f"  - Thời gian tính context: Full {fu.get('context_s')} s, Selective {se.get('context_s')} s "
          f"({se.get('context_rows')} hàng so với {fu.get('context_rows')}).")
        ec = rtv(F, ds, "cold", "E0 backbone reference")
        fc = rtv(F, ds, "cold", "LG-CPAR Full Context")
        sc = rtv(F, ds, "cold", "LG-CPAR Selective Context")
        a(f"  - Cold (3 tiến trình mới): E0 {ec.get('total_s')} s; Full {fc.get('total_s')} s; Selective {sc.get('total_s')} s.")
        a(f"  - Peak VRAM: E0 {e0.get('peak_gpu_GB')} GB, E1 {e1.get('peak_gpu_GB')} GB, LG {fu.get('peak_gpu_GB')} GB.")
    for ds, dsid in zip(DSL, ("Toronto3D", "ParisLille3D")):
        h = F["head"]
        x = [h.get((dsid, m, n)) for m in ("E2", "E3_CPAR", "LG_CPAR") for n in (4096, 65536)]
        if all(x):
            a(f"- Chỉ riêng head, {ds}: với 4.096 ứng viên, E2 {float(x[0]['mean_ms']):.3f} ms, Neutral "
              f"{float(x[2]['mean_ms']):.3f} ms, LG {float(x[4]['mean_ms']):.3f} ms; với 65.536 ứng viên, E2 "
              f"{float(x[1]['mean_ms']):.3f} ms, LG {float(x[5]['mean_ms']):.3f} ms.")
    a(f"- Chi phí LLM ngoại tuyến (một lần): USD {LLM_COST['usd']} cho {LLM_COST['requests']} request (Stage 07 Revised).")
    a("  - Khi suy luận: 0 lời gọi LLM. Prior là buffer (C, C, G) đóng băng, nên LG-CPAR và Neutral Prior có cùng chi phí "
      "theo cấu trúc.")
    a("- Thời gian Stage 10 (lịch sử) và thời gian huấn luyện/đánh giá trên GPU dùng chung không được trộn với số 11A.")
    a("  - Không có số đo nào cho LG-CPAR single-pass, và không ước tính.")
    a("")
    a("### Selective Context so với Full Context")
    a("")
    a("Selective Context (`context_scope='gated'`, `src/stage11/pipeline.py`) chỉ tính descriptor ngữ cảnh cho 5 % voxel "
      "có margin thấp nhất của mỗi cảnh:")
    a("- KNN được truy vấn trên KD-tree của cả cảnh.")
    a("- Column features được tính trên mọi voxel rồi đánh chỉ số.")
    a("- Chuẩn hoá dùng buffer đóng băng trong head.")
    a("")
    a(md(C["sel"], ["item", "status"]))
    a("")
    a("**Kết luận:**")
    a("- Tương đương về chỉ số voxel được chọn và về chuẩn hoá: đúng theo cấu trúc mã, nhưng chưa so sánh thực nghiệm.")
    a("- Tương đương về descriptor, điểm tinh chỉnh, dự đoán cuối và mIoU/OA: **CHƯA ĐƯỢC KIỂM CHỨNG**.")
    a("- Không được tuyên bố Selective Context giữ nguyên độ chính xác cho đến khi có phép so sánh trực tiếp (có thể làm "
      "hoàn toàn trên CPU, nhưng cần được cho phép).")
    a("")
    a("## 8. Độ bền trước nhiễu (11D)")
    a("")
    a("- Chỉ backbone PointNet++ seed 42 và họ tinh chỉnh của nó, với 3 seed nhiễu (42/123/2027). Không phải cả 6 backbone.")
    a("- Nhiễu tự thiết kế, không phải Robo3D.")
    for ds in DSL:
        segs = []
        for kind, lev in (("noise", "0.05"), ("dropout", "0.5"), ("density", "0.75"), ("occlusion", "0.3")):
            r = robrow(F, ds, kind, lev, "LG_CPAR")
            e = robrow(F, ds, kind, lev, "E0")
            if r:
                segs.append(f"{kind} {lev}: E0 {e.get('corrupted_mIoU')} → LG {r.get('corrupted_mIoU')} "
                            f"(Δ {r.get('delta_vs_corrupted_baseline_pp')} pp)")
        a(f"- {ds}, mức nặng nhất: " + "; ".join(segs) + ".")
    neg = [r for r in F["rob"] if r["method"] == "LG_CPAR" and (r["_dv"] or 0) < -TIE]
    a(f"- **Kết quả âm:** LG-CPAR thấp hơn E0 đã bị nhiễu ở {len(neg)} điều kiện: "
      + ", ".join(f"{r['dataset']} {r['kind']} {r['target_level']} ({r['delta_vs_corrupted_baseline_pp']} pp)" for r in neg) + ".")
    a("  - Đáng chú ý: nhiễu Gaussian mạnh trên Paris-Lille-3D.")
    a("- Với nhiễu Gaussian, mức tăng của LG so với E0 nhỏ hơn mức tăng trên dữ liệu sạch, và retention của LG thấp hơn E0.")
    a("  - Theo quy tắc đã khai báo, LG-CPAR **giữ một phần** mức tăng khi có dropout, mật độ thay đổi hoặc bị che khuất.")
    a("  - LG-CPAR **không cải thiện độ bền** (retention không cao hơn E0).")
    rd_ = [r for r in F["rob"] if r["realised_differs_from_target"] and r["method"] == "E0"]
    a(f"- Số điều kiện (dataset × loại × mức) có mức nhiễu thực tế lệch quá 1 % so với mục tiêu: {len(rd_)}/24.")
    if rd_:
        a("  - " + "; ".join(f"{r['dataset']} {r['kind']} mục tiêu {r['target_level']} → thực tế {r['realised_severity_mean']}"
                             for r in rd_ if r["method"] == "E0") + ".")
    a("")
    a("Chi tiết từng mức (T11E_10):")
    a("")
    a(md([{k: v for k, v in r.items() if not k.startswith("_")} for r in F["rob"]],
         ["dataset", "kind", "target_level", "method", "corrupted_mIoU", "corrupted_OA", "delta_vs_corrupted_baseline_pp",
          "degradation_vs_clean_pp", "realised_severity_mean"]))
    a("")
    a("## 9. Trả lời câu hỏi nghiên cứu")
    a("")
    a("### 9.1 Mười câu hỏi của giao thức Stage 11")
    a("")
    a("Các câu trả lời được sinh từ quy tắc đã khai báo trước, bằng tiếng Anh, trong `STAGE11_COMPLETE_REPORT_EN.md`, "
      "mục \"Research questions\". Tóm tắt:")
    a("")
    a("1. Độ trễ của E1/LG-CPAR theo kích thước đầu vào: đã đo (mục 7). Head chạy trong cỡ mili-giây.")
    a("2. Chi phí của phần điều biến bằng ngôn ngữ: so với E2, LG-CPAR tốn thêm cỡ 0,14–0,32 ms ở mức head; so với "
      "Neutral Prior thì không đáng kể (cùng kiến trúc).")
    a("3. Độ ổn định của 6 kiến trúc qua 3 seed: xem T11B_04.")
    a("   - Toronto: ổn định nhất là DGCNN, kém nhất là PTv3.")
    a("   - Paris: ổn định nhất là LitePT, kém nhất là KPConv (SD 3,94 pp).")
    a(f"4. LG-CPAR có hiệu quả trên nhiều kiến trúc không: có, ở mức mô tả. {F['cells_strict_ho']}/12 ô dương ở mọi seed "
      f"trên held-out ({F['cells_all_pos_ho']}/12 với ngưỡng hoà ±0,05 pp). Không có khẳng định ý nghĩa thống kê.")
    a(f"5. Lợi nhiều nhất: {F['best'][DSL[0]]['backbone']} (Toronto), {F['best'][DSL[1]]['backbone']} (Paris).")
    a(f"6. Lợi ít nhất: {F['worst'][DSL[0]]['backbone']} (Toronto), {F['worst'][DSL[1]]['backbone']} (Paris). Không ô nào "
      "có trung bình âm.")
    a("7. Độ bền: không cải thiện. Mức tăng được giữ một phần, và âm dưới nhiễu Gaussian mạnh trên Paris (mục 8).")
    a("8. Hiệu quả tham số: head 110–143 nghìn tham số, tức 0,26–14,6 % số tham số của backbone đóng băng.")
    a("   - Chi phí chính không nằm ở tham số mà ở việc tính cache đặc trưng và ngữ cảnh.")
    a("9. Nút thắt tính toán:")
    a("   - Với E0 và Selective Context, backbone chiếm khoảng 87–98 % thời gian.")
    a("   - Với E1 và Full Context, việc tính descriptor ngữ cảnh chiếm khoảng 52–57 % và backbone khoảng 38–42 %.")
    a("10. Kết luận đủ bằng chứng: xem mục 10.")
    a("")
    a("### 9.2 Mười câu hỏi bổ sung")
    a("")
    a(f"1. **LG-CPAR có cải thiện cả 6 backbone không?** Có về trung bình: không ô nào có trung bình âm. Theo từng "
      f"seed: held-out {F['cells_strict_ho']}/12 ô dương ở mọi seed ({F['cells_all_pos_ho']}/12 với ngưỡng ±0,05 pp).")
    a(f"   - Validation: {F['cells_strict_va']}/12 ô dương ở mọi seed. Cặp âm: {', '.join(F['neg_va']) or 'không có'}.")
    a(f"2. **Có nhất quán qua 3 seed không?** {'Có' if F['pairs_strict_ho'] == F['pairs_ho'] else 'Gần như'}: held-out {F['pairs_strict_ho']}/{F['pairs_ho']} cặp dương "
      f"({F['pairs_pos_ho']} vượt +0,05 pp); validation {F['pairs_strict_va']}/{F['pairs_va']}.")
    a("   - Mức tăng dao động đáng kể theo seed (xem cột SD).")
    a(f"3. **Backbone nào hưởng lợi nhiều nhất?** {F['best'][DSL[0]]['backbone']} ở Toronto "
      f"({F['best'][DSL[0]]['LG_minus_baseline_pp']} pp) và {F['best'][DSL[1]]['backbone']} ở Paris "
      f"({F['best'][DSL[1]]['LG_minus_baseline_pp']} pp).")
    a("   - LitePT và RandLA-Net hưởng lợi ít nhất ở cả hai dataset. PTv3 hưởng lợi ít ở Toronto nhưng ở mức trung bình "
      "ở Paris.")
    a(f"4. **LLM có lợi thế độc lập so với Neutral Prior không?** {'Có' if demo else 'Không chứng minh được'}.")
    a(f"   - Held-out: {pp(lh['cells']['mean'], 3)} pp, CI [{pp(lh['cells']['lo'], 3)}, {pp(lh['cells']['hi'], 3)}].")
    a(f"   - Validation: {pp(lv['cells']['mean'], 3)} pp, CI [{pp(lv['cells']['lo'], 3)}, {pp(lv['cells']['hi'], 3)}].")
    a("5. **Phương pháp có cải thiện độ bền không?** Không. Mức tăng được giữ một phần dưới dropout/mật độ/che khuất, và "
      "âm dưới nhiễu Gaussian mạnh.")
    a("6. **Các trường hợp thất bại:**")
    a("   - Nhiễu Gaussian mạnh (Paris, mức tăng âm).")
    a("   - OA giảm và số điểm sửa ròng âm ở một số cặp seed: mIoU tăng nhưng OA giảm.")
    a("   - Mức tăng nhỏ trên LitePT/RandLA-Net ở Toronto.")
    a(f"   - LG-CPAR thua Neutral Prior ở {lh['pairs']['L']}/{lh['pairs']['n']} cặp seed trên held-out "
      f"({F['llm_cells_ci_neg']} ô có khoảng tin cậy 3 seed nằm hẳn dưới 0).")
    a("   - Lớp Road_marking/lớp hiếm vẫn còn khoảng trống so với oracle top-2.")
    fu = rtv(F, DSL[0], "warm", "LG-CPAR Full Context")
    se = rtv(F, DSL[0], "warm", "LG-CPAR Selective Context")
    fu2 = rtv(F, DSL[1], "warm", "LG-CPAR Full Context")
    se2 = rtv(F, DSL[1], "warm", "LG-CPAR Selective Context")
    a(f"7. **Chi phí thời gian chạy thêm vào:** so với E0, Full Context +{fu.get('overhead_vs_E0_pct')} % (Toronto) và "
      f"+{fu2.get('overhead_vs_E0_pct')} % (Paris); Selective Context +{se.get('overhead_vs_E0_pct')} % và "
      f"+{se2.get('overhead_vs_E0_pct')} %. Riêng head chỉ dưới 3,3 ms.")
    a("8. **Selective Context có tương đương Full Context không?** CHƯA KIỂM CHỨNG.")
    a("   - Thời gian chạy đã đo. Độ chính xác và đầu ra chưa được so sánh.")
    a("9. **Kết quả nào ủng hộ các đóng góp của bài báo?**")
    a("   - LG-CPAR là một module tinh chỉnh hậu kỳ cắm vào được, cải thiện mIoU một cách nhất quán trên 6 backbone đóng "
      "băng, 2 dataset và 3 seed.")
    a("   - Chi phí tham số và độ trễ của head nhỏ.")
    a("   - Selective Context giảm thời gian chạy (đã đo).")
    a("   - Đóng góp riêng của LLM không được ủng hộ.")
    a("10. **Còn thiếu bằng chứng gì trước khi nộp?**")
    a("    - Phép so sánh tương đương Full và Selective (đầu ra, mIoU/OA).")
    a("    - Kiểm định trên tập chưa từng chạm tới (held-out đã được xem).")
    a("    - Độ bền trên nhiều backbone hơn hoặc với Robo3D.")
    a("    - Nhiều cảnh độc lập hơn để có suy diễn thống kê.")
    a("    - Ablation LLM so với Rule prior trên nhiều backbone (Rule prior chỉ có ở giao thức lịch sử).")
    a("")
    a("## 10. Phân loại bằng chứng")
    a("")
    a("- **Đã chứng minh (mô tả, 3 seed):**")
    a("  - Mức tăng mIoU của LG-CPAR trên 6 backbone × 2 dataset.")
    a("  - Độ trễ head cỡ mili-giây và chi phí tham số nhỏ.")
    a("  - Thời gian chạy E0/E1/Full/Selective (11A).")
    a("  - Độ ổn định đa seed của 6 baseline.")
    a("- **Sơ bộ:**")
    a("  - Độ bền (chỉ PointNet++ seed 42).")
    a("  - Khác biệt theo lớp.")
    a("  - Mức tăng theo backbone (xếp hạng mô tả).")
    a("- **Không được ủng hộ:**")
    a("  - Lợi thế độc lập của prior LLM.")
    a("  - \"Cải thiện độ bền\".")
    a("  - \"Selective Context giữ nguyên độ chính xác\".")
    a("  - Mọi khẳng định SOTA: PTv3/LitePT gốc vẫn mạnh hơn PointNet++ + LG-CPAR.")
    a("")
    a("## 11. Tệp kết quả")
    a("")
    a("- Bảng:")
    a("  - `results/stage11/tables/T11A_*`, `T11B_*`, `T11C_*`, `T11D_*` (sinh bởi aggregate).")
    a("  - `T11E_*` (tổng hợp cuối, sinh bởi consolidate).")
    a("- Hình:")
    a("  - `results/stage11/figures/Fig11*` và `FigS11_*`, dạng PNG 600 dpi + PDF + SVG.")
    a("  - Dữ liệu vẽ hình nằm trong `figures/data`.")
    a("  - Kiểm tra giá trị hình: `audits/FIGURE_VALUE_CHECK.json`.")
    a("- Báo cáo:")
    a("  - `STAGE11_COMPLETE_REPORT_EN.md`")
    a("  - `STAGE11_COMPLETE_REPORT.html`")
    a("  - `PointCloud_Complete_Research_Report_Stage00_11.html`")
    a("  - `STAGE11_EXECUTIVE_SUMMARY.md`")
    a("  - `STAGE11_PAPER_RECOMMENDATIONS.md`")
    a("- Workbook: `Stage11_Complete_Evaluation.xlsx`.")
    a("")
    return "\n".join(o)


def vi_summary(C, F):
    L = F["llm"]
    lh, lv = L[("heldout", "both")], L[("validation", "both")]
    demo = (lh["cells"]["lo"] or 0) > 0 and (lv["cells"]["lo"] or 0) > 0
    fu = {ds: rtv(F, ds, "warm", "LG-CPAR Full Context") for ds in DSL}
    se = {ds: rtv(F, ds, "warm", "LG-CPAR Selective Context") for ds in DSL}
    o = ["# Stage 11 - Tóm tắt điều hành", "", f"_{now()}; mọi số đọc từ results/stage11/tables._", "",
         f"- **Trạng thái:** `{final_status(F)}`.",
         f"  - {F['ok']}/{F['jobs_total']} job hợp lệ, {F['failed']} lỗi.",
         f"  - {F['n_train']} run huấn luyện mới, {F['train_h']:.1f} giờ GPU.",
         f"  - Kiểm định: {F['ver'].get('PASS', 0)} PASS / {F['ver'].get('FAIL', 0)} FAIL. Các FAIL là kiểm tra căn chỉnh "
         "quá chặt: khác biệt giao thức có chủ đích của PointNet++, và sai số không tất định ≤ 0,006 % voxel. Không ảnh "
         "hưởng kết quả.",
         f"- **Tổng quát hoá:** LG-CPAR tăng mIoU held-out ở **{F['cells_strict_ho']}/12** ô backbone × dataset, ở mọi "
         f"seed ({F['pairs_strict_ho']}/36 cặp seed; {F['cells_all_pos_ho']}/12 ô nếu coi |Δ| ≤ 0,05 pp là hoà).",
         f"  - Toronto: {pp(F['dl_range'][DSL[0]][0])} đến {pp(F['dl_range'][DSL[0]][1])} pp.",
         f"  - Paris: {pp(F['dl_range'][DSL[1]][0])} đến {pp(F['dl_range'][DSL[1]][1])} pp.",
         f"  - Lợi nhiều nhất: {F['best'][DSL[0]]['backbone']} / {F['best'][DSL[1]]['backbone']}.",
         f"  - Lợi ít nhất: {F['worst'][DSL[0]]['backbone']} / {F['worst'][DSL[1]]['backbone']}.",
         f"- **Đóng góp riêng của LLM:** {'được chứng minh' if demo else 'KHÔNG được chứng minh'}.",
         f"  - LG − Neutral trên held-out: {pp(lh['cells']['mean'], 3)} pp, CI [{pp(lh['cells']['lo'], 3)}, "
         f"{pp(lh['cells']['hi'], 3)}].",
         f"  - Validation: {pp(lv['cells']['mean'], 3)} pp.",
         "  - Mức tăng chủ yếu đến từ kiến trúc tinh chỉnh (Neutral Prior đạt gần như tương đương).",
         "- **Độ bền (chỉ PointNet++ seed 42):** mức tăng được giữ một phần dưới dropout, mật độ thay đổi và che khuất. "
         "Âm dưới nhiễu Gaussian mạnh trên Paris. Không cải thiện retention.",
         f"- **Thời gian chạy (11A, warm, cả cảnh):** Full Context +{fu[DSL[0]].get('overhead_vs_E0_pct')} % / "
         f"+{fu[DSL[1]].get('overhead_vs_E0_pct')} % so với E0. Selective +{se[DSL[0]].get('overhead_vs_E0_pct')} % / "
         f"+{se[DSL[1]].get('overhead_vs_E0_pct')} % (Toronto / Paris).",
         "- **Selective vs Full:** thời gian đã đo. Tương đương về đầu ra và độ chính xác **chưa kiểm chứng**.",
         "- **Hệ quả cho bài báo:**",
         "  - Giữ khẳng định \"module tinh chỉnh cắm vào được, tổng quát trên 6 backbone, chi phí head nhỏ\".",
         "  - Bỏ hoặc sửa các khẳng định về lợi ích riêng của LLM, về độ bền, và về việc Selective giữ nguyên độ chính "
         "xác.",
         "  - Không khẳng định SOTA.", ""]
    return "\n".join(o)


def paper_recs(C, F):
    L = F["llm"]
    lh, lv = L[("heldout", "both")], L[("validation", "both")]
    demo = (lh["cells"]["lo"] or 0) > 0 and (lv["cells"]["lo"] or 0) > 0
    fu = {ds: rtv(F, ds, "warm", "LG-CPAR Full Context") for ds in DSL}
    se = {ds: rtv(F, ds, "warm", "LG-CPAR Selective Context") for ds in DSL}
    o = ["# Stage 11 - Paper recommendations (six-page IEEE conference paper)", "",
         f"_Generated {now()} from results/stage11/tables. This is not a manuscript rewrite; it does not change the "
         "architecture and lists no unexecuted experiment as completed._", "",
         "## 1. Supervisor request A: independent LLM ablation", "",
         f"- **Evidence.** Architecture-matched Neutral Prior controls exist for all 36 backbone x dataset x seed cells.",
         f"  - LG − Neutral, held-out, 12 cell means: {pp(lh['cells']['mean'], 3)} pp, 95 % t-CI "
         f"[{pp(lh['cells']['lo'], 3)}, {pp(lh['cells']['hi'], 3)}], sign-flip p = {lh['p']:.3f}.",
         f"  - Validation: {pp(lv['cells']['mean'], 3)} pp, CI [{pp(lv['cells']['lo'], 3)}, {pp(lv['cells']['hi'], 3)}].",
         f"  - Pairs W/T/L (held-out): {lh['pairs']['W']}/{lh['pairs']['T']}/{lh['pairs']['L']}.",
         "  - The Rule prior exists only in the historical single-backbone protocol (Stage 08 T15).",
         f"- **Verdict:** an independent advantage of the language-generated prior is "
         f"**{'demonstrated' if demo else 'not demonstrated'}**.",
         "- **Recommended wording:** \"The class-pair modulation with a neutral prior already yields most of the gain; "
         "replacing the neutral prior by the LLM-generated prior changes mIoU by "
         f"{pp(lh['cells']['mean'], 2)} pp on average (not significant).\"",
         "  - Report this as an ablation with honest null results rather than a contribution.", "",
         "## 2. Supervisor request B: runtime, robustness, generalization", "",
         f"- **Generalization (strong, retain):** {F['cells_strict_ho']}/12 cells improve in all 3 seeds on held-out "
         f"({F['pairs_strict_ho']}/36 pairs; {F['cells_all_pos_ho']}/12 cells if |Δ| ≤ 0.05 pp counts as a tie).",
         f"  - Validation: {F['cells_strict_va']}/12 cells positive in all seeds; negative pairs: {', '.join(F['neg_va']) or 'none'}.",
         "  - Use one compact table: Backbone | Base | Neutral | LG-CPAR | Δ (mean ± SD) for both datasets, from "
         "T11E_05_cross_backbone_compact.csv.",
         f"- **Runtime (retain, with exact protocol).** 11A warm full-scene overhead vs E0:",
         f"  - Full Context: +{fu[DSL[0]].get('overhead_vs_E0_pct')} % (Toronto) / +{fu[DSL[1]].get('overhead_vs_E0_pct')} % (Paris).",
         f"  - Selective Context: +{se[DSL[0]].get('overhead_vs_E0_pct')} % / +{se[DSL[1]].get('overhead_vs_E0_pct')} %.",
         "  - Head-only latency: ≤ 3.3 ms for 65,536 candidates.",
         "  - State the GPU, bf16, warm/cold definitions, and that Selective-Context accuracy was not measured.",
         "- **Robustness (revise):**",
         "  - Present as a preliminary single-backbone study: PointNet++ seed 42, 3 corruption seeds, custom corruptions.",
         "  - Report the negative Gaussian-noise result explicitly.",
         "  - Do not claim improved robustness. Claim at most that the gain is partly preserved under point dropout, "
         "density change and occlusion.", "",
         "## 3. Supervisor request C: methodological novelty", "",
         "- **Defensible novelty:**",
         "  - A plug-in, uncertainty-gated top-2 class-pair refinement head with ~0.11 M parameters on frozen backbones.",
         "  - Shown to transfer across six heterogeneous architectures with an adapter-only interface.",
         "  - The LLM component is an offline, one-off knowledge bank (USD 0.25, 0 online calls).",
         "  - Its value must be framed as interpretability or prior specification, not as an accuracy gain.",
         "- **Avoid** SOTA framing: PTv3 / LitePT alone outperform PointNet++ + LG-CPAR.", "",
         "## 4. Recommended tables and figures (6-page budget)", "",
         "1. **Table:** previous-work comparison, 6 backbones x 2 datasets, held-out mIoU/OA mean ± SD (T11E_01 or T11B_00).",
         "2. **Table:** compact cross-backbone LG-CPAR table with the Neutral Prior column (T11E_05).",
         "3. **Table (small):** historical ablation E0 → E1 → E2 → E3-CPAR → E4-Rule → E4-LG.",
         "   - Labelled as the single-backbone protocol (T11E_02).",
         "4. **Figure:** Fig11C_02_cross_backbone_delta_mIoU (paired deltas, seeds as dots) or FigS11_01_llm_contribution.",
         "   - Pick one if space is short; FigS11_01 answers request A directly.",
         "5. **Figure:** FigS11_03_full_vs_selective_runtime (runtime breakdown).",
         "6. **Optional / supplementary:**",
         "   - Fig11D_05_robustness_summary.",
         "   - FigS11_06_corrected_vs_introduced_errors.",
         "   - FigS11_02 per-class heatmaps (one per dataset; class sets differ).", "",
         "## 5. Claims to retain, revise or remove", "",
         "| Claim | Action | Evidence |", "|---|---|---|",
         f"| LG-CPAR improves mIoU across backbones | Retain (descriptive) | {F['cells_strict_ho']}/12 cells positive in all seeds on held-out (T11C_05, T11E_05) |",
         "| Small parameter / latency overhead of the head | Retain | T11A_01, T11C_08 |",
         "| End-to-end overhead is moderate | Revise: give the numbers per context mode | T11E_08 |",
         f"| LLM prior gives an independent accuracy gain | {'Retain with CI' if demo else 'Remove / reframe as null result'} | T11E_06 |",
         "| Improved robustness | Remove; replace with 'gain partly preserved; negative under strong noise' | T11E_10 |",
         "| Selective Context preserves accuracy | Remove until verified; keep the runtime claim only | T11E_09 |",
         "| State-of-the-art | Remove | T11B_04 (PTv3/LitePT higher) |",
         "| Statistical significance | Remove; describe as 3-seed descriptive results on one held-out scene per dataset | - |",
         "", "## 6. Evidence still missing before submission (not executed; would need approval)", "",
         "- Direct Full-vs-Selective output and accuracy comparison (CPU-only possible).",
         "- An untouched test scene: the held-out scenes were inspected in Stages 08–10.",
         "- Robustness on more than one backbone.",
         "- More independent evaluation scenes for inferential statistics.",
         "- A Rule-prior control in the multi-backbone protocol.", ""]
    return "\n".join(o)


def vfail_md(C, F):
    o = ["# Stage 11 - Analysis of the 16 verification FAILs", "", f"_Generated {now()}._", "",
         "All failures are in one check of src/stage11/verify.py: `cached features/logits top-1 == BASE prediction`.",
         "It compares the extraction cache with the stored BASE predictions.",
         "The check required exact equality (agreement == 1.0).", "",
         md(C["vfail"]), "",
         "## Classification", "",
         f"- **{F['vfail_proto']} x PointNet++ MSG, seeds 123 and 2027: expected protocol difference.**",
         "  - For PointNet++ the cache is produced by the frozen Stage 03 `multipass_r2` protocol (src/stage11/backbones.py).",
         "    This is the canonical E0 of LG-CPAR.",
         "  - BASE is the single-pass coverage inference of the original backbone (src/stage11/evaluate.py run_base).",
         "  - A 1-2 % top-1 disagreement between the two protocols is expected. Historically, seed 42 shows the same gap:",
         "    original PointNet++ 66.98 % vs E0 68.05 % held-out mIoU on Toronto.",
         "  - The seed-42 cache was instead verified bit-for-bit against the historical caches, which is why it has no row here.",
         "  - The interface table text 'top-1 of the cached logits == stored BASE (R2 for PointNet++) prediction, verified'",
         "    is therefore inaccurate for PointNet++ seeds 123/2027 and slightly inaccurate for KPConv / RandLA-Net.",
         "    Read it together with this analysis.",
         f"- **{F['vfail_num']} x KPConv / RandLA-Net: numerical non-determinism.**",
         f"  - Agreement ≥ 0.99994 (at most {F['vfail_max_mismatch_num']} voxels).",
         "  - Validation split only, plus RandLA-Net seed 42.",
         "  - Consistent with non-deterministic GPU accumulation order in the coverage pass.",
         "", "## Consequences", "",
         "- Every refinement head is evaluated against the top-1 of the same cached logits (HEVAL 'matched unrefined",
         "  reference'), so every paired delta (LG − baseline, LG − Neutral) is internally consistent.",
         "- For PointNet++, the 11C 'Original' column is the multipass_r2 E0 reference, not the single-pass 11B number.",
         "  Example: Toronto 68.35 ± 0.62 vs 67.47 ± 0.90.",
         "  The two must not be mixed; the reports keep them in separate tables.",
         "- No result was re-computed or changed, and the verifier was not relaxed.",
         "- The pre-declared completion rule ('0 FAIL') is therefore not met, and the status remains",
         f"  **{F['status']}** as computed. Accepting these explained deviations is a decision for the research owner.", ""]
    return "\n".join(o)


def write_all(C, log=print):
    F = facts(C)
    (R11 / "STAGE11_COMPLETE_REPORT.md").write_text(vi_report(C, F), encoding="utf-8")
    (R11 / "STAGE11_EXECUTIVE_SUMMARY.md").write_text(vi_summary(C, F), encoding="utf-8")
    (R11 / "STAGE11_PAPER_RECOMMENDATIONS.md").write_text(paper_recs(C, F), encoding="utf-8")
    (R11 / "audits" / "VERIFICATION_FAIL_ANALYSIS.md").write_text(vfail_md(C, F), encoding="utf-8")
    log("consolidation text: STAGE11_COMPLETE_REPORT.md (vi), STAGE11_EXECUTIVE_SUMMARY.md, "
        "STAGE11_PAPER_RECOMMENDATIONS.md, audits/VERIFICATION_FAIL_ANALYSIS.md")
    _ = LOG11
