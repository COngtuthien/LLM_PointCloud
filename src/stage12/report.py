"""Stage 12 report builder: tables, figures, the Vietnamese and English reports, HTML, workbook, paper tables, the
combined Stage 00-12 HTML and the notebooks. Every sentence with a number is generated from the tables."""
from __future__ import annotations

import base64
import csv
import html
import re
import shutil
import subprocess

import numpy as np

from src.stage12.agg import PAIRS_H, SP, build, class_mean, stats
from src.stage12.common import (CONFIGS, DATASETS_, DS_LABEL, LOG, OUT, PROJECT_ROOT, RES, SEEDS, load_json, now, save_json)
from src.stage12.tables import TAB, fmt, md_table, tex_table

HIST = PROJECT_ROOT / "results/stage11f/PointCloud_Complete_Research_Report_Stage00_11F.html"
COMB = RES / "PointCloud_Complete_Research_Report_Stage00_12.html"
DSL = list(DS_LABEL.values())
VI = {"SUPPORTED": "được hỗ trợ", "UNSUPPORTED": "không được hỗ trợ", "INCONCLUSIVE": "chưa kết luận được", "PENDING": "chưa có đủ kết quả"}
EN = {"SUPPORTED": "supported", "UNSUPPORTED": "not supported", "INCONCLUSIVE": "inconclusive", "PENDING": "pending"}


def pm(m, s, d=2):
    return "N/A" if m is None else f"{m:.{d}f} ± {s:.{d}f}" if s is not None else f"{m:.{d}f}"


def sg(x, d=2):
    return "N/A" if x is None else f"{x:+.{d}f}"


# ------------------------------------------------------------------ compact display tables
def t_main(T, sp):
    return [{"Dataset": r["dataset"], "Variant": r["variant"], **{k: pm(r[f"{k} mean"], r[f"{k} SD"]) for k in ("mIoU", "OA", "mAcc", "Macro-F1")},
             "ΔmIoU vs Full": "-" if r["config"] == "A0" else pm(r["ΔmIoU mean"], r["ΔmIoU SD"]),
             "ΔmIoU t95": "-" if r["config"] == "A0" else f"[{sg(r['ΔmIoU t95 low'])}, {sg(r['ΔmIoU t95 high'])}]",
             "ΔmIoU tile95": "-" if r["config"] == "A0" else f"[{sg(r['ΔmIoU tile95 low'])}, {sg(r['ΔmIoU tile95 high'])}]",
             "Head params (trainable)": f"{r['head parameters']} ({r['trainable parameters']})",
             "Obtained by": "-" if r["config"] == "E0" else "inference only" if r["config"] == "A5" else "trained"} for r in T["abl"] if r["split"] == sp]


def t_ref(T, sp):
    return [{"Dataset": r["dataset"], "Variant": r["variant"], **{k: pm(r[f"{k} mean"], r[f"{k} SD"]) for k in
             ("Top-2 Coverage", "Correction Rate", "Regression Rate")}, **{k: f"{r[f'{k} mean']:.0f}" for k in
             ("corrected", "introduced", "net corrected")}} for r in T["abl"] if r["split"] == sp and r["config"] != "E0"]


def t_sens(T, w, sp):
    M = [r for r in T[w] if r["split"] == sp and r["seed"] == "mean"]
    D = {(r["dataset"], r[w]): r for r in T[w] if r["split"] == sp and r["seed"] == "SD"}
    return [{"Dataset": r["dataset"], w: r[w], **{k: pm(r[k], D[(r["dataset"], r[w])][k], 3 if "Rate" in k else 2) for k in
             ("mIoU", "OA", "Correction Rate", "Regression Rate", "selected voxels (%)", "switched voxels (%)")},
             "corrected": f"{r['corrected']:.0f}", "introduced": f"{r['introduced']:.0f}"} for r in M]


def t_hyp(T, sp="held-out"):
    return [{"H": r["hypothesis"], "Comparison": r["comparison"], "Dataset": r["dataset"], "seeds 42 / 123 / 2027":
             " / ".join(sg(r.get(f"seed {s}"), 3) for s in SEEDS) if "seed 42" in r else "-", "mean effect (pp)": sg(float(np.mean([r[f"seed {s}"] for s in SEEDS])) if "seed 42" in r else None, 3),
             "t95": f"[{sg(r['t95 low'], 3)}, {sg(r['t95 high'], 3)}]" if "t95 low" in r else "-",
             "tile95": f"[{sg(r['tile95 low'], 3)}, {sg(r['tile95 high'], 3)}]" if r.get("tile95 low") is not None else "-",
             "ΔOA (pp)": "-" if r["hypothesis"] == "H5" else sg(r.get("mean ΔOA (pp)"), 3), "Verdict": r["verdict"]} for r in T["hyp"] if r["split"] == sp]


def t_orc(T, sp="held-out"):
    out = []
    for ds in DSL:
        for sc in ("gate 5 %", "all voxels"):
            R = [r for r in T["orc"] if r["dataset"] == ds and r["split"] == sp and r["scope"] == sc and "LG-CPAR mIoU" in r]
            if len(R) == 3:
                f = lambda k: pm(*stats([r[k] for r in R]))  # noqa: E731
                out.append({"Dataset": ds, "Scope": sc, "E0 mIoU": f("E0 mIoU"), "LG-CPAR mIoU": f("LG-CPAR mIoU"),
                            "Voxel oracle mIoU": f("voxel oracle mIoU"), "Raw-point oracle mIoU (not attainable)": f("raw-point oracle mIoU (not attainable)"),
                            "Headroom left (pp)": f("remaining headroom mIoU"), "Voxel oracle OA": f("voxel oracle OA"),
                            "Errors outside Top-2 / E0 errors (%)": f"{100 * np.mean([r['errors outside Top-2 in scope'] / r['E0 errors'] for r in R]):.1f}"})
    return out


# ------------------------------------------------------------------ generated answers (en, vi)
def answers(S, T):
    A = {(r["dataset"], r["split"], r["config"]): r for r in T["abl"]}
    H = {(r["hypothesis"], r["dataset"], r["split"]): r for r in T["hyp"]}
    h = "held-out"
    ready = all((d, h, c) in A for d in DSL for c in ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"))
    if not ready:
        return [("Status", "Trạng thái", "The answers are generated when all configurations are evaluated.",
                 "Phần trả lời được sinh khi mọi cấu hình đã được đánh giá.")]
    dm = lambda d, c: f"{d} {sg(-A[(d, h, c)]['ΔmIoU mean'])} pp (t95 [{sg(-A[(d, h, c)]['ΔmIoU t95 high'])}, {sg(-A[(d, h, c)]['ΔmIoU t95 low'])}])"  # noqa: E731
    both = lambda c: "; ".join(dm(d, c) for d in DSL)  # noqa: E731
    vd = lambda k, L: "; ".join(f"{d}: {L[H[(k, d, h)]['verdict']]}" + (f" ({sg(H[(k, d, h)]['mean ΔmIoU (pp)'], 3)} pp)" if "mean ΔmIoU (pp)" in H[(k, d, h)] else "")  # noqa: E731
                                for d in DSL)
    sig = {d: [CONFIGS[c]["label"] for c in ("A1", "A2", "A3", "A4", "A6", "A7", "A8", "A5") if A[(d, h, c)]["ΔmIoU t95 high"] < 0] for d in DSL}
    sigt = "; ".join(f"{d}: {', '.join(v) or '-'}" for d, v in sig.items())
    g = lambda d, k: f"{A[(d, h, 'A0')][k + ' mean']:.2f}"  # noqa: E731
    cm = class_mean(T["cls"], h)
    from src.stage12.agg import FAM_LABEL
    top = {}
    for d in DSL:
        q = sorted(((v["ΔIoU vs E0"][0], k[2]) for k, v in cm.items() if k[0] == d and k[1] == FAM_LABEL["LG"] and "ΔIoU vs E0" in v), reverse=True)
        top[d] = q
    best = "; ".join(f"{d}: " + ", ".join(f"{n} {sg(x)}" for x, n in top[d][:3]) for d in DSL)
    worst = "; ".join(f"{d}: " + ", ".join(f"{n} {sg(x)}" for x, n in top[d][::-1][:2]) for d in DSL)
    P = {d: [r for r in T["pairs"] if r["dataset"] == d and r["split"] == h and r["config"] == "A0"] for d in DSL}
    bad = "; ".join(f"{d}: " + ", ".join(f"{r['Top-1']}→{r['Top-2']} {r['net (sum)'] / 3:+,.0f}" for r in sorted(P[d], key=lambda r: r["net (sum)"])[:3]) for d in DSL)
    O = {d: [r for r in T["orc"] if r["dataset"] == d and r["split"] == h] for d in DSL}
    orc = {d: (np.mean([r["remaining headroom mIoU"] for r in O[d] if r["scope"][0] == "g"]), np.mean([r["errors outside Top-2 in scope"] / r["E0 errors"] for r in O[d] if r["scope"][0] == "a"])) for d in DSL}
    nz = max((abs(r["difference (pp)"]) for r in T["noise"] if r["split"] == h), default=float("nan"))
    rng = lambda w: "; ".join(f"{d} {max(v) - min(v):.2f} pp" for d in DSL for v in [[r["mIoU"] for r in T[w] if r["dataset"] == d and r["split"] == "validation" and r["seed"] == "mean" and (w != "beta" or r[w] > 0)]])  # noqa: E731
    oa = "; ".join(f"{d} ΔmIoU {sg(A[(d, h, 'A0')]['mIoU mean'] - A[(d, h, 'E0')]['mIoU mean'])} / ΔOA {sg(A[(d, h, 'A0')]['OA mean'] - A[(d, h, 'E0')]['OA mean'])} pp" for d in DSL)
    cnt = lambda k: "; ".join(f"{d} {A[(d, h, 'A0')][k + ' mean']:,.0f}" for d in DSL)  # noqa: E731
    rate = lambda k: "; ".join(f"{d} {A[(d, h, 'A0')][k + ' mean']:.2f} %" for d in DSL)  # noqa: E731
    sup = lambda L: "; ".join(f"{k} {d}: {L[H[(k, d, h)]['verdict']]}" for k in ("H1", "H2", "H3", "H4", "H5", "H6") for d in DSL if (k, d, h) in H)  # noqa: E731
    return [
        ("1. Which components contribute?", "1. Thành phần nào thực sự có đóng góp?",
         f"Removing these components lowers held-out mIoU with a 95 % t interval below zero: {sigt}. For every other component the interval includes zero, so three seeds do not separate its effect from no effect.",
         f"Khi loại bỏ các thành phần sau, mIoU held-out giảm và khoảng t 95 % nằm hoàn toàn dưới 0: {sigt}. Với các thành phần còn lại, khoảng này chứa 0, nên ba seed chưa đủ để tách tác động của chúng khỏi mức không có tác động."),
        ("2. Is the contextual representation effective?", "2. Biểu diễn ngữ cảnh có hiệu quả không?",
         f"Gain of Full over the variant without the context branch: {both('A4')}. H1 (A3 over the backbone): {vd('H1', EN)}.",
         f"Mức tăng của Full so với bản không có nhánh ngữ cảnh: {both('A4')}. H1 (A3 so với backbone): {vd('H1', VI)}."),
        ("3. Geometric or semantic context?", "3. Ngữ cảnh hình học hay ngữ nghĩa đóng góp nhiều hơn?",
         f"Loss without geometry: {both('A6')}. Loss without neighbourhood semantics: {both('A7')}. (Positive = the component helps.)",
         f"Phần đóng góp của hình học: {both('A6')}. Phần đóng góp của ngữ nghĩa lân cận: {both('A7')}. (Dương = thành phần có ích.)"),
        ("4. Does class-pair modulation help?", "4. Điều biến theo cặp lớp có giúp ích không?",
         f"H2 (w/o LLM Prior over w/o Re-weighting): {vd('H2', EN)}. Full over w/o Adaptive Modulation: {both('A2')}.",
         f"H2 (bản không prior so với bản không re-weighting): {vd('H2', VI)}. Full so với bản không có điều biến học được: {both('A2')}."),
        ("5. Does the LLM prior help on its own?", "5. LLM prior có lợi ích độc lập không?",
         f"H3 (Full over the same architecture without the prior): {vd('H3', EN)}. For scale: training Full again with the same seed changed held-out mIoU by up to {nz:.2f} pp.", f"H3 (Full so với cùng kiến trúc không prior): {vd('H3', VI)}. Để so sánh: huấn luyện lại Full với cùng seed đã làm mIoU held-out thay đổi tới {nz:.2f} pp."),
        ("6. Correct prior or shuffled prior?", "6. Prior đúng có tốt hơn prior bị xáo trộn không?",
         f"H4: {vd('H4', EN)}. One fixed permutation was tested.", f"H4: {vd('H4', VI)}. Chỉ thử một hoán vị cố định."),
        ("7. Sensitivity to alpha, gamma, beta", "7. Độ nhạy với alpha, gamma, beta",
         f"Range of the seed-mean validation mIoU: alpha {rng('alpha')}; gamma {rng('gamma')}; beta (0.01 to 0.20) {rng('beta')}. H6: {vd('H6', EN)}.",
         f"Biên độ mIoU validation trung bình: alpha {rng('alpha')}; gamma {rng('gamma')}; beta (0,01 đến 0,20) {rng('beta')}. H6: {vd('H6', VI)}."),
        ("8. How far does Top-2 coverage limit the method?", "8. Top-2 Coverage giới hạn phương pháp đến đâu?",
         f"Coverage: {rate('Top-2 Coverage')}. " + "; ".join(f"{d}: {100 * orc[d][1]:.1f} % of the backbone errors lie outside Top-2, and {orc[d][0]:.2f} pp mIoU remain up to the voxel oracle inside the gate" for d in DSL) + ".",
         f"Độ phủ: {rate('Top-2 Coverage')}. " + "; ".join(f"{d}: {100 * orc[d][1]:.1f} % lỗi của backbone nằm ngoài Top-2, và còn {orc[d][0]:.2f} pp mIoU tới voxel oracle trong vùng gate" for d in DSL) + "."),
        ("9. Errors corrected", "9. Bao nhiêu lỗi được sửa?", f"Raw points per seed: {cnt('corrected')}. Correction Rate: {rate('Correction Rate')}.",
         f"Số điểm gốc trung bình mỗi seed: {cnt('corrected')}. Correction Rate: {rate('Correction Rate')}."),
        ("10. New errors introduced", "10. Bao nhiêu lỗi mới phát sinh?", f"Raw points per seed: {cnt('introduced')}. Regression Rate: {rate('Regression Rate')}. Net: {cnt('net corrected')}.",
         f"Số điểm gốc trung bình mỗi seed: {cnt('introduced')}. Regression Rate: {rate('Regression Rate')}. Net: {cnt('net corrected')}."),
        ("11. Classes that benefit most", "11. Lớp nào hưởng lợi nhiều nhất?", f"ΔIoU over E0 (pp): {best}. Smallest or negative: {worst}.",
         f"ΔIoU so với E0 (pp): {best}. Thấp nhất hoặc âm: {worst}."),
        ("12. Class pairs that cause failures", "12. Cặp lớp nào gây thất bại?", f"Largest net losses, raw points per seed: {bad}.", f"Tổn thất net lớn nhất, điểm gốc mỗi seed: {bad}."),
        ("13. mIoU and OA", "13. Đánh đổi mIoU và OA", f"Full over E0: {oa}. mIoU weights every class equally, OA weights points, so gains on rare classes can cost many points of large classes.",
         f"Full so với E0: {oa}. mIoU cho mọi lớp trọng số bằng nhau còn OA tính theo số điểm, nên lợi ích ở lớp hiếm có thể đi kèm mất nhiều điểm ở lớp lớn."),
        ("14. What the evidence supports", "14. Bằng chứng nào củng cố đóng góp của bài báo?", f"Predeclared rules, held-out: {sup(EN)}.", f"Theo quy tắc đặt trước, trên held-out: {sup(VI)}."),
        ("15. Limits to state in the paper", "15. Hạn chế cần ghi trong bài báo",
         "Three seeds only; one backbone family; one held-out scene per dataset, already examined in earlier stages; one shuffled permutation; "
         "E1 exists only on the seed-42 backbone; points are spatially correlated, so the tile bootstrap is conditional on the trained models.",
         "Chỉ có ba seed; một họ backbone; mỗi bộ dữ liệu một scene held-out và đã được xem ở các stage trước; chỉ một hoán vị prior; "
         "E1 chỉ có trên backbone seed 42; các điểm tương quan không gian nên bootstrap theo ô chỉ có giá trị có điều kiện trên các mô hình đã huấn luyện.")]


def revision(T):
    V = {(r["hypothesis"], r["dataset"]): r["verdict"] for r in T["hyp"] if r["split"] == "held-out"}
    name = {"H1": ("context refinement improves the backbone", "tinh chỉnh theo ngữ cảnh cải thiện backbone"),
            "H2": ("class-pair modulation adds accuracy", "điều biến theo cặp lớp tăng độ chính xác"),
            "H3": ("the LLM prior adds accuracy", "LLM prior tăng độ chính xác"),
            "H4": ("the correct prior beats a shuffled one", "prior đúng tốt hơn prior xáo trộn"),
            "H5": ("gating reduces newly introduced errors", "gating giảm lỗi mới phát sinh"),
            "H6": ("accuracy is stable over the tested grids", "độ chính xác ổn định trên các lưới đã thử")}
    out = []
    for h, (en, vi) in name.items():
        v = [V.get((h, d), "PENDING") for d in DSL]
        if "PENDING" in v:
            a, b = "pending", "chưa đủ kết quả"
        elif all(x == "SUPPORTED" for x in v):
            a, b = "can be claimed for both datasets", "có thể khẳng định cho cả hai bộ dữ liệu"
        elif "SUPPORTED" in v:
            a, b = f"claim only for {DSL[v.index('SUPPORTED')]}", f"chỉ khẳng định cho {DSL[v.index('SUPPORTED')]}"
        else:
            a, b = "do not claim; report the measured difference", "không khẳng định; chỉ báo cáo chênh lệch đo được"
        out.append({"claim / phát biểu": f"{en} / {vi}", **dict(zip(DSL, v)), "advice": a, "khuyến nghị": b})
    return out


FIGS_EN = {"Fig12_01": "Component ablation", "Fig12_02": "Hyper-parameter sensitivity", "Fig12_03": "Class-wise IoU", "Fig12_04": "Confusion matrices",
           "Fig12_05": "Confusion differences", "Fig12_06": "Corrected and introduced points", "Fig12_07": "Top-2 oracle", "Fig12_08": "Class pairs"}


def sections(S, T, figs, st, lang):
    vi = lang == "vi"
    t = lambda e, v: v if vi else e  # noqa: E731
    fg = lambda p: [("fig", f) for f in figs if f.startswith(p)]  # noqa: E731
    an, h = answers(S, T), "held-out"
    sec = [
        (t("Status and key answers", "Trạng thái và câu trả lời chính"), [("p", t(f"Status: {st['status']}. Jobs: {st['counts']}. Held-out results are the primary evidence; the held-out scenes were already used in Stages 08 to 11F.",
             f"Trạng thái: {st['status']}. Job: {st['counts']}. Kết quả held-out là bằng chứng chính; các scene held-out đã được dùng ở Stage 08 đến 11F."))] +
         [x for q in an for x in (("h", q[1] if vi else q[0]), ("p", q[3] if vi else q[2]))]),
        (t("Method notation and design", "Ký hiệu và thiết kế"), [("p", t("log w = alpha (tanh a - mean tanh a) + gamma P. alpha = 0.35 scales the learned class-pair modulation, gamma = 0.30 scales the frozen LLM prior, beta = 0.05 is the share of lowest-margin voxels refined per scene. A switch needs P(SWITCH) > 0.5.",
             "log w = alpha (tanh a - mean tanh a) + gamma P. alpha = 0,35 là hệ số điều biến học được theo cặp lớp, gamma = 0,30 là hệ số prior LLM đóng băng, beta = 0,05 là tỉ lệ voxel margin thấp nhất được tinh chỉnh trong mỗi scene. Chỉ đổi nhãn khi P(SWITCH) > 0,5.")),
             ("p", t("All variants share the same frozen backbone checkpoint and multipass_r2 cache per seed. A5 and beta are inference-only; all other changes are trained again. A3 is exactly the historical E2 module.",
                     "Với mỗi seed, mọi biến thể dùng chung một checkpoint backbone đóng băng và cache multipass_r2. A5 và beta chỉ suy luận; các thay đổi khác đều huấn luyện lại. A3 trùng hoàn toàn với module E2 cũ.")),
             ("table", [{"id": c, "variant": d["label"], "alpha": d["alpha"], "gamma": d["gamma"], "context": d["context"], "prior": d["bank"]} for c, d in CONFIGS.items() if c[0] == "A" and len(c) == 2])]),
        (t("Component ablation", "Ablation thành phần"), [("p", t("Mean ± sample SD of three seeds. t95 uses the three paired differences; tile95 resamples 25 m tiles and is conditional on the trained models.",
             "Trung bình ± SD mẫu của ba seed. t95 dùng ba hiệu số theo cặp; tile95 lấy mẫu lại các ô 25 m, có điều kiện trên các mô hình đã huấn luyện.")),
             ("table", t_main(T, h)), ("table", t_main(T, "validation"))] + fg("Fig12_01")),
        (t("Hypotheses", "Giả thuyết"), [("p", t("Rules were fixed before training (EXPERIMENT_PLAN.md). First table held-out, second validation. The effect is ΔmIoU, except H5: difference in the share of points made wrong (A5 minus A0).", "Quy tắc được cố định trước khi huấn luyện (EXPERIMENT_PLAN.md). Bảng đầu là held-out, bảng sau là validation. Hiệu ứng là ΔmIoU, riêng H5 là chênh lệch tỉ lệ điểm bị làm sai (A5 trừ A0).")),
             ("table", t_hyp(T)), ("table", t_hyp(T, "validation"))]),
        (t("Sensitivity", "Độ nhạy siêu tham số"), [("p", t("Main analysis on validation. No value was selected from these curves.", "Phân tích chính trên validation. Không chọn giá trị nào từ các đường cong này."))] +
             [x for w in ("alpha", "gamma", "beta") for x in [("table", t_sens(T, w, "validation"))] + fg(f"Fig12_02_sensitivity_{w}")]),
        (t("Top-2 refinement and errors", "Phân tích lỗi Top-2"), [("table", t_ref(T, h)), ("table", t_orc(T)),
             ("p", t("The oracle uses ground truth and is a bound, not a result. The raw-point oracle cannot be reached by a model that outputs one label per voxel.",
                     "Oracle dùng nhãn thật nên chỉ là cận phân tích, không phải kết quả. Raw-point oracle không thể đạt được bởi mô hình cho mỗi voxel một nhãn."))] + fg("Fig12_06") + fg("Fig12_07")),
        (t("Classes and class pairs", "Lớp và cặp lớp"), fg("Fig12_03") + fg("Fig12_08") + [("table", [{k: r[k] for k in ("dataset", "Top-1", "Top-2", "gated raw points (sum)", "gated Top-2 Coverage", "corrected (sum)", "introduced (sum)", "net (sum)", "seeds with net > 0")}
             for d in DSL for r in [x for x in T["pairs"] if x["dataset"] == d and x["split"] == h and x["config"] == "A0"][:8]]),
             ("p", t("Can any single context descriptor separate the two candidates inside the gate? 0.5 = no separation. These AUROC values describe association, not cause.",
                     "Có mô tả ngữ cảnh đơn lẻ nào tách được hai ứng viên trong vùng gate không? 0,5 = không tách được. Các giá trị AUROC này mô tả tương quan, không phải nguyên nhân.")),
             ("table", [r for r in T["desc"] if r["split"] == h])]),
        (t("Confusion matrices", "Ma trận nhầm lẫn"), [("p", t("Counts of three head seeds on the seed-42 backbone are summed, then normalised per row. This is the only family that contains E1. CSV files per seed are in tables/confusion.",
             "Cộng số đếm của ba head seed trên backbone seed 42 rồi chuẩn hoá theo hàng. Đây là nhóm duy nhất có E1. CSV từng seed nằm trong tables/confusion."))] + fg("Fig12_04") + fg("Fig12_05")),
        (t("Comparison with E1 on the fixed backbone", "So sánh với E1 trên backbone cố định"), [("p", t("SD is over head seeds, not over backbones; it must not be compared with the three-backbone SD.", "SD tính theo head seed chứ không theo backbone; không so sánh với SD của ba backbone độc lập.")),
             ("table", [{k: (fmt(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in T["fix"]])]),
        (t("Retraining noise", "Nhiễu khi huấn luyện lại"), [("p", t("A0 trained again with seed 42 in the Stage 12 code. Differences smaller than this cannot be attributed to a component.", "A0 được huấn luyện lại với seed 42 bằng mã Stage 12. Chênh lệch nhỏ hơn mức này không thể quy cho một thành phần.")), ("table", T["noise"])]),
        (t("Prompt and prior bank", "Prompt và prior bank"), [("p", t("See LLM_PROMPT.md and LLM_PRIOR_BANK.json. The prior is symmetric: it does not distinguish the Top-1 / Top-2 order.", "Xem LLM_PROMPT.md và LLM_PRIOR_BANK.json. Prior đối xứng: không phân biệt thứ tự Top-1 / Top-2.")),
             ("pfig", "LLM_prior_Toronto3D"), ("pfig", "LLM_prior_ParisLille3D")]),
        (t("Recommended paper revision", "RECOMMENDED PAPER REVISION (khuyến nghị sửa bài báo)"), [("table", [{k: v for k, v in r.items() if k != ("advice" if vi else "khuyến nghị")} for r in revision(T)]),
             ("list", t(["Main text: ablation table (held-out, PAPER_READY_TABLES.tex), one beta figure, one confusion-difference figure, one success and one regression example.",
                         "Settings paragraph: alpha, gamma, beta, training pool, seeds and stopping rule from TRAINING_CONFIGURATION.md.",
                         "Prompt: quote the task and the rating scale in the text; put the full prompt and bank in the supplement.",
                         "Supplement: alpha and gamma curves, per-seed table, class pairs, oracle, validation tables.",
                         "Name E1 'E1 - Context Refinement (Without LLM)'; use 'LG-CPAR w/o LLM Prior' for the strict control.",
                         "State that the held-out scenes were examined in earlier stages.", "Do not claim novelty from an ablation alone."],
                        ["Bài chính: bảng ablation (held-out, PAPER_READY_TABLES.tex), một hình beta, một hình hiệu ma trận nhầm lẫn, một ví dụ thành công và một ví dụ regression.",
                         "Đoạn thiết lập: alpha, gamma, beta, training pool, seed và luật dừng lấy từ TRAINING_CONFIGURATION.md.",
                         "Prompt: trích nhiệm vụ và thang điểm trong bài; đặt prompt đầy đủ và bank ở phần supplementary.",
                         "Supplementary: đường cong alpha và gamma, bảng từng seed, cặp lớp, oracle, bảng validation.",
                         "Gọi E1 là 'E1 - Context Refinement (Without LLM)'; dùng 'LG-CPAR w/o LLM Prior' cho đối chứng chặt.",
                         "Nêu rõ các scene held-out đã được xem ở các stage trước.", "Không tuyên bố tính mới chỉ dựa vào ablation."]))])]
    return sec


def md_of(sec, title):
    L = [f"# {title}", ""]
    for t, B in sec:
        L += [f"## {t}", ""]
        for k, b in B:
            L += {"p": lambda: [b, ""], "h": lambda: [f"### {b}", ""], "table": lambda: [md_table(b), ""], "fig": lambda: [f"![{b}](figures/{b}.png)", ""],
                  "pfig": lambda: [f"![{b}](prior_bank/{b}.png)", ""], "list": lambda: [f"- {x}" for x in b] + [""]}[k]()
    return "\n".join(L)


def anchor(t, pre):
    return pre + re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")[:50]


def html_of(sec, pre, level=2):
    E, out = html.escape, []
    out.append("<nav class='toc'><ol>" + "".join(f"<li><a href='#{anchor(t, pre + str(i))}'>{E(t)}</a></li>" for i, (t, _) in enumerate(sec)) + "</ol></nav>")
    for i, (t, B) in enumerate(sec):
        out.append(f"<h{level} id='{anchor(t, pre + str(i))}'>{E(t)}</h{level}>")
        for k, b in B:
            if k == "p":
                out.append(f"<p>{E(b)}</p>")
            elif k == "h":
                out.append(f"<h{level + 1}>{E(b)}</h{level + 1}>")
            elif k == "list":
                out.append("<ul>" + "".join(f"<li>{E(x)}</li>" for x in b) + "</ul>")
            elif k == "table":
                if not b:
                    out.append("<p>No data yet.</p>")
                    continue
                cols = list(dict.fromkeys(c for r in b for c in r))
                out.append("<div class='tbl-wrap'><table><thead><tr>" + "".join(f"<th>{E(c)}</th>" for c in cols) + "</tr></thead><tbody>" +
                           "".join("<tr>" + "".join(f"<td>{E(str(fmt(r.get(c, ''))))}</td>" for c in cols) + "</tr>" for r in b) + "</tbody></table></div>")
            else:
                p = RES / ("figures" if k == "fig" else "prior_bank") / f"{b}_preview.png"
                cap = next((v for q, v in FIGS_EN.items() if b.startswith(q)), "LLM prior bank")
                if p.exists():
                    out.append(f"<figure><img alt='{E(b)}' style='max-width:100%' src='data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}'>"
                               f"<figcaption>{E(cap)} ({E(b)})</figcaption></figure>")
    return "\n".join(out)


def combined(sec):
    if not HIST.exists():
        return
    s = HIST.read_text(encoding="utf-8")
    a, nav = '<section class="report-section" id="s02">', '<li><a href="#s02">'
    if a not in s or nav not in s:
        raise RuntimeError("anchor of the historical report not found")
    s = s.replace(a, '<section class="report-section" id="s12x"><h2>2d. Stage 12: ablation, độ nhạy siêu tham số và phân tích lỗi</h2>' + html_of(sec, "s12x-", 3) + "</section>" + a, 1)
    s = s.replace(nav, '<li><a href="#s12x">2d. Stage 12: ablation &amp; phân tích lỗi</a></li>' + nav, 1)
    s = re.sub(r"<title>[^<]*</title>", "<title>[Stage 00-12] PointCloud — Báo cáo nghiên cứu hoàn chỉnh</title>", s, count=1)
    COMB.write_text(s.replace("(Stage 00 → 11F)</h1>", "(Stage 00 → 12)</h1>", 1), encoding="utf-8")


def paper_tables(T):
    L = ["% Generated from results/stage12 tables. Mean +- sample SD of three seeds (42, 123, 2027); needs booktabs and graphicx."]
    keep = ("Variant", "mIoU", "OA", "mAcc", "Macro-F1", "ΔmIoU vs Full")
    for ds in DSL:
        R = [{k: r[k] for k in keep} for r in t_main(T, "held-out") if r["Dataset"] == ds]
        L.append(tex_table(R, f"Component ablation on the held-out scene of {ds} (%, mean ± SD of three seeds).", f"abl-{ds[:7].lower()}"))
        R = [{k: r[k] for k in r if k != "Dataset"} for r in t_ref(T, "held-out") if r["Dataset"] == ds]
        L.append(tex_table(R, f"Top-2 refinement on the held-out scene of {ds}. Counts are raw points per seed.", f"ref-{ds[:7].lower()}"))
    for w in ("alpha", "gamma", "beta"):
        L.append(tex_table([{k: r[k] for k in ("Dataset", w, "mIoU", "OA", "Correction Rate", "Regression Rate")} for r in t_sens(T, w, "validation")],
                           f"Sensitivity to {w} on validation (%, mean ± SD).", f"sens-{w}"))
    L.append(tex_table(t_orc(T), "Top-2 oracle on held-out. The oracle uses ground truth.", "oracle"))
    (RES / "PAPER_READY_TABLES.tex").write_text("\n".join(L), encoding="utf-8")


def llm_and_limits(S, T):
    an = {q[0].split(".")[0]: q[2] for q in answers(S, T)}
    L = ["# LLM contribution", "", "Strict control: same architecture, data, seed and training; only the prior differs.", "",
         md_table([r for sp in ("held-out", "validation") for r in t_hyp(T, sp) if r["H"] in ("H3", "H4")]), "", an.get("5", ""), "", an.get("6", ""), "",
         "Retraining the same configuration with the same seed gives this difference:", "", md_table(T["noise"]), "",
         "Notes", "", "- The first two rows per comparison are held-out, the others validation.", "- E1 is not the control for the prior: it also differs in modulation, training pool and gating.",
         "- The prior is a table of assumed relevances produced once by an LLM; no LLM runs at inference.", ""]
    (RES / "LLM_CONTRIBUTION_ANALYSIS.md").write_text("\n".join(L), encoding="utf-8")
    q = []
    for d in DATASETS_:
        m = load_json(RES / f"qualitative/{d}_regions.json", {"regions": {}})
        q += [{"dataset": DS_LABEL[d], "case": k, "corrected": r["corrected_raw"], "introduced": r["introduced_raw"], "label outside Top-2": r["outside_top2_raw"],
               "main switched pair": "→".join(r["dominant_switched_pair"])} for k, r in m["regions"].items()]
    L = ["# Limitations and failure cases", ""] + [f"- {x.strip()}" for x in an.get("15", "").rstrip(".").split(";")] + ["", "## Failure sources", "", an.get("8", ""), "", an.get("12", ""), "", an.get("13", ""), "",
         "## Pairs that descriptors do not separate", "", "Best single-descriptor AUROC inside the gate, held-out (0.5 = no separation).", "", md_table([r for r in T["desc"] if r["split"] == "held-out"]), "",
         "## Qualitative cases (raw points per 25 m tile)", "", "Tiles were chosen by fixed rules, including the worst regression and the largest uncorrectable area.", "", md_table(q), ""]
    (RES / "LIMITATIONS_AND_FAILURE_CASES.md").write_text("\n".join(L), encoding="utf-8")


def workbook(st):
    from openpyxl import Workbook
    from openpyxl.styles import Font
    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    for r in (["Stage 12 complete evaluation", st["status"], st["generated"]], ["Each sheet is one CSV of results/stage12/tables, full precision."],
              ["Accuracy in %, differences in percentage points, counts in raw points unless the column says voxel."], ["Oracle sheets use ground truth."]):
        ws.append(r)
    for p in sorted(TAB.glob("*.csv")):
        sh = wb.create_sheet(p.stem[:31])
        for i, row in enumerate(csv.reader(open(p, encoding="utf-8"))):
            v = []
            for x in row:
                try:
                    v.append(float(x) if i else x)
                except ValueError:
                    v.append(x)
            sh.append(v)
        for c in sh[1]:
            c.font = Font(bold=True)
        sh.freeze_panes = "A2"
    wb.save(RES / "Stage12_Complete_Evaluation.xlsx")


def status(final):
    s = load_json(LOG / "STATE.json", {"jobs": {}})
    J = {k: v for k, v in s["jobs"].items() if k not in ("REPORT", "VERIFY", "REPORT_INTERIM")}
    c = {}
    for v in J.values():
        c[v["status"]] = c.get(v["status"], 0) + 1
    v = load_json(RES / "audits/VERIFICATION.json")
    done = set(c) == {"COMPLETED"}
    st = "STAGE12_RUNNING" if not final else "STAGE12_COMPLETED" if done and v and v["passed"] else "STAGE12_PENDING_VERIFICATION" if done and not v else "STAGE12_PARTIAL_COMPLETE"
    return {"stage": "stage12", "status": st, "counts": c, "not_completed": [k for k, x in J.items() if x["status"] != "COMPLETED"], "generated": now(),
            "protocol_sha256": (OUT / "PROTOCOL.sha256").read_text().strip(), "verification": None if not v else {k: v[k] for k in ("passed", "n_pass", "n_fail", "failed")}}


CSS = ("body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:24px auto;max-width:1200px;color:#1b1f24;line-height:1.5;padding:0 16px}table{border-collapse:collapse;font-size:12px;margin:8px 0}"
       "th,td{border:1px solid #dfe3e8;padding:3px 6px;text-align:left}th{background:#f0f2f5}.tbl-wrap{overflow-x:auto}h2{border-bottom:1px solid #dfe3e8;margin-top:32px}figcaption{font-size:12px;color:#5a636e}")


def build_all(final=False, log=print, notebooks=True):
    from src.stage12.docs import training_docs
    from src.stage12.figures import all_figures
    S, T = build(final)
    figs, st = all_figures(S, T), status(final)
    training_docs()
    ti = "Stage 12 - Ablation, sensitivity and refinement error analysis of LG-CPAR"
    vi, en = sections(S, T, figs, st, "vi"), sections(S, T, figs, st, "en")
    (RES / "STAGE12_FINAL_REPORT.md").write_text(md_of(vi, "Stage 12 - Ablation, độ nhạy và phân tích lỗi của LG-CPAR"), encoding="utf-8")
    (RES / "STAGE12_FINAL_REPORT_EN.md").write_text(md_of(en, ti), encoding="utf-8")
    (RES / "STAGE12_FINAL_REPORT.html").write_text(f"<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>Stage 12</title><style>{CSS}</style></head>"
                                                   f"<body><h1>Stage 12 - Ablation, độ nhạy và phân tích lỗi của LG-CPAR</h1>{html_of(vi, 'r-')}</body></html>", encoding="utf-8")
    paper_tables(T)
    llm_and_limits(S, T)
    workbook(st)
    from src.stage12.extra_docs import build as extra
    extra(S, T, st)
    combined(vi)
    save_json(RES / "EXECUTION_STATUS.json", st)
    (RES / "manifests").mkdir(exist_ok=True)
    for f in ("STATE.json", "CONTROLLER.log"):
        if (LOG / f).exists():
            shutil.copy2(LOG / f, RES / "manifests" / f)
    if final and notebooks and (RES / "audits/VERIFICATION.json").exists():
        r = subprocess.run([str(PROJECT_ROOT / "environments/lidar-pt24/bin/python"), "scripts/update_notebooks_stage12.py"], cwd=str(PROJECT_ROOT), capture_output=True, text=True)
        log(f"notebooks rc {r.returncode} {r.stdout[-300:]} {r.stderr[-600:] if r.returncode else ''}")
        if r.returncode:
            raise RuntimeError("notebook update failed")
    log(f"{st['status']}: {len(figs)} figures")
    return S, T
