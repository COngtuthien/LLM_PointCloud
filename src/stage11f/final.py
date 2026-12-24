"""Stage 11F final consolidation (reporting only): summary table, full-scene statistics, speed-ups, trade-off, key answers.

Everything is computed from the valid controlled sub-measurements and the Stage 11F / Stage 11B accuracy rows; nothing is
estimated. Timing uses the seed-42 checkpoints; accuracy is the mean over the available independently trained backbones.
"""
from __future__ import annotations

import numpy as np

from src.stage11f.common import DATASETS_, DS_LABEL

ORDER = ["SP:E0", "DGCNN", "RandLANet", "KPConv", "PTv3", "LitePT", "SP:E1", "SP:E2", "SP:E3_CPAR", "SP:LG_FULL",
         "SP:LG_SEL", "MP:E0", "MP:E1", "MP:E2", "MP:E3_CPAR", "MP:LG_FULL", "MP:LG_SEL"]
SHORT = {"Toronto3D": "Toronto", "ParisLille3D": "Paris"}


def label(m):
    from src.stage11f.report import tm_label
    return "PointNet++ MSG = E0 (single-pass)" if m == "SP:E0" else tm_label(m)


def acc_values(rows, base, ds, m, sp, met="mIoU"):
    """Per-seed accuracy (independently trained backbones, head seed = backbone seed)."""
    from src.stage11f.report import SEEDS, group
    if ":" in m:
        p, x = m.split(":")
        return [r[met] for r in group(rows, "stage11", ds, p, x, sp)]
    return [base[(ds, m, s, sp)][met] for s in SEEDS if (ds, m, s, sp) in base]


def warm(T, ds, m, k="total_s"):
    from src.stage11f.report import tval, valid_subs
    return tval(valid_subs(T, "WARM", ds, m), k)


def cold(T, ds, m, k):
    from src.stage11f.report import tval, valid_subs
    return tval(valid_subs(T, "COLD", ds, m), k)


def fix(T, ds, m, n="16384"):
    from src.stage11f.report import valid_subs
    return valid_subs(T, "FIX", ds, m).get(n)


def pareto(points):
    """Methods for which no other method is at least as fast and at least as accurate (strictly better in one)."""
    return {m for m, (t, a) in points.items()
            if not any(t2 <= t and a2 >= a and (t2 < t or a2 > a) for o, (t2, a2) in points.items() if o != m)}


def tables(T, rows, base):
    from src.stage11f.report import mean, msd, num, sd, write_table
    summ, stat, spd, trade = [], [], [], []
    for m in ORDER:
        r = {"Method": label(m)}
        w0 = T.get(("WARM", DATASETS_[0], m))
        r["Parameters"] = w0["parameters"] if w0 else ""
        for ds in DATASETS_:
            f = fix(T, ds, m)
            r[f"{SHORT[ds]} latency (ms)"] = f"{num(f['mean_ms'])} ± {num(f['std_ms'])}" if f else "not measured"
        for ds in DATASETS_:
            w = warm(T, ds, m)
            r[f"{SHORT[ds]} runtime (s)"] = f"{num(mean(w), 2)} ± {num(sd(w), 2)}" if w else "not measured"
        for ds in DATASETS_:
            r[f"{SHORT[ds]} throughput (M raw points/s)"] = num(mean(warm(T, ds, m, "raw_points_per_s")) / 1e6, 3) \
                if warm(T, ds, m) else ""
        for ds in DATASETS_:
            r[f"{SHORT[ds]} peak VRAM (GB)"] = num(max(warm(T, ds, m, "peak_gpu_alloc_GB")), 2) if warm(T, ds, m) else ""
        for ds in DATASETS_:
            for met in ("mIoU", "OA"):
                r[f"{SHORT[ds]} held-out {met} (%)"] = msd(acc_values(rows, base, ds, m, "heldout", met))
        summ.append(r)
    for ds in DATASETS_:
        for m in ORDER:
            for mode, v in (("warm: end-to-end", warm(T, ds, m)), ("cold: pipeline", cold(T, ds, m, "total_s")),
                            ("cold: whole process", cold(T, ds, m, "process_wall_s"))):
                if v:
                    stat.append({"dataset": DS_LABEL[ds], "Method": label(m), "measure": mode, "n": len(v),
                                 "mean s": num(mean(v), 3), "SD s": num(sd(v), 3), "median s": num(float(np.median(v)), 3),
                                 "P95 s": num(float(np.percentile(v, 95)), 3), "min s": num(min(v), 3), "max s": num(max(v), 3)})
    pairs = [("SP:LG_SEL", "SP:LG_FULL"), ("MP:LG_SEL", "MP:LG_FULL"), ("SP:LG_SEL", "SP:E1"), ("SP:LG_FULL", "SP:E1"),
             ("MP:LG_SEL", "MP:E1"), ("SP:LG_SEL", "MP:LG_SEL"), ("SP:LG_SEL", "MP:LG_FULL"), ("SP:LG_SEL", "MP:E0")] + \
            [("SP:LG_SEL", m) for m in ORDER[:6]]
    for ds in DATASETS_:
        for a, b in pairs:
            wa, wb, fa, fb = warm(T, ds, a), warm(T, ds, b), fix(T, ds, a), fix(T, ds, b)
            ca, cb = cold(T, ds, a, "process_wall_s"), cold(T, ds, b, "process_wall_s")
            if wa and wb:
                spd.append({"dataset": DS_LABEL[ds], "method": label(a), "compared with": label(b),
                            "method runtime (s)": num(mean(wa), 2), "reference runtime (s)": num(mean(wb), 2),
                            "speedup warm (x)": num(mean(wb) / mean(wa), 2),
                            "runtime change (%)": f"{100 * (mean(wa) / mean(wb) - 1):+.1f}",
                            "speedup fixed 16,384 block (x)": num(fb["mean_ms"] / fa["mean_ms"], 2) if fa and fb else "",
                            "speedup cold process (x)": num(mean(cb) / mean(ca), 2) if ca and cb else ""})
    P = {}
    for ds in DATASETS_:
        pts = {sp: {m: (mean(warm(T, ds, m)), mean(acc_values(rows, base, ds, m, sp))) for m in ORDER
                    if warm(T, ds, m) and len(acc_values(rows, base, ds, m, sp)) == 3} for sp in ("validation", "heldout")}
        fam = {sp: {m: v for m, v in pts[sp].items() if ":" in m} for sp in pts}
        P[ds] = {"all": {sp: pareto(pts[sp]) for sp in pts}, "family": {sp: pareto(fam[sp]) for sp in fam}, "pts": pts}
        for m in ORDER:
            if not warm(T, ds, m):
                continue
            inn = m in pts["validation"]
            yn = (lambda s: ("yes" if m in s else "no") if inn else "not assessed (n<3)")
            trade.append({"dataset": DS_LABEL[ds], "Method": label(m), "runtime warm (s)": num(mean(warm(T, ds, m)), 2),
                          "validation mIoU (%)": msd(acc_values(rows, base, ds, m, "validation")),
                          "held-out mIoU (%)": msd(acc_values(rows, base, ds, m, "heldout")),
                          "Pareto-efficient, all methods (validation)": yn(P[ds]["all"]["validation"]),
                          "Pareto-efficient, all methods (held-out)": yn(P[ds]["all"]["heldout"]),
                          "Pareto-efficient, PointNet++ family (validation)":
                              yn(P[ds]["family"]["validation"]) if ":" in m else "",
                          "Pareto-efficient, PointNet++ family (held-out)":
                              yn(P[ds]["family"]["heldout"]) if ":" in m else ""})
    write_table("F16_final_comparison", summ, "Table F16 - Final comparison (latency: fixed 16,384-voxel block + support; "
                "runtime: warm full held-out scene; timing seed 42, accuracy mean ± SD over backbone seeds)")
    write_table("F17_full_scene_runtime_statistics", stat, "Table F17 - Full-scene runtime statistics (P95 is interpolated "
                "from n = 5 warm / n = 3 cold runs)")
    write_table("F18_speedups", spd, "Table F18 - Measured speed-ups (>1: the method is faster than the reference)")
    write_table("F19_accuracy_runtime_tradeoff", trade, "Table F19 - Accuracy-runtime trade-off (3-seed mean mIoU, "
                "seed-42 runtime)")
    return P


def key_answers(T, rows, base, P):
    """Answers to the eight final questions, (EN, VI)."""
    from src.stage11f.report import PREV, mean, msd, pct, pp, sd
    en, vi = [], []
    ms = lambda ds, m: f"{mean(warm(T, ds, m)):.2f} ± {sd(warm(T, ds, m)):.2f} s"
    fm = lambda ds, m: f"{fix(T, ds, m)['mean_ms']:.0f} ms"
    q = lambda fn: "; ".join(f"{DS_LABEL[ds]} {fn(ds)}" for ds in DATASETS_)
    need = ["SP:E1", "SP:LG_FULL", "SP:LG_SEL", "MP:LG_SEL", "MP:E0"] + [m for m in ORDER[:6]]
    if not all(warm(T, ds, m) and fix(T, ds, m) for ds in DATASETS_ for m in need):
        return ["Controlled timing incomplete: no final answer is generated."], ["Chưa đủ số đo thời gian: chưa kết luận."]
    for i, (m, name) in enumerate((("SP:E1", "E1"), ("SP:LG_FULL", "LG-CPAR Full Context"),
                                   ("SP:LG_SEL", "LG-CPAR Selective Context")), 1):
        a = q(lambda ds: f"{ms(ds, m)} ({fm(ds, m)})")
        en.append(f"RQ{i}. {name} single-pass, warm full held-out scene (fixed 16,384-voxel block): {a}.")
        vi.append(f"RQ{i}. {name} single-pass, warm toàn cảnh held-out (khối cố định 16.384 voxel): {a}.")
    rt = lambda a, b: q(lambda ds: f"{mean(warm(T, ds, b)) / mean(warm(T, ds, a)):.2f}x")
    en.append(f"RQ4. Selective vs Full Context speed-up: single-pass {rt('SP:LG_SEL', 'SP:LG_FULL')}; multipass "
              f"{rt('MP:LG_SEL', 'MP:LG_FULL')}. Predictions are identical.")
    vi.append(f"RQ4. Selective nhanh hơn Full Context: single-pass {rt('SP:LG_SEL', 'SP:LG_FULL')}; multipass "
              f"{rt('MP:LG_SEL', 'MP:LG_FULL')}. Dự đoán giống hệt nhau.")
    en.append(f"RQ5. LG-CPAR Selective vs E1, both single-pass: {rt('SP:LG_SEL', 'SP:E1')}. The gain comes from computing "
              f"context only for the gated 5 % of voxels, not from the LLM prior: with Full Context, LG-CPAR is only "
              f"{rt('SP:LG_FULL', 'SP:E1')} faster than E1. E2 and the Neutral Prior use the same gate and are also "
              f"output-equivalent under Selective Context, but their Selective runtime was not measured.")
    vi.append(f"RQ5. LG-CPAR Selective so với E1, cùng single-pass: nhanh hơn {rt('SP:LG_SEL', 'SP:E1')}. Mức tăng tốc đến "
              f"từ việc chỉ tính context cho 5 % voxel qua gate, không phải từ prior LLM: với Full Context, LG-CPAR chỉ nhanh "
              f"hơn E1 {rt('SP:LG_FULL', 'SP:E1')}. E2 và Neutral Prior dùng cùng gate và cũng cho dự đoán không đổi với "
              f"Selective Context, nhưng chưa đo runtime Selective của chúng.")
    for ds in DATASETS_:
        t, a = mean(warm(T, ds, "SP:LG_SEL")), mean(acc_values(rows, base, ds, "SP:LG_SEL", "heldout"))
        c = {k: [] for k in ("ff", "fs", "sf", "ss")}
        for m in PREV:
            mm = "SP:E0" if m == "PointNet2_MSG" else m
            t2, a2 = mean(warm(T, ds, mm)), mean(acc_values(rows, base, ds, mm, "heldout"))
            near = m != "PointNet2_MSG" and abs(a - a2) < max(sd(acc_values(rows, base, ds, "SP:LG_SEL", "heldout")),
                                     sd(acc_values(rows, base, ds, mm, "heldout")))
            c[("f" if t < t2 else "s") + ("f" if a > a2 else "s")].append(
                f"{'PointNet++' if m == 'PointNet2_MSG' else label(m)} ({t2:.2f} s, {pct(a2)} %{', <1 SD' if near else ''})")
        j = lambda k, none: ", ".join(c[k]) or none
        en.append(f"RQ6. {DS_LABEL[ds]}: LG-CPAR Selective single-pass ({t:.2f} s, held-out mIoU {pct(a)} %, 3-seed mean) is "
                  f"faster and more accurate than: {j('ff', 'none')}; faster but less accurate than: {j('fs', 'none')}; slower "
                  f"but more accurate than: {j('sf', 'none')}; slower and less accurate than: {j('ss', 'none')}. "
                  f"'<1 SD' marks an mIoU gap smaller than the larger seed SD, i.e. not a clear accuracy difference; "
                  f"PointNet++ is the matched backbone, for which the paired per-seed gain is reported under Q3.")
        vi.append(f"RQ6. {DS_LABEL[ds]}: LG-CPAR Selective single-pass ({t:.2f} s, mIoU held-out {pct(a)} %, trung bình 3 "
                  f"seed) nhanh hơn và chính xác hơn: {j('ff', 'không có')}; nhanh hơn nhưng kém chính xác hơn: "
                  f"{j('fs', 'không có')}; chậm hơn nhưng chính xác hơn: {j('sf', 'không có')}; chậm hơn và kém chính xác "
                  f"hơn: {j('ss', 'không có')}. '<1 SD' nghĩa là chênh lệch mIoU nhỏ hơn SD giữa các seed, tức chưa phải khác "
                  f"biệt rõ ràng về độ chính xác; PointNet++ là backbone ghép cặp, mức tăng theo từng seed xem ở Q3.")
    d = lambda ds, x: msd([a - b for a, b in zip(acc_values(rows, base, ds, f"SP:{x}", "heldout"),
                                               acc_values(rows, base, ds, f"MP:{x}", "heldout"))], pp)
    en.append(f"RQ7. Held-out mIoU change without multipass (3 seeds): LG-CPAR {q(lambda ds: d(ds, 'LG_SEL') + ' pp')}; "
              f"E0 {q(lambda ds: d(ds, 'E0') + ' pp')}.")
    vi.append(f"RQ7. Thay đổi mIoU held-out khi bỏ multipass (3 seed): LG-CPAR {q(lambda ds: d(ds, 'LG_SEL') + ' pp')}; "
              f"E0 {q(lambda ds: d(ds, 'E0') + ' pp')}.")
    fr = lambda ds, g: ", ".join(label(m) for m in ORDER if m in P[ds][g]["validation"])
    en.append(f"RQ8. Pareto-efficient on validation mIoU (3-seed mean) and warm runtime, all methods: "
              f"{'; '.join(DS_LABEL[ds] + ': ' + fr(ds, 'all') for ds in DATASETS_)}. Within the PointNet++ family: "
              f"{'; '.join(DS_LABEL[ds] + ': ' + fr(ds, 'family') for ds in DATASETS_)}.")
    vi.append(f"RQ8. Hiệu quả Pareto theo mIoU validation (trung bình 3 seed) và runtime warm, mọi phương pháp: "
              f"{'; '.join(DS_LABEL[ds] + ': ' + fr(ds, 'all') for ds in DATASETS_)}. Trong họ PointNet++: "
              f"{'; '.join(DS_LABEL[ds] + ': ' + fr(ds, 'family') for ds in DATASETS_)}.")
    dom = [ds for ds in DATASETS_ if all(P[ds]["pts"][s]["LitePT"][0] < P[ds]["pts"][s]["SP:LG_SEL"][0] and
                                         P[ds]["pts"][s]["LitePT"][1] > P[ds]["pts"][s]["SP:LG_SEL"][1]
                                         for s in ("validation", "heldout"))]
    cw = q(lambda ds: f"{mean(cold(T, ds, 'SP:LG_SEL', 'process_wall_s')):.2f} s vs "
                      f"{mean(cold(T, ds, 'LitePT', 'process_wall_s')):.2f} s")
    vr = q(lambda ds: f"{max(warm(T, ds, 'SP:LG_SEL', 'peak_gpu_alloc_GB')):.2f} GB vs "
                      f"{max(warm(T, ds, 'LitePT', 'peak_gpu_alloc_GB')):.2f} GB")
    if len(dom) == len(DATASETS_):
        en.append("RQ8 (conclusion). In warm runs LitePT is both faster and more accurate than LG-CPAR Selective single-pass on both "
                  "datasets and both splits, so it is the best measured overall trade-off, at about 6.4x the parameters. "
                  "LG-CPAR Selective single-pass is the balanced choice only within the PointNet++ refinement family. "
                  f"Cold whole-process time including start-up and model loading, LG-CPAR Selective vs LitePT: {cw}. Peak "
                  f"VRAM: {vr}.")
        vi.append("RQ8 (kết luận). Khi chạy warm, LitePT vừa nhanh hơn vừa chính xác hơn LG-CPAR Selective single-pass trên cả hai dataset và "
                  "cả hai split, nên là đánh đổi tốt nhất đo được trên tổng thể, với số tham số gấp khoảng 6,4 lần. LG-CPAR "
                  "Selective single-pass chỉ là lựa chọn cân bằng trong họ refinement PointNet++. "
                  f"Thời gian cold cả tiến trình (gồm khởi động và nạp model), LG-CPAR Selective so với LitePT: {cw}. "
                  f"VRAM đỉnh: {vr}.")
    lim = [("Timing uses one checkpoint (seed 42), one GPU (RTX 3090) and one held-out scene per dataset; the SD is the "
            "run-to-run spread within one process, not across seeds or machines. Methods with the same Full Context "
            "computation (E2, Neutral Prior, LG-CPAR Full) differ by up to about 6 % between jobs, so differences of that "
            "size between methods should not be interpreted.",
            "Thời gian đo trên một checkpoint (seed 42), một GPU (RTX 3090) và một cảnh held-out mỗi dataset; SD là dao động "
            "giữa các lần chạy trong một tiến trình, không phải giữa các seed hay máy. Các phương pháp có cùng phép tính Full "
            "Context (E2, Neutral Prior, LG-CPAR Full) lệch nhau tới khoảng 6 % giữa các job, nên không nên diễn giải khác "
            "biệt cỡ đó giữa các phương pháp."),
           ("Cold runs are process-cold: the operating-system page cache was not flushed.",
            "Chạy cold là khởi động tiến trình mới; page cache của hệ điều hành không bị xoá.")]
    for a, b in lim:
        en.append("Limitation. " + a)
        vi.append("Giới hạn. " + b)
    return en, vi
