"""Stage 11F aggregation, tables (F01-F05 + supplementary), figures, reports, workbook and the combined HTML.

Reads only Stage 11F job outputs and read-only historical result files. Timing tables use ONLY valid controlled
measurements (no foreign SM activity during the measurement); historical Stage 11A timings (separate campaign) are never mixed in.
Every sentence of the reports that states a result is generated from the computed numbers; missing measurements are
reported as missing (never estimated).
"""
from __future__ import annotations

import base64
import csv
import html
import json
import shutil

import numpy as np

from src.stage11f.common import (DATASETS_, DS_LABEL, LOG, OUT, OUT11, PROJECT_ROOT, RES, class_names, load_json, now,
                                 save_json)

TAB, FIGD = RES / "tables", RES / "figures"
PREV = ["PointNet2_MSG", "DGCNN", "RandLANet", "KPConv", "PTv3", "LitePT"]
PREV_LABEL = {"PointNet2_MSG": "PointNet++ MSG", "DGCNN": "DGCNN", "RandLANet": "RandLA-Net", "KPConv": "KPConv",
              "PTv3": "Point Transformer V3", "LitePT": "LitePT"}
FAM = ["E0", "E1", "E2", "E3_CPAR", "LG_FULL", "LG_SEL"]
FAM_LABEL = {"E0": "E0", "E1": "E1 Context Refinement", "E2": "E2 Uncertainty-Guided", "E3_CPAR": "E3-CPAR Neutral Prior",
             "LG_FULL": "LG-CPAR Full Context", "LG_SEL": "LG-CPAR Selective Context"}
PL = {"SP": "single-pass", "MP": "multipass_r2"}
SPLITS = ("validation", "heldout")
SEEDS = (42, 123, 2027)
HIST_HTML = PROJECT_ROOT / "results/stage11/PointCloud_Complete_Research_Report_Stage00_11.html"
NEW_HTML = RES / "PointCloud_Complete_Research_Report_Stage00_11F.html"


def tm_label(m):
    if m in PREV_LABEL:
        return PREV_LABEL[m]
    p, x = m.split(":")
    return f"{FAM_LABEL[x]} ({PL[p]})"


def pct(x, d=2):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{100 * x:.{d}f}"


def pp(x, d=2):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{100 * x:+.{d}f}"


def num(x, d=1):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def msd(vals, f=pct):
    v = [x for x in vals if x is not None]
    if not v:
        return ""
    if len(v) == 1:
        return f"{f(v[0])} (n=1)"
    return f"{f(float(np.mean(v)))} ± {pct(float(np.std(v, ddof=1)))}"


def mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def sd(v):
    v = [x for x in v if x is not None]
    return float(np.std(v, ddof=1)) if len(v) > 1 else None


def write_table(name, rows, title=None):
    TAB.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r)) or ["note"]
    rows = rows or [{"note": "no data yet"}]
    with open(TAB / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})
    md = [f"**{title or name}**", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        md.append("| " + " | ".join(str(r.get(k, "")) for k in cols) + " |")
    (TAB / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return rows


# ====================================================================== loading
def load_acc():
    rows = []
    for ds in DATASETS_:
        names = class_names(ds)
        for p in ("SP", "MP"):
            for s in SEEDS:
                r = load_json(OUT / "acc" / ds / f"ACC__{p}__seed{s}.json")
                if not r or r.get("status") != "COMPLETED":
                    continue
                for sp in SPLITS:
                    e = r["splits"][sp]
                    rows.append(arow(ds, p, s, "E0", None, sp, e["E0"], names, "both"))
                    for h in e["heads"]:
                        m = "LG_FULL" if h["method"] == "LG" else h["method"]
                        rows.append(arow(ds, p, s, m, h["head_seed"], sp, h["metrics"], names, h["protocol_family"]))
                eq = load_json(OUT / "equiv" / ds / f"EQUIV__{p}__seed{s}.json")
                if eq and eq.get("status") == "COMPLETED":
                    for sp in SPLITS:
                        for h in eq["splits"][sp]["heads"]:
                            if h["method"] != "LG" or "selective_metrics" not in h:
                                continue
                            fam = "fixed_backbone_multi_head_seed" if s == 42 else "independent_backbone_and_head"
                            rows.append(arow(ds, p, s, "LG_SEL", h["head_seed"], sp, h["selective_metrics"], names,
                                             fam, source="EQUIV selective path (candidates only)"))
    return rows


def arow(ds, p, s, m, hs, sp, met, names, fam, source="ACC (cache, all-voxel batch path)"):
    ref = met.get("refinement", {})
    r = {"dataset": ds, "protocol": p, "backbone_seed": s, "method": m, "head_seed": hs if hs is not None else "",
         "family": fam, "split": sp, "mIoU": met["mIoU"], "OA": met["OA"], "mAcc": met["mAcc"],
         "macro_F1": met["macro_F1"], "beneficial_raw": ref.get("beneficial_raw"), "harmful_raw": ref.get("harmful_raw"),
         "net_corrected_raw": ref.get("net_corrected_raw"), "switched_voxels": ref.get("switched_voxels"),
         "beneficial_voxels": ref.get("beneficial_voxels"), "harmful_voxels": ref.get("harmful_voxels"),
         "source": source}
    for n in names:
        r[f"IoU__{n}"] = met["per_class"][n]["IoU"]
    return r


def in_family(r, fam):
    """stage11: independent backbone seeds, head seed = backbone seed (seed 42 -> historical head seed 42)."""
    if r["method"] == "E0":
        return fam == "stage11" or r["backbone_seed"] == 42
    if fam == "stage11":
        return r["head_seed"] == r["backbone_seed"]
    return r["backbone_seed"] == 42


def group(rows, fam, ds, p, m, sp):
    return sorted([r for r in rows if in_family(r, fam) and r["dataset"] == ds and r["protocol"] == p
                   and r["method"] == m and r["split"] == sp], key=lambda r: (r["backbone_seed"], str(r["head_seed"])))


def e0_of(rows, ds, p, s, sp):
    for r in rows:
        if (r["dataset"], r["protocol"], r["backbone_seed"], r["method"], r["split"]) == (ds, p, s, "E0", sp):
            return r
    return None


def prev_base():
    """Previous-work accuracy: Stage 11B BASE results (single-pass native protocol; seed 42 = Stage 08/10 ingest)."""
    out = {}
    for ds in DATASETS_:
        for a in PREV:
            for s in SEEDS:
                r = load_json(OUT11 / "eval" / "base" / ds / f"BASE__{a}__seed{s}.json")
                if not r:
                    continue
                for sp in SPLITS:
                    m = r["splits"].get(sp, {}).get("metrics")
                    if m:
                        out[(ds, a, s, sp)] = {"mIoU": m["mIoU"], "OA": m["OA"], "mAcc": m.get("mAcc"),
                                               "macro_F1": m.get("macro_F1")}
    return out


def load_timing():
    T = {}
    for part in ("HEAD", "FWD", "FIX", "WARM", "COLD"):
        for ds in DATASETS_:
            d = OUT / "timing" / part / ds
            if not d.exists():
                continue
            for f in d.glob("*.json"):
                u = load_json(f)
                if u:
                    T[(part, ds, u["method"])] = u
    return T


def valid_subs(T, part, ds, method):
    u = T.get((part, ds, method))
    if not u:
        return {}
    return {k: v for k, v in u["subs"].items() if v.get("valid")}


# ====================================================================== accuracy tables
def accuracy_tables(rows, base):
    out = {}
    # F01 overall
    f01 = []
    for a in PREV:
        r = {"Method": PREV_LABEL[a], "Group": "previous work", "Inference": "native single-pass coverage"}
        for ds in DATASETS_:
            for sp in SPLITS:
                vals = [base.get((ds, a, s, sp)) for s in SEEDS]
                vals = [v for v in vals if v]
                r[f"{DS_LABEL[ds]} {sp} mIoU"] = msd([v["mIoU"] for v in vals])
                r[f"{DS_LABEL[ds]} {sp} OA"] = msd([v["OA"] for v in vals])
                r[f"{DS_LABEL[ds]} n seeds"] = len(vals)
        f01.append(r)
    for p in ("SP", "MP"):
        for m in FAM:
            r = {"Method": FAM_LABEL[m], "Group": "PointNet++ refinement family", "Inference": PL[p]}
            for ds in DATASETS_:
                for sp in SPLITS:
                    g = group(rows, "stage11", ds, p, m, sp)
                    r[f"{DS_LABEL[ds]} {sp} mIoU"] = msd([x["mIoU"] for x in g])
                    r[f"{DS_LABEL[ds]} {sp} OA"] = msd([x["OA"] for x in g])
                    r[f"{DS_LABEL[ds]} n seeds"] = len(g)
            f01.append(r)
    out["F01"] = write_table("F01_overall_accuracy", f01, "Table F01 - Overall accuracy (mean ± sample SD over "
                             "independently trained backbone seeds; %)")
    # matched SP vs MP + refinement improvements, both protocol families
    mt, imp, fh = [], [], []
    for fam in ("stage11", "historical"):
        for ds in DATASETS_:
            for sp in SPLITS:
                for m in FAM:
                    gs, gm = group(rows, fam, ds, "SP", m, sp), group(rows, fam, ds, "MP", m, sp)
                    if not gs and not gm:
                        continue
                    pairs = [(a, b) for a in gs for b in gm if (a["backbone_seed"], a["head_seed"]) ==
                             (b["backbone_seed"], b["head_seed"])]
                    mt.append({"family": fam, "dataset": DS_LABEL[ds], "split": sp, "Method": FAM_LABEL[m],
                               "n": len(pairs), "Single-pass mIoU": msd([x["mIoU"] for x in gs]),
                               "Multipass mIoU": msd([x["mIoU"] for x in gm]),
                               "Accuracy difference (pp, SP-MP)": msd([a["mIoU"] - b["mIoU"] for a, b in pairs], pp),
                               "Single-pass OA": msd([x["OA"] for x in gs]), "Multipass OA": msd([x["OA"] for x in gm]),
                               "OA difference (pp)": msd([a["OA"] - b["OA"] for a, b in pairs], pp)})
                    if m == "E0":
                        continue
                    for p, g in (("SP", gs), ("MP", gm)):
                        d = []
                        for x in g:
                            e = e0_of(rows, ds, p, x["backbone_seed"], sp)
                            if e:
                                d.append(x["mIoU"] - e["mIoU"])
                        imp.append({"family": fam, "dataset": DS_LABEL[ds], "split": sp, "protocol": PL[p],
                                    "Method": FAM_LABEL[m], "n": len(d), "delta mIoU vs matched E0 (pp)": msd(d, pp),
                                    "positive": sum(1 for v in d if v > 0), "negative": sum(1 for v in d if v < 0),
                                    "min (pp)": pp(min(d)) if d else "", "max (pp)": pp(max(d)) if d else "",
                                    "_mean": mean(d)})
    out["MATCHED"] = write_table("F00_matched_single_vs_multipass_accuracy", mt,
                                 "Matched comparison: single-pass vs multipass accuracy (%)")
    out["IMP"] = write_table("F00b_refinement_vs_matched_reference",
                             [{k: v for k, v in r.items() if not k.startswith("_")} for r in imp],
                             "Refinement improvement relative to the matching E0 of the same protocol and backbone")
    out["_imp"] = imp
    # F05a detailed per seed
    names_cols = ["dataset", "protocol", "backbone_seed", "head_seed", "family", "method", "split", "mIoU", "OA",
                  "mAcc", "macro_F1", "beneficial_raw", "harmful_raw", "net_corrected_raw", "switched_voxels",
                  "beneficial_voxels", "harmful_voxels", "source"]
    det = [{k: r.get(k) for k in names_cols} for r in rows]
    write_table("F05a_detailed_accuracy_all_seeds", det, "Table F05a - every individual seed result")
    # per-class (Stage 11 family, held-out)
    pc = []
    for ds in DATASETS_:
        for p in ("SP", "MP"):
            for m in FAM:
                g = group(rows, "stage11", ds, p, m, "heldout")
                if not g:
                    continue
                r = {"dataset": DS_LABEL[ds], "protocol": PL[p], "Method": FAM_LABEL[m], "n": len(g)}
                for c in class_names(ds):
                    r[c] = pct(mean([x[f"IoU__{c}"] for x in g]))
                pc.append(r)
    write_table("F14_per_class_IoU_heldout", pc, "Per-class IoU on held-out (%; mean over backbone seeds)")
    # corrections
    cr = []
    for fam in ("stage11", "historical"):
        for ds in DATASETS_:
            for sp in SPLITS:
                for p in ("SP", "MP"):
                    for m in FAM[1:]:
                        g = group(rows, fam, ds, p, m, sp)
                        if not g:
                            continue
                        cr.append({"family": fam, "dataset": DS_LABEL[ds], "split": sp, "protocol": PL[p],
                                   "Method": FAM_LABEL[m], "n": len(g),
                                   "beneficial raw (mean)": num(mean([x["beneficial_raw"] for x in g]), 0),
                                   "harmful raw (mean)": num(mean([x["harmful_raw"] for x in g]), 0),
                                   "net raw (mean)": num(mean([x["net_corrected_raw"] for x in g]), 0),
                                   "beneficial voxels (mean)": num(mean([x["beneficial_voxels"] for x in g]), 0),
                                   "harmful voxels (mean)": num(mean([x["harmful_voxels"] for x in g]), 0),
                                   "switched voxels (mean)": num(mean([x["switched_voxels"] for x in g]), 0)})
    write_table("F15_beneficial_harmful_corrections", cr, "Beneficial and harmful corrections")
    return out


# ====================================================================== verification tables
def verification_tables(rows):
    out = {}
    sx = []
    for ds in DATASETS_:
        for s in SEEDS:
            r = load_json(OUT / "caches/PointNet2_MSG" / ds / f"seed{s}" / "EXTRACTION_REPORT.json")
            if not r:
                continue
            for sp in SPLITS:
                c = r["splits"][sp]
                sh = c["shift_vs_multipass"]
                sx.append({"dataset": DS_LABEL[ds], "seed": s, "split": sp, "voxels": c["voxels"],
                           "SP top-1 agreement with stored BASE": c.get("base_top1_agreement"),
                           "mismatches vs BASE": c.get("base_top1_mismatches"),
                           "SP vs MP top-1 agreement": round(sh["top1_agreement_SP_vs_MP"], 5),
                           "feature cosine SP vs MP": round(sh["feature_cosine_mean"], 4),
                           "feature mean |diff|": round(sh["feature_mean_abs_diff"], 4),
                           "median margin SP": round(sh["margin_median_SP"], 4),
                           "median margin MP": round(sh["margin_median_MP"], 4),
                           "5 % gate Jaccard SP vs MP": round(sh["gate05_jaccard_SP_vs_MP"], 4),
                           "SP extraction s": round(c["extraction"].get("total_seconds") or 0, 1)})
    out["SPX"] = write_table("F11_single_pass_cache_checks", sx,
                             "Single-pass caches: reproduction of the stored BASE predictions and SP-vs-MP shift")
    # MP reproduction of historical numbers
    hist = {}
    p8 = PROJECT_ROOT / "results/stage08/tables/ALL_CHECKPOINT_RESULTS_LONG.csv"
    if p8.exists():
        for r in csv.DictReader(open(p8, encoding="utf-8")):
            if r["category"] != "validation_best":
                continue
            want = {"E0": "none", "E1": "all", "E2": "P", "E3_CPAR": "P", "E4_LG_CPAR": "P"}
            if r["method"] in want and r["op"] == want[r["method"]]:
                m = "LG_FULL" if r["method"] == "E4_LG_CPAR" else r["method"]
                hist[(r["dataset"], m, int(r["seed"]), r["split"])] = float(r["mIoU"])
    rp = []
    for r in rows:
        if r["protocol"] != "MP" or r["method"] == "LG_SEL":
            continue
        ref, src = None, None
        if r["backbone_seed"] == 42:
            k = (r["dataset"], r["method"], 42 if r["method"] == "E0" else int(r["head_seed"]), r["split"])
            ref, src = hist.get(k), "Stage 08 ALL_CHECKPOINT_RESULTS_LONG (validation_best)"
        else:
            h = load_json(OUT11 / "eval/heads" / r["dataset"] / f"HEVAL__PointNet2_MSG__seed{r['backbone_seed']}.json")
            if h:
                e = h["splits"][r["split"]]
                if r["method"] == "E0":
                    ref = e["reference"]["mIoU"]
                else:
                    v = "LG" if r["method"] == "LG_FULL" else "NEUTRAL"
                    ref = e["heads"].get(v, {}).get("ops", {}).get("P", {}).get("mIoU")
                src = "Stage 11 HEVAL"
        if ref is None:
            continue
        rp.append({"dataset": DS_LABEL[r["dataset"]], "backbone_seed": r["backbone_seed"], "method": r["method"],
                   "head_seed": r["head_seed"], "split": r["split"], "Stage 11F mIoU": r["mIoU"], "historical mIoU": ref,
                   "abs diff": abs(r["mIoU"] - ref), "exact (<1e-9)": abs(r["mIoU"] - ref) < 1e-9, "source": src})
    out["REPRO"] = write_table("F12_multipass_reproduction_check", rp,
                               "Multipass recomputation vs the recorded historical numbers")
    # equivalence levels
    eqr, eqh = [], []
    for ds in DATASETS_:
        for p in ("SP", "MP"):
            for s in SEEDS:
                e = load_json(OUT / "equiv" / ds / f"EQUIV__{p}__seed{s}.json")
                if not e or e.get("status") != "COMPLETED":
                    continue
                for sp in SPLITS:
                    x = e["splits"][sp]
                    L = x["levels"]
                    eqr.append({"dataset": DS_LABEL[ds], "protocol": PL[p], "seed": s, "split": sp,
                                "candidates": x["candidates"],
                                "candidate indices equal": L["candidates"]["exact_equal"],
                                "neighbour lists equal": L["neighbours"]["exact_equal"],
                                "neighbour mismatching entries": L["neighbours"].get("mismatches"),
                                "geometry exact fraction": L["geometry"]["exact_equal_elements"] / max(L["geometry"]["elements"], 1),
                                "geometry max |diff|": L["geometry"].get("max_abs_diff"),
                                "semantic exact fraction": L["semantic"]["exact_equal_elements"] / max(L["semantic"]["elements"], 1),
                                "semantic max |diff|": L["semantic"].get("max_abs_diff"),
                                "context fp16 exact fraction": L["context_fp16"]["exact_equal_elements"] / max(L["context_fp16"]["elements"], 1),
                                "context fp16 max |diff|": L["context_fp16"].get("max_abs_diff"),
                                "support = complete scene": all(q["tree_points"] == q["scene_voxels"] for q in x["support"]),
                                "neighbour slots outside candidates": round(float(np.mean([q["neighbour_slots_outside_candidate_set"] for q in x["support"]])), 4),
                                "selective context CPU s": round(x["selective_context_cpu_seconds"], 2)})
                    for h in x["heads"]:
                        hl = h["levels_cpu_fp32"]
                        eqh.append({"dataset": DS_LABEL[ds], "protocol": PL[p], "seed": s, "split": sp,
                                    "head": h["method"], "head_seed": h["head_seed"],
                                    "norm ctx max |diff|": hl["norm_ctx"].get("max_abs_diff"),
                                    "group weights max |diff|": hl.get("group_weights", {}).get("max_abs_diff", ""),
                                    "modulated ctx max |diff|": hl.get("modulated_ctx", {}).get("max_abs_diff", ""),
                                    "logits max |diff| (CPU fp32)": hl["logits"].get("max_abs_diff"),
                                    "KEEP/SWITCH mismatches (CPU fp32)": h["keep_switch_cpu_fp32"].get("mismatches"),
                                    "prob max |diff| (GPU bf16)": h.get("probability_gpu_bf16", {}).get("max_abs_diff", ""),
                                    "KEEP/SWITCH mismatches (GPU bf16)": h.get("keep_switch_gpu_bf16", {}).get("mismatches", ""),
                                    "final voxel mismatches": h["final_voxel_labels"].get("mismatches"),
                                    "voxel agreement": h["final_voxel_agreement"],
                                    "raw-point mismatches": h["raw_point_labels"]["mismatches"],
                                    "raw points": h["raw_point_labels"]["raw_points"],
                                    "mIoU diff (pp)": pp(h["metrics"]["mIoU"]["diff"], 4),
                                    "OA diff (pp)": pp(h["metrics"]["OA"]["diff"], 4),
                                    "mAcc diff (pp)": pp(h["metrics"]["mAcc"]["diff"], 4),
                                    "macro-F1 diff (pp)": pp(h["metrics"]["macro_F1"]["diff"], 4),
                                    "full(candidate path) vs ACC voxel mismatches": h.get("vs_ACC_all_voxel_batch_path", {}).get("full_context_candidate_batch_vs_ACC", {}).get("mismatches", ""),
                                    "_mIoU_diff": h["metrics"]["mIoU"]["diff"], "_agree": h["final_voxel_agreement"],
                                    "_raw_mis": h["raw_point_labels"]["mismatches"]})
    out["EQL"] = write_table("F13a_equivalence_descriptor_levels", eqr, "Full vs Selective: descriptor levels")
    out["EQH"] = write_table("F13b_equivalence_head_levels", [{k: v for k, v in r.items() if not k.startswith("_")}
                                                             for r in eqh], "Full vs Selective: head and prediction levels")
    out["_eqh"], out["_eqr"] = eqh, eqr
    pr = []
    for ds in DATASETS_:
        for p in ("SP", "MP"):
            e = load_json(OUT / "equiv" / ds / f"EQUIVPIPE__{p}__seed42.json")
            if not e or e.get("status") != "COMPLETED":
                continue
            for sp in SPLITS:
                x = e["splits"][sp]
                pr.append({"dataset": DS_LABEL[ds], "protocol": PL[p], "split": sp,
                           "pipeline backbone top-1 mismatches vs cache": x["backbone_vs_cache"]["top1"].get("mismatches"),
                           "pipeline logits max |diff| vs cache": x["backbone_vs_cache"]["logits"].get("max_abs_diff"),
                           "candidates equal": x["candidates"]["exact_equal"],
                           "P(SWITCH) max |diff|": x["switch_probability"].get("max_abs_diff"),
                           "KEEP/SWITCH mismatches": x["keep_switch"].get("mismatches"),
                           "final voxel mismatches": x["final_voxel_labels"].get("mismatches"),
                           "raw-point mismatches": x["raw_point_labels"]["mismatches"],
                           "mIoU full": pct(x["metrics"]["mIoU"]["full"], 3),
                           "mIoU selective": pct(x["metrics"]["mIoU"]["selective"], 3),
                           "mIoU diff (pp)": pp(x["metrics"]["mIoU"]["diff"], 4),
                           "context rows full / selective": f"{x['context_rows']['full']} / {x['context_rows']['selective']}"})
    out["EQP"] = write_table("F13c_equivalence_production_pipeline", pr,
                             "Full vs Selective in the production in-memory pipeline (seed 42, one backbone pass)")
    return out


# ====================================================================== timing tables
def tval(sub, k):
    v = [x.get(k) for x in sub.values() if x.get(k) is not None]
    return v


def timing_tables(T, rows, base):
    from src.stage11f.bench import METHODS
    out = {}
    tm = ["PointNet2_MSG"] + METHODS        # PointNet2_MSG = SP:E0 (one measurement)

    def src(m):
        return "SP:E0" if m == "PointNet2_MSG" else m
    # F02
    f02, f03, br, det, inval, cold = [], [], [], [], [], []
    for ds in DATASETS_:
        for m in tm:
            w = valid_subs(T, "WARM", ds, src(m))
            fx = valid_subs(T, "FIX", ds, src(m))
            tot = tval(w, "total_s")
            u = T.get(("WARM", ds, src(m))) or T.get(("FIX", ds, src(m))) or {}
            params = (list(w.values())[0].get("parameters") if w else None) or u.get("parameters") or \
                (list(fx.values())[0].get("parameters") if fx else None)
            f16 = fx.get("16384")
            f02.append({"dataset": DS_LABEL[ds], "Method": tm_label(m) if m != "PointNet2_MSG" else
                        "PointNet++ MSG (previous work; = E0 single-pass)",
                        "Parameters": params or "",
                        "Latency at matched input (16,384-voxel block + support, ms)":
                            f"{num(f16['mean_ms'])} ± {num(f16['std_ms'])}" if f16 else "not measured",
                        "matched input voxels incl. support": f16["input_voxels_with_support"] if f16 else "",
                        "End-to-end runtime (warm, s)": f"{num(mean(tot), 2)} ± {num(sd(tot), 2)}" if tot else "not measured",
                        "n warm": len(tot),
                        "Throughput (raw points/s)": num(mean(tval(w, "raw_points_per_s")), 0) if w else "",
                        "Peak VRAM (GB, torch max allocated)": num(max(tval(w, "peak_gpu_alloc_GB")), 2) if w else "",
                        "Peak CPU RAM (GiB, process tree)": num(max(tval(w, "peak_rss_mib_process_tree")) / 1024, 2) if w else "",
                        "_tot": mean(tot), "_m": m, "_ds": ds})
            for k, v in w.items():
                det.append({"part": "WARM", "dataset": ds, "method": src(m), "key": k, **flat(v)})
            if w:
                br.append({"dataset": DS_LABEL[ds], "Method": tm_label(src(m)) if m != "PointNet2_MSG" else "PointNet++ MSG",
                           **{c: num(mean(tval(w, c)), 2) for c in ("load_and_preprocess_s", "backbone_s", "gate_s",
                                                                     "context_s", "head_s", "reconstruct_s",
                                                                     "unaccounted_s", "total_s")},
                           "forward calls": list(w.values())[0]["forward_calls"],
                           "forward samples": list(w.values())[0]["forward_samples"],
                           "processed points": list(w.values())[0]["processed_points"],
                           "raw points": list(w.values())[0]["raw_points"], "_m": src(m), "_ds": ds})
    for part in ("HEAD", "FWD", "FIX", "COLD"):
        for (pa, ds, m), u in T.items():
            if pa != part:
                continue
            for k, v in u["subs"].items():
                det.append({"part": part, "dataset": ds, "method": m, "key": k, **flat(v)})
    for (pa, ds, m), u in T.items():
        for h in u.get("history", []):
            inval.append({"part": pa, "dataset": ds, "method": m, "key": h.get("key"), "measured": h.get("measured"),
                          "foreign_max_sm_percent": h.get("foreign_max_sm_percent"),
                          "foreign_active_pids": h.get("foreign_active_pids"), "status": h.get("status")})
    out["F02"] = write_table("F02_computational_efficiency",
                             [{k: v for k, v in r.items() if not k.startswith("_")} for r in f02],
                             "Table F02 - Computational efficiency (controlled, uncontended GPU; seed-42 checkpoints)")
    out["_f02"] = f02
    out["BR"] = write_table("F09_runtime_component_breakdown", [{k: v for k, v in r.items() if not k.startswith("_")}
                                                                for r in br], "Warm end-to-end runtime components (s)")
    out["_br"] = br
    write_table("F05b_detailed_timing_repetitions", det, "Table F05b - every valid timing sub-measurement / repetition")
    write_table("F05c_invalid_contended_measurements", inval,
                "Measurements discarded because another process used the GPU (repeated later)")
    # F03 SP vs MP
    for ds in DATASETS_:
        for m in FAM:
            ws, wm = tval(valid_subs(T, "WARM", ds, f"SP:{m}"), "total_s"), tval(valid_subs(T, "WARM", ds, f"MP:{m}"), "total_s")
            fs, fm = valid_subs(T, "FIX", ds, f"SP:{m}").get("16384"), valid_subs(T, "FIX", ds, f"MP:{m}").get("16384")
            r = {"dataset": DS_LABEL[ds], "Method": FAM_LABEL[m]}
            for sp in SPLITS:
                gs, gm = group(rows, "stage11", ds, "SP", m, sp), group(rows, "stage11", ds, "MP", m, sp)
                pairs = [(a, b) for a in gs for b in gm if a["backbone_seed"] == b["backbone_seed"]]
                r[f"mIoU difference {sp} (pp, SP-MP)"] = msd([a["mIoU"] - b["mIoU"] for a, b in pairs], pp)
                r[f"OA difference {sp} (pp)"] = msd([a["OA"] - b["OA"] for a, b in pairs], pp)
                r[f"n seeds {sp}"] = len(pairs)
            if ws and wm:
                r["Runtime reduction (%) warm e2e"] = num(100 * (1 - mean(ws) / mean(wm)), 1)
                r["Speedup (x) warm e2e"] = num(mean(wm) / mean(ws), 2)
            else:
                r["Runtime reduction (%) warm e2e"] = r["Speedup (x) warm e2e"] = "not measured"
            r["Speedup (x) fixed 16,384 block"] = num(fm["mean_ms"] / fs["mean_ms"], 2) if fs and fm else "not measured"
            r["_red"] = (1 - mean(ws) / mean(wm)) if ws and wm else None
            r["_spd"] = (mean(wm) / mean(ws)) if ws and wm else None
            f03.append(r)
    out["F03"] = write_table("F03_single_vs_multipass", [{k: v for k, v in r.items() if not k.startswith("_")}
                                                         for r in f03], "Table F03 - Single-pass versus multipass")
    out["_f03"] = f03
    # head-only, forward-only, fixed-input, cold
    hd = []
    for ds in DATASETS_:
        for k, v in valid_subs(T, "HEAD", ds, "heads").items():
            h, n = k.split("|")
            hd.append({"dataset": DS_LABEL[ds], "head": {"LG": "LG-CPAR (Full = Selective head)"}.get(h, FAM_LABEL.get(h, h)),
                       "candidates": int(n), "mean ms": round(v["mean_ms"], 4), "std ms": round(v["std_ms"], 4),
                       "median ms": round(v["median_ms"], 4), "p95 ms": round(v["p95_ms"], 4),
                       "candidates/s": num(v["throughput_points_per_s"], 0), "parameters": v["parameters"]})
    hd.sort(key=lambda r: (r["dataset"], r["head"], r["candidates"]))
    out["HEAD"] = write_table("F06_refinement_head_only_latency", hd, "Refinement-head-only latency (CUDA events, bf16)")
    fw = []
    for ds in DATASETS_:
        for a in PREV:
            for k, v in valid_subs(T, "FWD", ds, a).items():
                fw.append({"dataset": DS_LABEL[ds], "backbone": PREV_LABEL[a], "input": k, "status": v.get("status"),
                           "batch size": v.get("batch_size"), "input points": v.get("input_points"),
                           "processed points": v.get("processed_points", ""),
                           "mean ms": num(v.get("mean_ms"), 3), "std ms": num(v.get("std_ms"), 3),
                           "median ms": num(v.get("median_ms"), 3), "p95 ms": num(v.get("p95_ms"), 3),
                           "input points/s": num(v.get("throughput_points_per_s"), 0),
                           "peak alloc MB": num(v.get("peak_gpu_alloc_MB"), 0), "parameters": v.get("parameters")})
    out["FWD"] = write_table("F07_backbone_forward_only_latency", fw,
                             "Backbone forward-only latency (native batch and matched single-sample inputs)")
    fxr = []
    for ds in DATASETS_:
        for m in tm[1:]:
            for k, v in sorted(valid_subs(T, "FIX", ds, m).items(), key=lambda kv: int(kv[0])):
                fxr.append({"dataset": DS_LABEL[ds], "Method": tm_label(m), "target voxels": int(k),
                            "input voxels incl. support": v["input_voxels_with_support"],
                            "mean ms": num(v["mean_ms"]), "std ms": num(v["std_ms"]), "median ms": num(v["median_ms"]),
                            "p95 ms": num(v["p95_ms"]), "preprocess ms": num(v["preprocess_ms"]),
                            "backbone ms": num(v["backbone_ms"]), "gate ms": num(v["gate_ms"], 2),
                            "context ms": num(v["context_ms"]), "head ms": num(v["head_ms"], 2),
                            "reconstruct ms": num(v["reconstruct_ms"], 3), "forward calls": v["forward_calls"],
                            "forward samples": v["forward_samples"], "processed points": v["processed_points"],
                            "candidates": v["candidates"], "peak alloc MB": num(v["peak_gpu_alloc_MB"], 0)})
    out["FIX"] = write_table("F08_fixed_input_pipeline_latency", fxr, "Fixed-input full-pipeline latency")
    for ds in DATASETS_:
        for m in tm[1:]:
            c = valid_subs(T, "COLD", ds, m)
            if not c:
                continue
            cold.append({"dataset": DS_LABEL[ds], "Method": tm_label(m), "n": len(c),
                         "process wall s": f"{num(mean(tval(c, 'process_wall_s')), 2)} ± {num(sd(tval(c, 'process_wall_s')), 2)}",
                         "imports+startup s": num(mean(tval(c, "imports_and_startup_s")), 2),
                         "CUDA init s": num(mean(tval(c, "cuda_init_s")), 2),
                         "model load s": num(mean(tval(c, "model_load_s")), 2),
                         "pipeline total s": num(mean(tval(c, "total_s")), 2),
                         "peak CPU RAM GiB": num(max(tval(c, "peak_rss_mib_process_tree")) / 1024, 2)})
    out["COLD"] = write_table("F10_cold_inference", cold, "Cold inference (fresh process: imports, CUDA, model, one run)")
    return out


def flat(v):
    o = {}
    for k, x in v.items():
        if isinstance(x, (dict, list)):
            if k == "env":
                o.update({f"env_{a}": b for a, b in x.items() if not isinstance(b, (dict, list))})
            elif k == "metrics":
                o.update({f"run_{a}": b for a, b in x.items()})
            continue
        o[k] = x
    return o


# ====================================================================== F04
def f04_table(V, T):
    rows = []
    eqh, eqr = V.get("_eqh", []), V.get("_eqr", [])
    for ds in DATASETS_:
        for p in ("SP", "MP"):
            hs = [h for h in eqh if h["dataset"] == DS_LABEL[ds] and h["protocol"] == PL[p] and h["head"] == "LG"]
            rs = [r for r in eqr if r["dataset"] == DS_LABEL[ds] and r["protocol"] == PL[p]]
            if not hs:
                continue
            wf = tval(valid_subs(T, "WARM", ds, f"{p}:LG_FULL"), "total_s")
            ws = tval(valid_subs(T, "WARM", ds, f"{p}:LG_SEL"), "total_s")
            cf = tval(valid_subs(T, "WARM", ds, f"{p}:LG_FULL"), "context_s")
            cs = tval(valid_subs(T, "WARM", ds, f"{p}:LG_SEL"), "context_s")
            rows.append({"Dataset": DS_LABEL[ds], "Inference protocol": PL[p],
                         "checks (seed x split x LG head)": len(hs),
                         "Descriptor agreement (context fp16 exact fraction, min)":
                             f"{min(r['context fp16 exact fraction'] for r in rs):.6f}" if rs else "",
                         "descriptor max |diff|": max((r["context fp16 max |diff|"] or 0) for r in rs) if rs else "",
                         "Prediction agreement (voxel, min)": f"{min(h['_agree'] for h in hs):.6f}",
                         "voxel mismatches (total)": sum(h["final voxel mismatches"] or 0 for h in hs),
                         "raw-point mismatches (total)": sum(h["_raw_mis"] for h in hs),
                         "mIoU difference (pp, max |.|)": pp(max(abs(h["_mIoU_diff"]) for h in hs), 4),
                         "Runtime reduction (%) warm e2e": num(100 * (1 - mean(ws) / mean(wf)), 1) if wf and ws else "not measured",
                         "Context-stage reduction (%)": num(100 * (1 - mean(cs) / mean(cf)), 1) if cf and cs else "not measured"})
    return write_table("F04_full_vs_selective_context", rows, "Table F04 - Full Context versus Selective Context")


# ====================================================================== figures
def figures(A, V, TT, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.stage11.figures import AXIS, GRID, INK, INK2, SERIES, style
    style()
    FIGD.mkdir(parents=True, exist_ok=True)
    made = []

    def save(fig, name, data):
        for ext in ("png", "pdf", "svg"):
            fig.savefig(FIGD / f"{name}.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight")
        fig.savefig(FIGD / f"{name}_preview.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        (FIGD / "data").mkdir(exist_ok=True)
        cols = list(dict.fromkeys(k for r in data for k in r)) or ["note"]
        with open(FIGD / "data" / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in data or [{"note": "no data"}]:
                w.writerow({k: r.get(k, "") for k in cols})
        made.append(name)

    def pending(name, title):
        fig, ax = plt.subplots(figsize=(6.5, 1.6))
        ax.axis("off")
        ax.text(0.5, 0.5, f"{title}\nControlled timing not yet measured (waiting for an uncontended GPU).",
                ha="center", va="center", color=INK2, fontsize=8)
        save(fig, name, [{"note": "pending"}])

    f02 = {(r["_ds"], r["_m"]): r for r in TT.get("_f02", [])}
    br = TT.get("_br", [])
    T = TT.get("_T", {})
    # F1 runtime SP vs MP
    if any(f02.get((ds, f"SP:{m}"), {}).get("_tot") for ds in DATASETS_ for m in FAM):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
        data = []
        for ax, ds in zip(axes, DATASETS_):
            y = np.arange(len(FAM))
            for k, (p, c) in enumerate((("SP", SERIES[0]), ("MP", SERIES[1]))):
                vals, errs = [], []
                for m in FAM:
                    t = tval(valid_subs(T, "WARM", ds, f"{p}:{m}"), "total_s")
                    vals.append(mean(t) or 0)
                    errs.append(sd(t) or 0)
                    data.append({"dataset": ds, "protocol": p, "method": m, "mean_s": mean(t), "sd_s": sd(t), "n": len(t)})
                ax.barh(y + (k - 0.5) * 0.38, vals, height=0.36, xerr=errs, color=c, label=PL[p],
                        error_kw={"elinewidth": 0.7, "ecolor": INK2, "capsize": 1.5}, edgecolor="white", linewidth=0.8)
                for yy, v in zip(y + (k - 0.5) * 0.38, vals):
                    if v:
                        ax.text(v, yy, f" {v:.1f}", va="center", fontsize=6, color=INK2)
            ax.set_yticks(y, [FAM_LABEL[m] for m in FAM])
            ax.invert_yaxis()
            ax.set_xlabel("warm end-to-end runtime, held-out scene (s)")
            ax.set_title(DS_LABEL[ds])
        axes[0].legend(loc="lower right")
        fig.suptitle("Single-pass vs multipass_r2 runtime (controlled timing, mean ± SD of 5 warm runs)", fontsize=9)
        fig.tight_layout()
        save(fig, "FigF01_single_vs_multipass_runtime", data)
    else:
        pending("FigF01_single_vs_multipass_runtime", "Single-pass vs multipass runtime")
    # F2 accuracy SP vs MP (held-out + validation, Stage 11 family, seed dots)
    if rows:
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True)
        data = []
        for i, sp in enumerate(SPLITS):
            for j, ds in enumerate(DATASETS_):
                ax = axes[i, j]
                x = np.arange(len(FAM))
                for k, (p, c, mk) in enumerate((("SP", SERIES[0], "o"), ("MP", SERIES[1], "s"))):
                    mu = []
                    for q, m in enumerate(FAM):
                        g = group(rows, "stage11", ds, p, m, sp)
                        v42 = [100 * r["mIoU"] for r in g if r["backbone_seed"] == 42]
                        v = [100 * r["mIoU"] for r in g if r["backbone_seed"] != 42]
                        mu.append(v42[0] if v42 else np.nan)
                        ax.scatter([q + (k - 0.5) * 0.25] * len(v), v, s=9, color="#9c9c9c", zorder=2, linewidth=0)
                        for r in g:
                            data.append({"split": sp, "dataset": ds, "protocol": p, "method": m,
                                         "backbone_seed": r["backbone_seed"], "mIoU_pct": 100 * r["mIoU"]})
                    ax.scatter(x + (k - 0.5) * 0.25, mu, marker=mk, s=26, color=c, zorder=3, label=PL[p],
                               edgecolor="white", linewidth=0.6)
                ax.set_xticks(x, ["E0", "E1", "E2", "E3-CPAR", "LG Full", "LG Sel."], rotation=0)
                ax.set_title(f"{DS_LABEL[ds]} - {sp}")
                ax.set_ylabel("mIoU (%)")
        from matplotlib.lines import Line2D
        fig.legend([Line2D([], [], ls="", marker="o", color=SERIES[0]), Line2D([], [], ls="", marker="s", color=SERIES[1]),
                    Line2D([], [], ls="", marker="o", color="#9c9c9c", ms=3)],
                   ["single-pass (backbone seed 42)", "multipass_r2 (backbone seed 42)",
                    "backbone seeds 123 / 2027 (E0, E3-CPAR, LG-CPAR only)"], loc="lower center", ncol=3,
                   bbox_to_anchor=(0.5, -0.02))
        fig.suptitle("Accuracy: single-pass vs multipass_r2 (independently trained backbones, head seed = backbone seed)",
                     fontsize=8.5)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        save(fig, "FigF02_single_vs_multipass_accuracy", data)
    # F3 previous-work latency (fixed 16,384 block + forward-only matched 16,384)
    fx = {(ds, m): valid_subs(T, "FIX", ds, m).get("16384") for ds in DATASETS_ for m in
          (PREV[1:] + [f"SP:{x}" for x in FAM] + [f"MP:{x}" for x in FAM])}
    if any(fx.values()):
        order = PREV[1:] + ["SP:E0", "SP:LG_SEL", "SP:LG_FULL", "MP:E0", "MP:LG_SEL", "MP:LG_FULL"]
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
        data = []
        for ax, ds in zip(axes, DATASETS_):
            y = np.arange(len(order))
            for q, m in enumerate(order):
                v = fx.get((ds, m))
                c = SERIES[0] if m in PREV else (SERIES[2] if m.startswith("SP") else SERIES[1])
                if v:
                    ax.barh(q, v["mean_ms"], xerr=v["std_ms"], color=c, height=0.65, edgecolor="white",
                            error_kw={"elinewidth": 0.7, "ecolor": INK2})
                    ax.text(v["mean_ms"], q, f" {v['mean_ms']:.0f}", va="center", fontsize=6, color=INK2)
                    data.append({"dataset": ds, "method": m, "mean_ms": v["mean_ms"], "std_ms": v["std_ms"],
                                 "input_voxels": v["input_voxels_with_support"]})
            ax.set_yticks(y, [("PointNet++ (=E0 SP)" if m == "SP:E0" else tm_label(m).replace(" Context", "")
                               .replace("LG-CPAR", "LG")) for m in order], fontsize=6.5)
            ax.invert_yaxis()
            ax.set_xlabel("latency, 16,384-voxel block + support (ms)")
            ax.set_title(DS_LABEL[ds])
        from matplotlib.patches import Patch
        fig.legend([Patch(color=SERIES[0]), Patch(color=SERIES[2]), Patch(color=SERIES[1])],
                   ["previous work (native single-pass)", "PointNet++ family, single-pass", "PointNet++ family, multipass_r2"],
                   loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
        fig.suptitle("Fixed-input pipeline latency (controlled; mean ± SD of 30 timed runs)", fontsize=9)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        save(fig, "FigF03_previous_work_latency", data)
    else:
        pending("FigF03_previous_work_latency", "Previous-work latency comparison")
    # F4 e2e runtime all methods, F5 trade-off
    allm = ["PointNet2_MSG"] + PREV[1:] + [f"SP:{x}" for x in FAM[1:]] + [f"MP:{x}" for x in FAM]
    if any(f02.get((ds, m), {}).get("_tot") for ds in DATASETS_ for m in allm):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
        data = []
        for ax, ds in zip(axes, DATASETS_):
            for q, m in enumerate(allm):
                t = tval(valid_subs(T, "WARM", ds, "SP:E0" if m == "PointNet2_MSG" else m), "total_s")
                c = SERIES[0] if (m in PREV) else (SERIES[2] if m.startswith("SP") else SERIES[1])
                if t:
                    ax.barh(q, mean(t), xerr=sd(t) or 0, color=c, height=0.65, edgecolor="white",
                            error_kw={"elinewidth": 0.7, "ecolor": INK2})
                    ax.text(mean(t), q, f" {mean(t):.1f}", va="center", fontsize=6, color=INK2)
                    data.append({"dataset": ds, "method": m, "mean_s": mean(t), "sd_s": sd(t), "n": len(t)})
            ax.set_yticks(np.arange(len(allm)), [("PointNet++ MSG (= E0 SP)" if m == "PointNet2_MSG" else
                                                  tm_label(m).replace(" Context", "").replace("LG-CPAR", "LG"))
                                                 for m in allm], fontsize=6.3)
            ax.invert_yaxis()
            ax.set_xlabel("warm end-to-end runtime, held-out scene (s)")
            ax.set_title(DS_LABEL[ds])
        from matplotlib.patches import Patch
        fig.legend([Patch(color=SERIES[0]), Patch(color=SERIES[2]), Patch(color=SERIES[1])],
                   ["previous work", "PointNet++ family, single-pass", "PointNet++ family, multipass_r2"],
                   loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
        fig.suptitle("End-to-end held-out runtime (controlled; loading included; mean ± SD of 5 warm runs)", fontsize=9)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        save(fig, "FigF04_end_to_end_runtime", data)
        # F5
        base = A.get("_base", {})
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
        data = []
        for ax, ds in zip(axes, DATASETS_):
            for m in allm:
                mm = "SP:E0" if m == "PointNet2_MSG" else m
                t = tval(valid_subs(T, "WARM", ds, mm), "total_s")
                if not t:
                    continue
                if m in PREV:
                    acc = base.get((ds, m, 42, "heldout"), {}).get("mIoU")
                    c, mk = SERIES[0], "o"
                else:
                    p, x = mm.split(":")
                    g = [r for r in rows if (r["dataset"], r["protocol"], r["backbone_seed"], r["method"], r["split"]) ==
                         (ds, p, 42, x, "heldout") and (x == "E0" or r["head_seed"] == 42)]
                    acc = g[0]["mIoU"] if g else None
                    c, mk = (SERIES[2], "^") if p == "SP" else (SERIES[1], "s")
                if acc is None:
                    continue
                ax.scatter(mean(t), 100 * acc, color=c, marker=mk, s=28, edgecolor="white", linewidth=0.6, zorder=3)
                lab = {"PointNet2_MSG": "PN++", "DGCNN": "DGCNN", "RandLANet": "RandLA", "KPConv": "KPConv",
                       "PTv3": "PTv3", "LitePT": "LitePT"}.get(m)
                if lab is None and mm.split(":")[1] in ("LG_SEL", "LG_FULL", "E0"):
                    lab = {"LG_SEL": "LG Sel.", "LG_FULL": "LG Full", "E0": "E0"}[mm.split(":")[1]] + \
                        (" SP" if mm.startswith("SP") else " MP")
                if lab:
                    ax.annotate(lab, (mean(t), 100 * acc), xytext=(3, 2), textcoords="offset points", fontsize=5.8,
                                color=INK2)
                data.append({"dataset": ds, "method": m, "runtime_s": mean(t), "heldout_mIoU_pct": 100 * acc})
            ax.set_xscale("log")
            ax.set_xlabel("warm end-to-end runtime (s, log scale)")
            ax.set_ylabel("held-out mIoU (%), seed 42")
            ax.set_title(DS_LABEL[ds])
        from matplotlib.lines import Line2D
        fig.legend([Line2D([], [], ls="", marker="o", color=SERIES[0]), Line2D([], [], ls="", marker="^", color=SERIES[2]),
                    Line2D([], [], ls="", marker="s", color=SERIES[1])],
                   ["previous work", "PointNet++ family, single-pass", "PointNet++ family, multipass_r2"],
                   loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
        fig.suptitle("Accuracy-runtime trade-off (seed-42 checkpoints, controlled timing)", fontsize=9)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        save(fig, "FigF05_accuracy_runtime_tradeoff", data)
    else:
        pending("FigF04_end_to_end_runtime", "End-to-end runtime comparison")
        pending("FigF05_accuracy_runtime_tradeoff", "Accuracy-runtime trade-off")
    # F6 full vs selective
    eqh = V.get("_eqh", [])
    if eqh:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
        data = []
        cats = [(ds, p) for ds in DATASETS_ for p in ("SP", "MP")]
        ax = axes[0]
        ax.axis("off")
        cell = []
        for ds, p in cats:
            hs = [h for h in eqh if h["dataset"] == DS_LABEL[ds] and h["protocol"] == PL[p] and h["head"] == "LG"]
            if not hs:
                continue
            mis = sum(h["final voxel mismatches"] or 0 for h in hs)
            raw_mis = sum(h["_raw_mis"] for h in hs)
            raw_n = sum(h["raw points"] for h in hs)
            dmax = max(abs(h["_mIoU_diff"]) for h in hs) * 100
            cell.append([f"{DS_LABEL[ds]}\n{PL[p]}", str(len(hs)), f"{mis}", f"{raw_mis} / {raw_n / 1e6:.0f} M",
                         f"{dmax:.4f}"])
            data.append({"dataset": ds, "protocol": p, "checks": len(hs), "voxel_mismatches_total": mis,
                         "raw_point_mismatches_total": raw_mis, "raw_points_compared": raw_n,
                         "max_abs_mIoU_diff_pp": dmax})
        if cell:
            tb = ax.table(cellText=cell, colLabels=["dataset /\nprotocol", "checks", "voxel\nmismatches",
                                                    "raw-point\nmismatches", "max |ΔmIoU|\n(pp)"],
                          loc="center", cellLoc="center")
            tb.auto_set_font_size(False)
            tb.set_fontsize(6.5)
            tb.scale(1, 2.1)
            for (r, c), cl in tb.get_celld().items():
                cl.set_edgecolor(GRID)
                if r == 0:
                    cl.set_facecolor("#f0f2f5")
        ax.set_title("Prediction agreement, LG-CPAR (all seeds, both splits, all head seeds)")
        ax = axes[1]
        have = False
        for q, (ds, p) in enumerate(cats):
            for k, (mm, c) in enumerate(((f"{p}:LG_FULL", SERIES[0]), (f"{p}:LG_SEL", SERIES[1]))):
                t = tval(valid_subs(T, "WARM", ds, mm), "total_s")
                if t:
                    have = True
                    ax.bar(q + (k - 0.5) * 0.38, mean(t), width=0.36, color=c, yerr=sd(t) or 0,
                           error_kw={"elinewidth": 0.7, "ecolor": INK2})
                    data.append({"dataset": ds, "protocol": p, "method": mm, "warm_total_s": mean(t)})
        ax.set_xticks(range(len(cats)), [f"{DS_LABEL[d]}\n{PL[p]}" for d, p in cats], fontsize=6.5)
        ax.set_ylabel("warm end-to-end runtime (s)")
        ax.set_title("Runtime (controlled)" if have else "Runtime: controlled timing pending")
        from matplotlib.patches import Patch
        if have:
            ax.legend([Patch(color=SERIES[0]), Patch(color=SERIES[1])], ["Full Context", "Selective Context"])
        fig.tight_layout()
        save(fig, "FigF06_full_vs_selective_context", data)
    # F7 breakdown
    if br:
        comps = [("load_and_preprocess_s", "loading + preprocessing"), ("backbone_s", "backbone"), ("gate_s", "gate"),
                 ("context_s", "context"), ("head_s", "modulation + head"), ("reconstruct_s", "reconstruction")]
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8), sharey=True)
        data = []
        order = ["SP:E0"] + PREV[1:] + [f"SP:{x}" for x in FAM[1:]] + [f"MP:{x}" for x in FAM]
        for ax, ds in zip(axes, DATASETS_):
            for q, m in enumerate(order):
                r = next((x for x in br if x["_ds"] == ds and x["_m"] == m), None)
                if not r:
                    continue
                left = 0.0
                for k, (c, lab) in enumerate(comps):
                    v = float(r[c] or 0)
                    ax.barh(q, v, left=left, color=SERIES[k], height=0.66, edgecolor="white", linewidth=0.8,
                            label=lab if q == 0 else None)
                    left += v
                    data.append({"dataset": ds, "method": m, "component": c, "seconds": v})
            ax.set_yticks(np.arange(len(order)), [("PointNet++ MSG (= E0 SP)" if m == "SP:E0" else tm_label(m)
                                                   .replace(" Context", "").replace("LG-CPAR", "LG")) for m in order],
                          fontsize=6.3)
            ax.invert_yaxis()
            ax.set_xlabel("warm runtime (s)")
            ax.set_title(DS_LABEL[ds])
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.03), fontsize=6.5)
        fig.suptitle("Runtime component breakdown (controlled warm runs, mean)", fontsize=9)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        save(fig, "FigF07_runtime_breakdown", data)
    else:
        pending("FigF07_runtime_breakdown", "Runtime component breakdown")
    return made


# ====================================================================== status and narrative
def status(V, TT, final):
    from src.stage11f.controller import build_queue
    st = load_json(LOG / "STATE.json", {})
    jobs = st.get("jobs", {})
    acc_ok = all(jobs.get(j, {}).get("status") == "COMPLETED" for j, _ in build_queue()
                 if j.split("|")[0] in ("SPX", "ACC", "EQUIV", "EQUIVPIPE"))
    tim = [j for j, _ in build_queue() if j.split("|")[0] in ("HEAD", "FWD", "FIX", "WARM", "COLD")]
    tdone = sum(1 for j in tim if jobs.get(j, {}).get("status") == "COMPLETED")
    tblk = sum(1 for j in tim if jobs.get(j, {}).get("status") in ("BLOCKED", "FAILED"))
    if acc_ok and tdone == len(tim):
        s = "STAGE11F_COMPLETED"
    elif acc_ok and not final:
        s = "STAGE11F_ACCURACY_COMPLETE_TIMING_PENDING"
    elif acc_ok:
        s = "STAGE11F_PARTIAL_TIMING_INCOMPLETE"
    else:
        s = "STAGE11F_PARTIAL"
    return {"status": s, "accuracy_and_verification_jobs_complete": acc_ok, "timing_units_total": len(tim),
            "timing_units_completed": tdone, "timing_units_blocked_or_failed": tblk,
            "job_counts": st.get("counts"), "generated": now(), "final": final,
            "stage11_status_unchanged": "STAGE11_PARTIAL_COMPLETE (16 explained verification FAILs) - not modified"}


def narrative(A, V, TT, rows, S):
    """Research-question answers computed from the tables: returns (EN lines, VI lines, verdict dict)."""
    en, vi, verdict = [], [], {}
    T = TT.get("_T", {})
    # ---- Q1 runtime
    for r in TT.get("_f03", []):
        if r["_red"] is not None:
            en.append(f"Q1 {r['dataset']} {r['Method']}: warm end-to-end runtime reduction single-pass vs multipass = "
                      f"{100 * r['_red']:.1f} % (speedup {r['_spd']:.2f}x; fixed 16,384-voxel block speedup "
                      f"{r['Speedup (x) fixed 16,384 block']}x).")
            vi.append(f"Q1 {r['dataset']} {r['Method']}: thời gian end-to-end (warm) giảm {100 * r['_red']:.1f} % khi "
                      f"thay multipass bằng single-pass (nhanh hơn {r['_spd']:.2f} lần; khối cố định 16.384 voxel: "
                      f"{r['Speedup (x) fixed 16,384 block']} lần).")
    if not any(r["_red"] is not None for r in TT.get("_f03", [])):
        en.append("Q1: controlled runtime not yet measured (no uncontended GPU window so far); no runtime claim is made.")
        vi.append("Q1: chưa đo được runtime có kiểm soát (chưa có khoảng GPU không tranh chấp); không đưa ra kết luận "
                  "về runtime.")
    # ---- Q2 accuracy
    for ds in DATASETS_:
        for sp in ("heldout", "validation"):
            for m in FAM:
                gs, gm = group(rows, "stage11", ds, "SP", m, sp), group(rows, "stage11", ds, "MP", m, sp)
                pairs = [(a, b) for a in gs for b in gm if a["backbone_seed"] == b["backbone_seed"]]
                if not pairs:
                    continue
                d = [a["mIoU"] - b["mIoU"] for a, b in pairs]
                verdict[("Q2", ds, sp, m)] = mean(d)
                en.append(f"Q2 {DS_LABEL[ds]} {sp} {FAM_LABEL[m]}: single-pass − multipass mIoU = {msd(d, pp)} pp over "
                          f"{len(d)} backbone seed(s) (range {pp(min(d))} … {pp(max(d))}).")
                vi.append(f"Q2 {DS_LABEL[ds]} {sp} {FAM_LABEL[m]}: mIoU single-pass − multipass = {msd(d, pp)} pp trên "
                          f"{len(d)} seed backbone (khoảng {pp(min(d))} … {pp(max(d))}).")
    # ---- Q3 LG vs matched single-pass backbone
    for r in A.get("_imp", []):
        if r["family"] == "stage11" and r["protocol"] == "single-pass" and r["n"] and \
                r["Method"] in (FAM_LABEL["LG_FULL"], FAM_LABEL["LG_SEL"], FAM_LABEL["E3_CPAR"]):
            en.append(f"Q3 {r['dataset']} {r['split']} {r['Method']} (single-pass): Δ mIoU vs matched single-pass E0 = "
                      f"{r['delta mIoU vs matched E0 (pp)']} pp; positive in {r['positive']}/{r['n']} backbone seeds.")
            vi.append(f"Q3 {r['dataset']} {r['split']} {r['Method']} (single-pass): Δ mIoU so với E0 single-pass cùng "
                      f"backbone = {r['delta mIoU vs matched E0 (pp)']} pp; dương ở {r['positive']}/{r['n']} seed.")
    for r in A.get("_imp", []):
        if r["family"] == "historical" and r["protocol"] == "single-pass" and r["n"] and r["split"] == "heldout":
            en.append(f"Q3 (fixed seed-42 backbone, head seeds) {r['dataset']} held-out {r['Method']}: Δ = "
                      f"{r['delta mIoU vs matched E0 (pp)']} pp, positive {r['positive']}/{r['n']}.")
            vi.append(f"Q3 (backbone seed 42 cố định, nhiều seed head) {r['dataset']} held-out {r['Method']}: Δ = "
                      f"{r['delta mIoU vs matched E0 (pp)']} pp, dương {r['positive']}/{r['n']}.")
    # ---- Q4 equivalence
    eqh, eqr = V.get("_eqh", []), V.get("_eqr", [])
    if eqh:
        lg = [h for h in eqh if h["head"] == "LG"]
        mis_v = sum(h["final voxel mismatches"] or 0 for h in lg)
        mis_r = sum(h["_raw_mis"] for h in lg)
        ctx_exact = all(r["context fp16 exact fraction"] == 1.0 for r in eqr)
        nb_exact = all(r["neighbour lists equal"] for r in eqr)
        dmax = max(abs(h["_mIoU_diff"]) for h in lg)
        allh = sum(h["final voxel mismatches"] or 0 for h in eqh)
        if ctx_exact and nb_exact and mis_v == 0 and mis_r == 0:
            v = "EQUIVALENT (bit-identical descriptors and identical predictions in every check)"
            vv = "TƯƠNG ĐƯƠNG (descriptor trùng từng bit, dự đoán trùng hoàn toàn ở mọi lần kiểm tra)"
        elif mis_v == 0 and mis_r == 0:
            v = "PREDICTION-EQUIVALENT (descriptors not bit-identical, predictions identical)"
            vv = "TƯƠNG ĐƯƠNG Ở MỨC DỰ ĐOÁN (descriptor không trùng từng bit nhưng dự đoán trùng hoàn toàn)"
        else:
            v = f"NOT EQUIVALENT ({mis_v} voxel / {mis_r} raw-point mismatches)"
            vv = f"KHÔNG TƯƠNG ĐƯƠNG ({mis_v} voxel / {mis_r} điểm raw khác nhau)"
        verdict["Q4"] = v
        en.append(f"Q4 Selective vs Full Context (LG-CPAR, {len(lg)} checks = datasets x protocols x seeds x splits x "
                  f"head seeds): {v}; neighbour lists identical: {nb_exact}; context fp16 bit-identical: {ctx_exact}; "
                  f"voxel mismatches {mis_v}; raw-point mismatches {mis_r}; max |ΔmIoU| {100 * dmax:.6f} pp. All gated "
                  f"heads (E2, E3-CPAR, LG-CPAR): {allh} voxel mismatches.")
        vi.append(f"Q4 Selective so với Full Context (LG-CPAR, {len(lg)} lần kiểm tra): {vv}; danh sách láng giềng "
                  f"trùng: {nb_exact}; context fp16 trùng từng bit: {ctx_exact}; voxel khác {mis_v}; điểm raw khác "
                  f"{mis_r}; |ΔmIoU| lớn nhất {100 * dmax:.6f} pp. Mọi head có gate (E2, E3-CPAR, LG-CPAR): {allh} "
                  f"voxel khác.")
    # ---- Q5 comparison with previous works (seed-42 checkpoints)
    base = A.get("_base", {})
    for ds in DATASETS_:
        tl = tval(valid_subs(T, "WARM", ds, "SP:LG_SEL"), "total_s")
        g = [r for r in rows if (r["dataset"], r["protocol"], r["backbone_seed"], r["method"], r["split"], r["head_seed"])
             == (ds, "SP", 42, "LG_SEL", "heldout", 42)]
        acc = g[0]["mIoU"] if g else None
        if acc is None:
            continue
        better_acc = [PREV_LABEL[a] for a in PREV if base.get((ds, a, 42, "heldout")) and
                      base[(ds, a, 42, "heldout")]["mIoU"] > acc]
        s_en = (f"Q5 {DS_LABEL[ds]}: LG-CPAR Selective single-pass held-out mIoU (seed 42) {pct(acc)} %; previous works "
                f"with higher held-out mIoU (seed 42): {', '.join(better_acc) or 'none'}.")
        s_vi = (f"Q5 {DS_LABEL[ds]}: LG-CPAR Selective single-pass đạt mIoU held-out (seed 42) {pct(acc)} %; các "
                f"previous work có mIoU held-out cao hơn (seed 42): {', '.join(better_acc) or 'không có'}.")
        if tl:
            faster = [PREV_LABEL[a] for a in PREV[1:] if tval(valid_subs(T, "WARM", ds, a), "total_s") and
                      mean(tval(valid_subs(T, "WARM", ds, a), "total_s")) < mean(tl)]
            slower = [PREV_LABEL[a] for a in PREV[1:] if tval(valid_subs(T, "WARM", ds, a), "total_s") and
                      mean(tval(valid_subs(T, "WARM", ds, a), "total_s")) >= mean(tl)]
            s_en += (f" Its controlled warm runtime is {mean(tl):.2f} s; faster previous works: {', '.join(faster) or 'none'}; "
                     f"slower or equal: {', '.join(slower) or 'none'}.")
            s_vi += (f" Runtime warm có kiểm soát {mean(tl):.2f} s; previous work nhanh hơn: {', '.join(faster) or 'không có'}; "
                     f"chậm hơn hoặc bằng: {', '.join(slower) or 'không có'}.")
        else:
            s_en += " Controlled runtime not measured yet."
            s_vi += " Chưa có runtime có kiểm soát."
        en.append(s_en)
        vi.append(s_vi)
    return en, vi, verdict


def build_sections(A, V, TT, F04, figs, S, rows):
    en_rq, vi_rq, _ = narrative(A, V, TT, rows, S)

    def tb(name):
        p = TAB / f"{name}.csv"
        return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []
    sec = []
    sec.append(("Status and scope", [
        ("p", f"Stage 11F status: {S['status']}. Accuracy/verification jobs complete: "
              f"{S['accuracy_and_verification_jobs_complete']}. Controlled timing units completed: "
              f"{S['timing_units_completed']}/{S['timing_units_total']} (blocked/failed {S['timing_units_blocked_or_failed']})."),
        ("p", "No model was trained, no checkpoint was modified, no LLM/API call was made. Single-pass inference is the "
              "existing baseline coverage procedure (Experiment.infer); every logit, feature, candidate, uncertainty and "
              "context descriptor of the single-pass rows is recomputed from single-pass outputs."),
        ("p", "Distribution-shift caveat: every refinement head was trained on multipass_r2-derived features. Applying "
              "it to single-pass features is an inference-only transfer experiment; thresholds (0.5), gate budget (5 %), "
              "normalisation buffers and the frozen LLM prior are unchanged and were not tuned on held-out data."),
        ("p", "Two protocol families are kept separate: (i) Stage 11 independent backbones (seeds 42/123/2027, head seed = "
              "backbone seed; E3-CPAR and LG-CPAR available for all three, E1 and E2 only for seed 42 -> n=1); "
              "(ii) the historical fixed seed-42 backbone with head seeds 42/123/2027 (E1, E2, E3-CPAR, LG-CPAR)."),
        ("p", "The original Stage 11 status STAGE11_PARTIAL_COMPLETE and its 16 documented verification FAILs are "
              "unchanged; Stage 00-11 results were not rewritten.")]))
    sec.append(("Key answers and final comparison", [
        ("list", TT.get("_key_en", [])), ("table", tb("F16_final_comparison")), ("table", tb("F18_speedups")),
        ("table", tb("F19_accuracy_runtime_tradeoff"))]))
    sec.append(("Table F01 - overall accuracy", [("table", tb("F01_overall_accuracy"))]))
    sec.append(("Single-pass vs multipass accuracy (matched)", [("table", tb("F00_matched_single_vs_multipass_accuracy")),
                                                               ("fig", "FigF02_single_vs_multipass_accuracy")]))
    sec.append(("Refinement relative to the matching reference", [("table", tb("F00b_refinement_vs_matched_reference"))]))
    sec.append(("Table F03 - single-pass versus multipass (accuracy and runtime)", [("table", tb("F03_single_vs_multipass")),
                                                                                    ("fig", "FigF01_single_vs_multipass_runtime")]))
    sec.append(("Table F04 - Full Context versus Selective Context", [
        ("table", tb("F04_full_vs_selective_context")), ("fig", "FigF06_full_vs_selective_context"),
        ("p", "Level-by-level checks (descriptors, neighbour lists, normalisation, modulation weights, logits, decisions, "
              "voxel and raw-point labels) are in F13a/F13b; the production in-memory pipeline check is F13c."),
        ("table", tb("F13a_equivalence_descriptor_levels")), ("table", tb("F13c_equivalence_production_pipeline"))]))
    sec.append(("Table F02 - computational efficiency (controlled)", [
        ("p", "Timing protocol: seed-42 checkpoints, RTX 3090, exclusive or independently verified uncontended GPU "
              "(no foreign SM activity in nvidia-smi pmon during the measurement), CUDA-synchronised boundaries; "
              "warm = in-process, loading of the processed voxel files included, model loading excluded. "
              "Historical Stage 11A timings (a separate campaign and code path) are NOT mixed in here."),
        ("table", tb("F02_computational_efficiency")), ("fig", "FigF04_end_to_end_runtime"),
        ("fig", "FigF03_previous_work_latency"), ("fig", "FigF05_accuracy_runtime_tradeoff")]))
    sec.append(("Runtime components, head-only, forward-only, fixed-input and cold runs", [
        ("table", tb("F09_runtime_component_breakdown")), ("fig", "FigF07_runtime_breakdown"),
        ("table", tb("F06_refinement_head_only_latency")), ("table", tb("F07_backbone_forward_only_latency")),
        ("table", tb("F08_fixed_input_pipeline_latency")), ("table", tb("F10_cold_inference")),
        ("table", tb("F17_full_scene_runtime_statistics"))]))
    sec.append(("Verification", [("table", tb("F11_single_pass_cache_checks")),
                                 ("table", tb("F12_multipass_reproduction_check")[:60])]))
    sec.append(("Research questions (computed statements)", [("list", en_rq)]))
    return sec, vi_rq


def md_table(rows, maxrows=400):
    if not rows:
        return "_no data yet_"
    cols = list(rows[0].keys())
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows[:maxrows]:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def write_md(sec, title, path, extra_head=None):
    L = [f"# {title}", ""] + (extra_head or [])
    for t, blocks in sec:
        L += [f"## {t}", ""]
        for k, b in blocks:
            if k == "p":
                L += [b, ""]
            elif k == "table":
                L += [md_table(b), ""]
            elif k == "fig":
                L += [f"![{b}](figures/{b}.png)", ""]
            elif k == "list":
                L += [f"- {x}" for x in b] + [""]
    path.write_text("\n".join(L), encoding="utf-8")


def html_table(rows):
    if not rows:
        return "<p class='muted'>no data yet</p>"
    cols = list(rows[0].keys())
    h = ["<div class='tbl-wrap'><table><thead><tr>"] + [f"<th>{html.escape(c)}</th>" for c in cols] + ["</tr></thead><tbody>"]
    for r in rows:
        h.append("<tr>" + "".join(f"<td>{html.escape(str(r.get(c, '')))}</td>" for c in cols) + "</tr>")
    return "".join(h) + "</tbody></table></div>"


def img64(name):
    p = FIGD / f"{name}_preview.png"
    if not p.exists():
        return f"<p class='muted'>figure {name} not available</p>"
    b = base64.b64encode(p.read_bytes()).decode()
    return (f"<figure><img alt='{name}' style='max-width:100%' src='data:image/png;base64,{b}'><figcaption>{name} "
            f"(PNG 600 dpi / PDF / SVG in results/stage11f/figures)</figcaption></figure>")


def anchor(t):
    return "s11f-" + "".join(ch if ch.isalnum() else "-" for ch in t.lower())[:60].strip("-")


def body_html(sec, level=2):
    out = []
    for t, blocks in sec:
        out.append(f"<h{level} id='{anchor(t)}'>{html.escape(t)}</h{level}>")
        for k, b in blocks:
            if k == "p":
                out.append(f"<p>{html.escape(b)}</p>")
            elif k == "table":
                out.append(html_table(b))
            elif k == "fig":
                out.append(img64(b))
            elif k == "list":
                out.append("<ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in b) + "</ul>")
    return "\n".join(out)


def toc(sec):
    return ("<nav class='toc'><strong>Contents</strong><ol>" +
            "".join(f"<li><a href='#{anchor(t)}'>{html.escape(t)}</a></li>" for t, _ in sec) + "</ol></nav>")


def write_xlsx(S):
    from openpyxl import Workbook
    from openpyxl.styles import Font
    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    ws.append(["Stage 11F evaluation workbook", S["status"], S["generated"]])
    ws.append(["Every sheet is a CSV table from results/stage11f/tables. Accuracy values are fractions or % as the "
               "column says; timing only from valid (uncontended) controlled measurements."])
    for k, v in S.items():
        if not isinstance(v, (dict, list)):
            ws.append([k, str(v)])
    ws["A1"].font = Font(bold=True)
    for p in sorted(TAB.glob("*.csv")):
        sh = wb.create_sheet(p.stem[:31])
        for i, row in enumerate(csv.reader(open(p, encoding="utf-8"))):
            conv = []
            for x in row:
                try:
                    conv.append(float(x) if i > 0 and x not in ("", "True", "False") else x)
                except ValueError:
                    conv.append(x)
            sh.append(conv)
        for c in sh[1]:
            c.font = Font(bold=True)
        sh.freeze_panes = "A2"
    wb.save(RES / "Stage11F_Evaluation.xlsx")


CSS = ("body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:24px auto;max-width:1200px;color:#1b1f24;"
       "line-height:1.45;padding:0 16px}table{border-collapse:collapse;font-size:11.5px;margin:8px 0}"
       "th,td{border:1px solid #dfe3e8;padding:3px 6px;text-align:left}th{background:#f0f2f5}"
       ".tbl-wrap{overflow-x:auto}.muted{color:#5a636e}h2{border-bottom:1px solid #dfe3e8;padding-bottom:4px;"
       "margin-top:32px}figure{margin:12px 0}figcaption{font-size:11px;color:#5a636e}"
       ".toc{background:#f6f8fa;border:1px solid #dfe3e8;padding:8px 16px;font-size:13px}.toc ol{margin:4px 0}"
       ".callout{border-left:4px solid #f2a600;background:#fff8e6;padding:8px 12px;margin:10px 0}")


def write_combined(sec, S, key_vi=()):
    if not HIST_HTML.exists():
        return None
    s = HIST_HTML.read_text(encoding="utf-8")
    vn = ("<div class='callout'><strong>Stage 11F (" + html.escape(S["status"]) + ").</strong> Suy luận single-pass, "
          "kiểm định tương đương Selective/Full Context và benchmark hiệu năng có kiểm soát. Không huấn luyện mới, không "
          "gọi LLM. Mọi số liệu đọc từ results/stage11f/tables; trạng thái Stage 11 (STAGE11_PARTIAL_COMPLETE, 16 FAIL "
          "đã giải thích) được giữ nguyên. Ghi chú 'Selective Context UNVERIFIED' ở mục Stage 11 phản ánh trạng thái tại "
          "thời điểm đó; Stage 11F đã kiểm định tương đương. Nội dung chi tiết bằng tiếng Anh.</div><h3>Kết luận chính "
          "Stage 11F</h3><ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in key_vi) + "</ul>")
    block = (f"<section class=\"report-section\" id=\"s11f\"><h2>2c. Stage 11F: suy luận single-pass, Selective Context "
             f"&amp; benchmark hiệu năng có kiểm soát <small class=muted>· Stage 11F update</small></h2>{vn}{toc(sec)}"
             f"{body_html(sec, level=3)}</section>")
    a = '<section class="report-section" id="s02">'
    nav = '<li><a href="#s02">'
    if a in s and nav in s:
        s = s.replace(a, block + a, 1)
        s = s.replace(nav, '<li><a href="#s11f">2c. Stage 11F: single-pass &amp; hiệu năng</a></li>' + nav, 1)
    else:
        s = s.replace("</body>", block + "</body>")
    import re
    s = re.sub(r"<title>[^<]*</title>", "<title>[Stage 00-11F] PointCloud — Báo cáo nghiên cứu hoàn chỉnh "
               "(Stage 00 → 11F)</title>", s, count=1)
    s = s.replace("(Stage 00 → 10)</h1>", "(Stage 00 → 11F)</h1>", 1)
    NEW_HTML.write_text(s, encoding="utf-8")
    return NEW_HTML


def build_all(final=False, log=print):
    RES.mkdir(parents=True, exist_ok=True)
    rows = load_acc()
    base = prev_base()
    A = accuracy_tables(rows, base)
    A["_base"] = base
    V = verification_tables(rows)
    T = load_timing()
    TT = timing_tables(T, rows, base)
    TT["_T"] = T
    F04 = f04_table(V, T)
    from src.stage11f import final as fin
    P = fin.tables(T, rows, base)
    TT["_key_en"], TT["_key_vi"] = fin.key_answers(T, rows, base, P)
    S = status(V, TT, final)
    figs = figures(A, V, TT, rows)
    sec, vi_rq = build_sections(A, V, TT, F04, figs, S, rows)
    write_md(sec, "Stage 11F - Single-pass inference, Selective Context equivalence and controlled efficiency benchmark",
             RES / "STAGE11F_FINAL_REPORT_EN.md")
    from src.stage11f.report_vi import write_vi
    write_vi(sec, vi_rq, S, rows, A, V, TT, F04)
    doc = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Stage 11F final report</title>"
           f"<style>{CSS}</style></head><body><h1>Stage 11F - Single-pass inference, Selective Context equivalence and "
           f"controlled efficiency benchmark</h1><div class='callout'>Status: {html.escape(S['status'])}</div>"
           f"{toc(sec)}{body_html(sec)}</body></html>")
    (RES / "STAGE11F_FINAL_REPORT.html").write_text(doc, encoding="utf-8")
    write_xlsx(S)
    write_combined(sec, S, TT["_key_vi"])
    save_json(RES / "STAGE11F_STATUS.json", S)
    # lightweight copies of manifests / logs
    m = RES / "manifests"
    m.mkdir(exist_ok=True)
    for p in (LOG / "STATE.json", LOG / "CONTROLLER.log"):
        if p.exists():
            shutil.copy2(p, m / p.name)
    import subprocess
    nb = subprocess.run([str(PROJECT_ROOT / "environments/lidar-pt24/bin/python"), "scripts/update_notebooks_stage11f.py"],
                        cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    log(f"[report] notebooks: rc {nb.returncode} {nb.stdout.strip()[-400:]} {nb.stderr.strip()[-300:] if nb.returncode else ''}")
    log(f"[report] {S['status']}: {len(rows)} accuracy rows, {len(figs)} figures, timing units "
        f"{S['timing_units_completed']}/{S['timing_units_total']}")
    return S
