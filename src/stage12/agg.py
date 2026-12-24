"""Stage 12 aggregation: evaluation JSONs -> tables. All values in % / pp / raw counts; no manual numbers."""
from __future__ import annotations

import numpy as np

from src.stage12.common import (ABLATIONS, ALPHA_ID, BETA_GRID, CONFIGS, DATASETS_, DS_LABEL, GAMMA_ID, OUT, RES, SEEDS,
                                SPLITS, class_names, load_json)
from src.stage12.evaluate import base_json12, eval_dir, eval_json
from src.stage12.tables import write

SP = {"validation": "validation", "heldout": "held-out"}
T975_DF2 = 4.302652729911275
M4 = (("mIoU", "mIoU"), ("OA", "OA"), ("mAcc", "mAcc"), ("macro_F1", "Macro-F1"))
FAM_LABEL = {"E0": "E0 - Backbone", "E1": "E1 - Context Refinement (Without LLM)", "E2": "E2 - Uncertainty-Guided",
             "E3_CPAR": "LG-CPAR w/o LLM Prior", "LG": "LG-CPAR Full"}
PAIRS_H = {"H1": ("A3", "E0"), "H2": ("A1", "A3"), "H3": ("A0", "A1"), "H4": ("A0", "A8")}


class Store:
    def __init__(self):
        self.c = {}

    def raw(self, ds, s, cid):
        k = (ds, s, cid)
        if k not in self.c:
            p = base_json12(ds, s) if cid == "E0" else eval_json(cid, ds, s)
            j = load_json(p)
            self.c[k] = j if j and j.get("status") == "COMPLETED" else None
        return self.c[k]

    def get(self, ds, s, cid, split, op="P"):
        if cid == "A5":
            cid, op = "A0", "all"
        j = self.raw(ds, s, cid)
        if j is None:
            return None
        return j["splits"][split]["E0"] if cid == "E0" else j["splits"][split].get(op)

    def params(self, ds, s, cid):
        j = self.raw(ds, s, "A0" if cid == "A5" else cid)
        return 0 if cid == "E0" else (j["head"]["parameters"] if j else None)

    def tiles(self, ds, s, cid, split, op="P"):
        if cid == "A5":
            cid, op = "A0", "all"
        f = eval_dir(ds, s) / "predictions" / (f"E0_{split}.npz" if cid == "E0" else f"{cid}_{op}_{split}.npz")
        return np.load(f)["tiles"] if f.exists() else None


def stats(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else None


def tci(d):
    m, s = stats(d)
    if len(d) != 3:
        return None, None
    h = T975_DF2 * s / np.sqrt(3)
    return m - h, m + h


def miou_oa(C):
    tp = np.diagonal(C, axis1=-2, axis2=-1).astype(float)
    u = C.sum(-1) + C.sum(-2) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * np.nanmean(np.where(u > 0, tp / u, np.nan), -1), 100 * tp.sum(-1) / C.sum((-1, -2))


def boot(S, ds, a, b, split, B=2000, seeds=SEEDS):
    """Tile-cluster bootstrap CI of the seed-mean paired difference (a - b), conditional on the trained models."""
    dm, do = [], []
    w = None
    for s in seeds:
        x, y = S.tiles(ds, s, a, split), S.tiles(ds, s, b, split)
        if x is None or y is None:
            return None
        T, C, _ = x.shape
        if w is None:
            w = np.random.default_rng(12).multinomial(T, np.ones(T) / T, size=B).astype(np.float64)
        r = [miou_oa((w @ z.reshape(T, -1).astype(np.float64)).reshape(B, C, C)) for z in (x, y)]
        dm.append(r[0][0] - r[1][0])
        do.append(r[0][1] - r[1][1])
    q = lambda d: tuple(float(v) for v in np.percentile(np.mean(d, 0), [2.5, 97.5]))  # noqa: E731
    return {"mIoU": q(dm), "OA": q(do), "tiles": T}


def paired(S, ds, a, b, split, key="mIoU"):
    d = []
    for s in SEEDS:
        x, y = S.get(ds, s, a, split), S.get(ds, s, b, split)
        if x is None or y is None:
            return None
        d.append(100 * (x["metrics"][key] - y["metrics"][key]))
    return d


def verdict(d):
    if d is None:
        return "PENDING"
    m, (lo, hi) = float(np.mean(d)), tci(d)
    if m > 0 and min(d) > 0 and lo > 0:
        return "SUPPORTED"
    if m <= 0 or hi < 0.10:
        return "UNSUPPORTED"
    return "INCONCLUSIVE"


def refine_cols(o):
    r = o["raw"]
    p = lambda v: None if v is None else 100 * v  # noqa: E731
    return {"Top-2 Coverage": p(r["top2_coverage"]), "Correction Rate": p(r["correction_rate"]),
            "Regression Rate": p(r["regression_rate"]), "corrected": r["corrected"], "introduced": r["introduced"],
            "net corrected": r["net"]}


def ablation(S):
    per, summ = [], []
    for ds in DATASETS_:
        for sp in SPLITS:
            for c in ["E0"] + ABLATIONS:
                R = []
                for s in SEEDS:
                    o, f = S.get(ds, s, c, sp), S.get(ds, s, "A0", sp)
                    if o is None:
                        continue
                    n = S.params(ds, s, c)
                    row = {"dataset": DS_LABEL[ds], "split": SP[sp], "config": c,
                           "variant": "E0 - Backbone" if c == "E0" else CONFIGS[c]["label"], "seed": s,
                           **{l: 100 * o["metrics"][k] for k, l in M4}, "head parameters": n, "trainable parameters": n,
                           **refine_cols(o)}
                    if f is not None:
                        row.update({f"Δ{l} vs Full": 100 * (o["metrics"][k] - f["metrics"][k]) for k, l in M4})
                    R.append(row)
                per += R
                if len(R) < 3:
                    continue
                q = {k: R[0][k] for k in ("dataset", "split", "config", "variant", "head parameters", "trainable parameters")}
                for k in [l for _, l in M4] + ["Top-2 Coverage", "Correction Rate", "Regression Rate", "corrected",
                                              "introduced", "net corrected"]:
                    q[f"{k} mean"], q[f"{k} SD"] = stats([r[k] for r in R])
                for k in ("mIoU", "OA"):
                    d = [r[f"Δ{k} vs Full"] for r in R]
                    q[f"Δ{k} mean"], q[f"Δ{k} SD"] = stats(d)
                    q[f"Δ{k} t95 low"], q[f"Δ{k} t95 high"] = tci(d) if c != "A0" else (0.0, 0.0)
                if c != "A0":
                    b = boot(S, ds, c, "A0", sp)
                    for k in ("mIoU", "OA"):
                        q[f"Δ{k} tile95 low"], q[f"Δ{k} tile95 high"] = b[k]
                    q["tiles"] = b["tiles"]
                summ.append(q)
    return per, summ


def sensitivity(S, which):
    rows = []
    for ds in DATASETS_:
        for sp in SPLITS:
            grid = BETA_GRID if which == "beta" else sorted(ALPHA_ID if which == "alpha" else GAMMA_ID)
            for g in grid:
                R = []
                for s in SEEDS:
                    if which == "beta":
                        o, cid = S.get(ds, s, "A0", sp, f"b{int(round(1000 * g)):03d}"), "A0"
                    else:
                        cid = (ALPHA_ID if which == "alpha" else GAMMA_ID)[g]
                        o = S.get(ds, s, cid, sp)
                    if o is None:
                        continue
                    x = refine_cols(o)
                    R.append({"dataset": DS_LABEL[ds], "split": SP[sp], which: g, "config": cid, "seed": s,
                              **{l: 100 * o["metrics"][k] for k, l in M4}, "Correction Rate": x["Correction Rate"],
                              "Regression Rate": x["Regression Rate"], "selected voxels (%)": 100 * o["selected_fraction"],
                              "switched voxels (%)": 100 * o["switched_fraction"], "corrected": x["corrected"],
                              "introduced": x["introduced"], "net corrected": x["net corrected"]})
                rows += R
                if len(R) == 3:
                    num = [k for k in R[0] if k not in ("dataset", "split", which, "config", "seed")]
                    for t, i in (("mean", 0), ("SD", 1)):
                        rows.append({**{k: R[0][k] for k in ("dataset", "split", which, "config")}, "seed": t,
                                     **{k: stats([r[k] for r in R])[i] for k in num}})
    return rows


def refinement_tables(S):
    met, tr = [], []
    ids = ABLATIONS + [f"{m}__h{h}" for m in ("E1", "E2", "E3_CPAR", "LG") for h in SEEDS]
    for ds in DATASETS_:
        for sp in SPLITS:
            for c in ids:
                for s in ([42] if "__h" in c else SEEDS):
                    m = c.split("__")[0]
                    o = S.get(ds, s, c, sp, "all" if m == "E1" else "P")
                    if o is None:
                        continue
                    b = {"dataset": DS_LABEL[ds], "split": SP[sp], "config": m,
                         "family": "fixed backbone (seed 42)" if "__h" in c else "independent backbones",
                         "method": FAM_LABEL.get(m) or CONFIGS[m]["label"], "backbone seed": s,
                         "head seed": int(c.split("__h")[1]) if "__h" in c else s}
                    for lv, sc, k in (("raw point", "scene", "raw"), ("raw point", "gate", "raw_gate"),
                                      ("voxel", "scene", "voxel"), ("voxel", "gate", "voxel_gate")):
                        r = o[k]
                        p = lambda v: None if v is None else 100 * v  # noqa: E731
                        met.append({**b, "level": lv, "scope": sc, "units evaluated": r["points"],
                                    "Top-2 Coverage": p(r["top2_coverage"]),
                                    "Top-2 Coverage of initially wrong": p(r["top2_coverage_of_initially_wrong"]),
                                    "Correction Rate": p(r["correction_rate"]), "Regression Rate": p(r["regression_rate"])})
                        tr.append({**b, "level": lv, "scope": sc, "evaluated": r["points"], "voxels selected": o["selected_voxels"],
                                   "voxels switched": o["switched_voxels"], "units in switched voxels": r["switched_points"],
                                   "C→C": r["C_to_C"], "C→I": r["C_to_I"], "I→C": r["I_to_C"], "I→I": r["I_to_I"],
                                   "corrected": r["corrected"], "introduced": r["introduced"], "net": r["net"],
                                   "ΔOA (pp)": 100 * o["delta_OA"] if k == "raw" else None,
                                   "100·net/total": 100 * r["net"] / r["points"] if k == "raw" else None})
    return met, tr


def oracle_table(S):
    rows = []
    for ds in DATASETS_:
        for sp in SPLITS:
            for s in SEEDS:
                b, f = S.raw(ds, s, "E0"), S.get(ds, s, "A0", sp)
                if b is None:
                    continue
                e = b["splits"][sp]
                for scope, tag in (("gate 5 %", "gate05"), ("all voxels", "all")):
                    o = e["oracle"][tag]
                    v, r = o["voxel_oracle"], o["rawpoint_oracle"]
                    E0m = 100 * e["E0"]["metrics"]["mIoU"]
                    row = {"dataset": DS_LABEL[ds], "split": SP[sp], "seed": s, "scope": scope, "E0 mIoU": E0m,
                           "E0 OA": 100 * e["E0"]["metrics"]["OA"], "voxel oracle mIoU": 100 * v["mIoU"],
                           "voxel oracle OA": 100 * v["OA"], "raw-point oracle mIoU (not attainable)": 100 * r["mIoU"],
                           "raw-point oracle OA (not attainable)": 100 * r["OA"],
                           "E0 errors": e["E0"]["raw"]["initially_wrong"],
                           "errors outside Top-2 in scope": o["unfixable_errors_outside_top2_raw"],
                           "errors with label = Top-2 in scope": o["fixable_errors_raw"]}
                    if f:
                        g = 100 * f["metrics"]["mIoU"]
                        row.update({"LG-CPAR mIoU": g, "LG-CPAR OA": 100 * f["metrics"]["OA"],
                                    "remaining headroom mIoU": 100 * v["mIoU"] - g,
                                    "remaining headroom OA": 100 * (v["OA"] - f["metrics"]["OA"]),
                                    "share of mIoU headroom used (%)": 100 * (g - E0m) / (100 * v["mIoU"] - E0m)})
                    rows.append(row)
    return rows


def classwise(S):
    rows = []
    for ds in DATASETS_:
        for sp in SPLITS:
            for fam in ("independent backbones", "fixed backbone (seed 42)"):
                ids = [("E0", "E0"), ("A1", "E3_CPAR"), ("A0", "LG")] if fam[0] == "i" else \
                    [("E0", "E0"), ("E1", "E1"), ("E3_CPAR", "E3_CPAR"), ("LG", "LG")]
                for c, lab in ids:
                    for hs in SEEDS:
                        s = hs if fam[0] == "i" else 42
                        cid = c if fam[0] == "i" or c == "E0" else f"{c}__h{hs}"
                        o, e = S.get(ds, s, cid, sp, "all" if c == "E1" else "P"), S.get(ds, s, "E0", sp)
                        if o is None or e is None:
                            continue
                        for n in class_names(ds):
                            p, q = o["per_class"][n], e["per_class"][n]
                            f = lambda v: None if v is None else 100 * v  # noqa: E731
                            rows.append({"dataset": DS_LABEL[ds], "split": SP[sp], "family": fam, "method": FAM_LABEL[lab],
                                         "backbone seed": s, "head seed": hs, "class": n, "GT raw points": p["support"],
                                         "IoU": f(p["IoU"]), "ΔIoU vs E0": f(p["IoU"] - q["IoU"]) if p["IoU"] is not None and
                                         q["IoU"] is not None else None, "precision": f(p["precision"]), "recall": f(p["recall"]),
                                         "Top-2 Coverage": f(p["scene_top2_coverage"]),
                                         "gate Top-2 Coverage": f(p["gate_top2_coverage"]),
                                         "Correction Rate": f(p["scene_correction_rate"]),
                                         "Regression Rate": f(p["scene_regression_rate"]),
                                         "corrected": p["scene_corrected"], "introduced": p["scene_introduced"]})
    return rows


def class_mean(rows, sp="held-out", fam="independent backbones"):
    """{(dataset, method, class): {column: (mean, sd)}}"""
    G = {}
    for r in rows:
        if r["split"] == sp and r["family"] == fam:
            G.setdefault((r["dataset"], r["method"], r["class"]), []).append(r)
    return {k: {c: stats([r[c] for r in v]) for c in ("IoU", "ΔIoU vs E0", "corrected", "introduced", "GT raw points")
                if all(r[c] is not None for r in v)} for k, v in G.items()}


def pair_tables(S, min_points=1000):
    rows, conf = [], []
    for ds in DATASETS_:
        for sp in SPLITS:
            P = {}
            for s in SEEDS:
                b = S.raw(ds, s, "E0")
                for r in (b["splits"][sp]["confusions"] if b else []):
                    conf.append({"dataset": DS_LABEL[ds], "split": SP[sp], "seed": s, "true": r["true"], "predicted": r["predicted"],
                                 "raw points": r["raw_points"], "label is Top-2": r["label_is_top2"],
                                 "Top-2 Coverage": 100 * r["top2_coverage"] if r["raw_points"] >= min_points else None})
                for c in ("A0", "A1", "A3"):
                    o = S.get(ds, s, c, sp)
                    for r in (o["pairs"] if o else []):
                        P.setdefault((c, r["top1"], r["top2"]), {})[s] = r
            for (c, a, b), d in P.items():
                g = lambda k: sum(d[s][k] for s in d)  # noqa: E731
                n = g("gated_raw_top1_label") + g("gated_raw_top2_label") + g("gated_raw_other_label")
                rows.append({"dataset": DS_LABEL[ds], "split": SP[sp], "config": c, "Top-1": a, "Top-2": b, "seeds": len(d),
                             "gated raw points (sum)": n, "gated Top-2 Coverage": 100 * (n - g("gated_raw_other_label")) / n
                             if n >= min_points else None, "switched voxels (sum)": g("switched_voxels"),
                             "corrected (sum)": g("beneficial_raw"), "introduced (sum)": g("harmful_raw"),
                             "net (sum)": g("net_raw"), "seeds with net > 0": sum(d[s]["net_raw"] > 0 for s in d)})
    rows.sort(key=lambda r: (r["dataset"], r["split"], r["config"], -abs(r["net (sum)"])))
    conf.sort(key=lambda r: (r["dataset"], r["split"], r["seed"], -r["raw points"]))
    return rows, conf


def hypotheses(S):
    rows = []
    for ds in DATASETS_:
        for sp in ("heldout", "validation"):
            for h, (a, b) in PAIRS_H.items():
                d = paired(S, ds, a, b, sp)
                if d is None:
                    rows.append({"hypothesis": h, "comparison": f"{a} - {b}", "dataset": DS_LABEL[ds], "split": SP[sp], "verdict": "PENDING"})
                    continue
                o, bt = paired(S, ds, a, b, sp, "OA"), boot(S, ds, a, b, sp)
                lo, hi = tci(d)
                rows.append({"hypothesis": h, "comparison": f"{a} - {b}", "dataset": DS_LABEL[ds], "split": SP[sp],
                             **{f"seed {s}": x for s, x in zip(SEEDS, d)}, "mean ΔmIoU (pp)": float(np.mean(d)), "SD": stats(d)[1],
                             "t95 low": lo, "t95 high": hi, "tile95 low": bt["mIoU"][0], "tile95 high": bt["mIoU"][1],
                             "mean ΔOA (pp)": float(np.mean(o)), "verdict": verdict(d)})
            d = []
            for s in SEEDS:
                x, y = S.get(ds, s, "A5", sp), S.get(ds, s, "A0", sp)
                if x and y:
                    d.append(100 * (x["raw"]["introduced"] - y["raw"]["introduced"]) / x["raw"]["points"])
            if len(d) == 3:
                lo, hi = tci(d)
                mi = paired(S, ds, "A0", "A5", sp)
                rows.append({"hypothesis": "H5", "comparison": "A5 - A0 introduced errors (% of points)", "dataset": DS_LABEL[ds],
                             "split": SP[sp], **{f"seed {s}": x for s, x in zip(SEEDS, d)}, "mean ΔmIoU (pp)": float(np.mean(mi)),
                             "SD": stats(d)[1], "t95 low": lo, "t95 high": hi, "mean ΔOA (pp)": float(np.mean(paired(S, ds, "A0", "A5", sp, "OA"))),
                             "verdict": verdict(d), "note": "seed values, SD and interval refer to introduced errors; ΔmIoU / ΔOA are gated minus ungated"})
            rg = {}
            for w, ID in (("alpha", ALPHA_ID), ("gamma", GAMMA_ID)):
                m = [np.mean([S.get(ds, s, c, sp)["metrics"]["mIoU"] for s in SEEDS]) for c in ID.values()
                     if all(S.get(ds, s, c, sp) for s in SEEDS)]
                rg[w] = 100 * (max(m) - min(m)) if len(m) == len(ID) else None
            if None not in rg.values():
                mx = max(rg.values())
                rows.append({"hypothesis": "H6", "comparison": f"range over grid: alpha {rg['alpha']:.3f}, gamma {rg['gamma']:.3f} pp",
                             "dataset": DS_LABEL[ds], "split": SP[sp],
                             "verdict": "SUPPORTED" if mx <= 0.5 else "UNSUPPORTED" if mx > 1 else "INCONCLUSIVE"})
    return rows


def fixed_family(S):
    rows = []
    for ds in DATASETS_:
        for sp in SPLITS:
            for m in ("E0", "E1", "E2", "E3_CPAR", "LG"):
                O = [S.get(ds, 42, m if m == "E0" else f"{m}__h{h}", sp, "all" if m == "E1" else "P") for h in SEEDS]
                if None in O:
                    continue
                e = S.get(ds, 42, "E0", sp)
                r = {"dataset": DS_LABEL[ds], "split": SP[sp], "method": FAM_LABEL[m]}
                for k, l in M4:
                    r[f"{l} mean"], r[f"{l} SD (head seeds)"] = stats([100 * o["metrics"][k] for o in O])
                r["ΔmIoU vs E0"] = r["mIoU mean"] - 100 * e["metrics"]["mIoU"]
                r["ΔOA vs E0"] = r["OA mean"] - 100 * e["metrics"]["OA"]
                r["net corrected mean"] = stats([o["raw"]["net"] for o in O])[0]
                rows.append(r)
    return rows


def noise(S):
    rows = []
    for ds in DATASETS_:
        for sp in SPLITS:
            a, b = S.get(ds, 42, "R0", sp), S.get(ds, 42, "A0", sp)
            if a and b:
                rows.append({"dataset": DS_LABEL[ds], "split": SP[sp], "seed": 42, "A0 mIoU": 100 * b["metrics"]["mIoU"],
                             "retrained A0 mIoU": 100 * a["metrics"]["mIoU"],
                             "difference (pp)": 100 * (a["metrics"]["mIoU"] - b["metrics"]["mIoU"]),
                             "OA difference (pp)": 100 * (a["metrics"]["OA"] - b["metrics"]["OA"])})
    return rows


def descriptors():
    D = {}
    for ds in DATASETS_:
        for s in SEEDS:
            for r in (load_json(OUT / "eval" / ds / f"DESC_seed{s}.json") or {}).get("rows", []):
                D.setdefault((DS_LABEL[ds], SP[r["split"]], r["top1"], r["top2"]), {}).setdefault(s, []).append(r)
    rows = []
    for (ds, sp, a, b), by in D.items():
        best, geo, sem, ref = [], [], [], {}
        for s, L in by.items():
            strength = lambda q: max((abs(r["auroc"] - .5) + .5, r["descriptor"]) for r in L if q(r["group"]))  # noqa: E731
            sg = ("semantic_context", "candidate_support")
            g = strength(lambda x: x not in sg + ("reference", "unmodulated_control"))
            m = strength(lambda x: x in sg)
            geo.append(g); sem.append(m)
            for r in L:
                if r["group"] == "reference":
                    ref.setdefault(r["descriptor"], []).append(r["auroc"])
        rows.append({"dataset": ds, "split": sp, "Top-1": a, "Top-2": b, "seeds": len(by),
                     "voxels (mean)": float(np.mean([L[0]["voxels"] for L in by.values()])),
                     "share needing a switch (%)": 100 * float(np.mean([L[0]["switch_target_fraction"] for L in by.values()])),
                     "best geometric AUROC": float(np.mean([x[0] for x in geo])), "geometric descriptor (first seed)": geo[0][1],
                     "best semantic AUROC": float(np.mean([x[0] for x in sem])), "semantic descriptor (first seed)": sem[0][1],
                     **{f"{k} AUROC": float(np.mean(v)) for k, v in ref.items()}})
    rows.sort(key=lambda r: (r["dataset"], r["split"], -r["voxels (mean)"]))
    return rows


def confusion(S, ds, split, m, fam="fixed"):
    """List of raw count matrices (three head seeds on backbone 42, or three independent backbones)."""
    out = []
    for hs in SEEDS:
        if fam == "fixed":
            o = S.get(ds, 42, m if m == "E0" else f"{m}__h{hs}", split, "all" if m == "E1" else "P")
        else:
            o = S.get(ds, hs, {"E0": "E0", "E3_CPAR": "A1", "LG": "A0"}[m], split)
        if o is None:
            return None
        out.append(np.array(o["confusion_matrix"], np.int64))
    return out


def confusion_csv(S):
    import csv
    d = RES / "tables/confusion"
    d.mkdir(parents=True, exist_ok=True)
    for ds in DATASETS_:
        n = class_names(ds)
        for sp in SPLITS:
            for fam, ms in (("fixed", ("E0", "E1", "E3_CPAR", "LG")), ("independent", ("E0", "E3_CPAR", "LG"))):
                for m in ms:
                    L = confusion(S, ds, sp, m, fam)
                    if L is None:
                        continue
                    with open(d / f"{ds}_{sp}_{fam}_{m}.csv", "w", newline="", encoding="utf-8") as f:
                        w = csv.writer(f)
                        w.writerow(["seed", "normalisation", "true \\ predicted"] + n)
                        for s, C in list(zip(SEEDS, L)) + [("sum", sum(L))]:
                            for i, c in enumerate(n):
                                w.writerow([s, "raw count", c] + C[i].tolist())
                            for i, c in enumerate(n):
                                w.writerow([s, "row %", c] + (100 * C[i] / max(C[i].sum(), 1)).tolist())


def build(final=False):
    S, T = Store(), {}
    T["per"], T["abl"] = ablation(S)
    write("ABLATION_PER_SEED", T["per"], "Ablation, individual seeds", top=True, latex=False)
    write("ABLATION_RESULTS", T["abl"], "Ablation, mean and sample SD over three seeds", top=True, latex=False)
    for w in ("alpha", "gamma", "beta"):
        T[w] = write(f"SENSITIVITY_{w.upper()}", sensitivity(S, w), f"Sensitivity to {w}", top=True, latex=False)
    T["met"], T["tr"] = refinement_tables(S)
    write("TOP2_REFINEMENT_METRICS", T["met"], "Top-2 coverage, correction and regression rates", top=True, latex=False)
    write("PREDICTION_TRANSITIONS", T["tr"], "Prediction transitions", top=True, latex=False)
    T["orc"] = write("TOP2_ORACLE_ANALYSIS", oracle_table(S), "Top-2 oracle (uses ground truth; analytic bound)", top=True, latex=False)
    T["cls"] = write("CLASSWISE_ANALYSIS", classwise(S), "Class-wise analysis", top=True, latex=False)
    T["pairs"], T["conf"] = pair_tables(S)
    write("CLASS_PAIR_ANALYSIS", T["pairs"], "Directed candidate pairs inside the gate", latex=False)
    write("BACKBONE_CONFUSIONS", T["conf"], "Backbone confusions and their Top-2 coverage", latex=False)
    T["hyp"] = write("HYPOTHESES", hypotheses(S), "Hypothesis tests with predeclared rules", latex=False)
    T["fix"] = write("FIXED_BACKBONE_COMPARISON", fixed_family(S), "Fixed seed-42 backbone, three head seeds", latex=False)
    T["noise"] = write("RETRAINING_NOISE", noise(S), "A0 trained again with the same seed", latex=False)
    T["desc"] = write("PAIR_SEPARABILITY", descriptors(), "Descriptor separability of the two candidates (AUROC)", latex=False)
    confusion_csv(S)
    return S, T
