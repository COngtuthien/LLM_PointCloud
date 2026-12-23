"""Frozen comparison and final-selection rules (Stage 07 Revised). Validation results only; practical thresholds,
not significance tests. RULES is written into FROZEN_STAGE07_REVISED_PROTOCOL.json before the first main run.
"""
from __future__ import annotations

import numpy as np

from src.ugl_net.common import DATASETS_, SEEDS, class_names
from src.ugl_net.cpar.feature_groups import GROUP_IDS

RULES = {
    "units": "percentage points of full-resolution validation mIoU / OA; seed-paired differences (same seed)",
    "tie": "|delta| <= tie_tolerance_pp (0.05) counts as a tie",
    "win": "delta > tie_tolerance_pp",
    "acceptable_improvement(variant)": "mean dmIoU vs E2 >= meaningful_gain_pp (0.10) on at least one dataset AND on no "
                                       "dataset mean dmIoU < -0.10 pp or mean OA < E2 mean OA - oa_tolerance_pp (0.10)",
    "LG_strong(dataset)": "mean(LG - E3) >= 0.10 and mean(LG - Rule) >= 0.10, LG wins >= 2/3 seeds in both comparisons, "
                          "and mean OA(LG) >= mean OA(E2) - 0.10",
    "order": ["E: no variant has an acceptable improvement",
              "A: LG_strong on both datasets",
              "B: LG_strong on exactly one dataset",
              "D: on both datasets mean(E3) >= max(mean Rule, mean LG) - 0.10 (learned modulation sufficient)",
              "C: otherwise (the rule prior performs similarly to or better than the GPT prior)"],
    "selection": {"A": "E4_LG_CPAR", "B": "highest dataset-averaged mean mIoU among variants with an acceptable "
                  "improvement (ties <= 0.05 pp -> simpler: E3 < Rule < LG)", "C": "E4_Rule if mean(Rule - E3) >= 0.10 "
                  "on both datasets else E3_CPAR", "D": "E3_CPAR", "E": "E2"},
    "stage08_readiness": "selected != E2 and mean dmIoU vs E2 >= 0.10 on BOTH datasets with acceptable OA; otherwise "
                         "not recommended without further evidence (decision for the research owner)",
}
LABELS = {"A": "strong language-prior evidence", "B": "mixed language-prior evidence", "C": "geometry prior sufficient",
          "D": "learned modulation sufficient", "E": "no meaningful improvement"}
SIMPLICITY = ["E3_CPAR", "E4_Rule", "E4_LG_CPAR"]


def _stats(runs, method, metric="mIoU", setting="primary"):
    v = [runs[f"{method}_seed{s}"][setting][metric] for s in SEEDS if f"{method}_seed{s}" in runs]
    return v


def compute(an, c):
    cc = c["comparison"]
    tie, gain, oatol, minw = cc["tie_tolerance_pp"], cc["meaningful_gain_pp"], cc["oa_tolerance_pp"], cc["min_seed_wins"]
    out = {"rules": RULES, "per_dataset": {}}
    methods = ["E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR"]
    for ds in DATASETS_:
        runs = an["datasets"][ds]["runs"]
        avail = [m for m in methods if len(_stats(runs, m)) == len(SEEDS)]
        D = {"available": avail, "methods": {}, "comparisons": {}}
        for m in avail:
            row = {}
            for k in ("mIoU", "OA", "mAcc", "macro_F1", "corrected", "corrupted", "net_corrected_points",
                      "switch_rate_voxels"):
                v = np.array(_stats(runs, m, k))
                row[k] = {"per_seed": v.tolist(), "mean": float(v.mean()), "sd": float(v.std(ddof=1))}
            if ds == "Toronto3D":
                v = np.array(_stats(runs, m, "mIoU_7class_excl_Road_marking"))
                row["mIoU_7class"] = {"per_seed": v.tolist(), "mean": float(v.mean()), "sd": float(v.std(ddof=1))}
            for k in ("mIoU", "OA"):
                v = np.array(_stats(runs, m, k, "secondary"))
                row[f"secondary_{k}"] = {"per_seed": v.tolist(), "mean": float(v.mean()), "sd": float(v.std(ddof=1))}
            D["methods"][m] = row
        for name, (a, b) in {"A_E3_minus_E2": ("E3_CPAR", "E2"), "B_Rule_minus_E3": ("E4_Rule", "E3_CPAR"),
                             "C_LG_minus_E3": ("E4_LG_CPAR", "E3_CPAR"), "D_LG_minus_Rule": ("E4_LG_CPAR", "E4_Rule")}.items():
            if a not in avail or b not in avail:
                D["comparisons"][name] = {"status": "N/A (variant not available)"}
                continue
            res = {}
            for k in ("mIoU", "OA"):
                d = 100 * (np.array(_stats(runs, a, k)) - np.array(_stats(runs, b, k)))
                res[k] = {"per_seed_pp": d.tolist(), "mean_pp": float(d.mean()), "sd_pp": float(d.std(ddof=1)),
                          "wins": int((d > tie).sum()), "ties": int((np.abs(d) <= tie).sum()), "losses": int((d < -tie).sum())}
            d7 = None
            if ds == "Toronto3D":
                d7 = 100 * (np.array(_stats(runs, a, "mIoU_7class_excl_Road_marking")) -
                            np.array(_stats(runs, b, "mIoU_7class_excl_Road_marking")))
                res["mIoU_7class"] = {"per_seed_pp": d7.tolist(), "mean_pp": float(d7.mean())}
            res["spatial_block_bootstrap"] = an["datasets"][ds].get("bootstrap", {}).get(name)
            D["comparisons"][name] = res
        mean = {m: D["methods"][m]["mIoU"]["mean"] for m in avail}
        oa = {m: D["methods"][m]["OA"]["mean"] for m in avail}
        D["delta_vs_E2_pp"] = {m: {"mIoU": 100 * (mean[m] - mean["E2"]), "OA": 100 * (oa[m] - oa["E2"])}
                               for m in avail if m != "E2"}
        if "E4_LG_CPAR" in avail:
            cC, cD = D["comparisons"]["C_LG_minus_E3"]["mIoU"], D["comparisons"]["D_LG_minus_Rule"]["mIoU"]
            D["LG_strong"] = bool(cC["mean_pp"] >= gain and cD["mean_pp"] >= gain and cC["wins"] >= minw and
                                  cD["wins"] >= minw and 100 * (oa["E4_LG_CPAR"] - oa["E2"]) >= -oatol)
        else:
            D["LG_strong"] = None
        out["per_dataset"][ds] = D
    P = out["per_dataset"]
    variants = [m for m in SIMPLICITY if all(m in P[ds]["available"] for ds in DATASETS_)]
    acc = {}
    for m in variants:
        dm = [P[ds]["delta_vs_E2_pp"][m]["mIoU"] for ds in DATASETS_]
        do = [P[ds]["delta_vs_E2_pp"][m]["OA"] for ds in DATASETS_]
        acc[m] = bool(max(dm) >= gain and min(dm) >= -gain and min(do) >= -oatol)
    out["acceptable_improvement"] = acc
    lgs = [P[ds]["LG_strong"] for ds in DATASETS_]
    if not any(acc.values()):
        o = "E"
    elif all(x is True for x in lgs):
        o = "A"
    elif sum(x is True for x in lgs) == 1:
        o = "B"
    elif all(P[ds]["methods"]["E3_CPAR"]["mIoU"]["mean"] >=
             max(P[ds]["methods"][m]["mIoU"]["mean"] for m in variants if m != "E3_CPAR") - gain / 100 for ds in DATASETS_):
        o = "D"
    else:
        o = "C"
    avg = {m: float(np.mean([P[ds]["methods"][m]["mIoU"]["mean"] for ds in DATASETS_])) for m in variants}
    if o == "A":
        sel = "E4_LG_CPAR"
    elif o == "B":
        cand = [m for m in variants if acc[m]] or variants
        best = max(avg[m] for m in cand)
        sel = next(m for m in SIMPLICITY if m in cand and avg[m] >= best - tie / 100)
    elif o == "C":
        sel = "E4_Rule" if ("E4_Rule" in variants and all(
            D["comparisons"]["B_Rule_minus_E3"]["mIoU"]["mean_pp"] >= gain for D in P.values())) else "E3_CPAR"
    elif o == "D":
        sel = "E3_CPAR"
    else:
        sel = "E2"
    ready = sel != "E2" and all(P[ds]["delta_vs_E2_pp"][sel]["mIoU"] >= gain and
                                P[ds]["delta_vs_E2_pp"][sel]["OA"] >= -oatol for ds in DATASETS_)
    out.update(outcome=o, outcome_label=LABELS[o], selected_method=sel, dataset_averaged_mean_mIoU=avg,
               stage08_readiness="READY_FOR_OWNER_DECISION" if ready else "NOT_RECOMMENDED_WITHOUT_FURTHER_EVIDENCE",
               lg_available=all("E4_LG_CPAR" in P[ds]["available"] for ds in DATASETS_))
    return out


def prior_agreement():
    from scipy.stats import spearmanr

    from src.ugl_net.cpar.prior_bank import load_bank
    from src.ugl_net.cpar.trainer import bank_path
    out = {"per_dataset": {}}
    for ds in DATASETS_:
        try:
            r, l = load_bank(bank_path("rule", ds)), load_bank(bank_path("llm", ds))
        except FileNotFoundError:
            out["per_dataset"][ds] = {"mean_spearman": None, "identical": None, "status": "LLM bank not available"}
            continue
        rows, rhos = [], []
        for p in r["entries"]:
            a, b = np.array(r["entries"][p]["ratings"]), np.array(l["entries"][p]["ratings"])
            pa, pb = np.array(r["entries"][p]["prior"]), np.array(l["entries"][p]["prior"])
            rho = None if a.std() == 0 or b.std() == 0 else float(spearmanr(a, b).statistic)
            if rho is not None:
                rhos.append(rho)
            rows.append({"pair": p, "spearman": rho, "mean_abs_prior_diff": float(np.abs(pa - pb).mean()),
                         "max_abs_prior_diff": float(np.abs(pa - pb).max()), "identical_ratings": bool((a == b).all()),
                         "llm_fallback": l["entries"][p]["fallback"]})
        mr = {g: float(np.mean([r["entries"][p]["ratings"][i] for p in r["entries"]])) for i, g in enumerate(GROUP_IDS)}
        ml = {g: float(np.mean([l["entries"][p]["ratings"][i] for p in l["entries"]])) for i, g in enumerate(GROUP_IDS)}
        out["per_dataset"][ds] = {"pairs": rows, "mean_spearman": round(float(np.mean(rhos)), 3) if rhos else None,
                                  "n_defined_spearman": len(rhos), "identical": sum(x["identical_ratings"] for x in rows),
                                  "nearly_identical_prior(max_abs_diff<=0.1)": sum(x["max_abs_prior_diff"] <= 0.1 for x in rows),
                                  "mean_rating_per_group_rule": mr, "mean_rating_per_group_llm": ml,
                                  "n_classes": len(class_names(ds))}
    return out
