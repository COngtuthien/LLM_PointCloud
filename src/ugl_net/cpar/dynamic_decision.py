"""Stage 07B frozen comparison and final-selection rules (validation only; practical screening thresholds from
configs/ugl_net/stage07b.yaml `decision`, not significance tests). RULES is written into FROZEN_STAGE07B_PROTOCOL.json
before the first main run. The primary decision uses Table A (best checkpoint within epochs 1-50); Table B (adaptive)
is reported alongside and never changes the outcome.
"""
from __future__ import annotations

import numpy as np

from src.ugl_net.common import DATASETS_, SEEDS
from src.ugl_net.cpar.dynamic_analysis import COMPARISONS
from src.ugl_net.cpar.dynamic_trainer import EXPERIMENTS

RULES = {
    "table": "Table A (best_upto_e050.pth) for every Dynamic run; historical methods from Stage 07 Revised (50 epochs)",
    "units": "percentage points of full-resolution validation mIoU / OA; seed-paired differences (same seed)",
    "tie": "|delta| <= 0.05 pp counts as a tie; win = delta > 0.05 pp",
    "meaningful(variant, dataset)": "mean dmIoU vs E2 >= 0.50 pp AND mean dOA vs E2 >= -0.20 pp AND dmIoU > 0 in >= 2 "
                                    "of 3 seeds AND no class with mean IoU below E2 by more than 1.00 pp",
    "LG_promising(dataset)": "mean(LG - Dyn) >= 0.10 and mean(LG - DynRule) >= 0.10, each positive (> 0) in >= 2/3 "
                             "seeds, mean dOA(LG vs E2) >= -0.20 pp, and LG mean net corrected raw points >= "
                             "min(Dyn, DynRule) - 2000",
    "LG_strong": "LG_promising on both datasets AND the 95 % paired spatial-block bootstrap intervals of LG - Dyn and "
                 "LG - DynRule exclude 0 on both datasets (stronger evidence; still validation only)",
    "outcomes": {"A": "LG meaningful on both datasets AND LG_promising on both datasets -> E6_Dynamic_LG",
                 "B": "Dyn or DynRule meaningful on both datasets, LG_promising on neither -> simpler validated method "
                      "(E5_Dynamic before E6_Dynamic_Rule)",
                 "C": "any meaningful variant or LG_promising on only one dataset, or meaningful on both but "
                      "LG_promising on exactly one -> mixed; selection E2 (no reliable new selection)",
                 "D": "no variant meaningful on any dataset and LG_promising on no dataset -> E2; stop the direction"},
    "order": "A, B, D, C",
    "status": {"A": "STAGE07B_COMPLETED_DYNAMIC_LG_SUPPORTED", "B": "STAGE07B_COMPLETED_DYNAMIC_ONLY_SUPPORTED",
               "C": "STAGE07B_COMPLETED_MIXED_RESULTS", "D": "STAGE07B_COMPLETED_NO_IMPROVEMENT"},
    "final_evaluation_readiness": "selected != E2 and meaningful on both datasets -> READY_FOR_OWNER_DECISION; "
                                  "otherwise NOT_RECOMMENDED_WITHOUT_FURTHER_EVIDENCE",
}
LABELS = {"A": "Dynamic-LG supported", "B": "Dynamic architecture supported, LLM not supported",
          "C": "mixed results", "D": "no meaningful improvement"}
HISTORICAL = ["E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR"]


def run_metric(D, method, s, key, table="A", setting="primary"):
    if method in HISTORICAL:
        r = D["historical_runs"][f"{method}_seed{s}"]
        return r[setting][key] if key in r[setting] else None
    r = D["runs"][f"{method}_seed{s}"]
    t = r[table] if "primary" in r.get(table, {}) else r["A"]
    return t[setting].get(key)


def vals(D, m, key, table="A", setting="primary"):
    return np.array([run_metric(D, m, s, key, table, setting) for s in SEEDS], dtype=float)


def compute(an, c):
    dc, tie = c["decision"], c["comparison"]["tie_tolerance_pp"]
    out = {"rules": RULES, "per_dataset": {}}
    for ds in DATASETS_:
        D = an["datasets"][ds]
        avail = HISTORICAL + [e for e in EXPERIMENTS if e in D["methods"]]
        P = {"available": avail, "methods": {}, "comparisons": {}, "comparisons_B": {}}
        for table in ("A", "B"):
            for m in avail:
                row = {}
                for k in ("mIoU", "OA", "mAcc", "macro_F1", "corrected", "corrupted", "net_corrected_points",
                          "switch_rate_voxels") + (("mIoU_7class_excl_Road_marking",) if ds == "Toronto3D" else ()):
                    v = vals(D, m, k, table)
                    row[k] = {"per_seed": v.tolist(), "mean": float(v.mean()), "sd": float(v.std(ddof=1))}
                for k in ("mIoU", "OA"):
                    v = vals(D, m, k, table, "secondary")
                    row[f"secondary_{k}"] = {"per_seed": v.tolist(), "mean": float(v.mean()), "sd": float(v.std(ddof=1))}
                iou = {n: float(np.mean([run_metric(D, m, s, "IoU", table)[n] for s in SEEDS])) for n in D["classes"]}
                row["IoU_mean"] = iou
                P["methods" if table == "A" else "methods_B"] = P.get("methods" if table == "A" else "methods_B", {})
                P["methods" if table == "A" else "methods_B"][m] = row
            tgt = P["comparisons"] if table == "A" else P["comparisons_B"]
            for name, (a, b) in COMPARISONS.items():
                if a not in avail or b not in avail:
                    tgt[name] = {"status": "N/A (variant not available)"}
                    continue
                res = {}
                for k in ("mIoU", "OA", "net_corrected_points"):
                    d = vals(D, a, k, table) - vals(D, b, k, table)
                    d = d * (100 if k != "net_corrected_points" else 1)
                    res[k] = {"per_seed": d.tolist(), "mean": float(d.mean()), "sd": float(d.std(ddof=1)),
                              "positive_seeds": int((d > 0).sum())}
                    if k != "net_corrected_points":
                        res[k].update(wins=int((d > tie).sum()), ties=int((np.abs(d) <= tie).sum()),
                                      losses=int((d < -tie).sum()))
                if ds == "Toronto3D":
                    d7 = 100 * (vals(D, a, "mIoU_7class_excl_Road_marking", table)
                                - vals(D, b, "mIoU_7class_excl_Road_marking", table))
                    res["mIoU_7class"] = {"per_seed": d7.tolist(), "mean": float(d7.mean())}
                res["spatial_block_bootstrap"] = (D.get(f"bootstrap_{table}") or {}).get(name)
                tgt[name] = res
        M = P["methods"]
        meaningful = {}
        for m in [e for e in EXPERIMENTS if e in avail]:
            dmi = 100 * (vals(D, m, "mIoU") - vals(D, "E2", "mIoU"))
            doa = 100 * (M[m]["OA"]["mean"] - M["E2"]["OA"]["mean"])
            worst_cls = min(100 * (M[m]["IoU_mean"][n] - M["E2"]["IoU_mean"][n]) for n in D["classes"])
            meaningful[m] = {"mean_dmIoU_pp": float(dmi.mean()), "mean_dOA_pp": float(doa),
                             "positive_seeds": int((dmi > 0).sum()), "worst_class_dIoU_pp": float(worst_cls),
                             "meaningful": bool(dmi.mean() >= dc["meaningful_gain_vs_E2_pp"]
                                                and doa >= -dc["max_oa_drop_vs_E2_pp"]
                                                and (dmi > 0).sum() >= dc["min_positive_seeds"]
                                                and worst_cls >= -dc["max_class_iou_drop_vs_E2_pp"])}
        P["meaningful"] = meaningful
        if all(e in avail for e in EXPERIMENTS):
            cD, cE = P["comparisons"]["D_DynLG_minus_Dyn"]["mIoU"], P["comparisons"]["E_DynLG_minus_DynRule"]["mIoU"]
            netlg = M["E6_Dynamic_LG"]["net_corrected_points"]["mean"]
            netc = min(M["E5_Dynamic"]["net_corrected_points"]["mean"], M["E6_Dynamic_Rule"]["net_corrected_points"]["mean"])
            prom = bool(cD["mean"] >= dc["lg_min_advantage_pp"] and cE["mean"] >= dc["lg_min_advantage_pp"]
                        and cD["positive_seeds"] >= dc["lg_min_positive_seeds"]
                        and cE["positive_seeds"] >= dc["lg_min_positive_seeds"]
                        and meaningful["E6_Dynamic_LG"]["mean_dOA_pp"] >= -dc["max_oa_drop_vs_E2_pp"]
                        and netlg >= netc - dc["lg_max_net_points_loss"])
            bD = P["comparisons"]["D_DynLG_minus_Dyn"]["spatial_block_bootstrap"] or {}
            bE = P["comparisons"]["E_DynLG_minus_DynRule"]["spatial_block_bootstrap"] or {}
            P["LG_promising"] = prom
            P["LG_ci_excludes_zero"] = bool(bD.get("ci_low_pp", -1) > 0 and bE.get("ci_low_pp", -1) > 0)
        else:
            P["LG_promising"], P["LG_ci_excludes_zero"] = None, None
        P["delta_vs_E2_pp"] = {m: {"mIoU": 100 * (M[m]["mIoU"]["mean"] - M["E2"]["mIoU"]["mean"]),
                                   "OA": 100 * (M[m]["OA"]["mean"] - M["E2"]["OA"]["mean"])} for m in avail if m != "E2"}
        out["per_dataset"][ds] = P
    PD = out["per_dataset"]
    full = all(all(e in PD[ds]["available"] for e in EXPERIMENTS) for ds in DATASETS_)
    mean_ok = lambda m: [PD[ds]["meaningful"].get(m, {}).get("meaningful", False) for ds in DATASETS_]  # noqa: E731
    lgp = [bool(PD[ds]["LG_promising"]) for ds in DATASETS_]
    lg_m, dyn_m, rule_m = mean_ok("E6_Dynamic_LG"), mean_ok("E5_Dynamic"), mean_ok("E6_Dynamic_Rule")
    if all(lg_m) and all(lgp):
        o = "A"
    elif (all(dyn_m) or all(rule_m)) and not any(lgp):
        o = "B"
    elif not any(lg_m + dyn_m + rule_m) and not any(lgp):
        o = "D"
    else:
        o = "C"
    if o == "A":
        sel = "E6_Dynamic_LG"
    elif o == "B":
        sel = "E5_Dynamic" if all(dyn_m) else "E6_Dynamic_Rule"
    else:
        sel = "E2"
    ready = sel != "E2" and all(mean_ok(sel))
    out.update(outcome=o, outcome_label=LABELS[o], selected_method=sel, all_runs_available=full,
               LG_strong=bool(all(lgp) and all(PD[ds]["LG_ci_excludes_zero"] for ds in DATASETS_)),
               final_evaluation_readiness="READY_FOR_OWNER_DECISION" if ready else
               "NOT_RECOMMENDED_WITHOUT_FURTHER_EVIDENCE",
               status=RULES["status"][o] if full else "STAGE07B_COMPLETED_WITH_LIMITATIONS")
    return out
