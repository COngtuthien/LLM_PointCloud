"""Pilot assessment of the teacher at anchor level (NOT segmentation mIoU) and the pre-declared acceptance rule.

ABSTAIN keeps the original Top-1. Comparisons on exactly the same anchors:
  E0        always KEEP (original Top-1);
  E2        original E2 heads (3 seeds), decision sigmoid(z) > 0.5, (a) conditional on the anchor (b) with the
            original training-split 5 % gate (switch only if the anchor lies inside the scene-wise 5 % gate);
  prob-only p_top2 ranking with the same number of switches as the teacher (label-free matched count);
  top-2 availability: share of anchors whose ground truth is top1 or top2 (theoretical ceiling of any Top-2 rule).
Natural and label-balanced pilots are reported separately; only the natural pilot decides acceptance.
"""
from __future__ import annotations

import numpy as np

ACCEPTANCE = {"min_valid_rate": 0.95, "min_coverage": 0.30, "min_beneficial": 10, "min_acc_gain_vs_e2_pp": 2.0,
              "net_positive": True, "max_hcr_excess_vs_e2_pp": 2.0, "min_generation_candidates": 500,
              "min_recoverable_anchors_for_evaluation": 10}


def decisions_metrics(switch: np.ndarray, y_keep: np.ndarray, y_switch: np.ndarray):
    """switch: bool per anchor; y_keep: gt == top1; y_switch: gt == top2."""
    switch = switch.astype(bool)
    final_correct = np.where(switch, y_switch, y_keep)
    ben = int((switch & y_switch).sum())
    harm = int((switch & y_keep).sum())
    n_sw = int(switch.sum())
    return {"n": int(len(switch)), "accuracy": float(final_correct.mean()) if len(switch) else None,
            "switched": n_sw, "beneficial": ben, "harmful": harm, "net_corrected": ben - harm,
            "switch_precision": ben / n_sw if n_sw else None,
            "ECR": ben / int(y_switch.sum()) if y_switch.sum() else None,
            "HCR": harm / int(y_keep.sum()) if y_keep.sum() else None}


def teacher_arrays(recs):
    st = np.array([r["status"] for r in recs])
    well = np.isin(st, ["VALID", "ABSTAIN"])
    valid = st == "VALID"
    sw = np.array([r.get("decision") == "SWITCH" for r in recs]) & valid
    score = np.array([r["switch_score"] if r.get("switch_score") is not None else np.nan for r in recs], float)
    return well, valid, sw, score


def auroc(score, pos):
    m = ~np.isnan(score)
    s, p = score[m], pos[m]
    if p.sum() == 0 or (~p).sum() == 0:
        return None
    r = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1.0
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, r)
    r = (sums / cnt)[inv]
    n1, n0 = p.sum(), (~p).sum()
    return float((r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def evaluate_population(recs, man, e2_prob, e2_gate5, p_top2, cost_usd, boot=2000, seed=0):
    """recs/man: aligned lists; e2_prob: (S, n) E2 SWITCH scores; e2_gate5: bool (n,); p_top2: (n,)."""
    gt = np.array([m["ground_truth"] for m in man])
    t1 = np.array([m["top1"] for m in man])
    t2 = np.array([m["top2"] for m in man])
    yk, ys = gt == t1, gt == t2
    well, valid, sw_t, score = teacher_arrays(recs)
    n = len(recs)
    out = {"n": n, "valid_response_rate": float(well.mean()) if n else None,
           "non_abstention_coverage": float(valid.mean()) if n else None,
           "abstentions": int(sum(r["status"] == "ABSTAIN" for r in recs)),
           "invalid": int((~well).sum()), "gt_outside_top2": int((~(yk | ys)).sum()), "n_gt_top2": int(ys.sum()),
           "top2_availability": float((yk | ys).mean()) if n else None}
    in2 = valid & (yk | ys)
    out["candidate_disambiguation_accuracy"] = float(((sw_t == ys)[in2]).mean()) if in2.any() else None
    out["teacher"] = decisions_metrics(sw_t, yk, ys)
    out["E0"] = decisions_metrics(np.zeros(n, bool), yk, ys)
    S = e2_prob.shape[0]
    e2c = [decisions_metrics(e2_prob[s] > 0.5, yk, ys) for s in range(S)]
    e2g = [decisions_metrics((e2_prob[s] > 0.5) & e2_gate5, yk, ys) for s in range(S)]
    mean = lambda L, k: float(np.mean([x[k] for x in L if x[k] is not None])) if any(x[k] is not None for x in L) else None  # noqa
    keys = ("accuracy", "switched", "beneficial", "harmful", "net_corrected", "switch_precision", "ECR", "HCR")
    out["E2_conditional"] = {k: mean(e2c, k) for k in keys} | {"per_seed": e2c}
    out["E2_gated5"] = {k: mean(e2g, k) for k in keys} | {"per_seed": e2g}
    k = int(sw_t.sum())
    sw_p = np.zeros(n, bool)
    if k:
        sw_p[np.argsort(-p_top2, kind="stable")[:k]] = True
    out["prob_only_matched_count"] = decisions_metrics(sw_p, yk, ys)
    # disagreement with E2 (seed-wise, conditional decisions)
    tc = np.where(sw_t, ys, yk)
    dis = []
    for s in range(S):
        sw_e = e2_prob[s] > 0.5
        ec = np.where(sw_e, ys, yk)
        dis.append({"disagree": int((sw_e != sw_t).sum()), "teacher_correct_e2_wrong": int((tc & ~ec).sum()),
                    "teacher_wrong_e2_correct": int((~tc & ec).sum())})
    out["teacher_vs_E2"] = {k_: float(np.mean([d[k_] for d in dis])) for k_ in dis[0]} | {"per_seed": dis}
    # paired difference teacher - E2 (mean of seeds), anchor bootstrap (one anchor per 5 m cell -> cell bootstrap)
    e2acc = np.mean([np.where(e2_prob[s] > 0.5, ys, yk) for s in range(S)], 0)
    d = tc.astype(float) - e2acc
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, n, n)].mean() for _ in range(boot)] if n else []
    out["paired_acc_diff_teacher_minus_E2_pp"] = {"mean": 100 * float(d.mean()) if n else None,
                                                  "ci95": [100 * float(np.percentile(bs, 2.5)),
                                                           100 * float(np.percentile(bs, 97.5))] if n else None,
                                                  "note": "descriptive; anchor (= 5 m cell) bootstrap, small n"}
    out["teacher_score_AUROC_gt_top2_vs_top1"] = auroc(score[valid & (yk | ys)], ys[valid & (yk | ys)]) \
        if (valid & (yk | ys)).any() else None
    ben = out["teacher"]["beneficial"]
    out["cost_usd"] = cost_usd
    out["cost_per_valid_response_usd"] = cost_usd / max(int(well.sum()), 1)
    out["cost_per_beneficial_correction_usd"] = cost_usd / ben if ben else None
    # pair-level
    pairs = {}
    for p in sorted(set(f"{a}->{b}" for a, b in zip(t1, t2))):
        m = np.array([f"{a}->{b}" == p for a, b in zip(t1, t2)])
        pairs[p] = {"n": int(m.sum()), "coverage": float(valid[m].mean()),
                    "teacher": decisions_metrics(sw_t[m], yk[m], ys[m]),
                    "E2_conditional_seed_mean_accuracy": float(np.mean([np.where(e2_prob[s][m] > 0.5, ys[m], yk[m]).mean()
                                                                        for s in range(S)]))}
    out["pairs"] = pairs
    return out


def acceptance(nat: dict, n_generation_after_exclusion: int, rule=ACCEPTANCE) -> dict:
    """Pre-declared rule on the NATURAL pilot. Returns PASS / FAIL / INCONCLUSIVE with each criterion."""
    t, e2 = nat["teacher"], nat["E2_conditional"]
    n_recoverable = nat["n_gt_top2"]
    crit = {
        "1_valid_rate": (nat["valid_response_rate"] or 0) >= rule["min_valid_rate"],
        "2_coverage": (nat["non_abstention_coverage"] or 0) >= rule["min_coverage"],
        "3_beneficial": t["beneficial"] >= rule["min_beneficial"],
        "4_acc_gain_vs_E2": (t["accuracy"] - e2["accuracy"]) * 100 >= rule["min_acc_gain_vs_e2_pp"],
        "5_net_positive": t["net_corrected"] > 0,
        "6_hcr_vs_E2": ((t["HCR"] or 0) - (e2["HCR"] or 0)) * 100 <= rule["max_hcr_excess_vs_e2_pp"],
        "7_generation_candidates": n_generation_after_exclusion >= rule["min_generation_candidates"],
    }
    if n_recoverable < rule["min_recoverable_anchors_for_evaluation"] and not crit["3_beneficial"]:
        dec = "INCONCLUSIVE"
    else:
        dec = "PASS" if all(crit.values()) else "FAIL"
    return {"decision": dec, "criteria": crit, "recoverable_anchors_natural": n_recoverable,
            "teacher_minus_E2_accuracy_pp": (t["accuracy"] - e2["accuracy"]) * 100,
            "teacher_minus_E2_HCR_pp": ((t["HCR"] or 0) - (e2["HCR"] or 0)) * 100, "rule": rule}
