"""Stage 06D — frozen evaluation of the spatially disjoint primary pilot (REFINEMENT-HEAD-OUT-OF-SAMPLE).

Every anchor has a binary decision KEEP (Top-1) / SWITCH (Top-2); correct = decided class == ground truth, so an anchor
whose ground truth is outside the Top-2 is wrong for every method. All denominators are the full primary population
unless stated ("answered" = VALID non-abstained teacher responses).

Methods (conditional on the anchor; the 5 % training-split gate convention is reported separately):
  E0            always KEEP
  E2-Historical historical E2 seed42 head (its training pool contains these anchors: in-sample diagnostic only)
  E2-CrossFit   head trained without pilot tiles and buffer (primary baseline), SWITCH iff p > 0.5
  GPT-Direct    GPT decision if answered, else KEEP
  Hybrid-0      GPT decision if answered, else E2-CrossFit
  Control       E2-CrossFit with the k decisions of smallest |p - 0.5| flipped (ties: smaller backbone margin,
                then sample_id); k = number of anchors where Hybrid-0 differs from E2-CrossFit (GPT overrides).
Pure functions (no I/O except scores_for); tested with synthetic responses only.
"""
from __future__ import annotations

import numpy as np

from src.ugl_net.llm_teacher.pilot_evaluation import teacher_arrays

CRITERIA = ["C01_valid_rate", "C02_B", "C03_B_minus_C", "C04_C_over_B", "C05_hybrid_gain_pp", "C06_ci_low_pp",
            "C07_net_vs_control", "C08_matched_answered_gap_pp", "C09_B_per_request", "C10_B_pairs",
            "C11_comparator_quality", "C12_stage_cost"]


# ------------------------------------------------------------------ scores (I/O)
def scores_for(ds, rows, ckpts: dict, device="cpu"):
    """sigmoid(SWITCH logit) of each checkpoint on the given anchors (rows need scene, voxel_local, voxel)."""
    import torch

    from src.models.ugl_net import build_refiner
    from src.ugl_net import context_features as cf
    from src.ugl_net import feature_cache as fc
    from src.ugl_net.common import class_names, load_json
    from src.ugl_net.error_diagnostics import _load_split_arrays
    from src.ugl_net.uncertainty_gate import scene_ranks, select
    a = _load_split_arrays(ds, "train")
    man = load_json(fc.cache_dir(ds, "train") / "manifest.json")
    F = {s: np.load(fc.cache_dir(ds, "train") / f"{s}_features.npy", mmap_mode="r") for s in man["scenes"]}
    X = {s: np.load(cf.cache_dir(ds, "train") / f"{s}_context.npy", mmap_mode="r") for s in man["scenes"]}
    gv = np.array([r["voxel"] for r in rows], np.int64)
    struct = torch.from_numpy(np.stack([np.asarray(F[r["scene"]][r["voxel_local"]], np.float32) for r in rows]))
    ctxv = torch.from_numpy(np.stack([np.asarray(X[r["scene"]][r["voxel_local"]], np.float32) for r in rows]))
    t1, t2 = torch.from_numpy(a["top3"][gv, 0]), torch.from_numpy(a["top3"][gv, 1])
    out = {}
    for name, path in ckpts.items():
        ck = torch.load(path, map_location="cpu", weights_only=False)  # own checkpoints (config dict inside)
        m = build_refiner(len(class_names(ds)), ck["ctx_dim"], ck["config"]["model"])
        m.load_state_dict(ck["model"])
        m.eval().to(device)
        with torch.no_grad():
            z = m(struct.to(device), ctxv.to(device), t1.to(device), t2.to(device))
        out[name] = torch.sigmoid(z.float()).cpu().numpy().astype(np.float64)
    g5 = select(scene_ranks(a["margin"], a["offsets"]), a["offsets"], 0.05)
    out["gate5_train"] = g5[gv]
    out["top_ok"] = bool(np.array_equal(a["top3"][gv, 0], [class_names(ds).index(r["top1"]) for r in rows]))
    return out


# ------------------------------------------------------------------ core
def control_switch(p_cf, margin, sids, k):
    """Frozen label-free control: flip E2-CrossFit on the k anchors with the smallest |p - 0.5|."""
    sw = p_cf > 0.5
    out = sw.copy()
    if k <= 0:
        return out
    order = sorted(range(len(p_cf)), key=lambda i: (abs(p_cf[i] - 0.5), margin[i], sids[i]))
    idx = np.array(order[:k], np.int64)
    out[idx] = ~out[idx]
    return out


def block_bootstrap(diff, blocks, reps, seed, level=0.95, min_blocks=20):
    """Cluster (block) bootstrap of mean(diff): resample blocks with replacement, ratio estimator."""
    ub, inv = np.unique(blocks, return_inverse=True)
    nb = len(ub)
    s = np.bincount(inv, weights=diff, minlength=nb)
    c = np.bincount(inv, minlength=nb).astype(float)
    rng = np.random.default_rng(seed)
    bs = np.empty(reps)
    for r in range(reps):
        j = rng.integers(0, nb, nb)
        bs[r] = s[j].sum() / c[j].sum()
    lo, hi = np.percentile(bs, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return {"mean_pp": 100 * float(diff.mean()), "ci_low_pp": 100 * float(lo), "ci_high_pp": 100 * float(hi),
            "blocks": int(nb), "reps": reps, "seed": seed, "level": level, "method": "percentile, 20 m block bootstrap",
            "sufficient_blocks": bool(nb >= min_blocks)}


def evaluate(rows, recs, p_cf, p_hist, gate5, ecfg):
    """rows: primary manifest rows (ordered); recs: sample_id -> validated record (joined by id)."""
    n = len(rows)
    missing = [r["sample_id"] for r in rows if r["sample_id"] not in recs]
    R = [recs.get(r["sample_id"], {"status": "MISSING", "decision": None}) for r in rows]
    gt = np.array([r["ground_truth"] for r in rows], dtype=object)
    t1 = np.array([r["top1"] for r in rows], dtype=object)
    t2 = np.array([r["top2"] for r in rows], dtype=object)
    yk, ys = gt == t1, gt == t2
    margin = np.array([r["margin"] for r in rows], float)
    sids = [r["sample_id"] for r in rows]
    pairs = np.array([r["pair"] for r in rows], dtype=object)
    blocks = np.array([r["block"] for r in rows], np.int64)
    p_cf, p_hist, gate5 = np.asarray(p_cf, float), np.asarray(p_hist, float), np.asarray(gate5, bool)
    well, ans, sw_gpt, score = teacher_arrays(R)
    thr = ecfg.get("e2_threshold", 0.5)
    sw_cf, sw_hist = p_cf > thr, p_hist > thr
    sw_hyb = np.where(ans, sw_gpt, sw_cf)
    k = int((sw_hyb != sw_cf).sum())
    sw_ctl = control_switch(p_cf, margin, sids, k)

    def corr(sw):
        return np.where(sw, ys, yk)
    dec = {"E0": np.zeros(n, bool), "E2_Historical": sw_hist, "E2_CrossFit": sw_cf, "GPT_Direct": ans & sw_gpt,
           "Hybrid_0": sw_hyb, "Control_nonLLM": sw_ctl}
    C = {m: corr(s) for m, s in dec.items()}
    acc = {m: float(c.mean()) if n else None for m, c in C.items()}
    cnt = {m: int(c.sum()) for m, c in C.items()}
    acc_gated = {m: float(corr(s & gate5).mean()) if n else None for m, s in dec.items() if m != "E0"}
    # complementarity on answered anchors (GPT vs E2-CrossFit)
    g_ok, e_ok = corr(sw_gpt), C["E2_CrossFit"]
    A = int((ans & g_ok & e_ok).sum())
    B = int((ans & g_ok & ~e_ok).sum())
    Cc = int((ans & ~g_ok & e_ok).sum())
    D = int((ans & ~g_ok & ~e_ok).sum())
    st = np.array([r["status"] for r in R])
    abst = st == "ABSTAIN"
    ab_cat = {"abstain_E2CF_correct": int((abst & e_ok).sum()), "abstain_E2CF_wrong": int((abst & ~e_ok).sum()),
              "not_well_formed": int((~well).sum())}

    def pc(mask):
        d = {}
        for p in pairs[mask]:
            d[p] = d.get(p, 0) + 1
        return d
    Bpairs, Cpairs = pc(ans & g_ok & ~e_ok), pc(ans & ~g_ok & e_ok)
    n_ans = int(ans.sum())
    matched_gpt = float(g_ok[ans].mean()) if n_ans else None
    matched_cf = float(e_ok[ans].mean()) if n_ans else None
    net_hyb = cnt["Hybrid_0"] - cnt["E2_CrossFit"]
    net_ctl = cnt["Control_nonLLM"] - cnt["E2_CrossFit"]
    rnd = ecfg.get("non_llm_control", {}).get("random_diagnostic", {"draws": 1000, "seed": 0})
    rng = np.random.default_rng(rnd["seed"])
    rnet = []
    for _ in range(rnd["draws"] if k else 0):
        s = sw_cf.copy()
        j = rng.choice(n, k, replace=False)
        s[j] = ~s[j]
        rnet.append(int(corr(s).sum()) - cnt["E2_CrossFit"])
    bcfg = ecfg["bootstrap"]
    boot = block_bootstrap(C["Hybrid_0"].astype(float) - C["E2_CrossFit"].astype(float), blocks, bcfg["reps"],
                           bcfg["seed"], bcfg["level"], bcfg["min_blocks"])

    def ovr(sw):   # overrides relative to E2-CrossFit
        d = sw != sw_cf
        good = d & corr(sw) & ~e_ok
        bad = d & ~corr(sw) & e_ok
        return {"overrides": int(d.sum()), "beneficial": int(good.sum()), "harmful": int(bad.sum()),
                "net": int(good.sum()) - int(bad.sum())}
    sc = score[ans]
    fin = sc[np.isfinite(sc)]
    return {
        "n": n, "missing_joins": missing, "status_counts": {s: int((st == s).sum()) for s in sorted(set(st.tolist()))},
        "valid_rate": float(well.mean()) if n else 0.0, "answered": n_ans, "coverage": n_ans / n if n else 0.0,
        "abstentions": int(abst.sum()), "abstention_rate": float(abst.mean()) if n else 0.0,
        "gt_outside_top2": int((~(yk | ys)).sum()), "gt_top1": int(yk.sum()), "gt_top2": int(ys.sum()),
        "accuracy": acc, "correct": cnt, "accuracy_gated5": acc_gated, "gate5_anchors": int(gate5.sum()),
        "matched_answered": {"n": n_ans, "GPT": matched_gpt, "E2_CrossFit": matched_cf,
                             "E2_Historical": float(C["E2_Historical"][ans].mean()) if n_ans else None,
                             "gap_pp": 100 * (matched_gpt - matched_cf) if n_ans else None},
        "complementarity": {"A": A, "B": B, "C": Cc, "D": D, **ab_cat, "B_minus_C": B - Cc,
                            "B_per_request": B / n if n else 0.0, "C_over_B": (Cc / B) if B else None,
                            "B_pairs": Bpairs, "C_pairs": Cpairs, "n_B_pairs": len(Bpairs),
                            "denominator": "A+B+C+D = answered anchors; B/request over all primary anchors"},
        "hybrid_gain_pp": 100 * (acc["Hybrid_0"] - acc["E2_CrossFit"]) if n else 0.0,
        "overrides": {"GPT_vs_E2CF": ovr(sw_hyb), "Control_vs_E2CF": ovr(sw_ctl), "k": k},
        "net_hybrid": net_hyb, "net_control": net_ctl,
        "random_matched": {"draws": len(rnet), "mean_net": float(np.mean(rnet)) if rnet else None,
                           "share_ge_hybrid": float(np.mean(np.array(rnet) >= net_hyb)) if rnet else None},
        "bootstrap": boot,
        "hist_vs_cf_disagreements": int((sw_hist != sw_cf).sum()),
        "switch_rates": {m: float(s.mean()) if n else None for m, s in dec.items()},
        "teacher_scores": {"n": int(len(fin)), "distinct": int(len(np.unique(fin))),
                           "std": float(np.std(fin)) if len(fin) else None},
        "spatial": {"blocks": int(len(np.unique(blocks))), "scenes": int(len({r['scene'] for r in rows}))},
    }


def acceptance(ev, comparator_ok: bool, stage_cost: float, a: dict):
    """Pre-declared criteria -> {criterion: {value, threshold, result}} and an overall verdict."""
    cp = ev["complementarity"]
    B, Cc = cp["B"], cp["C"]
    inc = ev["n"] == 0 or bool(ev["missing_joins"])
    out = {}

    def put(k, v, thr, ok, inconclusive=False):
        out[k] = {"value": v, "threshold": thr,
                  "result": "INCONCLUSIVE" if (inconclusive or v is None) else ("PASS" if ok else "FAIL")}
    put("C01_valid_rate", ev["valid_rate"], f">= {a['min_valid_rate']}", ev["valid_rate"] >= a["min_valid_rate"], inc)
    put("C02_B", B, f">= {a['min_B']}", B >= a["min_B"], inc)
    put("C03_B_minus_C", B - Cc, f">= {a['min_net_B_minus_C']}", B - Cc >= a["min_net_B_minus_C"], inc)
    if B == 0:   # C/B undefined; harmful overrides with no benefit cannot satisfy the ratio
        put("C04_C_over_B", "undefined (B = 0)", f"<= {a['max_C_over_B']}", False, inconclusive=(Cc == 0 or inc))
    else:
        put("C04_C_over_B", Cc / B, f"<= {a['max_C_over_B']}", Cc / B <= a["max_C_over_B"], inc)
    put("C05_hybrid_gain_pp", ev["hybrid_gain_pp"], f">= {a['min_hybrid0_gain_pp']}",
        ev["hybrid_gain_pp"] >= a["min_hybrid0_gain_pp"], inc)
    bt = ev["bootstrap"]
    put("C06_ci_low_pp", bt["ci_low_pp"], f">= {a['min_ci_low_pp']}", bt["ci_low_pp"] >= a["min_ci_low_pp"],
        inc or not bt["sufficient_blocks"])
    put("C07_net_vs_control", ev["net_hybrid"] - ev["net_control"], f">= {a['min_net_advantage_over_control']}",
        ev["net_hybrid"] - ev["net_control"] >= a["min_net_advantage_over_control"], inc)
    g = ev["matched_answered"]["gap_pp"]
    put("C08_matched_answered_gap_pp", g, f">= {a['min_matched_answered_gap_pp']}",
        g is not None and g >= a["min_matched_answered_gap_pp"], inc)
    put("C09_B_per_request", cp["B_per_request"], f">= {a['min_B_per_request']}",
        cp["B_per_request"] >= a["min_B_per_request"], inc)
    put("C10_B_pairs", cp["n_B_pairs"], f">= {a['min_B_pairs']}", cp["n_B_pairs"] >= a["min_B_pairs"], inc)
    put("C11_comparator_quality", bool(comparator_ok), "frozen sanity checks pass", bool(comparator_ok),
        inconclusive=not comparator_ok)   # no credible comparator -> inconclusive, never a teacher PASS/FAIL
    put("C12_stage_cost", stage_cost, f"<= {a['max_stage_cost_usd']}", stage_cost <= a["max_stage_cost_usd"] + 1e-12)
    res = [v["result"] for v in out.values()]
    if not comparator_ok:
        verdict = "INCONCLUSIVE"
    elif all(r == "PASS" for r in res):
        verdict = "PASS"
    elif "FAIL" in res:
        verdict = "FAIL"
    else:
        verdict = "INCONCLUSIVE"
    return out, verdict


def outcome(verdicts: dict):
    """Section 23: A both PASS, B exactly one PASS, C both FAIL, D otherwise (an INCONCLUSIVE dataset, none PASS)."""
    v = list(verdicts.values())
    n_pass = sum(x == "PASS" for x in v)
    if n_pass == len(v):
        return "A", "Continue E3-B+ on both datasets"
    if n_pass == 1:
        return "B", f"Continue E3-B+ on {[d for d, x in verdicts.items() if x == 'PASS'][0]} only"
    if all(x == "FAIL" for x in v):
        return "C", "Stop the current LLM teacher direction"
    return "D", "Inconclusive due to a specific validity failure"
