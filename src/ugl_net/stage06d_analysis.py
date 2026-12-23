"""Stage 06D analysis pieces: historical reconciliation (S02), E2-CrossFit quality (S08), sampler-level leakage audit
(S09), primary evaluation (S14), secondary cache yield (S15/S16), soft-score diagnosis and recommendation (S16)."""
from __future__ import annotations

import numpy as np

from src.ugl_net.common import OUT, PROJECT_ROOT, class_names, load_json, run_dir
from src.ugl_net.llm_teacher.manifests import TEACHER_OUT

DSN = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
R06C = PROJECT_ROOT / "results/ugl_net_stage06c"


# ============================================================================ S02 reconciliation
def reconcile():
    """Reproduce both Stage 06 / 06C figure pairs from the per-anchor records (population_PRIVATE.csv)."""
    import pandas as pd
    df = pd.read_csv(OUT / "stage06c/population_PRIVATE.csv")
    summ = load_json(R06C / "STAGE06C_SUMMARY.json")
    rows, out = [], {}
    for ds in ("Toronto3D", "ParisLille3D"):
        nat = df[(df.dataset == ds) & (df.role == "pilot_natural")]
        ans = nat[nat.t_answered.astype(bool)]
        in2 = ans[ans.in_top2.astype(bool)]
        ev = load_json(TEACHER_OUT / "pilot" / ds / "pilot_evaluation.json")["pilot_natural"]
        a_all = float(ans.t_correct.astype(bool).mean())
        a_in2 = float(in2.t_correct.astype(bool).mean())
        ref = summ["E2_out_of_sample_reference"][ds]
        rec = summ["recommendation"]["per_dataset"][ds]
        e2_in, e0_in = ref["E2_acc_pilot_in_sample_mean"], ref["E0_acc_pilot_in_sample"]
        p3b = pd.read_csv(R06C / "tables/P03b_E2_in_sample_vs_out_of_sample.csv")
        r3 = p3b[(p3b.dataset == ds) & (p3b.subset == "natural: all")].iloc[0]
        e2_val, e0_val = float(r3["E2_acc_validation_reweighted_mean"]), float(r3["E0_acc_validation_reweighted"])
        raw = 100 * (e2_in - e2_val)
        infl = 100 * ((e2_in - e0_in) - (e2_val - e0_val))
        o = {"natural_pilot_n": len(nat), "answered_n": len(ans), "answered_gt_in_top2_n": len(in2),
             "gpt_acc_answered_all": a_all, "gpt_acc_answered_gt_in_top2": a_in2,
             "stage06_stored_candidate_accuracy": ev["candidate_disambiguation_accuracy"],
             "stage06_reproduced": abs(a_in2 - ev["candidate_disambiguation_accuracy"]) < 1e-9,
             "gt_outside_top2_among_answered": int(len(ans) - len(in2)),
             "E2_in_sample": e2_in, "E0_in_sample": e0_in, "E2_validation_matched": e2_val, "E0_validation_matched": e0_val,
             "raw_gap_pp": raw, "inflation_did_pp": infl,
             "stage06c_stored_raw_gap_pp": rec["E2_in_sample_gap_raw_pp"],
             "stage06c_stored_inflation_pp": rec["E2_in_sample_inflation_pp"],
             "raw_reproduced": abs(raw - rec["E2_in_sample_gap_raw_pp"]) < 1e-6,
             "inflation_reproduced": abs(infl - rec["E2_in_sample_inflation_pp"]) < 1e-6}
        out[ds] = o
        rows += [
            {"dataset": DSN[ds], "quantity": "GPT accuracy, Stage 06 'candidate accuracy'",
             "definition": "answered (VALID, non-abstained) natural-pilot anchors whose GT is Top-1 or Top-2",
             "n": len(in2), "value_pct": 100 * a_in2, "stored_pct": 100 * ev["candidate_disambiguation_accuracy"]},
            {"dataset": DSN[ds], "quantity": "GPT accuracy, Stage 06C 'matched non-abstained'",
             "definition": "all answered natural-pilot anchors; GT outside Top-2 counted wrong",
             "n": len(ans), "value_pct": 100 * a_all, "stored_pct": None},
            {"dataset": DSN[ds], "quantity": "E2 raw in-sample gap",
             "definition": "E2 acc (pilot, in-sample, 3-seed mean) - E2 acc (validation voxels re-weighted to pilot mix)",
             "n": len(nat), "value_pct": raw, "stored_pct": rec["E2_in_sample_gap_raw_pp"]},
            {"dataset": DSN[ds], "quantity": "E2 in-sample inflation (difference-in-differences)",
             "definition": "(E2 - E0) on pilot - (E2 - E0) on re-weighted validation; removes the population "
                           "difficulty shift E0_pilot - E0_val", "n": len(nat), "value_pct": infl,
             "stored_pct": rec["E2_in_sample_inflation_pp"]}]
    errs = [ds for ds, o in out.items() if not (o["stage06_reproduced"] and o["raw_reproduced"] and o["inflation_reproduced"])]
    return {"per_dataset": out, "rows": rows, "errata_required": bool(errs), "datasets_not_reproduced": errs,
            "explanation_A": "Different denominators: Stage 06 'candidate disambiguation accuracy' excludes answered "
                             "anchors whose ground truth lies outside the Top-2 (where any KEEP/SWITCH is wrong); "
                             "Stage 06C counts them as wrong. Abstentions are excluded in both; sample role identical "
                             "(natural pilot). No implementation error.",
            "explanation_B": "Two different quantities: the raw gap compares E2 accuracy on the in-sample pilot with "
                             "re-weighted validation voxels; the inflation estimate subtracts the population difficulty "
                             "shift visible in E0 (E0_pilot - E0_val), i.e. a difference-in-differences. Both are "
                             "computed correctly; the 06C reports should label which one is used. Neither is evidence "
                             "that GPT outperforms E2 outside the refinement-head training population."}


# ============================================================================ S08 quality
def quality(ds, cfg):
    import pandas as pd
    q = cfg["crossfit"]["quality_check"]
    rd, hd = run_dir("E2_CrossFit", ds, 42), run_dir("E2", ds, 42)
    m, h = load_json(rd / "metrics.json"), load_json(hd / "metrics.json")
    im, ih = load_json(rd / "initialization_manifest.json"), load_json(hd / "initialization_manifest.json")
    hist = pd.read_csv(rd / "training_history.csv")
    hh = pd.read_csv(hd / "training_history.csv")
    au = load_json(rd / "crossfit_isolation_audit.json")
    part = load_json(OUT / "stage06d/partitions" / ds / "partition_summary.json")
    cfm, hm = m["primary"]["mIoU"], h["primary"]["mIoU"]
    drop = 100 * (hm - cfm)
    s05c, s05h = m["settings"]["E2_budget_0.05"], h["settings"]["E2_budget_0.05"]
    best_c = hist[hist.epoch == m["best_epoch"]].iloc[0]
    best_h = hh[hh.epoch == h["best_epoch"]].iloc[0]
    checks = {
        "all_updates": m["optimizer_updates"] == cfg["crossfit"]["expected_updates"]
                       and m["epochs_trained"] == cfg["crossfit"]["epochs"],
        "finite_losses": bool(np.isfinite(hist.train_loss).all() and np.isfinite(hist.val_mIoU).all()),
        "param_count": im["trainable_parameters"] == cfg["crossfit"]["expected_trainable_parameters"][ds]
                       == ih["trainable_parameters"],
        "backbone_frozen": im["backbone_trainable_parameters"] == 0
                           and im["backbone_checkpoint_sha256"] == ih["backbone_checkpoint_sha256"],
        "zero_label_exposure": au["pool_in_pilot"] == 0 and au["pool_in_buffer"] == 0 and au["pool_equals_crossfit_pool"],
        "class_weights_crossfit": bool(np.allclose(im["class_weights"], part["class_weights_crossfit"], rtol=1e-6)),
        "initial_state_equal_hist_e2_seed42": im["initial_trainable_state_sha256"] == ih["initial_trainable_state_sha256"],
        "miou_drop_within_2pp": drop <= q["max_miou_drop_vs_hist_e2_seed42_pp"],
        "no_collapse": cfm >= m["E0"]["mIoU"] - 0.005,
    }
    return {"dataset": ds, "checks": checks, "passed": all(checks.values()),
            "crossfit_mIoU": cfm, "historical_mIoU": hm, "E0_mIoU": m["E0"]["mIoU"], "drop_pp": drop,
            "crossfit_OA": m["primary"]["OA"], "historical_OA": h["primary"]["OA"],
            "best_epoch": m["best_epoch"], "historical_best_epoch": h["best_epoch"],
            "epochs": m["epochs_trained"], "updates": m["optimizer_updates"], "stop_reason": m["stop_reason"],
            "trainable_parameters": im["trainable_parameters"],
            "switch_rate_b05_best": float(best_c.val_switch_rate_b05), "hist_switch_rate_b05_best": float(best_h.val_switch_rate_b05),
            "final_train_loss": float(hist.train_loss.iloc[-1]), "hist_final_train_loss": float(hh.train_loss.iloc[-1]),
            "IoU_crossfit": s05c["IoU"], "IoU_historical": s05h["IoU"],
            "train_pool_voxels": im["train_pool_stats"]["pool_voxels"],
            "hist_train_pool_voxels": ih["train_pool_stats"]["pool_voxels"],
            "normalization_sha256": im["normalization_sha256"], "hist_normalization_sha256": ih["normalization_sha256"]}


# ============================================================================ S09 leakage audit
def leakage(ds, cfg):
    from scipy.spatial import cKDTree

    from src.datasets.dataset_info import DATASETS
    from src.ugl_net import feature_cache as fc
    from src.ugl_net.dataset import epoch_indices
    from src.ugl_net.llm_teacher.manifests import load_stage05b
    from src.ugl_net.spatial_pilot_partition import load_manifest, load_partition, scene_of, train_xy
    from src.ugl_net.error_diagnostics import _load_split_arrays
    P = load_partition(ds)
    a = _load_split_arrays(ds, "train")
    pool = np.flatnonzero(P["crossfit_pool"])
    import yaml
    tr = yaml.safe_load(open(PROJECT_ROOT / "configs/ugl_net/common.yaml"))["training"]
    bp = tr["batch_size"] * tr["points_per_sample"]
    used = np.zeros(len(pool), bool)
    max_idx, draws = -1, 0
    for ep in range(1, cfg["crossfit"]["epochs"] + 1):
        idx = epoch_indices(42, ep, len(pool), tr["steps_per_epoch"], bp).numpy().ravel()
        max_idx = max(max_idx, int(idx.max()))
        used[idx] = True
        draws += idx.size
    sampled = pool[used]
    _, rows = load_manifest(ds)
    prim = np.array([r["voxel"] for r in rows if r["role"] == "primary"], np.int64)
    sec = np.array([r["voxel"] for r in rows if r["role"] == "secondary"], np.int64)
    _, hman = load_stage05b(ds)
    si = {s: i for i, s in enumerate(a["scenes"])}
    hv = np.array([int(a["offsets"][si[m["scene"]]]) + int(m["voxel_local"]) for m in hman], np.int64)
    hid = {m["sample_id"] for m in hman}
    hcells = set(P["cell_code"][hv].tolist())
    # validation / held-out
    va_hits = 0
    for r in rows:
        p = fc.cache_dir(ds, "validation") / f"{r['scene']}_sub_index.npy"
        if p.exists() and r["sub_index"] in set(np.load(p).tolist()):
            va_hits += 1
    heldout = set(DATASETS[ds]["heldout"])
    # geometric separation: primary anchors vs every supervised (sampled) voxel, L-infinity, same scene
    xy = train_xy(ds, a)
    sc = scene_of(a)
    dmin = np.inf
    for s in np.unique(sc[prim]):
        ss = sampled[sc[sampled] == s]
        pp = prim[sc[prim] == s]
        if len(ss) and len(pp):
            d, _ = cKDTree(xy[ss]).query(xy[pp], k=1, p=np.inf)
            dmin = min(dmin, float(d.min()))
    checks = {
        "train_supervised ∩ pilot = ∅": int(P["pilot"][sampled].sum()),
        "train_supervised ∩ buffer = ∅": int(P["buffer"][sampled].sum()),
        "primary_pilot_in_pilot_tiles": int((~P["pilot"][prim]).sum()),
        "historical_pilot ∩ new_pilot = ∅ (voxels)": int(np.isin(np.concatenate([prim, sec]), hv).sum()),
        "historical_pilot ∩ new_pilot = ∅ (sample ids)": len(hid & {r["sample_id"] for r in rows}),
        "historical_cells ∩ new_pilot_cells = ∅": int(sum(int(P["cell_code"][v]) in hcells for v in np.concatenate([prim, sec]))),
        "new_pilot ∩ validation = ∅": va_hits,
        "new_pilot ∩ held_out = ∅": int(sum(r["scene"] in heldout for r in rows)),
        "secondary ∩ primary = ∅": int(np.isin(sec, prim).sum()),
        "sampler_max_index_within_pool": int(max_idx >= len(pool)),
    }
    return {"dataset": ds, "violations": checks, "passed": all(v == 0 for v in checks.values()),
            "sampler_replay": {"epochs": cfg["crossfit"]["epochs"], "draws": int(draws), "pool_size": int(len(pool)),
                               "distinct_supervised_voxels": int(used.sum()), "max_index": max_idx,
                               "generator": "torch.Generator(cpu).manual_seed(42*1000003+epoch) (trainer stream)"},
            "min_linf_distance_primary_to_supervised_m": dmin,
            "buffer_m": load_json(OUT / "stage06d/partitions" / ds / "partition_summary.json")["buffer_m"],
            "audited_components": {
                "dataset_indexing": "CachedSplit(train, pool=0.10) with select() restricted to the permitted region; "
                                    "pool_index == CrossFit pool (crossfit_isolation_audit.json)",
                "sampling_with_replacement": "sampler replayed for every epoch; all draws index the CrossFit pool",
                "training_patches": "none: E2 samples individual cached voxels (no spatial patches)",
                "candidate_targets_and_loss_masks": "targets/masks are computed only for sampled pool voxels",
                "normalization": "fitted on train minus pilot minus buffer (features only, no labels)",
                "class_weighting": "preprocess.py formula over permitted labelled voxels",
                "checkpoint_selection": "original validation split, 5 % budget mIoU (no pilot label)",
                "hyperparameters": "historical E2 configuration, not tuned"},
            "disclosed_exposures": {
                "frozen_backbone": "PointNet++ MSG was trained on the whole original training split, pilot tiles "
                                   "included: REFINEMENT-HEAD-OUT-OF-SAMPLE only",
                "label_free_context": "context features of voxels near the tile border use neighbouring geometry and "
                                      "frozen structural predictions (no labels); 5 m buffer >= 99.9 % k32 radius and "
                                      "the 2 m / 5 m column cells align with the 40 m tiles",
                "pilot_payload_features": "payloads use label-free context only"}}


# ============================================================================ S16 secondary yield / soft scores
def secondary_yield(rows, recs, p_cf, cost_usd):
    from src.ugl_net.llm_teacher.pilot_evaluation import teacher_arrays
    R = [recs.get(r["sample_id"], {"status": "MISSING", "decision": None}) for r in rows]
    well, ans, sw, score = teacher_arrays(R)
    gt = np.array([r["ground_truth"] for r in rows], dtype=object)
    yk = gt == np.array([r["top1"] for r in rows], dtype=object)
    ys = gt == np.array([r["top2"] for r in rows], dtype=object)
    g_ok = np.where(sw, ys, yk) & ans
    e_ok = np.where(np.asarray(p_cf) > 0.5, ys, yk)
    n = len(rows)
    tcew = int((g_ok & ~e_ok).sum())
    pairs = {}
    for r, a_ in zip(rows, ans):
        if a_:
            pairs[r["pair"]] = pairs.get(r["pair"], 0) + 1
    return {"n": n, "valid_yield": float(well.mean()), "non_abstention_yield": float(ans.mean()),
            "gt_correct_teacher_yield": float(g_ok.mean()), "teacher_correct_E2CF_wrong_yield": tcew / n if n else 0,
            "teacher_correct_E2CF_wrong": tcew, "cost_usd": cost_usd,
            "accepted_targets_per_usd": float(g_ok.sum() / cost_usd) if cost_usd else None,
            "complementary_targets_per_usd": float(tcew / cost_usd) if cost_usd else None,
            "keep_switch": {"KEEP": int((ans & ~sw).sum()), "SWITCH": int((ans & sw).sum())},
            "pairs_answered": pairs,
            "note": "secondary anchors lie in the E2-CrossFit TRAINING pool: E2-CrossFit is in-sample there"}


def soft_scores(rows, recs, p_cf):
    from src.ugl_net.llm_teacher.pilot_evaluation import teacher_arrays
    R = [recs.get(r["sample_id"], {"status": "MISSING", "decision": None}) for r in rows]
    well, ans, sw, score = teacher_arrays(R)
    gt = np.array([r["ground_truth"] for r in rows], dtype=object)
    yk = gt == np.array([r["top1"] for r in rows], dtype=object)
    ys = gt == np.array([r["top2"] for r in rows], dtype=object)
    p_cf = np.asarray(p_cf, float)
    e_ok = np.where(p_cf > 0.5, ys, yk)
    g_ok = np.where(sw, ys, yk)
    m = ans & np.isfinite(score)
    margin = np.array([r["margin"] for r in rows], float)

    def sp(x, y):
        from scipy.stats import spearmanr
        return float(spearmanr(x, y).correlation) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else None
    pairs = np.array([r["pair"] for r in rows], dtype=object)
    within = []
    for p in set(pairs[m].tolist()):
        v = score[m & (pairs == p)]
        if len(v) >= 3:
            within.append(float(np.std(v)))
    B = m & g_ok & ~e_ok
    A = m & g_ok & e_ok
    return {"n_scores": int(m.sum()), "distinct": int(len(np.unique(score[m]))), "std": float(np.std(score[m])) if m.any() else None,
            "mean_within_pair_std": float(np.mean(within)) if within else None,
            "spearman_vs_E2CF": sp(score[m], p_cf[m]), "spearman_vs_margin": sp(score[m], margin[m]),
            "mean_score_B": float(score[B].mean()) if B.any() else None, "std_score_B": float(score[B].std()) if B.any() else None,
            "mean_score_A": float(score[A].mean()) if A.any() else None, "std_score_A": float(score[A].std()) if A.any() else None,
            "note": "self-reported scores, not calibrated probabilities; feasibility diagnosis only"}


NON_LLM_ALTERNATIVE = {
    "name": "Class-pair-aware selective refinement (pair-conditioned SWITCH thresholds + pair-balanced sampling)",
    "mechanism": "E2 already decides KEEP/SWITCH almost perfectly on its own training anchors but its benefit is "
                 "concentrated in a few directed pairs and limited by Top-2 availability. A pair-conditioned head "
                 "(directed-pair embedding, pair-balanced batches) with per-pair thresholds chosen on validation "
                 "addresses the dominant confusions (Toronto Road<->Road_marking, Natural<->Building; Paris "
                 "Natural<->Barrier, Ground<->Natural) without any external teacher.",
    "evidence": "Stage 05B error diagnostics (pair-concentrated errors), Stage 06C pair analysis, Stage 06D "
                "E2-CrossFit vs E0 per-pair corrections",
    "status": "proposal only — not implemented or trained in Stage 06D"}


def e3_proposal(passing):
    return {"datasets": passing, "seeds": [42, 123, 2027],
            "runs": {"E3-B+": 3 * len(passing), "matched_non_LLM_control": 3 * len(passing)},
            "design": ["ground-truth supervised refinement (E2 loss)", "valid non-abstained teacher targets only",
                       "teacher decisions compatible with ground truth", "complementary-target prioritisation",
                       "balanced KEEP/SWITCH supervision", "matched non-LLM auxiliary targets (probability-only "
                       "control with identical counts)", "identical sample exposure and optimizer budget"],
            "baseline_note": "E3-B+ and its control must both use the E2-CrossFit sampler/partition or both the "
                             "historical one; historical E2 is not a matched baseline for a spatially restricted run",
            "authorized": False}
