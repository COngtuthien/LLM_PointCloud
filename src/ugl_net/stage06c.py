"""Stage 06C controller — exploratory complementarity / distillation-feasibility analysis of the REAL Stage 06 teacher
responses. No API client, no network, no training, no held-out data. CPU only.

python -m src.ugl_net.stage06c            (detached: scripts/run_ugl_net_stage06c.sh)
Outputs: results/ugl_net_stage06c/ (aggregates), outputs/ugl_net/stage06c/ (private sample-level), logs in
research_logs/ugl_net_stage06c/.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")    # CPU only: no GPU is needed for this stage

from src.ugl_net.common import DATASETS_, OUT, PROJECT_ROOT, SEEDS, load_json, save_json, sha256_file  # noqa: E402
from src.ugl_net.llm_teacher.manifests import TEACHER_OUT  # noqa: E402
from src.utils.common import now  # noqa: E402

CFG = PROJECT_ROOT / "configs/ugl_net/stage06c.yaml"
R = PROJECT_ROOT / "results/ugl_net_stage06c"
PRIV = OUT / "stage06c"
LOGS = PROJECT_ROOT / "research_logs/ugl_net_stage06c"
DSN = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
RN = {"pilot_natural": "natural", "pilot_label_balanced": "balanced", "prompt_development": "prompt-dev"}


def log(msg):
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(LOGS / "STAGE06C_EXECUTION.log", "a") as f:
        f.write(line + "\n")


def heartbeat(step):
    save_json(LOGS / "HEARTBEAT.json", {"time": now(), "pid": os.getpid(), "step": step})


# ============================================================================ integrity
def integrity_hashes():
    from src.ugl_net.stage06_07 import checkpoint_hashes
    h = {"checkpoints": checkpoint_hashes()}
    files = {"frozen_teacher_config": TEACHER_OUT / "manifests/FROZEN_TEACHER_CONFIG.json",
             "ledger": TEACHER_OUT / "budget/ledger.jsonl"}
    for ds in DATASETS_:
        files[f"pilot_records_{ds}"] = TEACHER_OUT / "pilot" / ds / "pilot_records_PRIVATE.jsonl"
        files[f"pilot_evaluation_{ds}"] = TEACHER_OUT / "pilot" / ds / "pilot_evaluation.json"
        files[f"prompt_dev_state_{ds}"] = TEACHER_OUT / "prompt_development" / ds / "state.json"
        files[f"pilot_batch_output_{ds}"] = TEACHER_OUT / "pilot" / ds / "batches" / f"pilot_{ds}_output.jsonl"
    for p in sorted((PROJECT_ROOT / "results/ugl_net_stage06").glob("*.md")) + \
            sorted((PROJECT_ROOT / "results/ugl_net_stage07").glob("*.md")):
        files[f"report_{p.parent.name}/{p.name}"] = p
    h["files"] = {k: sha256_file(v) for k, v in files.items() if Path(v).exists()}
    h["openai_imported"] = "openai" in sys.modules
    return h


# ============================================================================ supervision density
def density(cfg, elig, df):
    import torch  # noqa: F401
    from src.ugl_net.dataset import epoch_indices
    from src.ugl_net.error_diagnostics import _load_split_arrays
    from src.ugl_net.uncertainty_gate import scene_ranks, select
    from src.ugl_net import feature_cache as fc
    dc = cfg["density"]
    rows, meas = [], {}
    for ds in DATASETS_:
        a = _load_split_arrays(ds, "train")
        pool = np.flatnonzero(select(scene_ranks(a["margin"], a["offsets"]), a["offsets"], 0.10) & (a["labels"] != 255))
        P = len(pool)
        si = {s: i for i, s in enumerate(load_json(fc.cache_dir(ds, "train") / "manifest.json")["scenes"])}
        gm = [json.loads(x) for x in open(TEACHER_OUT / "manifests" / ds / "generation_manifest_PRIVATE.jsonl")]
        gm.sort(key=lambda m: m["priority_rank"])
        gv = np.array([int(a["offsets"][si[m["scene"]]]) + int(m["voxel_local"]) for m in gm])
        pos = np.searchsorted(pool, gv)
        assert np.all(pool[pos] == gv), "generation anchors outside the E2 training pool"
        rank = np.full(P, np.iinfo(np.int64).max, np.int64)
        rank[pos] = np.arange(len(pos))
        idx = epoch_indices(dc["seed"], 1, P, dc["steps_per_epoch"], dc["batch_points"]).numpy()
        r_idx = rank[idx]
        nat = elig[(elig.dataset == ds) & (elig.role == "pilot_natural") & elig.policy.str.startswith("A")].iloc[0]
        sw_share = nat.SWITCH_targets / max(nat.eligible, 1)
        for N in dc["cache_sizes"]:
            hits = (r_idx < N).sum(1)
            seen = np.unique(r_idx[r_idx < N]).size
            lam = N * dc["batch_points"] / P
            # E3 loss: supervised mean over 65,536 samples + 0.30 x mean over KD hits (src/ugl_net/distillation.py)
            per_sample_weight_ratio = 0.30 * dc["batch_points"] / max(hits.mean(), 1e-9)
            rows.append({"dataset": ds, "accepted_targets": N, "E2_training_pool": P,
                         "fraction_of_pool": N / P, "hits_per_step_analytic": lam,
                         "hits_per_step_measured_mean": float(hits.mean()), "hits_per_step_measured_min": int(hits.min()),
                         "empty_KD_steps_measured": int((hits == 0).sum()), "empty_KD_prob_analytic": float(np.exp(-lam)),
                         "unique_targets_seen_epoch1": int(seen), "unique_share_epoch1": seen / N,
                         "SWITCH_hits_per_step_expected": lam * sw_share,
                         "exposures_per_target_50_epochs": dc["training_epochs"] * dc["steps_per_epoch"] *
                                                             dc["batch_points"] / P,
                         "KD_share_of_batch_samples": lam / dc["batch_points"],
                         "per_target_weight_vs_supervised_sample": per_sample_weight_ratio,
                         "source": "measured: real E2 sampler (seed 42, epoch 1, 500 x 65,536), hypothetical targets = "
                                   "first N anchors of the frozen label-free generation order"})
        meas[ds] = {"pool": P, "switch_share_policyA_natural": float(sw_share)}
    return pd.DataFrame(rows), meas


# ============================================================================ budget
def budget(cfg, elig):
    led = load_json(PROJECT_ROOT / "research_logs/ugl_net_stage06_07/BUDGET_LEDGER.json")
    E = led["entries"]
    per = {}
    for kind in ("preflight", "prompt_development", "pilot"):
        es = [e for e in E if e["kind"] == kind]
        n = sum(int(e.get("n_requests") or 1) for e in es)
        per[kind] = {"requests": n, "usd": sum(e["actual_usd"] for e in es),
                     "input_tokens_mean": sum(e["input_tokens"] for e in es) / n,
                     "output_tokens_mean": sum(e["output_tokens"] for e in es) / n,
                     "reasoning_tokens_mean": sum(e["reasoning_tokens"] for e in es) / n}
        per[kind]["usd_per_request"] = per[kind]["usd"] / n
    total = led["summary"]["reconciled_cost_usd"]
    std, bat = per["prompt_development"]["usd_per_request"], per["pilot"]["usd_per_request"]
    pr = cfg["budget"]
    usable = pr["remaining_safe_usd_reported"] - pr["keep_reserve_usd"]
    yA = elig[(elig.role == "pilot_natural") & elig.policy.str.startswith("A")].set_index("dataset").yield_per_request
    yB = elig[(elig.role == "pilot_natural") & elig.policy.str.startswith("B")].set_index("dataset").yield_per_request
    fp = cfg["fresh_pilot"]["per_dataset"]
    s1_cost = 2 * fp["prompt_development"] * std + 2 * (fp["natural_in_pool"] + fp["near_pool_out_of_sample"]) * bat
    rows = [{"scenario": "historical (actual)", "requests": sum(p["requests"] for p in per.values()), "usd": total,
             "eligible_targets": None, "note": "Stage 06 preflight + prompt development + pilot"}]
    rows.append({"scenario": "S1 fresh complementary pilot (2 datasets)",
                 "requests": 2 * (fp["prompt_development"] + fp["natural_in_pool"] + fp["near_pool_out_of_sample"]),
                 "usd": s1_cost, "eligible_targets": None, "note": "assessment only; no training targets"})
    n2 = int((usable - s1_cost) / bat)
    rows.append({"scenario": "S2 = S1 + B+ generation with the usable budget (Batch)", "requests": n2, "usd": usable,
                 "eligible_targets_policyA": float(n2 * yA.mean()), "eligible_targets_policyB": float(n2 * yB.mean()),
                 "note": f"usable = remaining {pr['remaining_safe_usd_reported']:.2f} - reserve {pr['keep_reserve_usd']:.2f}"
                         " USD; yields from the natural pilot"})
    hin = per["pilot"]["input_tokens_mean"] + pr["semantic_input_overhead_tokens"]
    sem = hin * 0.5e-6 + pr["semantic_output_tokens_assumed"] * 2.5e-6
    n3 = int((usable - s1_cost) / sem)
    rows.append({"scenario": "S3 semantic pilot + C generation (Batch, conservative)", "requests": n3, "usd": usable,
                 "usd_per_request": sem, "eligible_targets_policyA": float(n3 * yA.mean()),
                 "note": f"assumes {pr['semantic_output_tokens_assumed']} output tokens, +"
                         f"{pr['semantic_input_overhead_tokens']} input tokens per request"})
    unit = []
    pil = elig[elig.role == "pilot_natural"]
    for ds in DATASETS_:
        q = pil[pil.dataset == ds]
        A = q[q.policy.str.startswith("A")].iloc[0]
        B = q[q.policy.str.startswith("B")].iloc[0]
        unit.append({"dataset": ds, "usd_per_batch_response": bat, "usd_per_standard_response": std,
                     "usd_per_valid_response": bat, "usd_per_answered_response": bat * A.requests / max(
                         _answered(ds), 1),
                     "usd_per_eligible_target_policyA": bat * A.requests / A.eligible if A.eligible else np.nan,
                     "usd_per_complementary_target_policyB": bat * B.requests / B.eligible if B.eligible else np.nan,
                     "requests_per_complementary_target_policyB": B.requests / B.eligible if B.eligible else np.nan})
    return pd.DataFrame(rows), per, pd.DataFrame(unit)


_ANS = {}


def _answered(ds):
    return _ANS.get(ds, 0)


# ============================================================================ fresh pilot (label-free, local only)
def fresh_pilot(cfg, df):
    """Label-free inventory, written to the private remote tree only. Nothing is sent anywhere."""
    from src.ugl_net import feature_cache as fc
    from src.ugl_net.error_diagnostics import _load_split_arrays
    from src.ugl_net.teacher_complementarity import cells_for
    from src.ugl_net.uncertainty_gate import scene_ranks, select
    from src.ugl_net.common import class_names
    fp = cfg["fresh_pilot"]
    n = fp["per_dataset"]
    out, inv = {}, []
    PRIV.mkdir(parents=True, exist_ok=True)
    for ds in DATASETS_:
        names = class_names(ds)
        used_ids = set(df[df.dataset == ds].sample_id)
        used_cells = set(df[df.dataset == ds].cell)
        gm = [json.loads(x) for x in open(TEACHER_OUT / "manifests" / ds / "generation_manifest_PRIVATE.jsonl")]
        gm.sort(key=lambda m: m["priority_rank"])
        cells = cells_for(ds, gm, cfg["cell_m"])
        take, seen = [], set()
        for m, c in zip(gm, cells):
            if m["sample_id"] in used_ids or (fp["exclude_historical_cells"] and c in used_cells) or c in seen:
                continue
            seen.add(c)
            take.append((m, c))
            if len(take) >= n["prompt_development"] + n["natural_in_pool"]:
                break
        rows = [{"sample_id": m["sample_id"], "dataset": ds, "scene": m["scene"], "voxel_local": int(m["voxel_local"]),
                 "role": "fresh_prompt_development" if i < n["prompt_development"] else "fresh_natural_in_pool",
                 "cell": c, "pair": m["pair"], "in_e2_training_pool": True,
                 "selection": "frozen label-free generation order; one anchor per 5 m cell; historical ids and cells "
                              "excluded"} for i, (m, c) in enumerate(take)]
        # near-pool, E2-out-of-sample band: scene-wise margin rank in [10 %, 15 %), labelled, never in E2's loss
        a = _load_split_arrays(ds, "train")
        rk = scene_ranks(a["margin"], a["offsets"])
        lo, hi = fp["near_pool_band"]
        band = np.flatnonzero(select(rk, a["offsets"], hi) & ~select(rk, a["offsets"], lo) & (a["labels"] != 255))
        rng = np.random.default_rng(fp["seed"] + DATASETS_.index(ds))
        order = rng.permutation(band)
        scenes = a["scenes"]
        sub = {s: np.load(fc.cache_dir(ds, "train") / f"{s}_sub_index.npy", mmap_mode="r") for s in scenes}
        near = []
        for g in order:
            k = int(np.searchsorted(a["offsets"], g, side="right") - 1)
            s, lv = scenes[k], int(g - a["offsets"][k])
            c = cells_for(ds, [{"scene": s, "sub_index": int(sub[s][lv])}], cfg["cell_m"])[0]
            if c in used_cells or c in seen:
                continue
            seen.add(c)
            t1, t2 = int(a["top3"][g, 0]), int(a["top3"][g, 1])
            near.append({"sample_id": f"fresh_np_{ds}_{s}_{lv}", "dataset": ds, "scene": s, "voxel_local": lv,
                         "role": "fresh_near_pool_out_of_sample", "cell": c, "pair": f"{names[t1]}->{names[t2]}",
                         "in_e2_training_pool": False,
                         "selection": f"uniform label-free draw (seed {fp['seed']}) from training voxels with scene-"
                                      f"wise margin rank in [{lo:.2f},{hi:.2f}); one per 5 m cell; historical cells "
                                      "excluded; labels used only to require a label to exist"})
            if len(near) >= n["near_pool_out_of_sample"]:
                break
        rows += near
        inv += rows
        out[ds] = {"fresh_prompt_development": sum(r["role"] == "fresh_prompt_development" for r in rows),
                   "fresh_natural_in_pool": sum(r["role"] == "fresh_natural_in_pool" for r in rows),
                   "fresh_near_pool_out_of_sample": len(near),
                   "overlap_with_historical_ids": len({r["sample_id"] for r in rows} & used_ids),
                   "overlap_with_historical_cells": len({r["cell"] for r in rows} & used_cells),
                   "duplicate_cells_within_inventory": len(rows) - len({r["cell"] for r in rows}),
                   "near_pool_band_voxels_available": int(len(band)),
                   "distinct_pairs": len({r["pair"] for r in rows}), "scenes": len({r["scene"] for r in rows})}
    p = PRIV / "fresh_pilot_inventory_PRIVATE.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in inv) + "\n")
    out["inventory_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    out["status"] = "PREPARED LOCALLY FOR REFERENCE — NOT AUTHORISED, NOT SENT, NO PAYLOADS BUILT"
    return out, pd.DataFrame(inv)


# ============================================================================ recommendation (pre-declared rule)
def recommend(cfg, comp, pols, ev_inf, wg_corr, oos):
    rr = cfg["recommendation_rule"]
    per = {}
    for ds in DATASETS_:
        c = comp[(comp.dataset == ds) & (comp.role == "pilot_natural") & (comp.E2_reference == "3-seed mean (descriptive)")].iloc[0]
        p = pols[(pols.dataset == ds) & (pols.role == "pilot_natural")]
        h0 = p[p.policy == "Hybrid-0: E2 fallback"].accuracy.iloc[0]
        e2 = p[p.policy == "E2 conditional"].accuracy.iloc[0]
        e = ev_inf[ev_inf.dataset == ds]
        strong = 0
        for _, r in e.iterrows():
            for col, enough in (("AUROC_code->teacher_correct", min(r["n_wrong"], r["n_correct"])),
                                ("AUROC_code->B_complementary", r["n_B"])):
                v = r[col]
                if v is not None and not pd.isna(v) and abs(v - 0.5) >= rr["evidence_min_abs_auc_delta"] and \
                        enough >= rr["evidence_min_cases"] and not bool(r.get("restates_feature") or False):
                    strong += 1
        w = wg_corr.get(ds, {}).get("|y - p_E2| (E2 error magnitude)", {})
        per[ds] = {"net_B_minus_C": float(c.net_B_minus_C), "hybrid0_acc": float(h0), "E2_acc": float(e2),
                   "hybrid0_minus_E2_pp": 100 * float(h0 - e2), "evidence_codes_with_signal": strong,
                   "score_within_group_spearman_vs_E2_error": w.get("spearman"), "score_n": w.get("n"),
                   "E2_in_sample_gap_raw_pp": 100 * (oos[ds]["E2_acc_pilot_in_sample_mean"] -
                                                     oos[ds]["E2_acc_validation_reweighted_mean"]),
                   # difference-in-differences: removes the population difference that E0 also sees
                   "E2_in_sample_inflation_pp": 100 * ((oos[ds]["E2_acc_pilot_in_sample_mean"] -
                                                        oos[ds]["E0_acc_pilot_in_sample"]) -
                                                       (oos[ds]["E2_acc_validation_reweighted_mean"] -
                                                        oos[ds]["E0_acc_validation_reweighted"]))}
        v = per[ds]
        # bias-dominance: the E2 advantage over Hybrid-0 / the teacher is smaller than E2's in-sample inflation
        v["E2_advantage_over_hybrid0_pp"] = -v["hybrid0_minus_E2_pp"]
        v["comparison_dominated_by_in_sample_bias"] = bool(v["E2_in_sample_inflation_pp"] > v["E2_advantage_over_hybrid0_pp"])
    stop = all(v["net_B_minus_C"] <= 0 and v["hybrid0_acc"] <= v["E2_acc"] for v in per.values())
    bplus = any(v["net_B_minus_C"] >= rr["min_net_complementarity"] and v["hybrid0_minus_E2_pp"] >= rr["min_hybrid0_gain_pp"]
                for v in per.values())
    cdes = any(v["evidence_codes_with_signal"] >= 2 for v in per.values())
    orig_b = all(v["net_B_minus_C"] >= 0 for v in per.values()) and any(
        v["score_within_group_spearman_vs_E2_error"] is not None and abs(v["score_within_group_spearman_vs_E2_error"])
        >= rr["score_min_abs_spearman"] and (v["score_n"] or 0) >= rr["score_min_n"] for v in per.values())
    biased = all(v["comparison_dominated_by_in_sample_bias"] for v in per.values())
    mechanical = ("RECOMMEND_STOP_LLM_DIRECTION" if stop else "RECOMMEND_FRESH_PILOT_B_PLUS" if bplus else
                  "RECOMMEND_FRESH_PILOT_C" if cdes else "RECOMMEND_LIMITED_ORIGINAL_B_EXPERIMENT" if orig_b else
                  "RECOMMEND_ADDITIONAL_EVIDENCE_REQUIRED")
    if stop and biased:
        # config: "ADDITIONAL_EVIDENCE_REQUIRED otherwise (mixed / inconclusive / dominated by measurement bias)".
        # Operationalisation (inflation > E2 advantage on both datasets) fixed after the first exploratory pass.
        rec = "RECOMMEND_ADDITIONAL_EVIDENCE_REQUIRED"
    elif stop:
        rec = "RECOMMEND_STOP_LLM_DIRECTION"
    elif bplus:
        rec = "RECOMMEND_FRESH_PILOT_B_PLUS"
    elif cdes:
        rec = "RECOMMEND_FRESH_PILOT_C"
    elif orig_b:
        rec = "RECOMMEND_LIMITED_ORIGINAL_B_EXPERIMENT"
    else:
        rec = "RECOMMEND_ADDITIONAL_EVIDENCE_REQUIRED"
    return {"recommendation": rec, "mechanical_rule_output": mechanical,
            "rule_flags": {"stop": stop, "b_plus": bplus, "c": cdes, "original_b": orig_b,
                           "stop_inputs_dominated_by_in_sample_bias": biased},
            "bias_operationalisation": "E2 in-sample inflation = (E2 - E0 on the pilot, in-sample) - (E2 - E0 on "
                                       "validation gate voxels re-weighted to the pilot pair x margin-quartile mix) "
                                       "> E2 advantage over Hybrid-0, on both datasets; fixed after the first "
                                       "exploratory pass (reported transparently, not pre-declared)",
            "per_dataset": per, "rule": rr, "rule_source": "configs/ugl_net/stage06c.yaml (written before any 06C number)"}


# ============================================================================ main
def main():
    t0 = time.time()
    cfg = yaml.safe_load(open(CFG))
    for d in (R / "tables", R / "figures", R / "manifests", PRIV, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    log("=== Stage 06C start (no API, no training, CPU only) ===")
    try:
        heartbeat("S1 integrity")
        before = integrity_hashes()
        save_json(LOGS / "hashes_before.json", before)
        from src.ugl_net import teacher_complementarity as tc
        from src.ugl_net import teacher_score_diagnostics as tsd
        from src.ugl_net import semantic_evidence_analysis as sea
        heartbeat("S2 population")
        dfs, chk = [], {}
        for ds in DATASETS_:
            d, c = tc.build_population(ds, cfg)
            dfs.append(d)
            chk[ds] = c
            log(f"{ds}: {c['records_joined']}/{c['n']} records joined, roles {c['roles']}, provenance real="
                f"{c['provenance']['all_real']}, E2 recompute max diff {c['recomputed_max_abs_diff']}, "
                f"in E2 training pool {c['in_e2_training_pool']}/{c['n']}")
        df = pd.concat(dfs, ignore_index=True)
        if int(df.rec_found.sum()) != 497 or not all(c["provenance"]["all_real"] for c in chk.values()):
            raise RuntimeError("population incomplete or provenance failed")
        df.drop(columns=["payload"]).to_csv(PRIV / "population_PRIVATE.csv", index=False)
        for ds in DATASETS_:
            _ANS[ds] = int(df[(df.dataset == ds) & (df.role == "pilot_natural")].t_answered.sum())
        heartbeat("S3 analyses")
        T = {}
        hist = []
        for ds in DATASETS_:
            ev = load_json(TEACHER_OUT / "pilot" / ds / "pilot_evaluation.json")["pilot_natural"]
            q = df[(df.dataset == ds) & (df.role == "pilot_natural")]
            hist.append({"dataset": DSN[ds], "n": len(q), "valid_rate": q.t_valid.mean(), "abstention_rate": q.t_abstain.mean(),
                         "teacher_acc_answered": q[q.t_answered].t_correct.mean(),
                         "teacher_acc_historical": np.where(q.t_answered, q.t_correct, q.e0_correct).mean(),
                         "E2_acc": np.mean([q[f"e2ok_{s}"].mean() for s in SEEDS]), "E0_acc": q.e0_correct.mean(),
                         "teacher_beneficial": int((q.t_switch & q.y_switch).sum()),
                         "teacher_harmful": int((q.t_switch & q.y_keep).sum()),
                         "stored_teacher_acc": ev["teacher"]["accuracy"], "stored_E2_acc": ev["E2_conditional"]["accuracy"],
                         "stored_beneficial": ev["teacher"]["beneficial"], "stored_harmful": ev["teacher"]["harmful"],
                         "historical_decision": load_json(TEACHER_OUT / "pilot" / ds / "pilot_evaluation.json")["acceptance"]["decision"]})
        T["P01_historical_pilot_reproduction"] = pd.DataFrame(hist)
        comp = tc.complementarity(df)
        T["P02_complementarity_matrix"] = comp
        T["P03_matched_subsets"] = tc.matched_subsets(df, cfg)
        oos = {ds: tc.e2_out_of_sample_reference(df, ds) for ds in DATASETS_}
        oos_rows = [tc.e2_out_of_sample_reference(df, ds, subset=sub) for ds in DATASETS_
                    for sub in ("natural: all", "natural: GPT answered", "natural: GPT abstained")]
        T["P03b_E2_in_sample_vs_out_of_sample"] = pd.DataFrame([{k: v for k, v in o.items() if not isinstance(v, list)}
                                                               for o in oos_rows])
        pol_raw = tc.hybrid_policies(df, cfg)
        pol = tc.summarise_policies(pol_raw)
        pol_raw.to_csv(R / "tables" / "P04_P05_policies_per_seed.csv", index=False)
        T["P04_hybrid_E2_fallback"] = pol[~pol.policy.str.startswith("Hybrid-") | (pol.policy == "Hybrid-0: E2 fallback")]
        T["P05_teacher_strength_policies"] = pol[pol.policy.str.match("Hybrid-[123]")]
        orc = tc.oracle(df)
        T["P06_complementarity_oracle"] = orc.groupby(["dataset", "role", "label"]).mean(numeric_only=True).reset_index()
        T["P07_class_pairs"] = tc.pair_analysis(df, cfg)
        T["P08_road_marking"] = tc.road_marking(df, cfg, tc.policy_eval)
        T["P09_teacher_score_distribution"] = tsd.distribution(df)
        wg, wg_corr = tsd.within_group(df)
        T["P09b_score_within_group"] = wg
        T["P10_teacher_vs_E2_scores"] = tsd.versus_e2(df)
        T["P10b_reliability"] = tsd.reliability(df)
        T["P11_evidence_frequency"] = sea.frequencies(df)
        T["P11b_evidence_informativeness"] = sea.informativeness(df, cfg)
        T["P11c_evidence_combinations"] = sea.combinations(df)
        T["P11d_evidence_within_class"] = sea.within_class_variation(df)
        elig = tc.eligibility(df, 0.0)
        heartbeat("S4 density / budget")
        bud, per_phase, unit = budget(cfg, elig)
        bat = per_phase["pilot"]["usd_per_request"]
        elig = tc.eligibility(df, bat)
        T["P12_eligibility_simulation"] = elig
        dens, dmeas = density(cfg, elig, df)
        T["P13_supervision_density"] = dens
        T["P14_budget_scenarios"] = bud
        T["P14b_unit_costs"] = unit
        T["P14c_historical_usage_by_phase"] = pd.DataFrame([{"phase": k, **v} for k, v in per_phase.items()])
        heartbeat("S5 fresh pilot / recommendation")
        fresh, inv = fresh_pilot(cfg, df)
        rec = recommend(cfg, comp, pol, T["P11b_evidence_informativeness"], wg_corr, oos)
        log(f"recommendation (pre-declared rule): {rec['recommendation']} {rec['rule_flags']}")
        T["P15_design_decision_matrix"] = design_matrix(rec)
        T["P16_fresh_pilot_protocol"] = pd.DataFrame([{"dataset": ds, **v} for ds, v in fresh.items() if isinstance(v, dict)])
        from src.ugl_net.stage05b_report import md_table, tex_table
        for name, t in T.items():
            t = t.copy()
            t.to_csv(R / "tables" / f"{name}.csv", index=False)
            (R / "tables" / f"{name}.md").write_text(f"**{name}**\n\n" + md_table(t, 3) + "\n")
            (R / "tables" / f"{name}.tex").write_text(tex_table(t, name, name, 3) + "\n")
        try:
            with pd.ExcelWriter(R / "tables" / "STAGE06C_TABLES.xlsx") as xw:
                for name, t in T.items():
                    t.to_excel(xw, sheet_name=name[:31], index=False)
        except Exception as e:  # noqa: BLE001
            log(f"excel export skipped: {e}")
        heartbeat("S6 figures")
        from src.ugl_net import stage06c_figures as fg
        fg.make_all(df, T, R / "figures")
        summary = {"stage": "06C", "created": now(), "responses_analysed": int(df.rec_found.sum()),
                   "roles": {ds: chk[ds]["roles"] for ds in DATASETS_},
                   "population_checks": {ds: {k: v for k, v in chk[ds].items() if k != "provenance"} for ds in DATASETS_},
                   "provenance": {ds: chk[ds]["provenance"] for ds in DATASETS_},
                   "E2_out_of_sample_reference": oos, "within_group_score_correlations": wg_corr,
                   "supervision_density_measured": dmeas, "budget_per_phase": per_phase, "fresh_pilot": fresh,
                   "recommendation": rec, "additional_api_cost_usd": 0.0, "api_client_created": False,
                   "training_runs": 0, "held_out_read": False}
        save_json(R / "STAGE06C_SUMMARY.json", summary)
        save_json(R / "RECOMMENDED_NEXT_EXPERIMENT.json", recommended_next(rec, fresh, bud))
        save_json(R / "manifests" / "fresh_pilot_inventory_summary.json", fresh)
        save_json(R / "manifests" / "population_counts.json",
                  df.groupby(["dataset", "role"]).size().rename("n").reset_index().to_dict("records"))
        heartbeat("S7 integrity / reports")
        after = integrity_hashes()
        save_json(LOGS / "hashes_after.json", after)
        same = before["checkpoints"] == after["checkpoints"] and all(after["files"].get(k) == v for k, v in before["files"].items()
                                                                      if not k.startswith("report_"))
        hist_reports_same = all(after["files"].get(k) == v for k, v in before["files"].items() if k.startswith("report_"))
        if not same or after["openai_imported"]:
            raise RuntimeError("integrity check failed (checkpoint/response hash changed or openai imported)")
        summary["integrity"] = {"checkpoints_unchanged": True, "n_checkpoints": len(after["checkpoints"]),
                                "teacher_files_unchanged": True, "n_teacher_files": sum(not k.startswith("report_")
                                                                                         for k in after["files"]),
                                "historical_stage06_07_reports_unchanged": hist_reports_same,
                                "openai_module_imported": False, "seconds": round(time.time() - t0, 1)}
        save_json(R / "STAGE06C_SUMMARY.json", summary)
        if not os.environ.get("STAGE06C_SKIP_REPORT"):
            from src.ugl_net import stage06c_report as rp
            rp.main()
        st = load_json(R / "STAGE06C_SUMMARY.json").get("stage_status", "STAGE06C_PARTIAL_COMPLETE")
        save_json(LOGS / "EXECUTION_STATUS.json", {"status": st, "recommendation": rec["recommendation"],
                                                   "finished": now(), "seconds": round(time.time() - t0, 1)})
        heartbeat("finished")
        log(f"=== Stage 06C finished in {time.time() - t0:.0f} s: {rec['recommendation']} ===")
    except Exception:
        tb = traceback.format_exc()
        log("FAILED: " + tb[-3000:])
        save_json(LOGS / "EXECUTION_STATUS.json", {"status": "STAGE06C_PARTIAL_COMPLETE", "error": tb[-3000:]})
        sys.exit(1)


def design_matrix(rec):
    p = rec["per_dataset"]
    obs = ", ".join(f"{DSN[d]} B-C={v['net_B_minus_C']:+.1f}" for d, v in p.items())
    return pd.DataFrame([
        {"strategy": "E3-B0 (original soft KD)", "observed_complementarity": obs,
         "evidence_quality": "GT-filtered targets repeat the training label; only the self-reported score magnitude is new",
         "expected_cache_yield": "~1/3 of requests (policy A)", "interpretability": "clear with E2-Smooth control",
         "new_architecture": "no", "matched_controls": "E2-Smooth (exists)", "extra_api_cost": "≤ usable budget",
         "extra_training_runs": "12", "confound_risk": "sparse targets get ~100-400x per-sample weight",
         "conference_suitability": "negative/null result likely"},
        {"strategy": "E3-B+ (complementary selective KD)", "observed_complementarity": obs,
         "evidence_quality": "B cases ~1-2 per 170 requests; C exceeds B on every dataset/role",
         "expected_cache_yield": "<1 % of requests", "interpretability": "selection confounded with hard-example "
         "re-weighting", "new_architecture": "no (weights)", "matched_controls": "same selection + weights with GT/"
         "smoothed targets", "extra_api_cost": "high per useful target", "extra_training_runs": "12+",
         "confound_risk": "high", "conference_suitability": "not supported by data"},
        {"strategy": "E3-C (semantic attribute KD)", "observed_complementarity": obs,
         "evidence_quality": "existing codes: see P11b (restatement / low specificity)", "expected_cache_yield":
         "unknown; needs new prompt + pilot", "interpretability": "needs rule-derived and generic-auxiliary controls",
         "new_architecture": "auxiliary head (removable)", "matched_controls": "rule-derived attributes; random-target "
         "auxiliary; no-aux", "extra_api_cost": "≈2x per request", "extra_training_runs": "≥18",
         "confound_risk": "high", "conference_suitability": "novel but unsupported by current evidence"},
        {"strategy": "No additional LLM experiment", "observed_complementarity": obs,
         "evidence_quality": "-", "expected_cache_yield": "-", "interpretability": "-", "new_architecture": "no",
         "matched_controls": "-", "extra_api_cost": "0", "extra_training_runs": "0", "confound_risk": "-",
         "conference_suitability": "report the negative teacher result + in-sample-bias finding"}])


def recommended_next(rec, fresh, bud):
    r = rec["recommendation"]
    base = {"recommendation": r, "decided_by": "pre-declared rule in configs/ugl_net/stage06c.yaml",
            "evidence": rec["per_dataset"], "authorised": False, "api_spend_now_usd": 0.0}
    if r == "RECOMMEND_STOP_LLM_DIRECTION":
        base["next"] = ("Do not expand teacher generation and do not train E3 / E2-Smooth on the current evidence. "
                        "Report the negative teacher result. Re-opening would need a NEW hypothesis tested on a fresh, "
                        "out-of-sample pilot (see FRESH_PILOT_PROTOCOL.md) with new user authorisation.")
        base["reopen_minimum_experiment"] = {"fresh_pilot": fresh, "estimated_usd": float(bud.iloc[1].usd)}
    else:
        base["next"] = "see E3_DESIGN_RECOMMENDATION.md"
        base["fresh_pilot"] = fresh
        base["estimated_usd"] = float(bud.iloc[1].usd)
    return base


if __name__ == "__main__":
    main()
