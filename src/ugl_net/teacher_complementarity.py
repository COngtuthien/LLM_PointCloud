"""Stage 06C — teacher / E2 complementarity on the 497 REAL Stage 06 GPT-6.1 Terra responses (exploratory, post hoc).

No API client is created or imported here. Only files under outputs/ugl_net/llm_teacher_openai (real run) are read;
the synthetic mock tree (outputs/ugl_net/smoke/stage06_mock) is rejected by the provenance check.

Binary anchor task: KEEP (Top-1) vs SWITCH (Top-2). Predicted class: SWITCH -> Top-2, KEEP -> Top-1. A prediction is
correct iff it equals the ground truth (if the ground truth is outside the Top-2, every method is wrong).
E2 decision ("conditional"): p_E2 > 0.5 on the anchor (seeds 42, 123, 2027). "Gated": additionally inside the
train-split 5 % gate. E0: Top-1. Teacher: VALID response (KEEP/SWITCH); ABSTAIN = no decision.
IMPORTANT: pilot anchors are training-split voxels inside E2's own 10 % training pool -> E2 (and the backbone) are
evaluated in-sample here, the teacher is not. `e2_out_of_sample_reference` quantifies this on validation voxels.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.ugl_net.common import OUT, PROJECT_ROOT, SEEDS, SMOKE_DIR, class_names, load_json
from src.ugl_net.llm_teacher.manifests import TEACHER_OUT, e2_anchor_scores, load_stage05b

ROLES = ("pilot_natural", "pilot_label_balanced", "prompt_development")
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
REAL_BATCH_RE = re.compile(r"^batch_[0-9a-f]{32}$")
REAL_RESP_RE = re.compile(r"^resp_[0-9a-f]{20,}$")


# ============================================================================ provenance + population
def provenance(ds, root: Path = TEACHER_OUT) -> dict:
    """Real-response provenance: real root (not the smoke tree), real provider ids in batch states / ledger."""
    root = Path(root).resolve()
    if str(root).startswith(str(Path(SMOKE_DIR).resolve())):
        raise ValueError("synthetic (smoke) teacher tree refused")
    bs = load_json(root / "pilot" / ds / "batches" / f"pilot_{ds}.json")
    ev = [json.loads(x) for x in open(root / "budget/ledger.jsonl") if x.strip()]
    dev_ids = {e["entry_id"]: e.get("provider_ids", []) for e in ev if e["event"] == "submitted"
               and e["entry_id"].startswith(f"dev_{ds}_")}
    recs = [json.loads(x) for x in open(root / "pilot" / ds / "pilot_records_PRIVATE.jsonl")]
    out = {"root": str(root), "pilot_batch_id_real": bool(REAL_BATCH_RE.match(bs["batch_id"] or "")),
           "pilot_provider_status": bs.get("provider_status"),
           "pilot_records": len(recs), "pilot_request_ids_uuid": sum(bool(UUID_RE.match(str(r.get("provider_request_id"))))
                                                                     for r in recs),
           "dev_ledger_entries": len(dev_ids),
           "dev_response_ids_real": sum(all(REAL_RESP_RE.match(i) for i in v) and len(v) > 0 for v in dev_ids.values())}
    out["all_real"] = (out["pilot_batch_id_real"] and out["pilot_request_ids_uuid"] == len(recs)
                       and out["dev_response_ids_real"] == out["dev_ledger_entries"])
    return out


def dev_records(ds, root: Path = TEACHER_OUT) -> dict:
    """sample_id -> final prompt-development record (latest iteration tag)."""
    st = load_json(Path(root) / "prompt_development" / ds / "state.json", {"done": {}})
    out = {}
    for k, rec in sorted(st["done"].items()):
        _, _, tag, sid = k.split("_", 3)
        if sid not in out or tag > out[sid][0]:
            out[sid] = (tag, rec)
    return {s: r for s, (t, r) in out.items()}


def cells_for(ds, rows, cell_m=5.0):
    """(scene, cell_x, cell_y) exactly as Stage 05B: floor(sub_xyz[:, :2] / cell_m)."""
    out = []
    cache = {}
    for m in rows:
        s = m["scene"]
        if s not in cache:
            cache[s] = np.load(PROJECT_ROOT / "datasets/processed" / ds / s / "sub_xyz.npy", mmap_mode="r")
        xy = np.asarray(cache[s][int(m["sub_index"])], np.float64)[:2]
        c = np.floor(xy / cell_m).astype(np.int64)
        out.append(f"{s}:{int(c[0])}:{int(c[1])}")
    return out


def training_pool_membership(ds, rows):
    """True if the anchor is inside E2's training pool (scene-wise 10 % lowest margin, labelled)."""
    from src.ugl_net.error_diagnostics import _load_split_arrays
    from src.ugl_net.uncertainty_gate import scene_ranks, select
    from src.ugl_net import feature_cache as fc
    a = _load_split_arrays(ds, "train")
    pool = select(scene_ranks(a["margin"], a["offsets"]), a["offsets"], 0.10) & (a["labels"] != 255)
    si = {s: i for i, s in enumerate(load_json(fc.cache_dir(ds, "train") / "manifest.json")["scenes"])}
    gv = np.array([int(a["offsets"][si[m["scene"]]]) + int(m["voxel_local"]) for m in rows])
    return pool[gv]


def build_population(ds, cfg, root: Path = TEACHER_OUT, recompute_e2=True) -> tuple[pd.DataFrame, dict]:
    prov = provenance(ds, root)
    if not prov["all_real"]:
        raise RuntimeError(f"{ds}: provenance check failed {prov}")
    pays, man = load_stage05b(ds)
    pil = {json.loads(x)["sample_id"]: json.loads(x) for x in open(Path(root) / "pilot" / ds / "pilot_records_PRIVATE.jsonl")}
    dev = dev_records(ds, root)
    saved = np.load(Path(root) / "manifests" / ds / "pilot_E2_anchor_scores_PRIVATE.npz")
    chk = {"saved_rows": int(saved["e2_prob"].shape[1])}
    if recompute_e2:
        sc = e2_anchor_scores(ds, man)
        chk.update(recomputed_max_abs_diff=float(np.abs(sc["e2_prob"] - saved["e2_prob"]).max()),
                   top1_consistent=bool(sc["top1_ok"]))
        e2p, g5 = sc["e2_prob"], sc["gate5_train"]
    else:
        e2p, g5 = saved["e2_prob"], saved["gate5_train"]
    cells = cells_for(ds, man, cfg["cell_m"])
    inpool = training_pool_membership(ds, man)
    rows = []
    for i, (p, m) in enumerate(zip(pays, man)):
        assert p["sample_id"] == m["sample_id"]
        assert p["candidates"]["top1"] == m["top1"] and p["candidates"]["top2"] == m["top2"], "candidate order"
        role = m["subset_type"]
        rec = dev.get(m["sample_id"]) if role == "prompt_development" else pil.get(m["sample_id"])
        r = {"sample_id": m["sample_id"], "dataset": ds, "role": role, "scene": m["scene"], "cell": cells[i],
             "in_e2_training_pool": bool(inpool[i]), "top1": m["top1"], "top2": m["top2"], "pair": m["pair"],
             "p_top1": float(p["model_derived"]["probabilities"]["top1"]),
             "p_top2": float(m["p_top2"]), "margin": float(m["margin"]), "gt": m["ground_truth"],
             "gate5": bool(g5[i]), "rec_found": rec is not None}
        r["y_keep"], r["y_switch"] = r["gt"] == r["top1"], r["gt"] == r["top2"]
        r["in_top2"] = r["y_keep"] or r["y_switch"]
        for k, s in enumerate(SEEDS):
            r[f"e2p_{s}"] = float(e2p[k, i])
        rec = rec or {"status": "MISSING"}
        r.update(t_status=rec["status"], t_decision=rec.get("decision"), t_score=rec.get("switch_score"),
                 t_candidate=rec.get("candidate_index"), t_evidence=json.dumps(rec.get("evidence_codes") or []),
                 t_sufficient=rec.get("evidence_sufficient"),
                 in_tok=(rec.get("usage") or {}).get("input_tokens"), out_tok=(rec.get("usage") or {}).get("output_tokens"),
                 reason_tok=(rec.get("usage") or {}).get("reasoning_tokens"))
        r["payload"] = p
        rows.append(r)
    df = pd.DataFrame(rows)
    chk.update(provenance=prov, n=len(df), records_joined=int(df.rec_found.sum()),
               roles=df.role.value_counts().to_dict(), in_e2_training_pool=int(df.in_e2_training_pool.sum()),
               unique_cells=int(df.cell.nunique()))
    return derive(df), chk


def derive(df: pd.DataFrame, thr=0.5) -> pd.DataFrame:
    """Decision / correctness columns (pure function, used by the tests on synthetic frames)."""
    df = df.copy()
    df["t_valid"] = df.t_status.isin(["VALID", "ABSTAIN"])
    df["t_answered"] = df.t_status == "VALID"
    df["t_abstain"] = df.t_status == "ABSTAIN"
    df["t_switch"] = df.t_answered & (df.t_decision == "SWITCH")
    df["t_score"] = pd.to_numeric(df.t_score, errors="coerce")
    df["t_strength"] = np.where(df.t_answered, np.maximum(df.t_score, 1 - df.t_score), np.nan)
    df["t_correct"] = np.where(df.t_answered, np.where(df.t_switch, df.y_switch, df.y_keep), False).astype(bool)
    df["e0_correct"] = df.y_keep.astype(bool)
    for s in SEEDS:
        sw = df[f"e2p_{s}"] > thr
        df[f"e2sw_{s}"] = sw
        df[f"e2ok_{s}"] = np.where(sw, df.y_switch, df.y_keep).astype(bool)
        g = sw & df.gate5
        df[f"e2gok_{s}"] = np.where(g, df.y_switch, df.y_keep).astype(bool)
    df["e2p_mean"] = df[[f"e2p_{s}" for s in SEEDS]].mean(1)
    df["e2sw_maj"] = df[[f"e2sw_{s}" for s in SEEDS]].sum(1) >= 2
    df["e2ok_maj"] = np.where(df.e2sw_maj, df.y_switch, df.y_keep).astype(bool)
    return df


# ============================================================================ complementarity
def comp_counts(d: pd.DataFrame, e2ok: str) -> dict:
    a, ab = d.t_answered, d.t_abstain
    tc, ec = d.t_correct, d[e2ok]
    c = {"n": len(d), "answered": int(a.sum()), "abstained": int(ab.sum()), "invalid": int((~d.t_valid).sum()),
         "A_T1_E1": int((a & tc & ec).sum()), "B_T1_E0": int((a & tc & ~ec).sum()),
         "C_T0_E1": int((a & ~tc & ec).sum()), "D_T0_E0": int((a & ~tc & ~ec).sum()),
         "E_abst_E1": int((ab & ec).sum()), "F_abst_E0": int((ab & ~ec).sum()),
         "E2_errors": int((~ec).sum()), "E2_errors_answered": int((a & ~ec).sum())}
    c["net_B_minus_C"] = c["B_T1_E0"] - c["C_T0_E1"]
    c["complementary_rate"] = c["B_T1_E0"] / c["answered"] if c["answered"] else np.nan      # / answered
    c["interference_rate"] = c["C_T0_E1"] / c["answered"] if c["answered"] else np.nan       # / answered
    c["frac_E2_errors_resolved"] = c["B_T1_E0"] / c["E2_errors"] if c["E2_errors"] else np.nan   # / all E2 errors
    # GPT corrections = teacher SWITCH that is correct (it changes E0's Top-1 into the true Top-2)
    tcorr = a & d.t_switch & d.y_switch
    c["gpt_corrections_vs_E0"] = int(tcorr.sum())
    c["frac_gpt_corrections_already_solved_by_E2"] = float((tcorr & ec).sum() / tcorr.sum()) if tcorr.sum() else np.nan
    sw_col = e2ok.replace("ok", "sw")
    if sw_col in d:
        agree = a & (d.t_switch == d[sw_col])
        c["frac_answered_no_new_decision_vs_E2"] = float(agree.sum() / a.sum()) if a.sum() else np.nan
    c["frac_answered_keep_no_change_vs_E0"] = float((a & ~d.t_switch).sum() / a.sum()) if a.sum() else np.nan
    return c


def complementarity(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, role), d in df.groupby(["dataset", "role"]):
        for ref in [f"e2ok_{s}" for s in SEEDS] + ["e2ok_maj"]:
            rows.append({"dataset": ds, "role": role, "E2_reference": ref.replace("e2ok_", "seed ").replace("seed maj",
                                                                                                          "majority (diagnostic)"),
                         **comp_counts(d, ref)})
    out = pd.DataFrame(rows)
    seeds = out[out.E2_reference.str.startswith("seed")]
    num = [c for c in out.columns if c not in ("dataset", "role", "E2_reference")]
    mean = seeds.groupby(["dataset", "role"])[num].mean().reset_index()
    mean["E2_reference"] = "3-seed mean (descriptive)"
    return pd.concat([out, mean], ignore_index=True)


# ============================================================================ matched subsets
def cell_bootstrap(diff: np.ndarray, cells: np.ndarray, reps=2000, seed=0):
    if len(diff) == 0:
        return (np.nan, np.nan)
    u, inv = np.unique(cells, return_inverse=True)
    sums = np.bincount(inv, diff)
    cnt = np.bincount(inv)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(reps):
        k = rng.integers(0, len(u), len(u))
        bs.append(sums[k].sum() / cnt[k].sum())
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def matched_subsets(df: pd.DataFrame, cfg) -> pd.DataFrame:
    hs = cfg["high_strength_threshold"]
    rows = []
    for (ds, role), d in df.groupby(["dataset", "role"]):
        pops = {"all samples": np.ones(len(d), bool), "GPT non-abstained": d.t_answered.values,
                "GPT abstained": d.t_abstain.values,
                f"GPT high strength (>= {hs})": (d.t_answered & (d.t_strength >= hs)).values,
                f"GPT low strength (< {hs})": (d.t_answered & (d.t_strength < hs)).values,
                "ground truth within Top-2": d.in_top2.values,
                "GPT non-abstained & GT in Top-2": (d.t_answered & d.in_top2).values}
        for name, m in pops.items():
            q = d[m]
            if not len(q):
                continue
            e2 = np.array([q[f"e2ok_{s}"].mean() for s in SEEDS])
            r = {"dataset": ds, "role": role, "population": name, "n": len(q), "cells": q.cell.nunique(),
                 "mean_margin": q.margin.mean(), "E0_acc": q.e0_correct.mean(), "E2_acc_mean": e2.mean(),
                 "E2_acc_min": e2.min(), "E2_acc_max": e2.max(),
                 "E2_gated_acc_mean": np.mean([q[f"e2gok_{s}"].mean() for s in SEEDS])}
            if name == "all samples":
                r["GPT_acc"] = np.where(q.t_answered, q.t_correct, q.e0_correct).mean()
                r["GPT_acc_note"] = "historical policy (abstain -> Top-1)"
            elif name == "GPT abstained":
                r["GPT_acc"], r["GPT_acc_note"] = np.nan, "N/A (no decision)"
            elif name == "ground truth within Top-2":
                r["GPT_acc"] = np.where(q.t_answered, q.t_correct, q.e0_correct).mean()
                r["GPT_acc_note"] = "historical policy (abstain -> Top-1)"
            else:
                r["GPT_acc"], r["GPT_acc_note"] = q.t_correct.mean(), "answered only"
                diff = q.t_correct.values.astype(float) - np.mean([q[f"e2ok_{s}"].values for s in SEEDS], 0)
                lo, hi = cell_bootstrap(diff, q.cell.values, cfg["bootstrap"]["reps"], cfg["bootstrap"]["seed"])
                r.update(GPT_minus_E2_pp=100 * diff.mean(), CI95_low_pp=100 * lo, CI95_high_pp=100 * hi)
            rows.append(r)
    return pd.DataFrame(rows)


# ============================================================================ hybrid policies
def policy_eval(d: pd.DataFrame, use_teacher: np.ndarray, s) -> dict:
    """Final = teacher decision where use_teacher, else E2 (seed s). Overrides counted against E2 and E0."""
    e2ok, e2sw = d[f"e2ok_{s}"].values, d[f"e2sw_{s}"].values
    sw = np.where(use_teacher, d.t_switch.values, e2sw)
    ok = np.where(sw, d.y_switch.values, d.y_keep.values).astype(bool)
    ov = use_teacher & (d.t_switch.values != e2sw)
    e0 = d.e0_correct.values
    n = len(d)
    return {"n": n, "teacher_usage_rate": use_teacher.mean(), "overrides_of_E2": int(ov.sum()), "accuracy": ok.mean(),
            "beneficial_overrides": int((ov & ok & ~e2ok).sum()), "harmful_overrides": int((ov & ~ok & e2ok).sum()),
            "net_vs_E2": int((ov & ok & ~e2ok).sum() - (ov & ~ok & e2ok).sum()),
            "beneficial_override_rate": float((ov & ok & ~e2ok).sum() / ov.sum()) if ov.sum() else np.nan,
            "harmful_override_rate": float((ov & ~ok & e2ok).sum() / ov.sum()) if ov.sum() else np.nan,
            "I2C_vs_E0": int((ok & ~e0).sum()), "C2I_vs_E0": int((~ok & e0).sum()),
            "net_corrected_vs_E0": int((ok & ~e0).sum() - (~ok & e0).sum())}


def fixed_eval(d, ok_col_or_arr, s=None):
    ok = d[ok_col_or_arr].values if isinstance(ok_col_or_arr, str) else ok_col_or_arr
    e0 = d.e0_correct.values
    return {"n": len(d), "accuracy": ok.mean(), "I2C_vs_E0": int((ok & ~e0).sum()), "C2I_vs_E0": int((~ok & e0).sum()),
            "net_corrected_vs_E0": int((ok & ~e0).sum() - (~ok & e0).sum())}


def hybrid_policies(df: pd.DataFrame, cfg) -> pd.DataFrame:
    rows = []
    for (ds, role), d in df.groupby(["dataset", "role"]):
        a = d.t_answered.values
        st = np.nan_to_num(d.t_strength.values, nan=0.0)
        # probability-only baseline with the teacher's switch count (as in Stage 06)
        k = int(d.t_switch.sum())
        sw_p = np.zeros(len(d), bool)
        if k:
            sw_p[np.argsort(-d.p_top2.values, kind="stable")[:k]] = True
        ok_p = np.where(sw_p, d.y_switch, d.y_keep).astype(bool)
        base = [("E0 (Top-1)", None, fixed_eval(d, "e0_correct")),
                ("historical teacher (abstain -> Top-1)", None,
                 fixed_eval(d, np.where(a, d.t_correct, d.e0_correct).astype(bool))),
                ("probability-only, matched count", None, fixed_eval(d, ok_p))]
        for name, _, r in base:
            rows.append({"dataset": ds, "role": role, "policy": name, "threshold": None, "band": None, "seed": "-", **r})
        for s in SEEDS:
            pol = [("E2 conditional", None, None, np.zeros(len(d), bool)),
                   ("Hybrid-0: E2 fallback", None, None, a)]
            disagree = a & (d.t_switch.values != d[f"e2sw_{s}"].values)
            for t in cfg["strength_thresholds"]:
                pol.append(("Hybrid-1: strength >= t", t, None, a & (st >= t)))
                pol.append(("Hybrid-2: disagree & strength >= t", t, None, disagree & (st >= t)))
                for b in cfg["e2_margin_bands"]:
                    near = np.abs(d[f"e2p_{s}"].values - 0.5) < b
                    pol.append(("Hybrid-3: disagree & strength >= t & |p_E2-0.5| < band", t, b, disagree & (st >= t) & near))
            for name, t, b, use in pol:
                rows.append({"dataset": ds, "role": role, "policy": name, "threshold": t, "band": b, "seed": s,
                             **policy_eval(d, use, s)})
            rows.append({"dataset": ds, "role": role, "policy": "E2 5 % gate (deployment convention)", "threshold": None,
                         "band": None, "seed": s, **fixed_eval(d, f"e2gok_{s}")})
    out = pd.DataFrame(rows)
    return out


def summarise_policies(pol: pd.DataFrame) -> pd.DataFrame:
    num = ["n", "teacher_usage_rate", "overrides_of_E2", "accuracy", "beneficial_overrides", "harmful_overrides",
           "net_vs_E2", "I2C_vs_E0", "C2I_vs_E0", "net_corrected_vs_E0"]
    p = pol.copy()
    p["threshold"] = p["threshold"].fillna(-1)
    p["band"] = p["band"].fillna(-1)
    g = p.groupby(["dataset", "role", "policy", "threshold", "band"], sort=False)
    m = g[[c for c in num if c in p]].mean().reset_index()
    m["accuracy_min"] = g["accuracy"].min().values
    m["accuracy_max"] = g["accuracy"].max().values
    m["seeds"] = g["seed"].apply(lambda x: ",".join(str(v) for v in x)).values
    m = m.replace({"threshold": {-1: np.nan}, "band": {-1: np.nan}})
    return m


# ============================================================================ oracle
def oracle(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, role), d in df.groupby(["dataset", "role"]):
        for s in SEEDS:
            e2 = d[f"e2ok_{s}"].values
            rec = ~e2 & d.t_answered.values & d.t_correct.values
            orc = e2 | rec
            rows.append({"dataset": ds, "role": role, "seed": s, "n": len(d), "E2_acc": e2.mean(),
                         "oracle_acc": orc.mean(), "oracle_gain_pp": 100 * (orc.mean() - e2.mean()),
                         "recoverable_E2_errors": int(rec.sum()), "E2_errors": int((~e2).sum()),
                         "E2_errors_GT_outside_top2": int((~e2 & ~d.in_top2.values).sum()),
                         "label": "GROUND-TRUTH COMPLEMENTARITY ORACLE — NOT DEPLOYABLE PERFORMANCE"})
    return pd.DataFrame(rows)


# ============================================================================ pairs
def pair_analysis(df: pd.DataFrame, cfg) -> pd.DataFrame:
    rules = cfg["pair_rules"]
    rows = []
    pops = {"natural": df[df.role == "pilot_natural"],
            "assessment (natural + balanced)": df[df.role.isin(["pilot_natural", "pilot_label_balanced"])],
            "all roles (exploratory)": df}
    for pname, P in pops.items():
        for (ds, pair), d in P.groupby(["dataset", "pair"]):
            a = d[d.t_answered]
            B = np.mean([((d.t_answered) & d.t_correct & ~d[f"e2ok_{s}"]).sum() for s in SEEDS])
            C = np.mean([((d.t_answered) & ~d.t_correct & d[f"e2ok_{s}"]).sum() for s in SEEDS])
            agree = np.mean([(a.t_switch == a[f"e2sw_{s}"]).mean() for s in SEEDS]) if len(a) else np.nan
            ev = {}
            for x in a.t_evidence:
                for e in json.loads(x):
                    ev[e] = ev.get(e, 0) + 1
            r = {"population": pname, "dataset": ds, "pair": pair, "n": len(d), "answered": len(a),
                 "coverage": len(a) / len(d), "GT_in_top2": d.in_top2.mean(),
                 "teacher_acc_answered": a.t_correct.mean() if len(a) else np.nan,
                 "E2_acc_on_answered": np.mean([a[f"e2ok_{s}"].mean() for s in SEEDS]) if len(a) else np.nan,
                 "E2_acc_all": np.mean([d[f"e2ok_{s}"].mean() for s in SEEDS]), "E0_acc_all": d.e0_correct.mean(),
                 "B_complementary": B, "C_harmful": C, "net": B - C, "teacher_E2_agreement": agree,
                 "score_mean": a.t_score.mean() if len(a) else np.nan,
                 "score_sd": a.t_score.std(ddof=1) if len(a) > 1 else np.nan,
                 "top_evidence": ", ".join(f"{k}:{v}" for k, v in sorted(ev.items(), key=lambda kv: -kv[1])[:3])}
            if r["n"] < rules["sparse_if_n_below"] or r["answered"] < cfg["pair_min_answered"]:
                cat = "too sparse"
            elif r["coverage"] < rules["geometry_insufficient_if_coverage_below"]:
                cat = "evidence insufficient (teacher abstains)"
            elif B >= rules["promising_if"]["min_B"] and r["net"] >= rules["promising_if"]["min_net"] and \
                    C <= rules["promising_if"]["max_C_over_B"] * B:
                cat = "promising complementary"
            elif r["net"] < rules["harmful_if_net_below"]:
                cat = "teacher harmful vs E2"
            elif agree >= rules["duplicate_if_agreement_with_E2_at_least"]:
                cat = "duplicates E2"
            else:
                cat = "no clear complementarity"
            r["category"] = cat
            rows.append(r)
    return pd.DataFrame(rows).sort_values(["population", "dataset", "n"], ascending=[True, True, False])


def road_marking(df: pd.DataFrame, cfg, pol_fn) -> pd.DataFrame:
    rm = cfg["road_marking_class"]
    d = df[df.dataset == "Toronto3D"]
    is_rm = (d.top1 == rm) | (d.top2 == rm)
    rows = []
    for role, g in d.groupby("role"):
        for name, m in (("Road_marking pairs", is_rm[g.index]), ("excluding Road_marking pairs", ~is_rm[g.index]),
                        ("all pairs", np.ones(len(g), bool))):
            q = g[np.asarray(m, bool)]
            if not len(q):
                continue
            a = q[q.t_answered]
            c = [comp_counts(q, f"e2ok_{s}") for s in SEEDS]
            h0 = np.mean([pol_fn(q, q.t_answered.values, s)["accuracy"] for s in SEEDS])
            rows.append({"role": role, "subset": name, "n": len(q), "abstention_rate": q.t_abstain.mean(),
                         "teacher_acc_answered": a.t_correct.mean() if len(a) else np.nan,
                         "E2_acc_on_answered": np.mean([a[f"e2ok_{s}"].mean() for s in SEEDS]) if len(a) else np.nan,
                         "E2_acc_all": np.mean([q[f"e2ok_{s}"].mean() for s in SEEDS]),
                         "historical_teacher_acc": np.where(q.t_answered, q.t_correct, q.e0_correct).mean(),
                         "hybrid0_acc": h0, "B": np.mean([x["B_T1_E0"] for x in c]),
                         "C": np.mean([x["C_T0_E1"] for x in c]), "net": np.mean([x["net_B_minus_C"] for x in c])})
    return pd.DataFrame(rows)


# ============================================================================ eligibility simulation
def eligibility(df: pd.DataFrame, cost_per_batch_response: float, seed=0) -> pd.DataFrame:
    """SIMULATION on historical responses (no cache is written). Policies use local ground truth (training-only
    filtering) and, for B/C, the existing E2 majority decision. Never a deployable selection."""
    rng = np.random.default_rng(seed)
    rows = []
    for (ds, role), d in list(df.groupby(["dataset", "role"])) + [((ds, "all roles"), g) for ds, g in df.groupby("dataset")]:
        A = d.t_answered & d.in_top2 & d.t_correct
        B = A & ~d.e2ok_maj
        corr_ok = np.flatnonzero((A & d.e2ok_maj).values)
        nb = int(B.sum())
        take = rng.permutation(corr_ok)[:min(len(corr_ok), 2 * nb)] if nb else np.array([], int)
        Cm = B.values.copy()
        Cm[take] = True
        for name, m in (("A: valid, answered, GT in Top-2, teacher correct", A.values),
                        ("B: A and E2 (majority) wrong", B.values),
                        ("C: all B + up to 2x A-with-E2-correct (random, label-free draw)", Cm)):
            q = d[m]
            rows.append({"dataset": ds, "role": role, "policy": name, "requests": len(d), "eligible": len(q),
                         "yield_per_request": len(q) / len(d) if len(d) else np.nan,
                         "SWITCH_targets": int(q.y_switch.sum()), "KEEP_targets": int(q.y_keep.sum()),
                         "pairs": q.pair.nunique(), "cells": q.cell.nunique(), "scenes": q.scene.nunique(),
                         "score_sd": q.t_score.std(ddof=1) if len(q) > 1 else np.nan,
                         "score_distinct": q.t_score.nunique(),
                         "top_pair_share": q.pair.value_counts(normalize=True).iloc[0] if len(q) else np.nan,
                         "cost_per_eligible_usd": cost_per_batch_response * len(d) / len(q) if len(q) else np.nan,
                         "uses_ground_truth": True, "uses_E2_decision": not name.startswith("A")})
    return pd.DataFrame(rows)


# ============================================================================ E2 in-sample vs out-of-sample
def e2_out_of_sample_reference(df: pd.DataFrame, ds: str, nbins=4, subset: str = "natural: all") -> dict:
    """E2 / E0 accuracy on VALIDATION voxels of the 10 % gate (never seen in training), re-weighted to the natural
    pilot distribution over (directed pair x margin quartile). Validation labels are used only for this descriptive
    reference; no decision or model is tuned on it."""
    from src.ugl_net.error_diagnostics import _load_split_arrays
    from src.ugl_net.uncertainty_gate import scene_ranks, select
    a = _load_split_arrays(ds, "validation")
    names = class_names(ds)
    pool = select(scene_ranks(a["margin"], a["offsets"]), a["offsets"], 0.10) & (a["labels"] != 255)
    t1, t2, lab = a["top3"][:, 0], a["top3"][:, 1], a["labels"]
    probs = [np.load(OUT / "stage05b/scores" / ds / f"E2_seed{s}.npz")["prob_stage05_routine"].astype(np.float32)
             for s in SEEDS]
    if len(probs[0]) != len(lab):
        return {"error": f"score length {len(probs[0])} != validation voxels {len(lab)}"}
    nat0 = df[(df.dataset == ds) & (df.role == "pilot_natural")]
    edges = np.quantile(nat0.margin, np.linspace(0, 1, nbins + 1))
    nat = {"natural: all": nat0, "natural: GPT answered": nat0[nat0.t_answered],
           "natural: GPT abstained": nat0[nat0.t_abstain]}[subset]
    edges[0], edges[-1] = -np.inf, np.inf
    idx = np.flatnonzero(pool)
    vpair = np.array([f"{names[i]}->{names[j]}" for i, j in zip(t1[idx], t2[idx])])
    vbin = np.digitize(a["margin"][idx], edges[1:-1])
    target = nat.groupby([nat.pair, np.digitize(nat.margin, edges[1:-1])]).size()
    key = pd.Series(list(zip(vpair, vbin)))
    cnt = key.value_counts()
    w = np.zeros(len(idx))
    covered = 0
    for (p, b), n_t in target.items():
        c = cnt.get((p, b), 0)
        if c:
            covered += n_t
            w[(vpair == p) & (vbin == b)] = n_t / c
    w /= w.sum()
    yk, ys = lab[idx] == t1[idx], lab[idx] == t2[idx]
    e2 = [float((np.where(pr[idx] > 0.5, ys, yk) * w).sum()) for pr in probs]
    tacc = float(np.where(nat.t_answered, nat.t_correct, nat.e0_correct).mean())
    return {"dataset": ds, "subset": subset, "n_pilot": int(len(nat)), "validation_pool_voxels": int(len(idx)),
            "GPT_acc_pilot (abstain -> Top-1)": tacc,
            "natural_pilot_mass_covered": covered / len(nat), "E0_acc_validation_reweighted": float((yk * w).sum()),
            "E2_acc_validation_reweighted_mean": float(np.mean(e2)), "E2_acc_validation_reweighted_per_seed": e2,
            "E0_acc_pilot_in_sample": float(nat.e0_correct.mean()),
            "E2_acc_pilot_in_sample_mean": float(np.mean([nat[f"e2ok_{s}"].mean() for s in SEEDS])),
            "GT_in_top2_validation_reweighted": float(((yk | ys) * w).sum()),
            "GT_in_top2_pilot": float(nat.in_top2.mean()),
            "note": "voxel majority labels; anchor-like voxels matched by (pair, margin quartile); descriptive only"}
