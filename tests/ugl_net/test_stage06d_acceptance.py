"""Stage 06D teacher evaluation and financial safety (SYNTHETIC responses / mock client only, no network, no key):
id joins (not line order), abstention fallback, exact counts, Hybrid-0, matched control count, pair diversity,
acceptance verdicts, block-bootstrap CI and support rule, stage cap, ledger preservation, worst-case reservation,
retry / duplicate prevention."""
from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path

import numpy as np

from src.ugl_net import crossfit_pilot_evaluation as ev
from src.ugl_net.llm_teacher.budget import BudgetLedger, LedgerError
from tests.ugl_net.test_teacher_budget import CFG, PRICING

ECFG = {"e2_threshold": 0.5, "non_llm_control": {"random_diagnostic": {"draws": 50, "seed": 1}},
        "bootstrap": {"reps": 300, "seed": 7, "level": 0.95, "min_blocks": 20}}
ACC = {"min_valid_rate": 0.98, "min_B": 6, "min_net_B_minus_C": 3, "max_C_over_B": 0.5, "min_hybrid0_gain_pp": 2.0,
       "min_ci_low_pp": -1.0, "min_net_advantage_over_control": 2, "min_matched_answered_gap_pp": -2.0,
       "min_B_per_request": 0.05, "min_B_pairs": 3, "max_stage_cost_usd": 0.60}


def _rec(decision):
    if decision == "ABSTAIN":
        return {"status": "ABSTAIN", "decision": "ABSTAIN", "switch_score": None}
    if decision == "INVALID":
        return {"status": "INVALID_SCHEMA", "decision": None, "switch_score": None}
    return {"status": "VALID", "decision": decision, "switch_score": 0.8 if decision == "SWITCH" else 0.2}


def _population(kinds, n_blocks=30):
    """kinds: list of (gt_is, e2cf_switch, gpt) with gt_is in {'t1','t2','out'} and gpt in KEEP/SWITCH/ABSTAIN/INVALID."""
    rows, recs, p = [], {}, []
    pairs = ["A->B", "C->D", "E->F", "G->H"]
    for i, (g, sw, gpt) in enumerate(kinds):
        pr = pairs[i % len(pairs)]
        t1, t2 = pr.split("->")
        gt = {"t1": t1, "t2": t2, "out": "Z"}[g]
        sid = f"s{i:04d}"
        rows.append({"sample_id": sid, "top1": t1, "top2": t2, "ground_truth": gt, "pair": pr, "margin": 0.1 + i / 1000,
                     "block": i % n_blocks, "scene": "X"})
        recs[sid] = _rec(gpt)
        p.append(0.9 if sw else 0.1)
    items = list(recs.items())
    random.Random(3).shuffle(items)              # joined by id, never by order
    return rows, dict(items), np.array(p), np.array(p), np.zeros(len(rows), bool)


def test_counts_hybrid_abstention_and_joins():
    kinds = ([("t2", False, "SWITCH")] * 8 +          # B: GPT right, E2CF wrong
             [("t1", False, "SWITCH")] * 2 +          # C: GPT wrong, E2CF right
             [("t1", False, "KEEP")] * 20 +           # A
             [("out", False, "KEEP")] * 3 +           # D (GT outside Top-2: everyone wrong)
             [("t2", True, "ABSTAIN")] * 5 +          # abstain -> Hybrid keeps E2CF (right), GPT-Direct Top-1 (wrong)
             [("t1", False, "INVALID")] * 2)
    rows, recs, pcf, ph, g5 = _population(kinds)
    e = ev.evaluate(rows, recs, pcf, ph, g5, ECFG)
    c = e["complementarity"]
    assert (c["A"], c["B"], c["C"], c["D"]) == (20, 8, 2, 3)
    assert c["abstain_E2CF_correct"] == 5 and c["not_well_formed"] == 2 and e["abstentions"] == 5
    n = len(rows)
    assert e["correct"]["E2_CrossFit"] == 2 + 20 + 5 + 2
    assert e["correct"]["Hybrid_0"] == 8 + 20 + 5 + 2            # abstain/invalid -> E2-CrossFit
    assert e["correct"]["GPT_Direct"] == 8 + 20 + 0 + 2          # abstain -> Top-1 (wrong when GT = Top-2)
    assert abs(e["hybrid_gain_pp"] - 100 * 6 / n) < 1e-9
    assert e["net_hybrid"] == 6 and e["overrides"]["k"] == 10
    assert e["overrides"]["Control_vs_E2CF"]["overrides"] == 10      # control matches the GPT override count
    assert c["n_B_pairs"] == len(c["B_pairs"]) and sum(c["B_pairs"].values()) == 8
    assert e["gt_outside_top2"] == 3 and abs(e["valid_rate"] - (n - 2) / n) < 1e-12
    assert e["matched_answered"]["n"] == 33


def test_missing_join_is_inconclusive():
    rows, recs, pcf, ph, g5 = _population([("t2", False, "SWITCH")] * 30)
    recs.pop(rows[0]["sample_id"])
    e = ev.evaluate(rows, recs, pcf, ph, g5, ECFG)
    assert e["missing_joins"] == [rows[0]["sample_id"]]
    _, verdict = ev.acceptance(e, True, 0.1, ACC)
    assert verdict != "PASS"


def test_acceptance_pass_and_fail_and_comparator():
    kinds = [("t1", False, "KEEP")] * 100 + [("t2", False, "SWITCH")] * 12   # control flips the 12 lowest margins (A)
    rows, recs, pcf, ph, g5 = _population(kinds, n_blocks=40)
    e = ev.evaluate(rows, recs, pcf, ph, g5, ECFG)
    crit, v = ev.acceptance(e, True, 0.30, ACC)
    assert v == "PASS", crit
    crit, v = ev.acceptance(e, True, 0.61, ACC)
    assert v == "FAIL" and crit["C12_stage_cost"]["result"] == "FAIL"
    crit, v = ev.acceptance(e, False, 0.30, ACC)
    assert v == "INCONCLUSIVE" and crit["C11_comparator_quality"]["result"] == "INCONCLUSIVE"
    kinds = [("t2", False, "SWITCH")] * 4 + [("t1", False, "SWITCH")] * 4 + [("t1", False, "KEEP")] * 100
    rows, recs, pcf, ph, g5 = _population(kinds, n_blocks=40)
    crit, v = ev.acceptance(ev.evaluate(rows, recs, pcf, ph, g5, ECFG), True, 0.3, ACC)
    assert v == "FAIL" and crit["C02_B"]["result"] == "FAIL" and crit["C04_C_over_B"]["result"] == "FAIL"


def test_no_benefit_cb_undefined_and_ci_support():
    rows, recs, pcf, ph, g5 = _population([("t1", False, "SWITCH")] * 3 + [("t1", False, "KEEP")] * 30, n_blocks=5)
    e = ev.evaluate(rows, recs, pcf, ph, g5, ECFG)
    crit, v = ev.acceptance(e, True, 0.1, ACC)
    assert crit["C04_C_over_B"]["result"] == "FAIL" and v == "FAIL"
    assert crit["C06_ci_low_pp"]["result"] == "INCONCLUSIVE"     # 5 blocks < 20


def test_block_bootstrap_deterministic_and_clustered():
    d = np.r_[np.ones(10), np.zeros(90)]
    b = np.arange(100) % 25
    a1 = ev.block_bootstrap(d, b, 500, 11)
    a2 = ev.block_bootstrap(d, b, 500, 11)
    assert a1 == a2 and a1["blocks"] == 25 and a1["ci_low_pp"] <= 10 <= a1["ci_high_pp"]
    assert a1["sufficient_blocks"]


def test_control_rule_label_free_and_tiebreak():
    p = np.array([0.49, 0.9, 0.51, 0.1, 0.5])
    m = np.array([0.3, 0.1, 0.2, 0.1, 0.9])
    s = ev.control_switch(p, m, ["a", "b", "c", "d", "e"], 2)
    base = p > 0.5
    flipped = np.flatnonzero(s != base)
    assert set(flipped.tolist()) == {4, 2}       # |p-0.5| = 0 (idx 4), then 0.01 tie -> smaller margin (idx 2)


def test_outcomes():
    assert ev.outcome({"T": "PASS", "P": "PASS"})[0] == "A"
    assert ev.outcome({"T": "PASS", "P": "FAIL"})[0] == "B"
    assert ev.outcome({"T": "FAIL", "P": "FAIL"})[0] == "C"
    assert ev.outcome({"T": "FAIL", "P": "INCONCLUSIVE"})[0] == "D"


# ------------------------------------------------------------------ finance (mock client, temp ledger)
def _ctx(tmp, budget=4.5):
    from src.ugl_net.llm_teacher import pipeline as pl
    from src.ugl_net.llm_teacher import prompts
    cfg = dict(CFG, batch={"completion_window": "24h", "output_expires_after_s": 86400, "poll_interval_s": 0,
                           "max_wait_s": 60}, pricing=PRICING)
    (tmp / "manifests").mkdir(parents=True)
    (tmp / "manifests" / "FROZEN_TEACHER_CONFIG.json").write_text(json.dumps(
        {"model": cfg["model"], "prompt_version": prompts.PROMPT_VERSION, "max_output_tokens": 600, "reasoning_effort": "low"}))
    L = BudgetLedger(tmp / "ledger.jsonl", budget, 0.2, PRICING)
    return pl.Ctx(cfg, L, tmp, synthetic=True, log=lambda *a: None), L


def _pays(n, start=0):
    from src.ugl_net.llm_teacher.pipeline import synthetic_payload
    return [synthetic_payload(f"s{start + i:012d}") for i in range(n)]


def test_stage_cap_worst_case_and_ledger_preservation():
    from src.ugl_net import stage06d as s6
    from tests.ugl_net._mock_openai import MockClient
    with tempfile.TemporaryDirectory() as d:
        c, L = _ctx(Path(d))
        L.reserve("pilot_hist", kind="pilot", mode="batch", model="gpt-6.1-terra", prompt_version="p", input_tokens_est=1000,
                  max_output_tokens=600, n_requests=10, custom_ids=[f"h{i}" for i in range(10)])
        L.reconcile("pilot_hist", mode="batch", input_tokens=10000, output_tokens=900)
        hist = L.entries()["pilot_hist"]
        pays = _pays(20)
        wc = s6.batch_worst_case(c.cfg, "Toronto3D", pays)
        assert wc > 0
        cl = MockClient()
        try:
            s6.paid_batch(c, "Toronto3D", "s06d_primary_Toronto3D", "stage06d_primary", pays, cl, Path(d) / "r", cap=wc * 0.5)
            raise AssertionError("cap not enforced")
        except s6.StageCapExceeded:
            pass
        assert "s06d_primary_Toronto3D" not in L.entries() and cl.created == 0     # nothing reserved / sent
        recs = s6.paid_batch(c, "Toronto3D", "s06d_primary_Toronto3D", "stage06d_primary", pays, cl, Path(d) / "r", cap=0.6)
        assert len(recs) == 20 and cl.created == 1
        e = L.entries()["s06d_primary_Toronto3D"]
        assert e["status"] == "RECONCILED" and abs(e["reserved_usd"] - wc) < 1e-12 and e["actual_usd"] <= wc
        assert L.entries()["pilot_hist"] == hist                                    # historical entry untouched
        assert abs(s6.stage_committed(L) - e["actual_usd"]) < 1e-12 and s6.stage_spent(L) == e["actual_usd"]
        # resume: same key is never re-reserved or re-sent
        s6.paid_batch(c, "Toronto3D", "s06d_primary_Toronto3D", "stage06d_primary", pays, cl, Path(d) / "r", cap=0.6)
        assert cl.created == 1
        # duplicate custom ids under a new key are refused by the ledger
        try:
            s6.paid_batch(c, "Toronto3D", "s06d_secondary_Toronto3D", "stage06d_secondary", pays[:3], cl, Path(d) / "r2", cap=0.6)
            raise AssertionError("duplicate ids accepted")
        except LedgerError:
            pass
        assert cl.created == 1


def test_stage_cap_counts_outstanding_reservations():
    from src.ugl_net import stage06d as s6
    with tempfile.TemporaryDirectory() as d:
        c, L = _ctx(Path(d))
        L.reserve("s06d_primary_X", kind="k", mode="batch", model="gpt-6.1-terra", prompt_version="p", input_tokens_est=3000,
                  max_output_tokens=600, n_requests=120)
        L.retry("s06d_primary_X")
        assert s6.stage_committed(L) == L.entries()["s06d_primary_X"]["reserved_usd"]
        assert L.entries()["s06d_primary_X"]["retry_count"] == 1
        L.reserve("other_stage", kind="k", mode="batch", model="gpt-6.1-terra", prompt_version="p", input_tokens_est=3000,
                  max_output_tokens=600, n_requests=10)
        assert s6.stage_committed(L) == L.entries()["s06d_primary_X"]["reserved_usd"]   # other stages excluded
