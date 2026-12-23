"""Stage 06 teacher responses and cache: valid / abstain / invalid / inconsistent / out-of-range / incomplete /
refusal / malformed, out-of-order + duplicate batch output (SYNTHETIC mock client), interrupted submission recovery,
eligibility, E2-Smooth targets and the acceptance rule."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from src.ugl_net.llm_teacher.batch_controller import BatchRun
from src.ugl_net.llm_teacher.budget import BudgetLedger
from src.ugl_net.llm_teacher.pilot_evaluation import ACCEPTANCE, acceptance, evaluate_population
from src.ugl_net.llm_teacher.response_validation import validate_response
from src.ugl_net.llm_teacher.teacher_cache import build_cache, eligibility, smooth_targets
from tests.ugl_net._mock_openai import ABSTAIN, KEEP, SWITCH, MockClient, mock_body
from tests.ugl_net.test_teacher_budget import CFG, PRICING

BCFG = dict(CFG, batch={"completion_window": "24h", "output_expires_after_s": 86400})


def test_response_statuses():
    assert validate_response(mock_body(KEEP))["status"] == "VALID"
    assert validate_response(mock_body(SWITCH))["decision"] == "SWITCH"
    assert validate_response(mock_body(ABSTAIN))["status"] == "ABSTAIN"
    assert validate_response(mock_body(dict(KEEP, candidate_index=2)))["status"] == "INVALID_SCHEMA"
    assert validate_response(mock_body(dict(KEEP, switch_score=0.9)))["status"] == "INCONSISTENT"
    assert validate_response(mock_body(dict(SWITCH, candidate_index=0)))["status"] == "INCONSISTENT"
    assert validate_response(mock_body(dict(KEEP, switch_score=1.5)))["status"] == "INVALID_SCHEMA"
    assert validate_response(mock_body(dict(ABSTAIN, switch_score=0.5)))["status"] == "INCONSISTENT"
    assert validate_response(mock_body(dict(KEEP, evidence_codes=["PAINT_COLOUR"])))["status"] == "INVALID_SCHEMA"
    assert validate_response(mock_body(KEEP, status="incomplete", incomplete="max_output_tokens"))["status"] == "INCOMPLETE"
    assert validate_response(mock_body(refusal="cannot help"))["status"] == "REFUSAL"
    assert validate_response(mock_body(raw_text='{"decision": "KEEP"'))["status"] == "INVALID_JSON"
    assert validate_response(None, {"code": "server_error"})["status"] == "API_ERROR"
    r = validate_response(mock_body(KEEP, usage=(700, 300, 250)))
    assert r["usage"]["reasoning_tokens"] == 250 and r["usage"]["output_tokens"] == 300


def _items(n):
    pay = {"payload_version": "teacher_payload_v1"}
    return [(f"s{i:012x}", "Toronto-3D", pay, f"h{i}") for i in range(n)]


def test_batch_out_of_order_duplicate_and_reconcile():
    root = Path(tempfile.mkdtemp())
    L = BudgetLedger(root / "ledger.jsonl", 4.5, 0.2, PRICING)
    decide = lambda cid: SWITCH if int(cid[1:], 16) % 3 == 0 else (ABSTAIN if int(cid[1:], 16) % 3 == 1 else KEEP)  # noqa
    cl = MockClient(decide=decide, shuffle=True, duplicate=True)
    br = BatchRun(BCFG, L, root, "pilot_T_0001", "pilot")
    br.prepare(_items(30))
    br.reserve()
    br.submit(cl)
    br.submit(cl)                                   # idempotent: no second provider batch
    assert cl.created == 1
    br.poll(cl)
    recs, chk = br.results()
    assert chk["duplicates"] and not chk["unknown_ids"]
    for cid, r in recs.items():                     # joined by custom_id, not by line order
        assert r["decision"] == decide(cid)["decision"]
    st = br.reconcile()
    assert st["phase"] == "RECONCILED"
    s = L.summary()
    assert s["unresolved_reservations_usd"] == 0 and abs(s["reconciled_cost_usd"] - 30 * (500 * 0.5e-6 + 80 * 2.5e-6)) < 1e-9


def test_interrupted_submission_recovered_not_resubmitted():
    root = Path(tempfile.mkdtemp())
    L = BudgetLedger(root / "ledger.jsonl", 4.5, 0.2, PRICING)
    cl = MockClient()
    br = BatchRun(BCFG, L, root, "gen_T_0001", "generation")
    br.prepare(_items(5))
    br.reserve()
    br.submit(cl)
    st = br.state
    st.update(phase="SUBMITTING", batch_id=None)   # simulate crash after provider creation, before state write
    br.state_path.write_text(__import__("json").dumps(st))
    br.submit(cl)
    assert cl.created == 1 and br.state["phase"] == "SUBMITTED"


def test_eligibility_and_cache_summary():
    man = {"a": {"ground_truth": "Car", "top1": "Road", "top2": "Car", "dataset": "T", "scene": "L1", "voxel_local": 1},
           "b": {"ground_truth": "Road", "top1": "Road", "top2": "Car", "dataset": "T", "scene": "L1", "voxel_local": 2},
           "c": {"ground_truth": "Fence", "top1": "Road", "top2": "Car", "dataset": "T", "scene": "L1", "voxel_local": 3},
           "d": {"ground_truth": "Car", "top1": "Road", "top2": "Car", "dataset": "T", "scene": "L1", "voxel_local": 4}}
    recs = {"a": validate_response(mock_body(SWITCH)), "b": validate_response(mock_body(SWITCH)),
            "c": validate_response(mock_body(SWITCH)), "d": validate_response(mock_body(ABSTAIN))}
    assert eligibility(recs["a"], man["a"])[0] and not eligibility(recs["b"], man["b"])[0]
    rows, s = build_cache(recs, man, {"model": "m"})
    assert s["accepted"] == 1 and s["incorrect_teacher_decisions"] == 1 and s["gt_outside_top2"] == 1 \
        and s["abstained"] == 1


def test_smooth_targets_group_means_and_fallback():
    rows = [{"gt_binary": 1, "pair": "A->B", "switch_score": s} for s in np.linspace(0.6, 0.9, 12)] + \
           [{"gt_binary": 1, "pair": "C->D", "switch_score": 0.99}] + \
           [{"gt_binary": 0, "pair": "A->B", "switch_score": s} for s in np.linspace(0.05, 0.3, 12)]
    q, st = smooth_targets(rows, min_group=10)
    assert abs(q[0] - np.mean(np.linspace(0.6, 0.9, 12))) < 1e-9 and q[0] == q[11]      # no sample-specific variation
    assert abs(q[12] - np.mean([r["switch_score"] for r in rows if r["gt_binary"] == 1])) < 1e-9   # fallback
    assert st["fallback_records"] == 1


def test_population_metrics_and_acceptance_rule():
    rng = np.random.default_rng(0)
    n = 170
    man = [{"ground_truth": "Car" if i % 4 == 0 else "Road", "top1": "Road", "top2": "Car"} for i in range(n)]
    good = [validate_response(mock_body(SWITCH if m["ground_truth"] == "Car" else KEEP)) for m in man]
    e2 = rng.random((3, n))
    ev = evaluate_population(good, man, e2, np.ones(n, bool), rng.random(n), 0.1, boot=200)
    assert ev["teacher"]["accuracy"] == 1.0 and ev["teacher"]["harmful"] == 0
    assert acceptance(ev, 5000)["decision"] == "PASS"
    assert acceptance(ev, 100)["decision"] == "FAIL"                                     # criterion 7
    bad = [validate_response(mock_body(ABSTAIN))] * n
    ev2 = evaluate_population(bad, man, e2, np.ones(n, bool), rng.random(n), 0.1, boot=200)
    a2 = acceptance(ev2, 5000)
    assert a2["decision"] == "FAIL" and not a2["criteria"]["2_coverage"]
    few = [dict(m, ground_truth="Road") for m in man]                                   # no recoverable anchors
    ev3 = evaluate_population(good, few, e2, np.ones(n, bool), rng.random(n), 0.1, boot=200)
    assert acceptance(ev3, 5000)["decision"] == "INCONCLUSIVE"


def test_acceptance_rule_code_equals_predeclared_config():
    import yaml
    from src.ugl_net.common import PROJECT_ROOT
    cfg = yaml.safe_load(open(PROJECT_ROOT / "configs/ugl_net/teacher_openai.yaml"))
    assert cfg["acceptance"] == ACCEPTANCE   # the frozen config (S07) records the YAML block; both must agree


def test_mock_sync_and_batch_paths_never_store():
    from tests.ugl_net._mock_openai import KEEP, MockClient
    c = MockClient(decide=lambda x: KEEP)
    try:
        c.responses.create(store=True, input=[{"content": [{"text": "x"}]}])
        raise RuntimeError("mock accepted store=True")
    except AssertionError:
        pass


def test_credential_context_owner_acceptance_is_separate_from_private_flag():
    from src.ugl_net.llm_teacher.openai_client import credential_context
    assert credential_context({})["status"] == "NOT_ACCEPTED"
    ra = {"shared_account_credential_risk_accepted": True, "accepted_by": "owner", "date": "2026-12-12", "scope": "x"}
    c = credential_context({"private_execution_context_confirmed": False, "owner_risk_acceptance": ra})
    assert c["status"] == "OWNER_ACCEPTED_SHARED_ACCOUNT_RISK" and c["private_execution_context"] is False
    assert credential_context({"owner_risk_acceptance": dict(ra, accepted_by=None)})["status"] == "NOT_ACCEPTED"


def _ledger(d):
    import yaml
    from src.ugl_net.common import PROJECT_ROOT
    cfg = yaml.safe_load(open(PROJECT_ROOT / "configs/ugl_net/teacher_openai.yaml"))
    return cfg, BudgetLedger(Path(d) / "l.jsonl", 4.5, 0.2, cfg["pricing"])


def test_single_request_error_accounting():
    from types import SimpleNamespace as NS
    from src.ugl_net.llm_teacher.openai_client import single_request
    from src.ugl_net.llm_teacher.pipeline import synthetic_payload

    class Err(Exception):
        def __init__(self, code=None):
            super().__init__("boom")
            if code:
                self.status_code = code

    with tempfile.TemporaryDirectory() as d:
        cfg, L = _ledger(d)
        pay = synthetic_payload()
        for i, exc in enumerate([Err(), Err(429), Err(503)]):
            def raise_(**kw):
                raise exc
            cl = NS(responses=NS(create=raise_))
            r = single_request(cl, L, cfg, f"e{i}", f"c{i}", "Toronto-3D", pay, "h")
            assert "error" in r
        e = L.entries()
        assert e["e0"]["status"] == "AMBIGUOUS" and e["e2"]["status"] == "AMBIGUOUS"   # possibly processed: kept
        assert e["e1"]["status"] == "RECONCILED" and e["e1"]["actual_usd"] == 0.0      # 429: not billed
        assert L.summary()["unresolved_reservations_usd"] > 0


def test_batch_reserve_idempotent_after_crash_between_ledger_and_state():
    from src.ugl_net.llm_teacher.pipeline import synthetic_payload
    with tempfile.TemporaryDirectory() as d:
        cfg, L = _ledger(d)
        pay = synthetic_payload()
        br = BatchRun(cfg, L, Path(d), "k1", "generation", log=lambda *a: None)
        st = br.prepare([("c1", "Toronto-3D", pay, "h")])
        L.reserve("k1", kind="generation", mode="batch", model=cfg["model"], prompt_version="v",
                  input_tokens_est=st["input_tokens_est_max"], max_output_tokens=600, n_requests=1,
                  custom_ids=["c1"], payload_hashes=["h"])          # ledger written, state still PREPARED (crash)
        assert br.reserve()["phase"] == "RESERVED"                   # no duplicate-reservation error
        assert len(L.entries()) == 1


def test_prompt_development_never_resends_after_crash():
    from src.ugl_net.llm_teacher import pipeline as pl
    from tests.ugl_net._mock_openai import KEEP, MockClient
    with tempfile.TemporaryDirectory() as d:
        cfg, L = _ledger(d)
        c = pl.Ctx(cfg, L, Path(d), synthetic=True, log=lambda *a: None)
        pays, _ = pl._rows("Toronto3D", role="prompt_development")
        first_key = f"dev_Toronto3D_it1_{pays[0]['sample_id']}"
        L.reserve(first_key, kind="prompt_development", mode="standard", model=cfg["model"], prompt_version="v",
                  input_tokens_est=3000, max_output_tokens=600, custom_ids=["x"], payload_hashes=["h"])
        mc = MockClient(decide=lambda x: KEEP)
        summ = pl.prompt_development(c, "Toronto3D", mc)
        assert mc.sync_calls == len(pays) - 1                          # the interrupted request was not re-sent
        assert summ["status_counts"].get("MISSING") == 1
        assert mc.sync_calls == len(pays) - 1 and pl.prompt_development(c, "Toronto3D", mc) and mc.sync_calls == len(pays) - 1
