"""Stage 07 Revised: generic semantic-prior requests (payload boundaries, schema, validation, resolution, budget,
duplicate prevention) with a SYNTHETIC mock client — no API call, no charge."""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

from src.ugl_net.common import class_names
from src.ugl_net.cpar import semantic_generation as sg
from src.ugl_net.cpar import semantic_prompts as sp
from src.ugl_net.cpar.feature_groups import GROUP_IDS
from src.ugl_net.cpar.prior_bank import all_pairs
from src.ugl_net.cpar.semantic_schema import parse_record, validate_generation
from src.ugl_net.llm_teacher.budget import BudgetLedger
from tests.ugl_net._mock_openai import MockClient, mock_body

PRICING = {"version": "test", "standard": {"input": 1.0, "output": 5.0}, "batch": {"input": 0.5, "output": 2.5},
           "long_context_threshold_tokens": 272000}


def _gen(pair, r=3):
    return {"pair_id": pair, "feature_relevance": {g: {"rating": r if i % 2 else 1, "reason": "typical geometry"}
                                                   for i, g in enumerate(GROUP_IDS)},
            "xyz_distinguishability": "MODERATE", "limitations": ["partial views"], "unobservable_cues": ["color"]}


def _rev(pair, verdict="CONSISTENT"):
    return {"pair_id": pair, "checks": {c: True for c in ("physically_plausible", "ratings_match_group_definitions",
                                                          "relies_on_unavailable_modality", "strong_ratings_justified",
                                                          "exceptions_contradict_absolute_claims",
                                                          "confuses_local_and_whole_object_geometry")},
            "verdict": verdict, "flagged_groups": [], "issues": []}


def test_payload_contains_only_generic_content():
    for ds in ("Toronto3D", "ParisLille3D"):
        for p in all_pairs(class_names(ds)):
            pay = sp.gen_payload(ds, p)
            assert set(pay) == {"task", "pair_id", "class_a", "class_b", "sensing", "feature_groups", "rating_scale"}
            txt = sp.canonical(pay) + sp.GEN_INSTRUCTIONS
            assert not re.search(r"toronto|paris|lille|ajaccio|dijon|/media|outputs/|sk-|\.npy|L00\d", txt, re.I)
            nums = set(re.findall(r"\d+(?:\.\d+)?", sp.canonical(pay)))
            assert nums <= {"0", "1", "2", "3", "4", "5", "6", "16", "32"}, nums
            b = sg.request_body("gen", pay)
            assert b["store"] is False and b["model"] == "gpt-6.1-terra" and b["text"]["format"]["strict"] is True
            assert set(b) == {"model", "instructions", "input", "text", "reasoning", "max_output_tokens", "store"}


def test_schema_requires_every_group_once():
    s = sg.request_body("gen", sp.gen_payload("Toronto3D", "Building__Fence"))["text"]["format"]["schema"]
    fr = s["properties"]["feature_relevance"]
    assert fr["required"] == GROUP_IDS and fr["additionalProperties"] is False


def test_validation_good_and_bad():
    p = "Building__Fence"
    assert validate_generation(_gen(p), p)[0] == "VALID"
    bad = _gen(p)
    bad["feature_relevance"]["linearity"]["rating"] = 5
    assert validate_generation(bad, p)[0] == "INVALID_SCHEMA"
    assert validate_generation(_gen("Car__Fence"), p)[0] == "INVALID_SCHEMA"
    miss = _gen(p)
    del miss["feature_relevance"]["density"]
    assert validate_generation(miss, p)[0] == "INVALID_SCHEMA"
    r = parse_record(mock_body(_gen(p), status="incomplete", incomplete="max_output_tokens"), None, p, "gen")
    assert r["status"] == "INCOMPLETE"
    assert parse_record(mock_body(raw_text="{bad"), None, p, "gen")["status"] == "INVALID_JSON"


def test_resolution_rules():
    ds = "Toronto3D"
    pairs = all_pairs(class_names(ds))
    gen = {sg.cid("gen", ds, p): {"status": "VALID", "entry": {"ratings": [3] * 10}} for p in pairs}
    gen[sg.cid("gen", ds, pairs[0])] = {"status": "INVALID_SCHEMA", "entry": None}
    gen[sg.cid("gen", ds, pairs[1])] = {"status": "INVALID_SCHEMA", "entry": None}
    retry = {sg.cid("retry", ds, pairs[0]): {"status": "VALID", "entry": {"ratings": [4] * 10}},
             sg.cid("retry", ds, pairs[1]): {"status": "INCOMPLETE", "entry": None}}
    rev = {sg.cid("rev", ds, p): {"status": "VALID", "entry": {"verdict": "CONSISTENT"}} for p in pairs}
    rev[sg.cid("rev", ds, pairs[2])] = {"status": "VALID", "entry": {"verdict": "MAJOR_CONTRADICTION"}}
    rev[sg.cid("rev", ds, pairs[3])] = {"status": "VALID", "entry": {"verdict": "MAJOR_CONTRADICTION"}}
    regen = {sg.cid("regen", ds, pairs[2]): {"status": "VALID", "entry": {"ratings": [1] * 10}}}
    ratings, prov, stats = sg.resolve(gen, retry, rev, regen)
    T = prov[ds]
    assert T[pairs[0]]["source"] == "retry" and ratings[ds][pairs[0]] == [4] * 10
    assert T[pairs[1]]["source"] == "neutral_fallback" and ratings[ds][pairs[1]] == [2] * 10
    assert T[pairs[2]]["source"] == "regenerated_after_review" and ratings[ds][pairs[2]] == [1] * 10
    assert T[pairs[3]]["source"] == "neutral_fallback"
    assert stats[ds]["fallback"] == 2 and stats[ds]["incomplete_bank"] is True     # 2/28 > 5 %
    assert stats["ParisLille3D"]["fallback"] == 36                                  # no records at all


def _setup(tmp):
    L = BudgetLedger(tmp / "ledger.jsonl", 2.0, 0.1, PRICING)
    sg.ledger = lambda: L
    return L


def test_batch_round_mock_budget_and_duplicates():
    tmp = Path(tempfile.mkdtemp())
    orig = sg.ledger
    try:
        L = _setup(tmp)
        rows = sg.gen_rows({"Toronto3D": all_pairs(class_names("Toronto3D"))[:5]})
        cl = MockClient(decide=lambda c: _gen(sg.parse_cid(c)[2]))
        recs = sg.run_round("s07r_gen", "s07r_generation", rows, cl, cap=2.0, root=tmp, log=lambda *_: None)
        assert len(recs) == 5 and all(r["status"] == "VALID" for r in recs.values())
        e = L.entries()["s07r_gen"]
        assert e["status"] == "RECONCILED" and e["actual_usd"] > 0 and cl.created == 1
        recs2 = sg.run_round("s07r_gen", "s07r_generation", rows, cl, cap=2.0, root=tmp, log=lambda *_: None)
        assert cl.created == 1 and len(recs2) == 5, "a reconciled batch is never resubmitted"
        try:
            sg.run_round("s07r_x", "s07r_generation", rows, cl, cap=2.0, root=tmp, log=lambda *_: None)
            raise AssertionError("duplicate custom ids accepted")
        except Exception as ex:  # noqa: BLE001
            assert "already reserved" in str(ex) or "custom ids" in str(ex)
        big = sg.gen_rows({"ParisLille3D": all_pairs(class_names("ParisLille3D"))})
        try:
            sg.run_round("s07r_big", "s07r_generation", big, cl, cap=sg.stage_committed(L) + 1e-4, root=tmp,
                         log=lambda *_: None)
            raise AssertionError("stage cap not enforced")
        except sg.StageCapExceeded:
            pass
        assert "s07r_big" not in L.entries() and cl.created == 1
    finally:
        sg.ledger = orig


def test_review_payload_and_regeneration_payload_are_generic():
    p = "Building__Fence"
    entry = validate_generation(_gen(p), p)[2]
    rp = sp.review_payload("Toronto3D", p, entry)
    assert list(rp["entry_under_review"]["feature_relevance"]) == GROUP_IDS
    gp = sp.regen_payload("Toronto3D", p, entry, {"flagged_groups": ["density"], "issues": ["x"]})
    assert gp["review_feedback"]["flagged_groups"] == ["density"]
    txt = json.dumps(gp)
    assert "sk-" not in txt and "Toronto" not in txt


def test_paid_gate_closed_without_env():
    import os
    os.environ.pop("UGL_ALLOW_PAID_API", None)
    ok, why = sg.paid_gate(2.0)
    assert not ok and any("UGL_ALLOW_PAID_API" in w for w in why)
