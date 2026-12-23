"""Stage 06 API / financial safety: credentials, redaction, allowlist, reservations, concurrency, reasoning tokens,
batch worst case, retries, ambiguity, duplicate prevention, ledger recovery, over-budget rejection, paid gates."""
from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path

from src.ugl_net.llm_teacher import openai_client as oc
from src.ugl_net.llm_teacher.budget import BudgetExceeded, BudgetLedger, LedgerError, worst_case_cost

PRICING = {"version": "test", "standard": {"input": 1.0, "output": 5.0}, "batch": {"input": 0.5, "output": 2.5},
           "long_context_threshold_tokens": 272000}
CFG = {"model": "gpt-6.1-terra", "model_allowlist": ["gpt-6.1-terra"], "reasoning_effort": "low",
       "max_output_tokens": 600, "key_file": "/nonexistent/key", "budget": {"token_estimate": {
           "bytes_per_token": 2.0, "margin": 1.15, "overhead_tokens": 64}}}


def _ledger(budget=1.0, reserve=0.1):
    d = Path(tempfile.mkdtemp())
    return BudgetLedger(d / "ledger.jsonl", budget, reserve, PRICING)


def _raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


def test_missing_key_and_redaction():
    assert oc.check_key_file(Path("/nonexistent/key"))["exists"] is False
    _raises(oc.CredentialError, oc.read_key, CFG)
    s = oc.redact("error with key sk-proj-ABCDEFGH1234 in message")
    assert "ABCDEFGH" not in s and "REDACTED" in s


def test_key_file_mode_check():
    if os.name == "nt":
        return
    d = Path(tempfile.mkdtemp())
    os.chmod(d, 0o700)
    k = d / "key"
    k.write_text("sk-test")
    os.chmod(k, 0o644)
    assert not oc.check_key_file(k)["ok"]
    os.chmod(k, 0o600)
    assert oc.check_key_file(k)["ok"]


def test_model_allowlist_and_request_body():
    body = oc.request_body(CFG, "Toronto-3D", {"a": 1})
    assert body["store"] is False and body["model"] == "gpt-6.1-terra" and body["text"]["format"]["strict"] is True
    assert "tools" not in body
    _raises(oc.NotAuthorized, oc.request_body, dict(CFG, model="gpt-other"), "Toronto-3D", {"a": 1})


def test_reservation_and_over_budget_rejection():
    L = _ledger(1.0, 0.1)
    c = L.reserve("a", kind="t", mode="standard", model="m", prompt_version="p", input_tokens_est=1000,
                  max_output_tokens=600)
    assert abs(c - (1000e-6 + 600 * 5e-6)) < 1e-12
    _raises(BudgetExceeded, L.reserve, "big", kind="t", mode="standard", model="m", prompt_version="p",
            input_tokens_est=10 ** 6, max_output_tokens=600)
    assert "big" not in L.entries()   # nothing recorded on rejection
    s = L.summary()
    assert abs(s["unresolved_reservations_usd"] - c) < 1e-12 and s["reconciled_cost_usd"] == 0


def test_concurrent_reservations_never_exceed_budget():
    L = _ledger(0.05, 0.0)
    per = worst_case_cost(PRICING, "standard", 1000, 600)   # 0.004
    ok = []

    def go(i):
        try:
            L.reserve(f"r{i}", kind="t", mode="standard", model="m", prompt_version="p", input_tokens_est=1000,
                      max_output_tokens=600)
            ok.append(i)
        except BudgetExceeded:
            pass
    th = [threading.Thread(target=go, args=(i,)) for i in range(40)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert len(ok) == int(0.05 // per) and L.summary()["unresolved_reservations_usd"] <= 0.05 + 1e-12


def test_reasoning_tokens_and_batch_worst_case():
    L = _ledger(5.0, 0.0)
    L.reserve("b", kind="batch", mode="batch", model="m", prompt_version="p", input_tokens_est=1500,
              max_output_tokens=600, n_requests=100)
    e = L.entries()["b"]
    assert abs(e["reserved_usd"] - 100 * (1500 * 0.5e-6 + 600 * 2.5e-6)) < 1e-12
    # output_tokens INCLUDE reasoning tokens: 300 output of which 250 reasoning are billed as 300 output tokens
    cost = L.reconcile("b", mode="batch", input_tokens=150000, output_tokens=30000, reasoning_tokens=25000)
    assert abs(cost - (150000 * 0.5e-6 + 30000 * 2.5e-6)) < 1e-12
    s = L.summary()
    assert s["reasoning_tokens"] == 25000 and s["unresolved_reservations_usd"] == 0


def test_retry_ambiguous_duplicate_and_release():
    L = _ledger(1.0, 0.0)
    L.reserve("x", kind="t", mode="standard", model="m", prompt_version="p", input_tokens_est=100,
              max_output_tokens=100, custom_ids=["s1"])
    L.retry("x")
    L.retry("x")
    _raises(LedgerError, L.retry, "x")                  # at most two retries
    L.ambiguous("x", "timeout")
    assert L.entries()["x"]["status"] == "AMBIGUOUS" and L.summary()["unresolved_reservations_usd"] > 0
    _raises(LedgerError, L.reserve, "x", kind="t", mode="standard", model="m", prompt_version="p",
            input_tokens_est=1, max_output_tokens=1)    # duplicate entry
    _raises(LedgerError, L.reserve, "y", kind="t", mode="standard", model="m", prompt_version="p",
            input_tokens_est=1, max_output_tokens=1, custom_ids=["s1"])   # duplicate custom id
    L.reconcile("x", mode="standard", input_tokens=100, output_tokens=50)
    _raises(LedgerError, L.release, "x", "late")         # no event after terminal state


def test_ledger_recovery_after_torn_write():
    L = _ledger(1.0, 0.0)
    L.reserve("a", kind="t", mode="standard", model="m", prompt_version="p", input_tokens_est=100, max_output_tokens=10)
    with open(L.path, "a") as f:
        f.write('{"event": "reserve", "entry_id": "b", "trunc')   # crash mid-write
    L2 = BudgetLedger(L.path, 1.0, 0.0, PRICING)
    assert set(L2.entries()) == {"a"} and L2.entries()["a"]["status"] == "RESERVED"


def test_paid_execution_gates_closed_by_default():
    os.environ.pop("UGL_ALLOW_PAID_API", None)
    ok, why = oc.paid_execution_allowed(CFG, {"datasets": {}}, "Toronto3D")
    assert not ok and any("not authorised" in w for w in why) and any("private execution" in w for w in why)
    auth = {"private_execution_context_confirmed": True, "datasets": {"Toronto3D": {
        "external_processing_authorized": True, "determined_by": "x", "date": "y"}}}
    ok, why = oc.paid_execution_allowed(CFG, auth, "Toronto3D")
    assert not ok and any("basis missing" in w for w in why)
