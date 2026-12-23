"""Validation of teacher responses. Only status VALID (KEEP/SWITCH) or ABSTAIN records are well-formed; every other
record is kept as a diagnostic and can never become a distillation target.

Statuses: VALID, ABSTAIN, REFUSAL, INCOMPLETE, INVALID_JSON, INVALID_SCHEMA, INCONSISTENT, API_ERROR, MISSING.
"""
from __future__ import annotations

import json

from src.ugl_net.llm_teacher.schema import DECISIONS, EVIDENCE_CODES

KEYS = {"decision", "candidate_index", "switch_score", "evidence_codes", "evidence_sufficient"}


def extract_response(body: dict) -> dict:
    """Responses API response object -> {status, text, refusal, usage, model, incomplete_reason}."""
    out = {"api_status": body.get("status"), "model": body.get("model"), "text": None, "refusal": None,
           "incomplete_reason": (body.get("incomplete_details") or {}).get("reason")}
    for item in body.get("output") or []:
        if item.get("type") != "message":
            continue
        for c in item.get("content") or []:
            if c.get("type") == "output_text":
                out["text"] = (out["text"] or "") + c.get("text", "")
            elif c.get("type") == "refusal":
                out["refusal"] = c.get("refusal", "refused")
    u = body.get("usage") or {}
    out["usage"] = {"input_tokens": int(u.get("input_tokens", 0) or 0),
                    "cached_input_tokens": int(((u.get("input_tokens_details") or {}).get("cached_tokens", 0)) or 0),
                    "output_tokens": int(u.get("output_tokens", 0) or 0),
                    "reasoning_tokens": int(((u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)) or 0)}
    return out


def validate_decision(obj) -> tuple[str, str | None]:
    if not isinstance(obj, dict) or set(obj) != KEYS:
        return "INVALID_SCHEMA", "keys"
    d, ci, sc, ev, suf = (obj[k] for k in ("decision", "candidate_index", "switch_score", "evidence_codes",
                                            "evidence_sufficient"))
    if d not in DECISIONS:
        return "INVALID_SCHEMA", "decision"
    if not isinstance(ev, list) or not 1 <= len(ev) <= 4 or any(e not in EVIDENCE_CODES for e in ev) \
            or len(set(ev)) != len(ev):
        return "INVALID_SCHEMA", "evidence_codes"
    if not isinstance(suf, bool):
        return "INVALID_SCHEMA", "evidence_sufficient"
    if ci is not None and (not isinstance(ci, int) or isinstance(ci, bool) or ci not in (0, 1)):
        return "INVALID_SCHEMA", "candidate_index"
    if sc is not None and (not isinstance(sc, (int, float)) or isinstance(sc, bool) or not 0.0 <= float(sc) <= 1.0):
        return "INVALID_SCHEMA", "switch_score_range"
    if d == "ABSTAIN":
        if ci is not None or sc is not None:
            return "INCONSISTENT", "abstain_with_candidate_or_score"
        return "ABSTAIN", None
    if ci is None or sc is None:
        return "INCONSISTENT", "missing_candidate_or_score"
    if d == "KEEP" and not (ci == 0 and float(sc) < 0.5):
        return "INCONSISTENT", "keep_vs_candidate_or_score"
    if d == "SWITCH" and not (ci == 1 and float(sc) >= 0.5):
        return "INCONSISTENT", "switch_vs_candidate_or_score"
    return "VALID", None


def validate_response(body: dict | None, error: dict | None = None) -> dict:
    """Full record for one request (body = Responses API response object, or None with `error`)."""
    if body is None:
        return {"status": "API_ERROR" if error else "MISSING", "reason": (error or {}).get("code") or
                (error or {}).get("message"), "decision": None, "usage": None, "model": None}
    r = extract_response(body)
    base = {"usage": r["usage"], "model": r["model"], "decision": None, "candidate_index": None,
            "switch_score": None, "evidence_codes": None, "evidence_sufficient": None}
    if r["refusal"]:
        return {**base, "status": "REFUSAL", "reason": "refusal"}
    if r["api_status"] == "incomplete" or r["incomplete_reason"]:
        return {**base, "status": "INCOMPLETE", "reason": r["incomplete_reason"] or "incomplete"}
    if r["api_status"] not in (None, "completed"):
        return {**base, "status": "API_ERROR", "reason": f"status {r['api_status']}"}
    if not r["text"]:
        return {**base, "status": "INCOMPLETE", "reason": "no_output_text"}
    try:
        obj = json.loads(r["text"])
    except json.JSONDecodeError:
        return {**base, "status": "INVALID_JSON", "reason": "json"}
    st, why = validate_decision(obj)
    rec = {**base, "status": st, "reason": why}
    if st in ("VALID", "ABSTAIN", "INCONSISTENT"):
        rec.update({k: obj.get(k) for k in KEYS})
    return rec


def is_well_formed(rec: dict) -> bool:
    return rec.get("status") in ("VALID", "ABSTAIN")
