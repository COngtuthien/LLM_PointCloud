"""Strict Structured Outputs schemas (Responses API, json_schema strict=true) and deterministic validators for the
generic class-pair semantic prior (generation) and its consistency review.

Group coverage is enforced by the schema itself: feature_relevance is an object with exactly one required property
per frozen feature group (no duplicates, no unknown groups possible); the validator re-checks everything.
"""
from __future__ import annotations

import json
import re

from src.ugl_net.cpar.feature_groups import GROUP_IDS
from src.ugl_net.llm_teacher.response_validation import extract_response

GEN_SCHEMA_VERSION = "cpar_semantic_prior_output_v1"
REV_SCHEMA_VERSION = "cpar_semantic_review_output_v1"
DISTINGUISHABILITY = ("LOW", "MODERATE", "HIGH", "INSUFFICIENT_EVIDENCE")
VERDICTS = ("CONSISTENT", "MINOR_ISSUES", "MAJOR_CONTRADICTION")
CHECKS = ("physically_plausible", "ratings_match_group_definitions", "relies_on_unavailable_modality",
          "strong_ratings_justified", "exceptions_contradict_absolute_claims", "confuses_local_and_whole_object_geometry")
MODALITY_RE = re.compile(r"\b(colou?r|rgb|intensity|reflectan\w*|imagery|image|texture|material|paint\w*)\b", re.I)
DATASET_RE = re.compile(r"(\d+\s*%|\bdataset\b|toronto|paris|lille|ajaccio|dijon)", re.I)


def gen_schema():
    rel = {"type": "object", "properties": {"rating": {"type": "integer", "enum": [0, 1, 2, 3, 4]},
                                            "reason": {"type": "string"}},
           "required": ["rating", "reason"], "additionalProperties": False}
    return {"type": "object",
            "properties": {"pair_id": {"type": "string"},
                           "feature_relevance": {"type": "object", "properties": {g: rel for g in GROUP_IDS},
                                                 "required": list(GROUP_IDS), "additionalProperties": False},
                           "xyz_distinguishability": {"type": "string", "enum": list(DISTINGUISHABILITY)},
                           "limitations": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                           "unobservable_cues": {"type": "array", "items": {"type": "string"}, "maxItems": 6}},
            "required": ["pair_id", "feature_relevance", "xyz_distinguishability", "limitations", "unobservable_cues"],
            "additionalProperties": False}


def rev_schema():
    return {"type": "object",
            "properties": {"pair_id": {"type": "string"},
                           "checks": {"type": "object", "properties": {c: {"type": "boolean"} for c in CHECKS},
                                      "required": list(CHECKS), "additionalProperties": False},
                           "verdict": {"type": "string", "enum": list(VERDICTS)},
                           "flagged_groups": {"type": "array", "items": {"type": "string", "enum": list(GROUP_IDS)},
                                              "maxItems": len(GROUP_IDS)},
                           "issues": {"type": "array", "items": {"type": "string"}, "maxItems": 5}},
            "required": ["pair_id", "checks", "verdict", "flagged_groups", "issues"], "additionalProperties": False}


def text_format(kind):
    s, n = (gen_schema(), "cpar_semantic_prior") if kind == "gen" else (rev_schema(), "cpar_semantic_review")
    return {"format": {"type": "json_schema", "name": n, "strict": True, "schema": s}}


def _envelope(body, error):
    if body is None:
        return None, {"status": "API_ERROR" if error else "MISSING", "reason": str((error or {}).get("code") or
                      (error or {}).get("message") or "no output"), "usage": None, "model": None}
    r = extract_response(body)
    base = {"usage": r["usage"], "model": r["model"]}
    if r["refusal"]:
        return None, {**base, "status": "REFUSAL", "reason": "refusal"}
    if r["api_status"] == "incomplete" or r["incomplete_reason"]:
        return None, {**base, "status": "INCOMPLETE", "reason": r["incomplete_reason"] or "incomplete"}
    if r["api_status"] not in (None, "completed"):
        return None, {**base, "status": "API_ERROR", "reason": f"status {r['api_status']}"}
    if not r["text"]:
        return None, {**base, "status": "INCOMPLETE", "reason": "no_output_text"}
    try:
        return json.loads(r["text"]), {**base, "status": None, "reason": None}
    except json.JSONDecodeError:
        return None, {**base, "status": "INVALID_JSON", "reason": "json"}


def validate_generation(obj, expected_pair):
    """-> (status, reason, parsed entry | None, qc flags)."""
    if not isinstance(obj, dict) or set(obj) != {"pair_id", "feature_relevance", "xyz_distinguishability",
                                                 "limitations", "unobservable_cues"}:
        return "INVALID_SCHEMA", "keys", None, {}
    if obj["pair_id"] != expected_pair:
        return "INVALID_SCHEMA", "pair_id", None, {}
    fr = obj["feature_relevance"]
    if not isinstance(fr, dict) or set(fr) != set(GROUP_IDS):
        return "INVALID_SCHEMA", "groups", None, {}
    ratings = []
    for g in GROUP_IDS:
        e = fr[g]
        if not isinstance(e, dict) or set(e) != {"rating", "reason"}:
            return "INVALID_SCHEMA", f"group {g}", None, {}
        r = e["rating"]
        if not isinstance(r, int) or isinstance(r, bool) or not 0 <= r <= 4:
            return "INVALID_SCHEMA", f"rating {g}", None, {}
        if not isinstance(e["reason"], str) or not e["reason"].strip():
            return "INVALID_SCHEMA", f"reason {g}", None, {}
        ratings.append(r)
    if obj["xyz_distinguishability"] not in DISTINGUISHABILITY:
        return "INVALID_SCHEMA", "distinguishability", None, {}
    for k in ("limitations", "unobservable_cues"):
        if not isinstance(obj[k], list) or any(not isinstance(x, str) for x in obj[k]):
            return "INVALID_SCHEMA", k, None, {}
    strong_modality = [g for g in GROUP_IDS if fr[g]["rating"] >= 3 and MODALITY_RE.search(fr[g]["reason"])]
    texts = [fr[g]["reason"] for g in GROUP_IDS] + obj["limitations"]
    qc = {"strong_rating_reason_mentions_unobservable_modality": strong_modality,
          "dataset_specific_wording": [t[:80] for t in texts if DATASET_RE.search(t)],
          "all_ratings_equal": len(set(ratings)) == 1}
    entry = {"ratings": ratings, "reasons": {g: fr[g]["reason"] for g in GROUP_IDS},
             "xyz_distinguishability": obj["xyz_distinguishability"], "limitations": obj["limitations"],
             "unobservable_cues": obj["unobservable_cues"]}
    return "VALID", None, entry, qc


def validate_review(obj, expected_pair):
    if not isinstance(obj, dict) or set(obj) != {"pair_id", "checks", "verdict", "flagged_groups", "issues"}:
        return "INVALID_SCHEMA", "keys", None
    if obj["pair_id"] != expected_pair or obj["verdict"] not in VERDICTS:
        return "INVALID_SCHEMA", "pair_or_verdict", None
    if not isinstance(obj["checks"], dict) or set(obj["checks"]) != set(CHECKS) or \
            any(not isinstance(v, bool) for v in obj["checks"].values()):
        return "INVALID_SCHEMA", "checks", None
    if any(g not in GROUP_IDS for g in obj["flagged_groups"]) or any(not isinstance(x, str) for x in obj["issues"]):
        return "INVALID_SCHEMA", "flags", None
    return "VALID", None, {k: obj[k] for k in ("checks", "verdict", "flagged_groups", "issues")}


def parse_record(body, error, expected_pair, kind):
    obj, env = _envelope(body, error)
    if env["status"] is not None:
        return {**env, "entry": None, "qc": {}}
    if kind == "gen":
        st, why, entry, qc = validate_generation(obj, expected_pair)
    else:
        st, why, entry = validate_review(obj, expected_pair)
        qc = {}
    return {**env, "status": st, "reason": why, "entry": entry, "qc": qc}
