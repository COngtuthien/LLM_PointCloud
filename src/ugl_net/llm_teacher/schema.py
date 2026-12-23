"""Strict Structured Outputs schema for the teacher (Responses API text.format json_schema, strict=true).

All properties required; additionalProperties false; nullable fields use type arrays. ABSTAIN <=> candidate_index
null and switch_score null. switch_score is the teacher's EXPRESSED preference for switching (not a logit, not a
calibrated probability).
"""
from __future__ import annotations

SCHEMA_VERSION = "teacher_output_v1"
DECISIONS = ("KEEP", "SWITCH", "ABSTAIN")
EVIDENCE_CODES = ("LOCAL_GEOMETRY", "RELATIVE_HEIGHT", "VERTICAL_STRUCTURE", "PLANAR_SURFACE", "ELONGATED_STRUCTURE",
                  "NEIGHBOR_SUPPORT", "LOCAL_DENSITY", "SPATIAL_CONTEXT", "MODEL_CONFIDENCE", "CONFLICTING_EVIDENCE",
                  "INSUFFICIENT_GEOMETRY")

SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": list(DECISIONS)},
        "candidate_index": {"type": ["integer", "null"], "enum": [0, 1, None]},
        "switch_score": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
        "evidence_codes": {"type": "array", "items": {"type": "string", "enum": list(EVIDENCE_CODES)},
                           "minItems": 1, "maxItems": 4},
        "evidence_sufficient": {"type": "boolean"},
    },
    "required": ["decision", "candidate_index", "switch_score", "evidence_codes", "evidence_sufficient"],
    "additionalProperties": False,
}


def text_format():
    return {"format": {"type": "json_schema", "name": "ugl_teacher_decision", "strict": True, "schema": SCHEMA}}
