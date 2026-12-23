"""Strict, label-free teacher payload (version teacher_payload_v1).

Built from the Stage 05B candidate payload (src/ugl_net/teacher_sample_preparation.build_payload, which reads the
frozen context descriptors of configs/ugl_net/common.yaml) and re-organised so that the teacher can tell OBSERVED
XYZ-derived geometry apart from MODEL-DERIVED predictions. Every key is checked against an exact allowlist tree;
anything else (ground truth, coordinates, scene names, paths, roles, free-form metadata) is rejected.

Precision: probabilities / shape descriptors 3 decimals; lengths in metres 2 decimals (voxel size 0.06 m); counts
as integers.
"""
from __future__ import annotations

import hashlib
import json
import re

PAYLOAD_VERSION = "teacher_payload_v1"
TAXONOMY = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
SHAPE = ("linearity", "planarity", "scattering", "verticality", "omnivariance", "eigenentropy", "principal_vertical")
HEIGHT_KEYS = ("above_local_min_k32", "below_local_max_k32", "above_column_min_2m", "below_column_max_2m",
               "above_column_min_5m")
SUPPORT_KEYS = tuple(f"{w}_k{k}" for k in (16, 32) for w in ("agree_top1", "agree_top2", "support_top1", "support_top2"))
SAMPLE_ID_RE = re.compile(r"^s[0-9a-f]{12}$")

# allowlist tree: dict -> nested spec; "num" / "int" / "class" / "str:<name>" leaves; ("list", n, leaf); "classmap"
ALLOWLIST = {
    "payload_version": "str:version",
    "sample_id": "str:sample_id",
    "taxonomy": "str:taxonomy",
    "candidates": {"top1": "class", "top2": "class"},
    "model_derived": {
        "probabilities": {"top1": "num", "top2": "num", "top3_class": "class", "top3": "num"},
        "margin_top1_minus_top2": "num",
        "normalised_entropy": "num",
        "neighbour_predicted_class_distribution_k32": "classmap",
        "neighbour_candidate_support": {k: "num" for k in SUPPORT_KEYS},
        "neighbour_mean_margin_k16": "num",
        "neighbour_distribution_entropy_k32": "num",
    },
    "observed_geometry": {
        "k16": {**{k: "num" for k in SHAPE}, "extent_std_m": ("list", 3, "num"), "radius_m": "num"},
        "k32": {**{k: "num" for k in SHAPE}, "extent_std_m": ("list", 3, "num"), "radius_m": "num"},
        "relative_height_m": {k: "num" for k in HEIGHT_KEYS},
        "voxels_in_2m_column": "int",
    },
}


def from_stage05b(p: dict, ds: str) -> dict:
    """Stage 05B payload -> teacher_payload_v1 (pure re-organisation + rounding; no new information)."""
    r3 = lambda v: round(float(v), 3)  # noqa: E731
    r2 = lambda v: round(float(v), 2)  # noqa: E731
    geo = {}
    for k in ("k16", "k32"):
        g = p["local_geometry"][k]
        geo[k] = {**{n: r3(g[n]) for n in SHAPE}, "extent_std_m": [r2(x) for x in g["extent_std_m"]],
                  "radius_m": r2(g["radius_m"])}
    pr = p["probabilities"]
    return {
        "payload_version": PAYLOAD_VERSION, "sample_id": p["sample_id"], "taxonomy": TAXONOMY[ds],
        "candidates": {"top1": p["candidates"]["top1"], "top2": p["candidates"]["top2"]},
        "model_derived": {
            "probabilities": {"top1": r3(pr["top1"]), "top2": r3(pr["top2"]), "top3_class": pr["top3_class"],
                              "top3": r3(pr["top3"])},
            "margin_top1_minus_top2": r3(p["margin"]), "normalised_entropy": r3(p["normalised_entropy"]),
            "neighbour_predicted_class_distribution_k32": {k: r3(v) for k, v in
                                                           p["neighbour_predicted_classes_k32"].items()},
            "neighbour_candidate_support": {k: r3(p["candidate_support"][k]) for k in SUPPORT_KEYS},
            "neighbour_mean_margin_k16": r3(p["neighbour_context"]["mean_margin_k16"]),
            "neighbour_distribution_entropy_k32": r3(p["neighbour_context"]["mean_distribution_entropy_k32"]),
        },
        "observed_geometry": {**geo, "relative_height_m": {k: r2(p["relative_height_m"][k]) for k in HEIGHT_KEYS},
                              "voxels_in_2m_column": int(p["local_density"]["voxels_in_2m_column"])},
    }


def validate(payload: dict, class_vocab) -> list[str]:
    """Return a list of violations (empty = valid). Exact key sets; types; class names from the vocabulary only."""
    bad: list[str] = []
    vocab = set(class_vocab)

    def leaf(v, spec, path):
        if spec == "num":
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v != v or abs(v) > 1e6:
                bad.append(f"{path}: not a finite number")
        elif spec == "int":
            if not isinstance(v, int) or isinstance(v, bool):
                bad.append(f"{path}: not an integer")
        elif spec == "class":
            if v not in vocab:
                bad.append(f"{path}: not a class name")
        elif spec == "str:version":
            if v != PAYLOAD_VERSION:
                bad.append(f"{path}: wrong payload version")
        elif spec == "str:sample_id":
            if not isinstance(v, str) or not SAMPLE_ID_RE.match(v):
                bad.append(f"{path}: sample id must be an anonymous 's'+12 hex id")
        elif spec == "str:taxonomy":
            if v not in TAXONOMY.values():
                bad.append(f"{path}: unknown taxonomy")
        elif spec == "classmap":
            if not isinstance(v, dict):
                bad.append(f"{path}: not a mapping")
            else:
                for k, x in v.items():
                    if k not in vocab:
                        bad.append(f"{path}.{k}: key is not a class name")
                    leaf(x, "num", f"{path}.{k}")
        elif isinstance(spec, tuple) and spec[0] == "list":
            if not isinstance(v, list) or len(v) != spec[1]:
                bad.append(f"{path}: list of length {spec[1]} expected")
            else:
                for i, x in enumerate(v):
                    leaf(x, spec[2], f"{path}[{i}]")
        elif isinstance(spec, dict):
            if not isinstance(v, dict):
                bad.append(f"{path}: object expected")
                return
            if set(v) != set(spec):
                extra, missing = sorted(set(v) - set(spec)), sorted(set(spec) - set(v))
                bad.append(f"{path}: keys not allowlisted {extra} / missing {missing}")
            for k in set(v) & set(spec):
                leaf(v[k], spec[k], f"{path}.{k}" if path else k)
        else:
            bad.append(f"{path}: unknown spec")

    leaf(payload, ALLOWLIST, "")
    if isinstance(payload, dict) and isinstance(payload.get("candidates"), dict):
        c = payload["candidates"]
        if c.get("top1") == c.get("top2"):
            bad.append("candidates: top1 == top2")
    return bad


def canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def payload_hash(payload: dict) -> str:
    return hashlib.sha256(canonical(payload).encode()).hexdigest()
