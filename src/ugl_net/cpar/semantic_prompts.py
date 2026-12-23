"""Fixed generation / review instructions and the request payloads for the generic class-pair semantic prior.

A payload contains ONLY: the two generic class names, concise independently written class definitions (below), the
frozen feature-group definitions, the XYZ-only sensing assumption, the rating scale and the task. No point-cloud
sample, descriptor value, label, dataset statistic, coordinate, prediction, dataset name, path or credential.
"""
from __future__ import annotations

import json

from src.ugl_net.common import class_names
from src.ugl_net.cpar.feature_groups import GROUP_IDS, describe_for_prompt

GEN_PROMPT_VERSION = "cpar_semantic_prior_v1"
REV_PROMPT_VERSION = "cpar_semantic_review_v1"
TAXONOMY = {"Toronto3D": "urban_street_taxonomy_A", "ParisLille3D": "urban_street_taxonomy_B"}

CLASS_DEFINITIONS = {
    "Toronto3D": {
        "Road": "Drivable road surface (asphalt or concrete), including its unpainted parts.",
        "Road_marking": "Painted markings on the road surface (lane lines, arrows, crosswalk stripes); physically a thin "
                        "paint layer lying on the road.",
        "Natural": "Vegetation: trees, shrubs, hedges, grass and other plants.",
        "Building": "Building structures, mainly facades and roof edges visible from the street.",
        "Utility_line": "Overhead power, telephone or tram cables and wires.",
        "Pole": "Vertical poles: utility poles, lamp posts, traffic-light and sign poles, with small attached parts.",
        "Car": "Cars and other road vehicles, parked or moving.",
        "Fence": "Fences, railings and similar thin vertical barriers along streets or properties.",
    },
    "ParisLille3D": {
        "Ground": "Ground surfaces: roads, sidewalks, curbs, parking areas and other terrain.",
        "Building": "Buildings, mainly facades and walls of building structures.",
        "Pole": "Poles, road signs and traffic lights, including lamp posts.",
        "Bollard": "Bollards and small poles: short posts placed along sidewalks or roads.",
        "Trash_can": "Trash cans and litter bins on the street.",
        "Barrier": "Barriers: low walls, fences, guard rails, road barriers and similar separators.",
        "Pedestrian": "People walking or standing in the street.",
        "Car": "Cars and other road vehicles, parked or moving.",
        "Natural": "Natural vegetation: trees, bushes, potted plants and grass.",
    },
}

SENSING = ("Urban street scenes captured by a vehicle-mounted mobile laser scanner. Only XYZ coordinates are available "
           "(no colour, no intensity/reflectance, no imagery, no return number). Points are subsampled to roughly 6 cm. "
           "Every point is described by the feature groups below, computed from small local neighbourhoods (its 16 and "
           "32 nearest points) or from vertical xy columns (2 m and 5 m cells), plus summaries of the predictions of a "
           "frozen XYZ-only segmentation network. A refinement model uses these groups to decide between two candidate "
           "classes for points on which the base network is uncertain; your ratings will weight the groups for that "
           "decision.")

SCALE = {"0": "not useful or not observable", "1": "weakly useful", "2": "moderately useful", "3": "strongly useful",
         "4": "highly useful"}

GEN_INSTRUCTIONS = """You are a domain knowledge assistant for urban LiDAR XYZ-only semantic segmentation.
Given two object classes and a list of interpretable geometric and contextual feature groups, assess which groups could
help distinguish the two classes under realistic sensing conditions.
Consider typical geometry, shape and spatial extent, relative height, surface structure, multi-scale neighbourhood
relationships, predicted semantic context, common exceptions, ambiguous or indistinguishable situations, and the
limitations of XYZ-only sensing (local neighbourhoods often show only part of an object).
Return exactly one ordinal relevance rating (0-4, scale given in the input) for every feature group, each with a short
reason (at most 30 words). Use the full scale where justified; be conservative when the pair is intrinsically hard to
separate with XYZ geometry.
Rules: do not classify any individual point; do not estimate or invent dataset feature distributions, measurements or
statistics; do not treat a typical class property as a universal law; do not claim access to colour, intensity,
reflectance, imagery or material information (list such cues under unobservable_cues instead). Echo pair_id exactly.
Give concise justifications and limitations only (no step-by-step reasoning in the output)."""

REV_INSTRUCTIONS = """You are a careful reviewer of a semantic-prior entry for urban LiDAR XYZ-only segmentation.
The entry rates how useful each interpretable feature group is for distinguishing two object classes (0-4 scale).
Check: (1) is the reasoning physically plausible; (2) do the ratings match the given feature-group definitions;
(3) does the entry rely on sensing modalities that are unavailable (colour, intensity, reflectance, imagery, material);
(4) do strongly rated groups (3-4) have a meaningful explanation; (5) do stated exceptions contradict absolute claims;
(6) does it confuse local neighbourhood geometry with complete-object geometry.
Return the boolean checks, a verdict (CONSISTENT, MINOR_ISSUES, or MAJOR_CONTRADICTION when a rating is clearly
implausible or based on an unavailable modality), the feature groups whose ratings are questionable, and at most five
short issue statements. Echo pair_id exactly. Do not rewrite the entry; give no step-by-step reasoning."""


def gen_payload(ds: str, pair: str) -> dict:
    a, b = pair.split("__")
    d = CLASS_DEFINITIONS[ds]
    if sorted(d) != sorted(class_names(ds)):
        raise ValueError("class definitions do not match the taxonomy")
    return {"task": "rate feature-group relevance for distinguishing two urban object classes",
            "pair_id": pair, "class_a": {"name": a, "definition": d[a]}, "class_b": {"name": b, "definition": d[b]},
            "sensing": SENSING, "feature_groups": describe_for_prompt(), "rating_scale": SCALE}


def review_payload(ds: str, pair: str, entry: dict) -> dict:
    p = gen_payload(ds, pair)
    p["task"] = "review a semantic-prior entry"
    p["entry_under_review"] = {"feature_relevance": {g: {"rating": int(r), "reason": entry["reasons"][g]}
                                                     for g, r in zip(GROUP_IDS, entry["ratings"])},
                               "xyz_distinguishability": entry["xyz_distinguishability"],
                               "limitations": entry["limitations"], "unobservable_cues": entry["unobservable_cues"]}
    return p


def regen_payload(ds: str, pair: str, entry: dict, review: dict) -> dict:
    p = gen_payload(ds, pair)
    p["previous_entry"] = review_payload(ds, pair, entry)["entry_under_review"]
    p["review_feedback"] = {"flagged_groups": review["flagged_groups"], "issues": review["issues"]}
    p["task"] = ("produce a corrected entry for the pair; address the review feedback where it is valid, keep ratings "
                 "that remain justified")
    return p


def canonical(p: dict) -> str:
    return json.dumps(p, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
