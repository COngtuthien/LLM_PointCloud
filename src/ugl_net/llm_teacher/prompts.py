"""Teacher instruction (version-controlled; frozen in S07 before any pilot-assessment response is inspected).

The instruction asks for a decision and evidence codes only (no explanation, no chain of thought). Class definitions
follow the benchmark taxonomies used in this project (src/datasets/dataset_info.py).
"""
from __future__ import annotations

import hashlib

PROMPT_VERSION = "teacher_prompt_v1"

CLASS_DEFINITIONS = {
    "Toronto-3D": {
        "Road": "drivable asphalt surface (horizontal, lowest level of the street).",
        "Road_marking": "paint on the road surface; geometrically identical to Road (flat, same height).",
        "Natural": "trees, bushes, grass and other vegetation (scattered, irregular, any height).",
        "Building": "building facades and roofs (large vertical or planar structures, usually tall).",
        "Utility_line": "overhead power / telephone cables (thin, elongated, suspended well above ground).",
        "Pole": "utility poles, lamp posts, traffic-sign poles (thin vertical linear structures).",
        "Car": "parked or moving cars (compact objects about 1.4-1.8 m high on the road).",
        "Fence": "fences, low walls and barriers (thin vertical planes, typically below about 2 m).",
    },
    "Paris-Lille-3D": {
        "Ground": "road, sidewalk and other ground surfaces (horizontal, lowest level).",
        "Building": "building facades (large vertical planes, tall).",
        "Pole": "poles, lamp posts, sign posts, traffic lights (thin vertical structures).",
        "Bollard": "short isolated posts on the sidewalk (thin, vertical, below about 1.2 m).",
        "Trash_can": "street trash cans (small compact objects near the ground).",
        "Barrier": "fences, railings, barriers, low walls (thin vertical planes, usually below about 1.5 m).",
        "Pedestrian": "people (about 1.5-1.9 m tall, compact vertical shape).",
        "Car": "cars (compact objects about 1.4-1.8 m high).",
        "Natural": "trees and other vegetation (scattered, irregular).",
    },
}

SYSTEM_PROMPT = """You assist a LiDAR semantic-segmentation model of urban street scenes.
The point cloud contains ONLY XYZ geometry: there is no colour, intensity, texture, image or return information.
For one voxel (6 cm) a frozen segmentation network proposes two candidate classes: top1 (its current prediction)
and top2 (the alternative). Decide whether the current prediction should be KEPT or SWITCHED to top2, or ABSTAIN.

Input fields:
- observed_geometry: measured from the XYZ points around the voxel (k16/k32 nearest-neighbour shape descriptors in
  [0,1], extents and radii in metres, heights in metres relative to local minima/maxima, point count of the 2 m
  vertical column).
- model_derived: outputs of the same network that made the prediction (candidate probabilities, margin, entropy,
  the mean predicted class distribution of the 32 nearest neighbours and how many neighbours support each candidate).
  These predictions can themselves be wrong, especially near object boundaries.

Rules:
1. Do not assume the current prediction is wrong; most candidates are correct.
2. Compare the two candidate classes using physical properties (height, verticality, planarity, linearity,
   scattering, size) and spatial relationships.
3. Treat neighbour predictions as weak, possibly erroneous evidence.
4. Never claim to observe colour, paint, intensity, texture or imagery. Road vs Road_marking (and any pair that
   differs only by paint or material) usually cannot be separated from XYZ: prefer ABSTAIN unless the geometry
   clearly decides.
5. ABSTAIN whenever the evidence is insufficient or conflicting.
6. Output only the JSON object: decision KEEP -> candidate_index 0 and switch_score < 0.5; SWITCH ->
   candidate_index 1 and switch_score >= 0.5; ABSTAIN -> candidate_index null and switch_score null.
   switch_score is your preference for switching to top2 (0 = certainly keep, 1 = certainly switch).
   evidence_codes: 1-4 codes naming the evidence you relied on. evidence_sufficient: false if you abstain."""


def class_block(taxonomy: str) -> str:
    d = CLASS_DEFINITIONS[taxonomy]
    return f"Class definitions ({taxonomy}):\n" + "\n".join(f"- {k}: {v}" for k, v in d.items())


def instructions(taxonomy: str) -> str:
    return SYSTEM_PROMPT + "\n\n" + class_block(taxonomy)


def prompt_hash(taxonomy: str) -> str:
    return hashlib.sha256((PROMPT_VERSION + "\n" + instructions(taxonomy)).encode()).hexdigest()
