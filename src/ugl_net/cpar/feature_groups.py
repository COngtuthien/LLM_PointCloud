"""Interpretable feature groups of the EXISTING numerical context descriptors (context_features.py, schema
ugl_context_cache_v1): Toronto3D 66 columns (36 geometric + 30 semantic), ParisLille3D 68 (36 + 32).

Every column is assigned to exactly one primary group. Ten groups are modulated; the six prediction/uncertainty
CONTROL columns (centre p_top1, p_top2, margin, normalised entropy, neighbourhood mean entropy and mean margin) keep
weight 1 (unmodulated) so their existing E2 role is preserved. Only the 128-D structural features and the 64-D
context embedding are NOT touched (their individual dimensions are not interpretable).

Modulation is applied to the STANDARDISED (training-split mean/std, clipped +-8) columns, i.e. after the existing
normalisation and before the Context Branch MLP (Linear -> LayerNorm(hidden) -> ...). The LayerNorm acts on the hidden
units after mixing, so per-group relative weights are not cancelled.
"""
from __future__ import annotations

import hashlib
import json

from src.ugl_net.context_features import KS, feature_names

UNMODULATED = "unmodulated_control"

GROUPS = [
    {"id": "linearity", "source": "geometry",
     "math": "(l1 - l2) / l1 of the covariance eigenvalues of the k nearest voxels",
     "physical": "how line-like / elongated the local structure is (wires, thin poles)", "units": "dimensionless [0,1]"},
    {"id": "planarity", "source": "geometry",
     "math": "(l2 - l3) / l1", "physical": "how flat / surface-like the local structure is (ground, facades, car bodies)",
     "units": "dimensionless [0,1]"},
    {"id": "scattering", "source": "geometry",
     "math": "scattering l3/l1, omnivariance (e1 e2 e3)^(1/3), eigenentropy -sum e ln e, change of curvature e3",
     "physical": "volumetric, irregular spread of points (foliage, people, clutter)", "units": "dimensionless"},
    {"id": "orientation", "source": "geometry",
     "math": "verticality 1 - |n_z| (normal = eigenvector of l3) and |v1_z| (principal axis)",
     "physical": "whether local surfaces are vertical/horizontal and whether the dominant direction is vertical",
     "units": "dimensionless [0,1]"},
    {"id": "local_extent", "source": "geometry",
     "math": "log sqrt(l1), log sqrt(l2), log sqrt(l3)", "physical": "size of the local neighbourhood along its three "
     "principal directions (thickness across the thinnest direction)", "units": "log metres"},
    {"id": "density", "source": "geometry",
     "math": "log distance to the k-th neighbour, log mean neighbour distance, log voxel count in the 2 m xy column",
     "physical": "local sampling density / point spacing (depends on range to the scanner and on surface orientation)",
     "units": "log metres, log count"},
    {"id": "local_vertical_offset", "source": "geometry",
     "math": "z - min z, max z - z, z - mean z within the k nearest voxels",
     "physical": "vertical position of a point inside its small neighbourhood (top / bottom / middle of a local structure)",
     "units": "metres"},
    {"id": "column_height", "source": "geometry",
     "math": "z - min z and max z - z in the 2 m xy column, z - min z in the 5 m xy column",
     "physical": "elevation above the lowest point of the surrounding vertical column (approx. height above ground) and "
                 "distance below the highest point", "units": "metres"},
    {"id": "semantic_context", "source": "prediction",
     "math": "mean predicted class-probability vector of the 16 / 32 nearest other voxels (frozen backbone)",
     "physical": "which classes the frozen model predicts in the surrounding neighbourhood", "units": "probabilities"},
    {"id": "candidate_support", "source": "prediction",
     "math": "fraction of the 16 / 32 neighbours predicted as the centre's top-1 / top-2 class and their mean "
             "probability of top-1 / top-2", "physical": "how strongly the neighbourhood supports each of the two "
     "candidate classes", "units": "fractions / probabilities"},
]
GROUP_IDS = [g["id"] for g in GROUPS]
G = len(GROUPS)

_GEOM_MAP = {"linearity": "linearity", "planarity": "planarity", "scattering": "scattering",
             "omnivariance": "scattering", "eigenentropy": "scattering", "curvature_change": "scattering",
             "verticality": "orientation", "principal_vertical": "orientation", "log_ext1": "local_extent",
             "log_ext2": "local_extent", "log_ext3": "local_extent", "log_radius": "density",
             "log_mean_dist": "density", "z_above_min": "local_vertical_offset", "z_below_max": "local_vertical_offset",
             "z_minus_mean": "local_vertical_offset"}
_CONTROL = {"s32_mean_entropy_norm", "s16_mean_margin", "c_p_top1", "c_p_top2", "c_margin", "c_entropy_norm"}


def group_of(name: str) -> str:
    if name.startswith("col"):
        return "density" if name == "col2_log_count" else "column_height"
    if name[0] == "g" and "_" in name:
        return _GEOM_MAP[name.split("_", 1)[1]]
    if name in _CONTROL:
        return UNMODULATED
    if "_meanprob_" in name:
        return "semantic_context"
    if "_agree_" in name or "_support_" in name:
        return "candidate_support"
    raise KeyError(f"unmapped context feature {name}")


def schema(ds: str, class_list, names=None) -> dict:
    """Frozen group schema for one dataset. names = the actual cache column names (verified equal to the code's)."""
    g, s = feature_names(len(class_list), class_list)
    expected = g + s
    if names is not None and list(names) != expected:
        raise ValueError(f"{ds}: context-cache column names differ from context_features.feature_names")
    cols = [group_of(n) for n in expected]
    idx = {gid: [i for i, c in enumerate(cols) if c == gid] for gid in GROUP_IDS + [UNMODULATED]}
    column_group = [GROUP_IDS.index(c) if c != UNMODULATED else G for c in cols]
    out = {"schema_version": "cpar_feature_groups_v1", "dataset": ds, "context_schema": "ugl_context_cache_v1",
           "n_columns": len(expected), "n_groups": G, "group_ids": GROUP_IDS,
           "groups": [{**gr, "columns": idx[gr["id"]], "column_names": [expected[i] for i in idx[gr["id"]]],
                       "neighbourhood_scales": {"column_height": ["2 m column", "5 m column"],
                                                "density": ["k=16", "k=32", "2 m column"]}.get(gr["id"], ["k=16", "k=32"]),
                       "normalisation": "training-split z-score (outputs/ugl_net/normalization/<ds>.npz), clip +-8",
                       "missing_values": "non-finite descriptors were replaced by 0 when the cache was built (counted "
                                         "in the cache manifest); no other missing values"} for gr in GROUPS],
           "unmodulated": {"id": UNMODULATED, "columns": idx[UNMODULATED],
                           "column_names": [expected[i] for i in idx[UNMODULATED]],
                           "reason": "prediction confidence / uncertainty controls keep their E2 role (weight 1)"},
           "column_group": column_group, "column_names": expected, "neighbourhoods_k": list(KS)}
    out["schema_sha256"] = hashlib.sha256(json.dumps({k: out[k] for k in ("column_group", "column_names", "group_ids")},
                                                     sort_keys=True).encode()).hexdigest()
    return out


def describe_for_prompt():
    """Plain-language group definitions sent to the LLM (no dataset values)."""
    return [{"group_id": g["id"], "derived_from": "XYZ geometry" if g["source"] == "geometry" else
             "predictions of a frozen XYZ-only segmentation network (not ground truth)",
             "computation": g["math"], "meaning": g["physical"]} for g in GROUPS]
