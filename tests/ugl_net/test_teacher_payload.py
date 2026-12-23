"""Stage 06 payload / data separation: allowlist, no ground truth or metadata, stable anonymous ids, candidate
ordering, training-split-only manifests, role separation (manifest checks run where the caches exist)."""
from __future__ import annotations

import copy
import json

from src.ugl_net.llm_teacher.payload import from_stage05b, payload_hash, validate
from src.ugl_net.teacher_sample_preparation import anon_id
from tests.ugl_net._util import skip

NAMES = ["Road", "Road_marking", "Natural", "Building", "Utility_line", "Pole", "Car", "Fence"]


def _p05():
    geo = {n: 0.1 for n in ("linearity", "planarity", "scattering", "verticality", "omnivariance", "eigenentropy",
                            "principal_vertical")}
    return {"sample_id": "s0123456789ab", "class_vocabulary": NAMES, "candidates": {"top1": "Road", "top2": "Car"},
            "probabilities": {"top1": 0.5512, "top2": 0.4, "top3_class": "Fence", "top3": 0.03},
            "margin": 0.1512, "normalised_entropy": 0.4,
            "local_geometry": {k: {**geo, "extent_std_m": [0.1234, 0.2, 0.3], "radius_m": 0.45} for k in ("k16", "k32")},
            "relative_height_m": {k: 0.12 for k in ("above_local_min_k32", "below_local_max_k32", "above_column_min_2m",
                                                    "below_column_max_2m", "above_column_min_5m")},
            "local_density": {"voxels_in_2m_column": 120, "k32_radius_m": 0.4},
            "neighbour_predicted_classes_k32": {"Road": 0.6, "Car": 0.4},
            "candidate_support": {f"{w}_k{k}": 0.5 for k in (16, 32) for w in ("agree_top1", "agree_top2",
                                                                               "support_top1", "support_top2")},
            "neighbour_context": {"mean_margin_k16": 0.3, "mean_distribution_entropy_k32": 0.2}}


def test_valid_payload_and_rounding():
    P = from_stage05b(_p05(), "Toronto3D")
    assert validate(P, NAMES) == []
    assert P["candidates"] == {"top1": "Road", "top2": "Car"}            # candidate order preserved
    assert P["observed_geometry"]["k16"]["extent_std_m"][0] == 0.12      # metres -> 2 decimals
    assert P["model_derived"]["probabilities"]["top1"] == 0.551          # probabilities -> 3 decimals
    assert payload_hash(P) == payload_hash(json.loads(json.dumps(P)))   # stable hash


def test_forbidden_fields_rejected():
    P = from_stage05b(_p05(), "Toronto3D")
    for path, val in ((("ground_truth",), "Road"), (("model_derived", "is_correct"), True), (("xyz",), [1, 2, 3]),
                      (("observed_geometry", "scene"), "L001"), (("note",), "free text"), (("target",), 1)):
        Q = copy.deepcopy(P)
        o = Q
        for k in path[:-1]:
            o = o[k]
        o[path[-1]] = val
        assert validate(Q, NAMES), path
    Q = copy.deepcopy(P)
    Q["model_derived"]["neighbour_predicted_class_distribution_k32"]["/media/x"] = 0.1
    assert validate(Q, NAMES)
    Q = copy.deepcopy(P)
    Q["sample_id"] = "L001_123456"                                       # id must not encode scene / voxel
    assert validate(Q, NAMES)
    Q = copy.deepcopy(P)
    Q["candidates"]["top2"] = "Road"
    assert validate(Q, NAMES)


def test_anonymous_ids_stable_and_opaque():
    a = anon_id("Toronto3D", "L001", 123, "salt")
    assert a == anon_id("Toronto3D", "L001", 123, "salt") and a != anon_id("Toronto3D", "L001", 124, "salt")
    assert "L001" not in a and "123" not in a[1:4] and len(a) == 13


def test_stage05b_payloads_training_only_and_roles():
    try:
        from src.ugl_net.llm_teacher.manifests import load_stage05b, verify_training_split
        rows = {}
        for ds in ("Toronto3D", "ParisLille3D"):
            pays, man = load_stage05b(ds)
            rows[ds] = man
            from src.ugl_net.common import class_names
            assert all(validate(p, class_names(ds)) == [] for p in pays)
            rep = verify_training_split(ds, man)
            assert rep["ok"], rep
    except FileNotFoundError:
        skip("Stage 05B manifests / caches not available on this machine")
    for ds, man in rows.items():
        dev = {m["sample_id"] for m in man if m["role"] == "prompt_development"}
        pil = {m["sample_id"] for m in man if m["role"] == "pilot_assessment"}
        assert dev and pil and not (dev & pil)
        cells = [(m["scene"], tuple(m["xyz"][:2])) for m in man]
        assert len(set(cells)) == len(cells)
