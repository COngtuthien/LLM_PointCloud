"""Stage 07 Revised: interpretable feature-group schema over the existing 66/68-D context descriptors."""
from __future__ import annotations

from src.ugl_net.common import class_names
from src.ugl_net.context_features import feature_names
from src.ugl_net.cpar import feature_groups as fg


def _sch(ds):
    return fg.schema(ds, class_names(ds))


def test_partition_and_dimensions():
    for ds, D in (("Toronto3D", 66), ("ParisLille3D", 68)):
        s = _sch(ds)
        assert s["n_columns"] == D and s["n_groups"] == 10
        cols = [c for g in s["groups"] for c in g["columns"]] + s["unmodulated"]["columns"]
        assert sorted(cols) == list(range(D)) and len(cols) == len(set(cols)), "every column exactly once"
        assert len(s["column_group"]) == D and max(s["column_group"]) == fg.G


def test_group_contents():
    s = _sch("Toronto3D")
    g = {x["id"]: x["column_names"] for x in s["groups"]}
    assert g["linearity"] == ["g16_linearity", "g32_linearity"]
    assert set(g["column_height"]) == {"col2_z_above_min", "col2_z_below_max", "col5_z_above_min"}
    assert "col2_log_count" in g["density"]
    assert len(g["semantic_context"]) == 16 and len(g["candidate_support"]) == 8
    assert sum(len(v) for k, v in g.items() if k not in ("semantic_context", "candidate_support")) == 36
    assert set(s["unmodulated"]["column_names"]) == {"s32_mean_entropy_norm", "s16_mean_margin", "c_p_top1",
                                                     "c_p_top2", "c_margin", "c_entropy_norm"}
    assert len(_sch("ParisLille3D")["groups"][fg.GROUP_IDS.index("semantic_context")]["columns"]) == 18


def test_geometry_vs_prediction_sources():
    for g in fg.GROUPS:
        assert g["source"] == ("prediction" if g["id"] in ("semantic_context", "candidate_support") else "geometry")


def test_schema_checks_actual_names_and_hash_stable():
    ds = "Toronto3D"
    gn, sn = feature_names(8, class_names(ds))
    assert fg.schema(ds, class_names(ds), gn + sn)["schema_sha256"] == _sch(ds)["schema_sha256"]
    try:
        fg.schema(ds, class_names(ds), (gn + sn)[::-1])
    except ValueError:
        return
    raise AssertionError("mismatching cache column names must be rejected")


def test_prompt_description_has_no_values():
    for d in fg.describe_for_prompt():
        assert set(d) == {"group_id", "derived_from", "computation", "meaning"}
