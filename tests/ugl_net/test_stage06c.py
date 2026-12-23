"""Stage 06C tests: joins, candidate ordering, abstention, matrix counts, fallback, thresholds, oracle, roles,
synthetic exclusion, fresh-pilot disjointness, no API client. Real-data tests are skipped where the private teacher
tree is absent (e.g. on Windows)."""
from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys

import tempfile
from math import isclose
from pathlib import Path

import numpy as np
import pandas as pd

from src.ugl_net import teacher_complementarity as tc
from src.ugl_net.common import PROJECT_ROOT, SEEDS, SMOKE_DIR
from src.ugl_net.llm_teacher.manifests import TEACHER_OUT
from tests.ugl_net._util import skip

REAL = (TEACHER_OUT / "pilot/Toronto3D/pilot_records_PRIVATE.jsonl").exists()


def approx(a, b):
    return isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)


def cfg():
    import yaml
    return yaml.safe_load(open(PROJECT_ROOT / "configs/ugl_net/stage06c.yaml"))


def frame(rows):
    """rows: (y_keep, y_switch, status, decision, score, e2p) -> derived frame; same e2p for all seeds."""
    out = []
    for i, (yk, ys, st, dec, sc, p) in enumerate(rows):
        r = {"sample_id": f"s{i}", "dataset": "D", "role": "pilot_natural", "cell": f"c{i}", "pair": "A->B",
             "y_keep": yk, "y_switch": ys, "in_top2": yk or ys, "t_status": st, "t_decision": dec, "t_score": sc,
             "gate5": True, "margin": 0.1, "p_top2": 0.4, "t_evidence": "[]"}
        for s in SEEDS:
            r[f"e2p_{s}"] = p
        out.append(r)
    return tc.derive(pd.DataFrame(out))


# ---------------------------------------------------------------------------- pure logic
def test_candidate_ordering_and_abstention():
    d = frame([(False, True, "VALID", "SWITCH", 0.9, 0.2),    # teacher right (Top-2), E2 keeps -> wrong
               (True, False, "VALID", "SWITCH", 0.8, 0.1),    # teacher wrong
               (True, False, "ABSTAIN", None, None, 0.1),     # abstain: never counted as correct
               (False, False, "VALID", "KEEP", 0.1, 0.9)])    # GT outside Top-2: everyone wrong
    assert d.t_correct.tolist() == [True, False, False, False]
    assert d.t_answered.tolist() == [True, True, False, True]
    assert d.e2ok_42.tolist() == [False, True, True, False]
    assert np.isnan(d.t_strength[2]) and approx(d.t_strength[0], 0.9)


def test_matrix_counts():
    d = frame([(False, True, "VALID", "SWITCH", 0.9, 0.2),   # B
               (True, False, "VALID", "SWITCH", 0.8, 0.1),   # C
               (True, False, "VALID", "KEEP", 0.1, 0.1),     # A
               (False, False, "VALID", "KEEP", 0.1, 0.9),    # D
               (True, False, "ABSTAIN", None, None, 0.1),    # E
               (False, True, "ABSTAIN", None, None, 0.1)])   # F
    c = tc.comp_counts(d, "e2ok_42")
    assert (c["A_T1_E1"], c["B_T1_E0"], c["C_T0_E1"], c["D_T0_E0"], c["E_abst_E1"], c["F_abst_E0"]) == (1, 1, 1, 1, 1, 1)
    assert c["answered"] == 4 and c["net_B_minus_C"] == 0
    assert approx(c["frac_E2_errors_resolved"], 1 / 3)
    assert sum(c[k] for k in ("A_T1_E1", "B_T1_E0", "C_T0_E1", "D_T0_E0", "E_abst_E1", "F_abst_E0")) == c["n"]


def test_e2_fallback_and_strength_thresholds():
    d = frame([(False, True, "VALID", "SWITCH", 0.95, 0.2),  # strong, beneficial
               (True, False, "VALID", "SWITCH", 0.65, 0.1),  # weak, harmful
               (True, False, "ABSTAIN", None, None, 0.1)])   # abstain -> E2 (correct)
    h0 = tc.policy_eval(d, d.t_answered.values, 42)
    assert approx(h0["accuracy"], 2 / 3) and h0["beneficial_overrides"] == 1 and h0["harmful_overrides"] == 1
    st = np.nan_to_num(d.t_strength.values)
    h1 = tc.policy_eval(d, d.t_answered.values & (st >= 0.9), 42)
    assert approx(h1["accuracy"], 1.0) and h1["harmful_overrides"] == 0
    e2 = tc.policy_eval(d, np.zeros(3, bool), 42)
    assert e2["overrides_of_E2"] == 0 and approx(e2["accuracy"], 2 / 3)


def test_oracle_accounting():
    d = frame([(False, True, "VALID", "SWITCH", 0.9, 0.2),   # recoverable E2 error
               (False, True, "ABSTAIN", None, None, 0.2),    # E2 error, teacher abstained -> not recoverable
               (False, False, "VALID", "KEEP", 0.1, 0.2),    # GT outside Top-2
               (True, False, "VALID", "SWITCH", 0.9, 0.1)])  # E2 right; teacher wrong does NOT lower the oracle
    o = tc.oracle(d)
    r = o[o.seed == 42].iloc[0]
    assert r.recoverable_E2_errors == 1 and r.E2_errors == 3 and r.E2_errors_GT_outside_top2 == 1
    assert approx(r.oracle_acc, 0.5) and "NOT DEPLOYABLE" in r.label


def test_roles_are_not_pooled():
    d = pd.concat([frame([(False, True, "VALID", "SWITCH", 0.9, 0.2)]).assign(role="pilot_natural"),
                   frame([(True, False, "VALID", "SWITCH", 0.9, 0.1)]).assign(role="pilot_label_balanced",
                                                                             sample_id="b0")], ignore_index=True)
    c = tc.complementarity(d)
    assert set(c.role) == {"pilot_natural", "pilot_label_balanced"}
    nat = c[(c.role == "pilot_natural") & (c.E2_reference == "seed 42")].iloc[0]
    assert nat.n == 1 and nat.B_T1_E0 == 1 and nat.C_T0_E1 == 0


def test_dev_records_latest_iteration():
    tmp_path = Path(tempfile.mkdtemp())
    st = {"done": {"dev_D_it1_x": {"status": "ABSTAIN"}, "dev_D_it2_x": {"status": "VALID"}, "dev_D_it1_y": {"status": "VALID"}}}
    (tmp_path / "prompt_development/D").mkdir(parents=True)
    (tmp_path / "prompt_development/D/state.json").write_text(json.dumps(st))
    r = tc.dev_records("D", tmp_path)
    assert r["x"]["status"] == "VALID" and r["y"]["status"] == "VALID"


def test_synthetic_tree_refused():
    try:
        tc.provenance("Toronto3D", SMOKE_DIR / "stage06_mock")
    except ValueError:
        return
    raise AssertionError("synthetic tree accepted")


def test_no_api_client_in_stage06c_modules():
    code = ("import sys; import src.ugl_net.teacher_complementarity, src.ugl_net.teacher_score_diagnostics, "
            "src.ugl_net.semantic_evidence_analysis, src.ugl_net.stage06c, src.ugl_net.stage06c_report; "
            "assert 'openai' not in sys.modules and 'src.ugl_net.llm_teacher.openai_client' not in sys.modules")
    r = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True,
                       env={**__import__("os").environ, "OPENAI_API_KEY": ""})
    assert r.returncode == 0, r.stderr[-2000:]
    for f in ("teacher_complementarity", "teacher_score_diagnostics", "semantic_evidence_analysis", "stage06c",
              "stage06c_report", "stage06c_figures"):
        src = (PROJECT_ROOT / "src/ugl_net" / f"{f}.py").read_text(encoding="utf-8")
        assert "openai_client" not in src and "make_client" not in src and "api_key" not in src.lower()


# ---------------------------------------------------------------------------- real data (remote only)
def test_real_join_is_order_independent():
    if not REAL:
        skip("private teacher tree not present")
    tmp_path = Path(tempfile.mkdtemp(dir=PROJECT_ROOT / "outputs"))
    ds = "Toronto3D"
    c = cfg()
    a, chk = tc.build_population(ds, c, recompute_e2=False)
    assert chk["records_joined"] == 250 and chk["roles"] == {"pilot_natural": 170, "pilot_label_balanced": 50,
                                                             "prompt_development": 30}
    root = tmp_path / "llm_teacher_openai"
    for rel in (f"pilot/{ds}", f"prompt_development/{ds}", "budget", f"manifests/{ds}"):
        (root / rel).mkdir(parents=True, exist_ok=True)
    shutil.copytree(TEACHER_OUT / f"pilot/{ds}/batches", root / f"pilot/{ds}/batches")
    shutil.copy(TEACHER_OUT / f"prompt_development/{ds}/state.json", root / f"prompt_development/{ds}/state.json")
    shutil.copy(TEACHER_OUT / "budget/ledger.jsonl", root / "budget/ledger.jsonl")
    shutil.copy(TEACHER_OUT / f"manifests/{ds}/pilot_E2_anchor_scores_PRIVATE.npz", root / f"manifests/{ds}/")
    lines = open(TEACHER_OUT / f"pilot/{ds}/pilot_records_PRIVATE.jsonl").read().splitlines()
    random.Random(0).shuffle(lines)
    (root / f"pilot/{ds}/pilot_records_PRIVATE.jsonl").write_text("\n".join(lines) + "\n")
    b, _ = tc.build_population(ds, c, root=root, recompute_e2=False)
    cols = ["sample_id", "role", "t_status", "t_decision", "t_score", "t_correct", "e2ok_42"]
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True))
    shutil.rmtree(tmp_path)
    # provenance: every pilot record carries a real (UUID) provider request id
    assert chk["provenance"]["all_real"] and chk["provenance"]["pilot_request_ids_uuid"] == 220


def test_fresh_pilot_inventory_disjoint():
    if not REAL:
        skip("private teacher tree not present")
    p = PROJECT_ROOT / "outputs/ugl_net/stage06c/fresh_pilot_inventory_PRIVATE.jsonl"
    pop = PROJECT_ROOT / "outputs/ugl_net/stage06c/population_PRIVATE.csv"
    if not p.exists() or not pop.exists():
        skip("run the Stage 06C controller first")
    inv = [json.loads(x) for x in open(p)]
    hist = pd.read_csv(pop)
    for ds in ("Toronto3D", "ParisLille3D"):
        i = [r for r in inv if r["dataset"] == ds]
        h = hist[hist.dataset == ds]
        assert not ({r["sample_id"] for r in i} & set(h.sample_id))
        assert not ({r["cell"] for r in i} & set(h.cell))
        assert len({r["cell"] for r in i}) == len(i)
        assert all(not r["in_e2_training_pool"] for r in i if r["role"] == "fresh_near_pool_out_of_sample")
