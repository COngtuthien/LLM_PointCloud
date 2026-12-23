"""Stage 07 Revised: prior transform, pair inventory, banks (neutral / rule), symmetry, hashing, shuffling."""
from __future__ import annotations

import numpy as np

from src.ugl_net.common import class_names
from src.ugl_net.cpar import prior_bank as pb
from src.ugl_net.cpar import rule_bank
from src.ugl_net.cpar.feature_groups import G


def test_transform_properties():
    rng = np.random.default_rng(0)
    for _ in range(500):
        r = rng.integers(0, 5, G)
        p = pb.ratings_to_prior(r)
        assert np.all(np.isfinite(p)) and abs(p.mean()) < 1e-6 and np.abs(p).max() <= 1 + 1e-6
    assert np.allclose(pb.ratings_to_prior([2] * G), 0) and np.allclose(pb.ratings_to_prior([4] * G), 0)
    p = pb.ratings_to_prior([4] + [0] * (G - 1))
    assert p[0] > 0 and np.all(p[1:] < 0), "higher rating -> larger weight"
    for bad in ([5] * G, [-1] * G, [2] * (G - 1)):
        try:
            pb.ratings_to_prior(bad)
        except ValueError:
            continue
        raise AssertionError("invalid ratings accepted")


def test_pairs_and_order_invariance():
    t, p = class_names("Toronto3D"), class_names("ParisLille3D")
    assert len(pb.all_pairs(t)) == 28 and len(pb.all_pairs(p)) == 36
    assert pb.pair_id("Fence", "Building", t) == pb.pair_id("Building", "Fence", t) == "Building__Fence"


def test_neutral_bank_zero_and_tensor_symmetric():
    for ds in ("Toronto3D", "ParisLille3D"):
        b = pb.neutral_bank(ds, class_names(ds))
        T = pb.to_tensor(b)
        C = len(class_names(ds))
        assert T.shape == (C, C, G) and np.all(T == 0)
        r = rule_bank.build(ds)
        T = pb.to_tensor(r)
        assert np.allclose(T, T.transpose(1, 0, 2)) and np.all(T[np.arange(C), np.arange(C)] == 0)
        assert np.all(np.isfinite(T))


def test_rule_bank_deterministic_independent_and_exception():
    a, b = rule_bank.build("Toronto3D"), rule_bank.build("Toronto3D")
    assert a["content_sha256"] == b["content_sha256"]
    assert a["entries"]["Road__Road_marking"]["ratings"] == [2] * G
    assert np.allclose(a["entries"]["Road__Road_marking"]["prior"], 0)
    assert any(np.abs(e["prior"]).max() > 0 for e in a["entries"].values())
    imports = [ln for ln in open(rule_bank.__file__).read().splitlines() if ln.startswith(("import ", "from "))]
    assert not any(k in ln for ln in imports for k in ("semantic", "openai", "llm_teacher")), imports


def test_hash_detects_tampering_and_shuffle_preserves_vectors():
    import tempfile
    from pathlib import Path
    b = rule_bank.build("ParisLille3D")
    d = Path(tempfile.mkdtemp())
    pb.save_bank(b, d / "b.json")
    assert pb.load_bank(d / "b.json")["content_sha256"] == b["content_sha256"]
    import json
    j = json.loads((d / "b.json").read_text())
    k = next(iter(j["entries"]))
    j["entries"][k]["ratings"][0] = 4 if j["entries"][k]["ratings"][0] != 4 else 0
    (d / "c.json").write_text(json.dumps(j))
    try:
        pb.load_bank(d / "c.json")
        raise AssertionError("tampered bank accepted")
    except ValueError:
        pass
    s = pb.shuffled(b, 7)
    va = sorted(tuple(e["ratings"]) for e in b["entries"].values())
    vb = sorted(tuple(e["ratings"]) for e in s["entries"].values())
    assert va == vb and pb.shuffled(b, 7)["content_sha256"] == s["content_sha256"]
