"""Multi-seed aggregation, checkpoint-specific rankings, checkpoint classification / de-duplication / discovery."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.stage08 import aggregate as A
from src.stage08 import inventory as inv
from src.stage08.common import PROJECT_ROOT, REFINERS
from tests.ugl_net._util import skip


def test_seed_stats_sample_sd():
    g = pd.DataFrame({"seed": [42, 123, 2027], "mIoU": [0.70, 0.72, 0.71]})
    s = A.seed_stats(g, "mIoU")
    assert abs(s["mean"] - 0.71) < 1e-12
    assert abs(s["sd"] - np.std([0.70, 0.72, 0.71], ddof=1)) < 1e-12
    assert s["best_seed"] == 123 and s["worst_seed"] == 42 and abs(s["range"] - 0.02) < 1e-12
    assert A.seed_stats(g.iloc[:1], "mIoU")["sd"] is None


def test_multi_seed_table_groups_by_category():
    rows = []
    for m in ("E2", "E3_CPAR"):
        for s, v in zip((42, 123, 2027), (0.7, 0.71, 0.72)):
            rows.append({"dataset": "Toronto3D", "method": m, "seed": s, "mIoU": v + (0.01 if m == "E3_CPAR" else 0),
                         "OA": 0.9, "grp_validation_best": True})
            rows.append({"dataset": "Toronto3D", "method": m, "seed": s, "mIoU": 0.5, "OA": 0.9,
                         "grp_validation_best": False})   # another checkpoint of the same run: must NOT be pooled
    t = A.multi_seed_table(pd.DataFrame(rows))
    assert set(t.n_seeds) == {3}
    e3 = t[t.method == "E3_CPAR"].iloc[0]
    assert abs(e3.mIoU_mean - 0.72) < 1e-12 and e3.mIoU_best_seed == 2027


def test_checkpoint_specific_ranking_keeps_metrics_together():
    df = pd.DataFrame({"checkpoint_id": ["x", "y"], "mIoU": [0.7, 0.8], "OA": [0.95, 0.90], "macro_F1": [0.8, 0.79]})
    b = df.loc[df.mIoU.idxmax()]
    assert b.checkpoint_id == "y" and b.OA == 0.90            # OA reported from the SAME checkpoint
    o = df.loc[df.OA.idxmax()]
    assert o.checkpoint_id == "x"                              # metric-specific maximum is a different row


def test_classify_paths():
    P = PROJECT_ROOT
    k = inv.classify(P / "outputs/previous_work/Toronto3D/DGCNN/checkpoints/best.pth")
    assert k[:5] == ("baseline", "Toronto3D", "DGCNN", 42, "validation_best") and k[5] is None
    k = inv.classify(P / "outputs/previous_work/Toronto3D/DGCNN/preflight/checkpoints/last.pth")
    assert k[4] == "preflight" and k[5]
    k = inv.classify(P / "outputs/ugl_net/E6_Dynamic_LG/ParisLille3D/seed2027/checkpoints/best_upto_e050.pth")
    assert k[:5] == ("refinement", "ParisLille3D", "E6_Dynamic_LG", 2027, "best_within_50")
    k = inv.classify(P / "outputs/ugl_net/E2/Toronto3D/seed42/checkpoints/initial.pth")
    assert k[4] == "initial_untrained"
    for smoke in ("_smoke/E2/Toronto3D/seed42/checkpoints/best.pth", "smoke/stage06_mock/x.pth",
                  "_smoke_resume_stage07b/E5_Dynamic/Toronto3D/seed42/checkpoints/best.pth"):
        k = inv.classify(P / "outputs/ugl_net" / smoke)
        assert k[0] == "other" and k[5], smoke


def test_deduplication_by_state_hash():
    def row(cid, cat, h, m="E5_Dynamic"):
        return {"checkpoint_id": cid, "eligible": True, "kind": "refinement", "dataset": "Toronto3D",
                "architecture": "dynamic_cpar", "model_state_sha256": h, "path": cid, "method": m, "category": cat}
    rows = [row("a/best", "validation_best", "h1" * 32), row("a/best_upto_e050", "best_within_50", "h1" * 32),
            row("a/last", "final", "h2" * 32), row("a/initial", "initial_untrained", "h3" * 32)]
    st = inv.deduplicate(rows)
    assert len(st) == 3
    s1 = st[rows[0]["state_id"]]
    assert s1["n_aliases"] == 2 and s1["representative"] == "a/best"
    assert st[rows[3]["state_id"]]["diagnostic_only"] is True
    assert rows[0]["state_id"] == rows[1]["state_id"] != rows[2]["state_id"]


def test_complete_discovery_of_official_checkpoints():
    root = PROJECT_ROOT / "outputs"
    best = sorted(root.glob("ugl_net/*/*/seed*/checkpoints/best.pth"))
    if not best:
        skip("no checkpoints in this checkout (server-only test)")
    found = set(inv.discover())
    expect = [p for p in best if p.parts[-5] in REFINERS + ["E2_CrossFit"]]
    expect += sorted(root.glob("previous_work/*/*/checkpoints/*.pth"))
    missing = [p for p in expect if p not in found]
    assert not missing, missing[:5]
    for p in expect:
        k = inv.classify(p)
        assert k[5] is None and k[4] in ("validation_best", "final"), (p, k)
    # 8 main refiners x 2 datasets x 3 seeds
    n = sum(1 for p in best if p.parts[-5] in REFINERS)
    assert n == 48, n
