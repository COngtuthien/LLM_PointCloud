"""Pre-freeze smoke test of the Stage 08 inference paths on the VALIDATION split only (no held-out data is read).

Validation was already used for every historical model-selection decision, so this exposes nothing new. Outputs go to
outputs/stage08_smoke (never to outputs/stage08 or results/stage08). Checks: baseline coverage inference (best+last),
R2 cached/best + live multipass_r2 (last), refinement heads (E1, E2, E3, E5, E6-LG, CrossFit) against the historical
validation metrics, E0 references and Oracle code on validation.

python -m src.stage08.smoke_validation [--quick]
"""
from __future__ import annotations

import argparse
import json

import torch

from src.stage08 import evaluate as E
from src.stage08.common import OUT_UGL, PROJECT_ROOT, block_network, canonical_op, load_json, save_json, sha256_file

SMOKE = PROJECT_ROOT / "outputs" / "stage08_smoke"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="refinement heads + references only")
    a = ap.parse_args()
    block_network()
    E.OUT8 = SMOKE                      # module-level redirection: job/pred/tiles paths -> smoke folder
    E.SPLITS = ["validation"]           # held-out never touched
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ph = "SMOKE"
    rep = {}
    ds = "Toronto3D"
    # refinement heads
    rows, states = {}, []
    for meth in ("E1", "E2", "E3_CPAR", "E5_Dynamic", "E6_Dynamic_LG", "E2_CrossFit"):
        p = OUT_UGL / meth / ds / "seed42" / "checkpoints" / "best.pth"
        cid = f"{meth}|{ds}|s42|best"
        rows[cid] = {"path": str(p.relative_to(PROJECT_ROOT)), "dataset": ds, "method": meth, "seed": 42,
                     "checkpoint_id": cid, "saved_epoch": None}
        states.append({"state_id": f"smoke_{meth}", "representative": cid, "aliases": [cid], "methods": [meth],
                       "architecture": meth})
    sha_before = {c: sha256_file(PROJECT_ROOT / r["path"]) for c, r in rows.items()}
    E.run_refinement_states(ds, states, rows, ph, dev, print)
    for s in states:
        j = load_json(E.job_path(ds, f"REF|{s['state_id']}"))
        meth = s["methods"][0]
        op = canonical_op(meth)
        mfile = OUT_UGL / meth / ds / "seed42" / "metrics.json"
        hist = load_json(mfile, {})
        v = j["splits"]["validation"]["settings"]
        rep[meth] = {"stage08_val_mIoU_canonical": v[op]["mIoU"], "op": op,
                     "all_ops": {k: v[k]["mIoU"] for k in v}, "historical_metrics_json_keys": list(hist)[:30],
                     "historical": {k: hist.get(k) for k in ("best_val_mIoU", "primary_val_mIoU", "val_mIoU", "best_epoch",
                                                             "primary") if k in hist},
                     "unchanged_state": j["parameters_unchanged"]}
        print(meth, json.dumps(rep[meth])[:600], flush=True)
    rep["checkpoint_files_unchanged"] = all(sha256_file(PROJECT_ROOT / r["path"]) == sha_before[c] for c, r in rows.items())
    E.run_references(ds, ph, "cpu", print)
    r = load_json(E.job_path(ds, f"REFS|{ds}"))["splits"]["validation"]
    rep["E0_validation"] = {"mIoU": r["E0"]["mIoU"], "OA": r["E0"]["OA"],
                            "voxel_oracle_5pct": r["oracle"]["budget_0.05"]["voxel_oracle"]["mIoU"]}
    print("E0", rep["E0_validation"], flush=True)
    if not a.quick:
        E.run_r2(ds, ph, dev, print)
        for n in ("best", "last"):
            j = load_json(E.job_path(ds, f"R2|{ds}|PointNet2_MSG|{n}"))
            rep[f"R2_{n}"] = {k: j["splits"]["validation"]["settings"]["none"][k] for k in ("mIoU", "OA")}
        E.run_baseline(ds, "PointNet2_MSG", ph, dev, print)
        for n in ("best", "last"):
            j = load_json(E.job_path(ds, f"BASE|{ds}|PointNet2_MSG|{n}"))
            rep[f"BASE_PN2_{n}"] = {k: j["splits"]["validation"]["settings"]["none"][k] for k in ("mIoU", "OA")}
            rep[f"BASE_PN2_{n}"]["seconds"] = j["splits"]["validation"]["inference_seconds"]
    save_json(SMOKE / "SMOKE_VALIDATION_REPORT.json", rep)
    print(json.dumps(rep, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
