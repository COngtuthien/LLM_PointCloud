"""ACC|ds|seed|protocol : accuracy of E0 and every available refinement head on validation and held-out.

For one backbone checkpoint (seed) and one inference protocol (SP = single-pass, MP = multipass_r2) every method is
evaluated from the SAME cache (identical base logits, gate and context for all heads):
  E0       top-1 of the cached logits
  E1       head on every voxel, SWITCH iff P > 0.5 (canonical E1 operating mode "all")
  E2 / E3-CPAR / LG-CPAR   head on the scene-wise 5 % lowest-margin voxels, SWITCH iff P > 0.5 (canonical "P")
P(SWITCH) is computed for every voxel in 1M-row bf16 batches exactly as Stage 08 / Stage 11 HEVAL did, so the MP
results must reproduce the historical numbers (checked in the report). Metrics = Stage 08 raw-point metrics
(src.stage08.metrics.full_metrics on the W count matrix; ignore label excluded) + refinement statistics (beneficial /
harmful raw points and voxels). Thresholds, budgets and checkpoints are the canonical ones; nothing is tuned.
"""
from __future__ import annotations

import numpy as np
import torch

from src.stage08 import metrics as M
from src.stage11f.common import (BUDGET, HEADS, OUT, THRESHOLD, class_names, head_checkpoints, load_head, now,
                                 save_json, timer)
from src.stage11f.data import Split

SPLITS = ("validation", "heldout")


def acc_json(ds, seed, protocol):
    return OUT / "acc" / ds / f"ACC__{protocol}__seed{seed}.json"


def acc_pred(ds, seed, protocol, split):
    return OUT / "acc" / ds / "predictions" / f"ACC__{protocol}__seed{seed}_{split}.npz"


def slim(met):
    out = {k: v for k, v in met.items() if k != "confusion_matrix"}
    out["confusion_matrix"] = np.asarray(met["confusion_matrix"]).tolist()
    return out


def voxel_corrections(sub_labels, top1, final):
    lab = sub_labels.astype(np.int64)
    ok = lab != 255
    S = (final != top1) & ok
    return {"switched_labelled_voxels": int(S.sum()),
            "beneficial_voxels": int((S & (final == lab) & (top1 != lab)).sum()),
            "harmful_voxels": int((S & (top1 == lab) & (final != lab)).sum()),
            "wrong_to_wrong_voxels": int((S & (top1 != lab) & (final != lab)).sum())}


def metrics_of(D, pred, names, selected=None):
    met, cm = M.full_metrics(D.W, pred, names, D.sub_labels)
    met["confusion_matrix"] = cm
    met["refinement"] = M.refinement_stats(D.W, D.top1, D.top2, pred, selected)
    met["refinement"].update(voxel_corrections(D.sub_labels, D.top1, pred))
    return slim(met)


def apply_head(D, prob, budget):
    sw = prob > THRESHOLD
    if budget is None:
        return np.where(sw, D.top2, D.top1), None
    sel = D.sel[budget]
    return np.where(sw & sel, D.top2, D.top1), sel


def job_acc(ds, seed, protocol, device, log=print):
    names = class_names(ds)
    heads = [h for h in head_checkpoints(ds, seed) if h["path"].exists()]
    missing = [str(h["path"]) for h in head_checkpoints(ds, seed) if not h["path"].exists()]
    res = {"job": f"ACC|{ds}|{seed}|{protocol}", "dataset": ds, "seed": seed, "protocol": protocol,
           "started": now(), "operating_points": {"E1": "all voxels, P > 0.5", "others": "5 % gate, P > 0.5"},
           "heads": [], "missing_heads": missing, "splits": {},
           "transfer_note": ("heads trained on multipass_r2 features; applied unchanged to single-pass features "
                             "(inference-only transfer)") if protocol == "SP" else "heads applied to their training "
                                                                                     "protocol (multipass_r2)"}
    models = []
    for h in heads:
        m, info = load_head(h, device)
        models.append((h, m))
        res["heads"].append({**{k: v for k, v in h.items() if k != "path"}, **info})
    for split in SPLITS:
        t = timer()
        D = Split(protocol, ds, seed, split, device)
        entry = {"voxels": D.n, "load_seconds": t(), "gate05_voxels": int(D.sel[BUDGET].sum()),
                 "E0": metrics_of(D, D.top1, names), "top_k": M.top_k_coverage(D.W, D.top3),
                 "oracle_top2_budget05": M.oracle(D.W, D.top1, D.top2, D.sel[BUDGET], names)[0], "heads": []}
        store = {"top3": D.top3.astype(np.uint8), "sel05": D.sel[BUDGET]}
        for h, m in models:
            budget = HEADS[h["method"]][1]
            t = timer()
            prob = D.predict(m)
            secs = t()
            final, sel = apply_head(D, prob, budget)
            met = metrics_of(D, final, names, sel)
            key = f"{h['method']}__h{h['head_seed']}"
            store[f"final__{key}"] = final.astype(np.uint8)
            store[f"prob_gate__{key}"] = prob[D.sel[BUDGET]].astype(np.float32)
            entry["heads"].append({"method": h["method"], "head_seed": h["head_seed"], "source": h["source"],
                                   "protocol_family": h["protocol_family"], "operating_point": "all" if budget is None
                                   else "P", "head_seconds": secs, "metrics": met})
            log(f"ACC {protocol} {ds} s{seed} {split} {key}: E0 {entry['E0']['mIoU']:.4f} -> {met['mIoU']:.4f} "
                f"(net {met['refinement']['net_corrected_raw']:+.0f} raw)")
        p = acc_pred(ds, seed, protocol, split)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **store)
        res["splits"][split] = entry
        log(f"ACC {protocol} {ds} s{seed} {split}: E0 mIoU {entry['E0']['mIoU']:.4f} OA {entry['E0']['OA']:.4f}")
        D.free()
        del D
    for h, m in models:
        from src.stage11f.common import state_hash
        if state_hash(m.state_dict()) != next(x for x in res["heads"] if x["head_seed"] == h["head_seed"]
                                               and x["method"] == h["method"])["state_sha256"]:
            raise RuntimeError("head state changed during evaluation")
    res.update(status="COMPLETED", finished=now())
    save_json(acc_json(ds, seed, protocol), res)
    torch.cuda.empty_cache()
    return res
