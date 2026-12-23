"""Teacher cache (private, remote HDD): validated teacher records joined LOCALLY with training ground truth.

Primary distillation eligibility (deliberately conservative, uses training ground truth):
  status VALID (not abstained) AND ground truth in {top1, top2} AND teacher decision == ground-truth candidate.
Every other record is kept as a diagnostic with its rejection reason. The accepted count is NOT an unbiased count
of correct teacher decisions.

E2-Smooth control target (no API call): for an accepted record with binary GT target y and directed pair p,
  q_smooth = mean teacher switch_score over accepted records of the same (dataset, y, p) if that group has
  >= min_group records, else the mean over (dataset, y). Training-cache records only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REJECT_ORDER = ("not_well_formed", "abstained", "gt_outside_top2", "teacher_disagrees_with_gt")


def eligibility(rec: dict, man: dict) -> tuple[bool, str | None, int | None]:
    """rec: validated response; man: private manifest row with ground_truth/top1/top2 names.
    Returns (accepted, rejection_reason, binary_gt_target)."""
    gt, t1, t2 = man["ground_truth"], man["top1"], man["top2"]
    y = 1 if gt == t2 else (0 if gt == t1 else None)
    if rec.get("status") not in ("VALID", "ABSTAIN"):
        return False, "not_well_formed", y
    if rec["status"] == "ABSTAIN":
        return False, "abstained", y
    if y is None:
        return False, "gt_outside_top2", y
    if (rec["decision"] == "SWITCH") != (y == 1):
        return False, "teacher_disagrees_with_gt", y
    return True, None, y


def build_cache(records: dict, manifest: dict, meta: dict):
    """records: sample_id -> validated record; manifest: sample_id -> private row. Returns (rows, summary)."""
    rows = []
    for sid, rec in sorted(records.items()):
        m = manifest[sid]
        ok, why, y = eligibility(rec, m)
        rows.append({"sample_id": sid, "dataset": m["dataset"], "scene": m["scene"], "voxel_local": m["voxel_local"],
                     "pair": f"{m['top1']}->{m['top2']}", "top1": m["top1"], "top2": m["top2"],
                     "status": rec.get("status"), "decision": rec.get("decision"),
                     "candidate_index": rec.get("candidate_index"), "switch_score": rec.get("switch_score"),
                     "evidence_codes": rec.get("evidence_codes"), "evidence_sufficient": rec.get("evidence_sufficient"),
                     "gt_binary": y, "accepted": ok, "rejection_reason": why, "cell": m.get("cell"),
                     "usage": rec.get("usage"), **meta})
    acc = [r for r in rows if r["accepted"]]
    summ = {"generated": len(rows),
            "invalid": sum(r["status"] not in ("VALID", "ABSTAIN") for r in rows),
            "abstained": sum(r["status"] == "ABSTAIN" for r in rows),
            "gt_outside_top2": sum(r["rejection_reason"] == "gt_outside_top2" for r in rows),
            "incorrect_teacher_decisions": sum(r["rejection_reason"] == "teacher_disagrees_with_gt" for r in rows),
            "accepted": len(acc), "accepted_keep": sum(r["gt_binary"] == 0 for r in acc),
            "accepted_switch": sum(r["gt_binary"] == 1 for r in acc),
            "accepted_by_pair": _count(acc, "pair"), "unique_cells_accepted": len({(r["scene"], tuple(r["cell"] or ()))
                                                                                  for r in acc})}
    return rows, summ


def _count(rows, k):
    out = {}
    for r in rows:
        out[r[k]] = out.get(r[k], 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def smooth_targets(accepted_rows, min_group: int = 10):
    """Deterministic GT-conditioned control targets (see module docstring). Returns (targets list, stats)."""
    g3, g2 = {}, {}
    for r in accepted_rows:
        g3.setdefault((r["gt_binary"], r["pair"]), []).append(float(r["switch_score"]))
        g2.setdefault(r["gt_binary"], []).append(float(r["switch_score"]))
    out, fb = [], 0
    for r in accepted_rows:
        grp = g3[(r["gt_binary"], r["pair"])]
        if len(grp) >= min_group:
            out.append(float(np.mean(grp)))
        else:
            out.append(float(np.mean(g2[r["gt_binary"]])))
            fb += 1
    within = [float(np.std(v)) for v in g3.values() if len(v) >= min_group]
    stats = {"records": len(accepted_rows), "fallback_records": fb,
             "fallback_fraction": fb / max(len(accepted_rows), 1),
             "groups": len(g3), "groups_with_min_size": len(within),
             "mean_within_group_sd_of_teacher_score": float(np.mean(within)) if within else None,
             "low_within_group_variation": bool(within) and float(np.mean(within)) < 0.05,
             "min_group": min_group}
    return out, stats


def save_training_cache(path: Path, rows, smooth, scene_names):
    """Training-time cache: scene index, local voxel, teacher score, control score, binary GT, pair."""
    acc = [r for r in rows if r["accepted"]]
    sidx = {s: i for i, s in enumerate(scene_names)}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, scene_id=np.array([sidx[r["scene"]] for r in acc], np.int64),
             voxel_local=np.array([r["voxel_local"] for r in acc], np.int64),
             q_teacher=np.array([r["switch_score"] for r in acc], np.float32),
             q_smooth=np.array(smooth, np.float32), gt_binary=np.array([r["gt_binary"] for r in acc], np.int8),
             pair=np.array([r["pair"] for r in acc]), sample_id=np.array([r["sample_id"] for r in acc]))
    return len(acc)


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
