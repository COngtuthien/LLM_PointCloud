"""Stage 12 evaluation: every head of one (dataset, backbone seed) on validation and held-out from the SAME cache.

EVAL|ds|seed|group. Per head and split: P(SWITCH) of every voxel (fp32, bf16 forward in 1M batches as Stage 08/11F),
then the operating points
  P      scene-wise 5 % lowest-margin gate, P(SWITCH) > 0.5            (canonical; every head except E1)
  all    no gate, every voxel, same threshold                          (A5 = A0 at 'all'; canonical for E1)
  bXXX   gate budgets of BETA_GRID                                     (inference only; same checkpoint and scores)
All refinement accounting is given at raw-point level (primary; W = labelled raw points per voxel and class) and at voxel
level (voxel majority label). Labels are used by metrics only. Nothing is selected or tuned here.
"""
from __future__ import annotations

import numpy as np
import torch

from src.stage08 import metrics as M
from src.stage12.common import (BETA, BETA_GRID, CONFIGS, FIXED_FAMILY, OUT, SEEDS, SPLITS, THRESHOLD, A1_EXTENSION,
                                class_names, head_path, load_head12, load_json, now, save_json, timer)

BETA_HEADS = ("A0", "A1", "A2", "A3", "A8")     # budget curve reported for these heads; A0 is the main analysis


def group_heads(group, ds, seed):
    if group == "REUSED":
        h = ["A0", "A1hist"] + ([] if (ds, seed) == A1_EXTENSION else ["A1"]) + (["A3"] if seed == 42 else [])
        if seed == 42:
            h += [f"{m}__h{hs}" for m in FIXED_FAMILY for hs in SEEDS]
        return h
    if group == "CORE":
        return (["A1"] if (ds, seed) == A1_EXTENSION else []) + ["A2"] + ([] if seed == 42 else ["A3"]) + ["A4"] + \
            (["R0"] if seed == 42 else [])
    if group == "SENS":
        return [c for c, d in CONFIGS.items() if d["phase"] == 3]
    raise ValueError(group)


def eval_dir(ds, seed):
    return OUT / "eval" / ds / f"seed{seed}"


def eval_json(cid, ds, seed):
    return eval_dir(ds, seed) / f"{cid}.json"


def base_json12(ds, seed):
    return eval_dir(ds, seed) / "E0.json"


def _acc(W, lab_t1, lab_t2, sw, mask):
    """Transition counts of a per-voxel count matrix restricted to `mask`; returns totals and per-class arrays.
    Initially correct points of voxel v: W[v, t1]; a switch turns them wrong; W[v, t2] becomes correct."""
    C = W.shape[1]
    ar = np.arange(len(W))
    c1, c2 = W[ar, lab_t1].astype(np.float64), W[ar, lab_t2].astype(np.float64)
    m, s = mask, sw & mask
    bc = lambda idx, w, q: np.bincount(idx[q], weights=w[q], minlength=C)  # noqa: E731
    tot = W[m].sum(0).astype(np.float64)
    cor0, t2lab = bc(lab_t1, c1, m), bc(lab_t2, c2, m)
    ci, ic = bc(lab_t1, c1, s), bc(lab_t2, c2, s)
    wrong0 = tot - cor0
    n = float(tot.sum())
    out = {"points": n, "initially_correct": float(cor0.sum()), "initially_wrong": float(wrong0.sum()),
           "C_to_C": float((cor0 - ci).sum()), "C_to_I": float(ci.sum()), "I_to_C": float(ic.sum()),
           "I_to_I": float((wrong0 - ic).sum()), "corrected": float(ic.sum()), "introduced": float(ci.sum()),
           "net": float(ic.sum() - ci.sum()), "top2_covered": float((cor0 + t2lab).sum()),
           "top2_label_points": float(t2lab.sum()),
           "switched_points": float(W[s].sum()), "voxels": int(m.sum()), "switched_voxels": int(s.sum())}
    r = lambda a, b: float(a / b) if b > 0 else None  # noqa: E731
    out.update(correction_rate=r(out["corrected"], out["initially_wrong"]),
               regression_rate=r(out["introduced"], out["initially_correct"]),
               top2_coverage=r(out["top2_covered"], n),
               top2_coverage_of_initially_wrong=r(out["top2_label_points"], out["initially_wrong"]))
    per = [{"points": float(tot[c]), "initially_correct": float(cor0[c]), "initially_wrong": float(wrong0[c]),
            "corrected": float(ic[c]), "introduced": float(ci[c]), "top2_coverage": r(cor0[c] + t2lab[c], tot[c]),
            "top2_coverage_of_initially_wrong": r(t2lab[c], wrong0[c]),
            "correction_rate": r(ic[c], wrong0[c]), "regression_rate": r(ci[c], cor0[c])} for c in range(C)]
    return out, per


def onehot_voxel(sub_labels, C):
    V = np.zeros((len(sub_labels), C), np.int64)
    ok = np.flatnonzero(sub_labels != 255)
    V[ok, sub_labels[ok].astype(np.int64)] = 1
    return V


def op_metrics(D, names, sw, sel, detail):
    """sw = P > thr; sel = gate mask (None = every voxel)."""
    gate = np.ones(D.n, bool) if sel is None else sel
    S = sw & gate
    final = np.where(S, D.top2, D.top1)
    met, cm = M.full_metrics(D.W, final, names, D.sub_labels if detail else None)
    per_class = met.pop("per_class")
    raw, raw_c = _acc(D.W, D.top1, D.top2, S, np.ones(D.n, bool))
    raw_g, raw_gc = _acc(D.W, D.top1, D.top2, S, gate)
    n = raw["points"]
    e0_oa = raw["initially_correct"] / n
    out = {"metrics": {k: v for k, v in met.items()}, "confusion_matrix": np.asarray(cm).astype(np.int64).tolist(),
           "per_class": {c: {**per_class[c], **{f"scene_{k}": v for k, v in raw_c[i].items()},
                             **{f"gate_{k}": v for k, v in raw_gc[i].items()}} for i, c in enumerate(names)},
           "raw": raw, "raw_gate": raw_g, "selected_voxels": int(gate.sum()), "evaluated_voxels": int(D.n),
           "selected_fraction": float(gate.mean()), "switched_voxels": int(S.sum()), "switched_fraction": float(S.mean()),
           "delta_OA": met["OA"] - e0_oa, "delta_OA_from_transitions": raw["net"] / n}
    if abs(out["delta_OA"] - out["delta_OA_from_transitions"]) > 1e-12 or raw["net"] != raw_g["net"]:
        raise RuntimeError("transition accounting disagrees with the OA change")
    if detail:
        V = D.V
        out["voxel"], vc = _acc(V, D.top1, D.top2, S, np.ones(D.n, bool))
        out["voxel_gate"], _ = _acc(V, D.top1, D.top2, S, gate)
        out["pairs"] = M.pair_table(D.W, D.top1, D.top2, final, names, gate)
    return out, final


def load_split(ds, seed, split, device):
    from src.stage08.evaluate import Truth
    from src.stage11f.data import Split
    from src.ugl_net.uncertainty_gate import select
    D = Split("MP", ds, seed, split, device)
    D.V = onehot_voxel(D.sub_labels, D.C)
    D.gate = {b: select(D.rank, D.offsets, b) if b > 0 else np.zeros(D.n, bool) for b in BETA_GRID}
    tr = Truth(ds, split, D.scenes)
    if not np.array_equal(tr.W, D.W):
        raise RuntimeError("count matrix mismatch")
    D.tile, D.n_tiles = tr.tile, tr.n_tiles
    return D


def base_entry(D, names):
    """E0, Top-2 coverage and Top-2 oracles (use ground truth: analytic bounds, not attainable predictions)."""
    zero = np.zeros(D.n, bool)
    e0, _ = op_metrics(D, names, zero, D.gate[BETA], True)
    ar = np.arange(D.n)
    n_v = D.W.sum(1).astype(np.float64)
    c1, c2 = D.W[ar, D.top1].astype(np.float64), D.W[ar, D.top2].astype(np.float64)
    out = {"E0": e0, "top_k": M.top_k_coverage(D.W, D.top3), "oracle": {}, "tiles": int(D.n_tiles),
           "mixed_label_voxel_fraction": float(((D.W > 0).sum(1) > 1).mean()),
           "voxel_consistent_top1_ceiling_OA": float(D.W.max(1).sum() / n_v.sum())}
    for tag, sel in (("all", None), ("gate05", D.gate[BETA])):
        out["oracle"][tag] = M.oracle(D.W, D.top1, D.top2, sel, names)[0]
        m = np.ones(D.n, bool) if sel is None else sel
        out["oracle"][tag]["unfixable_errors_outside_top2_raw"] = float((n_v - c1 - c2)[m].sum())
        out["oracle"][tag]["fixable_errors_raw"] = float(c2[m].sum())
    # directed confusions among ALL raw points: true class x predicted Top-1, with share whose label is the Top-2
    C = D.C
    miss = np.zeros((C, C)); incand = np.zeros((C, C))
    for c in range(C):
        miss[c] = np.bincount(D.top1, weights=D.W[:, c], minlength=C)
        q = D.top2 == c
        incand[c] = np.bincount(D.top1[q], weights=D.W[q, c], minlength=C)
    out["confusions"] = [{"true": names[t], "predicted": names[p], "raw_points": miss[t, p],
                          "label_is_top2": incand[t, p], "top2_coverage": incand[t, p] / miss[t, p]}
                         for t in range(C) for p in range(C) if t != p and miss[t, p] > 0]
    return out


def run_eval(ds, seed, group, device, log=print):
    names = class_names(ds)
    heads = [h for h in group_heads(group, ds, seed)
             if (load_json(eval_json(h, ds, seed)) or {}).get("status") != "COMPLETED"]
    need_base = (load_json(base_json12(ds, seed)) or {}).get("status") != "COMPLETED"
    if not heads and not need_base:
        log("everything already evaluated")
        return
    models = {h: load_head12(h, ds, seed, device) for h in heads}
    res = {h: {"config_id": h, "dataset": ds, "seed": seed, "protocol": "multipass_r2", "head": models[h][1],
               "splits": {}, "started": now()} for h in heads}
    base = {"dataset": ds, "seed": seed, "protocol": "multipass_r2", "splits": {}}
    bsha = {models[h][1]["backbone_sha256"] for h in heads}
    if len(bsha) > 1:
        raise RuntimeError(f"heads of one comparison use different backbone checkpoints: {bsha}")
    pd_ = eval_dir(ds, seed) / "predictions"
    pd_.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        t = timer()
        D = load_split(ds, seed, split, device)
        if need_base:
            base["splits"][split] = base_entry(D, names)
            np.savez_compressed(pd_ / f"E0_{split}.npz", top3=D.top3.astype(np.uint8), gate05=D.gate[BETA],
                                tiles=M.tile_confusions(D.W, D.top1, D.tile, D.C))
        for h in heads:
            m = models[h][0]
            prob = D.predict(m)
            if not np.isfinite(prob).all():
                raise FloatingPointError(f"{h}: non-finite switch probability")
            sw = prob > THRESHOLD
            ops = {"P": D.gate[BETA], "all": None}
            if h in BETA_HEADS:
                ops.update({f"b{int(round(1000 * b)):03d}": D.gate[b] for b in BETA_GRID})
            entry = {}
            for op, sel in ops.items():
                entry[op], final = op_metrics(D, names, sw, sel, op in ("P", "all"))
                if op in ("P", "all"):
                    tl = M.tile_confusions(D.W, final, D.tile, D.C)
                    np.savez_compressed(pd_ / f"{h}_{op}_{split}.npz", final=final.astype(np.uint8), tiles=tl)
            np.save(pd_ / f"{h}_prob_{split}.npy", prob)
            res[h]["splits"][split] = entry
            log(f"{ds} s{seed} {split} {h}: mIoU {100 * entry['P']['metrics']['mIoU']:.3f} OA "
                f"{100 * entry['P']['metrics']['OA']:.3f} net {entry['P']['raw']['net']:+.0f} | all "
                f"{100 * entry['all']['metrics']['mIoU']:.3f}")
        log(f"{split} done in {t():.0f}s")
        D.free()
        del D
    if need_base:
        base.update(status="COMPLETED", finished=now())
        save_json(base_json12(ds, seed), base)
    for h in heads:
        res[h].update(status="COMPLETED", finished=now())
        save_json(eval_json(h, ds, seed), res[h])


def descriptor_job(ds, seed, device, log=print, top_pairs=6, min_side=200):
    """Can a context descriptor separate the two candidates inside the gate? AUROC of every descriptor (SWITCH = voxel
    majority label is the Top-2 class vs KEEP = Top-1) for the most frequent directed pairs, next to the head score and
    the backbone margin. Diagnostic only (uses labels; voxels are spatially correlated, so no p-values)."""
    from scipy.stats import rankdata
    names, rows = class_names(ds), []

    def auroc(x, y):
        r = rankdata(x)
        n1 = y.sum(); n0 = len(y) - n1
        return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

    from src.stage08.models import schema
    from src.ugl_net.cpar.feature_groups import group_of
    cols = schema(ds)["column_names"]
    for split in SPLITS:
        D = load_split(ds, seed, split, device)
        pr = {h: np.load(eval_dir(ds, seed) / "predictions" / f"{h}_prob_{split}.npy") for h in ("A0", "A1hist")}
        lab = D.sub_labels.astype(np.int64)
        g = D.gate[BETA] & ((lab == D.top1) | (lab == D.top2))
        key = D.top1 * D.C + D.top2
        cnt = np.bincount(key[g], minlength=D.C ** 2)
        for k in np.argsort(-cnt)[:top_pairs]:
            q = np.flatnonzero(g & (key == k))
            y = lab[q] == D.top2[q]
            if min(y.sum(), (~y).sum()) < min_side:
                continue
            X = D.ctx[torch.from_numpy(q).to(device)].float().cpu().numpy()
            base = {"dataset": ds, "seed": seed, "split": split, "top1": names[k // D.C], "top2": names[k % D.C],
                    "voxels": int(len(q)), "switch_target_fraction": float(y.mean())}
            for j, n in enumerate(cols):
                rows.append({**base, "descriptor": n, "group": group_of(n), "auroc": auroc(X[:, j], y)})
            rows.append({**base, "descriptor": "backbone_margin (inverted)", "group": "reference",
                         "auroc": auroc(-D.margin[q], y)})
            for h, lb in (("A0", "LG-CPAR Full score"), ("A1hist", "w/o LLM Prior score")):
                rows.append({**base, "descriptor": lb, "group": "reference", "auroc": auroc(pr[h][q], y)})
        D.free()
        del D
    save_json(OUT / "eval" / ds / f"DESC_seed{seed}.json", {"status": "COMPLETED", "rows": rows, "finished": now()})
    log(f"descriptor separability {ds} s{seed}: {len(rows)} rows")
