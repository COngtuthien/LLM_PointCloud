"""Stage 05B error diagnostics on cached Stage 05 artefacts (no training, no held-out data, no LLM).

  probability_only_control  AUROC / AUPRC of label-free signals vs the learned head for three DIFFERENT binary
                            targets (raw-point weighted):
                              error        pos = n_tot - c1 (E0 wrong)           neg = c1 (E0 right)
                              recoverable  pos = c2 (ground truth = E0 top-2)    neg = n_tot - c2
                              beneficial   pos = c2 (switch helps)               neg = c1 (switch hurts);
                                           raw points whose label is outside the top-2 are excluded
                            plus a matched-count comparison: inside the same gate, the probability-only rule
                            switches exactly as many voxels as E2 (k is label-free), ranked by p_top2.
  class_pairs               directed E0 candidate pairs (top-1 -> top-2) inside the gate
  road_marking              Toronto-3D Road_marking decomposition (official 8-class mIoU kept)
  oracle_headroom           voxel-label Top-2 oracle (achievable decision space) and unconstrained raw-point
                            oracle (NOT achievable by a voxel-level model); THEORETICAL UPPER BOUNDS
  distribution_shift        training-cache (IN-SAMPLE backbone predictions) vs validation-cache statistics
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.common import metrics_cm
from src.analysis.uncertainty_analysis import weighted_auc_ap
from src.ugl_net import context_features as cf
from src.ugl_net import feature_cache as fc
from src.ugl_net.calibration import SUBSETS, Evaluator, ValData
from src.ugl_net.common import SEEDS, load_json
from src.ugl_net.uncertainty_gate import scene_ranks, select

ORACLE_LABEL = "THEORETICAL UPPER BOUND — NOT ACTUAL LLM PERFORMANCE"


def _auc(score, pos, neg):
    if pos.sum() <= 0 or neg.sum() <= 0:
        return None, None
    return weighted_auc_ap(np.asarray(score, np.float64), pos, neg)


def prob_signals(vd: ValData):
    p1, p2 = vd.prob3[:, 0], vd.prob3[:, 1]
    return {"p_top2 (Stage 05 probability-only)": p2, "negative_margin": -vd.margin,
            "top2_conditional p2/(p1+p2)": p2 / np.maximum(p1 + p2, 1e-12), "negative_max_softmax": -p1,
            "normalised_entropy": vd.entropy_norm}


def targets(vd: ValData):
    n, c1, c2 = vd.n_tot, vd.c1, vd.c2
    return {"error": (n - c1, c1), "recoverable": (c2, n - c2), "beneficial": (c2, c1)}


def probability_only_control(vd: ValData, scores, subsets=("assessment", "full", "calibration")):
    rows = []
    sig = prob_signals(vd)
    tg = targets(vd)
    for sub in subsets:
        m = vd.masks[sub]
        for dom in ("all", 0.02, 0.05, 0.10):
            d = m & vd.sel[dom]
            for tname, (pos, neg) in tg.items():
                P, N = pos[d], neg[d]
                base = dict(dataset=vd.ds, subset=sub, domain=str(dom), target=tname, positive_weight=float(P.sum()),
                            negative_weight=float(N.sum()), prevalence=float(P.sum() / max(P.sum() + N.sum(), 1e-12)))
                for sn, s in sig.items():
                    a, ap = _auc(s[d], P, N)
                    rows.append({**base, "signal": sn, "family": "probability-only", "seed": -1, "AUROC": a, "AUPRC": ap})
                for exp in ("E1", "E2"):
                    for sd in SEEDS:
                        z = scores[(exp, sd)]
                        a, ap = _auc(z["logit"][d], P, N)
                        rows.append({**base, "signal": f"{exp} head", "family": "learned head", "seed": sd,
                                     "AUROC": a, "AUPRC": ap})
                        if exp == "E2":
                            for probe in ("ctx_neutral", "struct_neutral"):
                                a, ap = _auc(z[f"logit_{probe}"][d], P, N)
                                rows.append({**base, "signal": f"E2 head [{probe} probe]", "family": "inference probe",
                                             "seed": sd, "AUROC": a, "AUPRC": ap})
    return pd.DataFrame(rows)


def matched_count(vd: ValData, scores, configs, ev: Evaluator, class_w=None):
    """E2 vs probability-only rules switching the SAME number of voxels inside the same gate (full split k)."""
    rows, comp = [], []
    ranker = {"p_top2": vd.prob3[:, 1], "negative_margin": -vd.margin}
    for cname, (b, t) in configs.items():
        sel = vd.sel[b]
        idx = np.flatnonzero(sel)
        for sd in SEEDS:
            S_e2 = (scores[("E2", sd)]["score"] >= t) & sel
            k = int(S_e2.sum())
            sets = {"E2": S_e2}
            for rn, r in ranker.items():
                o = idx[np.argsort(-r[idx], kind="stable")[:k]]
                S = np.zeros(vd.n, bool)
                S[o] = True
                sets[f"probability-only ({rn})"] = S
            for rule, S in sets.items():
                for sub in SUBSETS:
                    r, _ = ev.evaluate(S, sub, sel)
                    rows.append({"dataset": vd.ds, "config": cname, "budget": b, "threshold": t, "seed": sd,
                                 "rule": rule, "k_switched_full": k, "subset": sub,
                                 **{c: r[c] for c in ("mIoU", "OA", "dmIoU_pp", "dOA_pp", "corrected", "corrupted",
                                                      "net_corrected", "switch_precision", "switched_voxels")
                                    if c in r}, "E0_mIoU": ev_e0(ev, sub)[0], "E0_OA": ev_e0(ev, sub)[1]})
                # composition of switches by target class (full split)
                for c, n in enumerate(vd.names):
                    mm = S & (vd.top2 == c)
                    comp.append({"dataset": vd.ds, "config": cname, "seed": sd, "rule": rule, "target_class": n,
                                 "switched_voxels": int(mm.sum()), "switched_raw": float(vd.n_tot[mm].sum()),
                                 "corrected": float(vd.c2[mm].sum()), "corrupted": float(vd.c1[mm].sum()),
                                 "class_weight": None if class_w is None else class_w[c]})
    df = pd.DataFrame(rows)
    df["dmIoU_pp"] = 100 * (df.mIoU - df.E0_mIoU)
    df["dOA_pp"] = 100 * (df.OA - df.E0_OA)
    return df, pd.DataFrame(comp)


def ev_e0(ev: Evaluator, sub):
    m = metrics_cm(ev.base[sub][0])
    return m["mIoU"], m["OA"]


# ----------------------------------------------------------------------------- class pairs
def class_pairs(vd: ValData, scores, configs, ev: Evaluator, gate=0.05, subsets=("full", "assessment")):
    rows = []
    C = vd.C
    sel = vd.sel[gate]
    pair = vd.top1.astype(np.int64) * C + vd.top2
    S_cfg = {cn: [(scores[("E2", sd)]["score"] >= t) & vd.sel[b] for sd in SEEDS] for cn, (b, t) in configs.items()}
    e0_full = metrics_cm(ev.base["full"][0])
    for sub in subsets:
        m = vd.masks[sub]
        dom = m & sel
        for pid in np.unique(pair[dom]):
            i, j = divmod(int(pid), C)
            pm = dom & (pair == pid)
            r = {"dataset": vd.ds, "subset": sub, "gate": gate, "pair": f"{vd.names[i]}->{vd.names[j]}",
                 "top1": vd.names[i], "top2": vd.names[j], "voxels": int(pm.sum()),
                 "candidate_raw_points": float(vd.n_tot[pm].sum()), "top1_correct": float(vd.c1[pm].sum()),
                 "top2_correct": float(vd.c2[pm].sum()),
                 "outside_top2": float((vd.n_tot - vd.c1 - vd.c2)[pm].sum()),
                 "mean_margin_voxel": float(vd.margin[pm].mean()),
                 "mean_margin_raw": float((vd.margin[pm] * vd.n_tot[pm]).sum() / max(vd.n_tot[pm].sum(), 1)),
                 "recoverable_all_voxels": float(vd.c2[m & (pair == pid)].sum()),
                 "recoverable_outside_gate": float(vd.c2[m & (pair == pid) & ~sel].sum())}
            for cn, Ss in S_cfg.items():
                acc = {k: [] for k in ("sw", "ben", "harm", "net", "prec", "remain", "dmiou", "diou1", "diou2")}
                for S in Ss:
                    Sp = S & pm
                    ben, harm = float(vd.c2[Sp].sum()), float(vd.c1[Sp].sum())
                    swr = float(vd.n_tot[Sp].sum())
                    acc["sw"].append(int(Sp.sum()))
                    acc["ben"].append(ben)
                    acc["harm"].append(harm)
                    acc["net"].append(ben - harm)
                    acc["prec"].append(ben / swr if swr else np.nan)
                    acc["remain"].append(float(vd.c2[pm & ~S].sum()))
                    if sub == "full":
                        cm, _, _ = ev.confusion(S & (pair == pid), "full")
                        mt = metrics_cm(cm)
                        acc["dmiou"].append(100 * (mt["mIoU"] - e0_full["mIoU"]))
                        acc["diou1"].append(100 * (mt["IoU"][i] - e0_full["IoU"][i]))
                        acc["diou2"].append(100 * (mt["IoU"][j] - e0_full["IoU"][j]))
                r.update({f"{cn}_switched_voxels": np.mean(acc["sw"]), f"{cn}_beneficial": np.mean(acc["ben"]),
                          f"{cn}_harmful": np.mean(acc["harm"]), f"{cn}_net": np.mean(acc["net"]),
                          f"{cn}_net_sd": np.std(acc["net"], ddof=1),
                          f"{cn}_switch_precision": np.nanmean(acc["prec"]) if np.isfinite(acc["prec"]).any() else None,
                          f"{cn}_remaining_recoverable": np.mean(acc["remain"])})
                if sub == "full":
                    r.update({f"{cn}_pair_only_dmIoU_pp": np.mean(acc["dmiou"]),
                              f"{cn}_pair_only_dIoU_top1_pp": np.mean(acc["diou1"]),
                              f"{cn}_pair_only_dIoU_top2_pp": np.mean(acc["diou2"])})
            rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- Road_marking (Toronto-3D)
def road_marking(vd: ValData, scores, configs, ev: Evaluator, thresholds):
    names = vd.names
    if "Road_marking" not in names:
        return pd.DataFrame()
    R, M = names.index("Road"), names.index("Road_marking")
    keep = [i for i in range(vd.C) if i != M]
    rr = (vd.top1 == R) & (vd.top2 == M)
    mr = (vd.top1 == M) & (vd.top2 == R)
    rows = []

    def rec(S, label, exp, sd, b, t, sub):
        cm, _, Sm = ev.confusion(S, sub)
        mt = metrics_cm(cm)
        return {"dataset": vd.ds, "config": label, "experiment": exp, "seed": sd, "budget": b, "threshold": t,
                "subset": sub, "mIoU_8class": mt["mIoU"], "mean_IoU_excl_Road_marking_7class": float(np.nanmean(mt["IoU"][keep])),
                "OA": mt["OA"], "IoU_Road": mt["IoU"][R], "IoU_Road_marking": mt["IoU"][M],
                "precision_Road_marking": mt["precision"][M], "recall_Road_marking": mt["recall"][M],
                "precision_Road": mt["precision"][R], "recall_Road": mt["recall"][R],
                "Road_pred_as_Road_marking": cm[R, M], "Road_marking_pred_as_Road": cm[M, R],
                "Road_switched_to_Road_marking_corrupted": float(vd.c1[Sm & rr].sum()),
                "Road_marking_recovered_from_Road": float(vd.c2[Sm & rr].sum()),
                "Road_marking_switched_to_Road_corrupted": float(vd.c1[Sm & mr].sum()),
                "Road_recovered_from_Road_marking": float(vd.c2[Sm & mr].sum())}

    for sub in ("full", "assessment", "calibration"):
        rows.append(rec(np.zeros(vd.n, bool), "E0", "E0", -1, "none", "KEEP_ALL", sub))
        for label, (exp, b, t) in configs.items():
            for sd in SEEDS:
                S = (scores[(exp, sd)]["score"] >= t) & vd.sel[b]
                rows.append(rec(S, label, exp, sd, str(b), t, sub))
        for b in (0.05,) + tuple(x for x in {configs.get("E2 calibrated", ("E2", 0.05, 0.5))[1]} if x != 0.05):
            for t in thresholds:
                for sd in SEEDS:
                    S = (scores[("E2", sd)]["score"] >= t) & vd.sel[b]
                    rows.append(rec(S, f"E2 curve b={b}", "E2", sd, str(b), t, sub))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- oracle
def oracle_headroom(vd: ValData, ev: Evaluator, ref: dict):
    """ref[(subset)] = {'E0':..., 'E2_original':..., 'E2_calibrated':..., 'E2_same_budget_0.5': {b: mIoU}, ...}."""
    rows = []
    C = vd.C
    for b in (0.02, 0.05, 0.10, "all"):
        sel = vd.sel[b]
        S = sel & (vd.c2 > vd.c1)
        for sub in SUBSETS:
            cm, _, Sm = ev.confusion(S, sub)
            mv = metrics_cm(cm)
            # unconstrained raw-point oracle: inside the selection every raw point labelled t1 or t2 is correct
            cmr = cm.copy()
            m = vd.masks[sub] & sel
            keep1 = m & ~S        # voxel oracle kept t1: the t2-labelled points become correct
            sw = m & S            # voxel oracle switched: the t1-labelled points become correct
            t1, t2 = vd.top1, vd.top2
            np.add.at(cmr, (t2[keep1], t1[keep1]), -vd.c2[keep1])
            np.add.at(cmr, (t2[keep1], t2[keep1]), vd.c2[keep1])
            np.add.at(cmr, (t1[sw], t2[sw]), -vd.c1[sw])
            np.add.at(cmr, (t1[sw], t1[sw]), vd.c1[sw])
            mr = metrics_cm(cmr)
            r0 = ref[sub]
            rows.append({"dataset": vd.ds, "budget": str(b), "subset": sub, "label": ORACLE_LABEL,
                         "E0_mIoU": r0["E0"], "oracle_voxel_mIoU": mv["mIoU"], "oracle_voxel_OA": mv["OA"],
                         "oracle_rawpoint_mIoU": mr["mIoU"], "oracle_rawpoint_OA": mr["OA"],
                         "oracle_voxel_switched_voxels": int(Sm.sum()),
                         "oracle_voxel_minus_E0_pp": 100 * (mv["mIoU"] - r0["E0"]),
                         "oracle_rawpoint_minus_E0_pp": 100 * (mr["mIoU"] - r0["E0"]),
                         "E2_original_mIoU": r0["E2_original"],
                         "oracle_voxel_minus_E2_original_pp": 100 * (mv["mIoU"] - r0["E2_original"]),
                         "E2_calibrated_mIoU": r0["E2_calibrated"],
                         "oracle_voxel_minus_E2_calibrated_pp": 100 * (mv["mIoU"] - r0["E2_calibrated"]),
                         "E2_same_budget_thr0.5_mIoU": r0.get("same_budget", {}).get(str(b)),
                         "oracle_voxel_minus_E2_same_budget_pp": None if r0.get("same_budget", {}).get(str(b)) is None
                         else 100 * (mv["mIoU"] - r0["same_budget"][str(b)])})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- distribution shift
def _load_split_arrays(ds, split):
    fd = fc.cache_dir(ds, split)
    man = load_json(fd / "manifest.json")
    ld = lambda f: np.concatenate([np.load(fd / f"{s}_{f}.npy") for s in man["scenes"]])  # noqa: E731
    top3 = ld("top3_idx").astype(np.int64)
    prob = ld("top3_prob").astype(np.float64)
    margin = ld("margin").astype(np.float64)
    ent = ld("entropy").astype(np.float64)
    lab = ld("labels").astype(np.int64)
    off = np.concatenate([[0], np.cumsum(man["sizes"])]).astype(np.int64)
    return {"top3": top3, "prob": prob, "margin": margin, "entropy": ent, "labels": lab, "offsets": off,
            "scenes": man["scenes"]}


def _js(p, q):
    p = np.asarray(p, np.float64) / max(np.sum(p), 1e-12)
    q = np.asarray(q, np.float64) / max(np.sum(q), 1e-12)
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log(np.where(a > 0, a, 1) / np.where(b > 0, b, 1)), 0)))  # noqa
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _ks_w1(a, b):
    from scipy.stats import ks_2samp, wasserstein_distance
    return float(ks_2samp(a, b).statistic), float(wasserstein_distance(a, b))


def distribution_shift(ds, names, sample=1_000_000, seed=20261212):
    C = len(names)
    sp = {s: _load_split_arrays(ds, s) for s in ("train", "validation")}
    rng = np.random.default_rng(seed)
    stats, dists, per_class, pairs, hist = [], [], [], [], []
    hb = np.linspace(0, 1, 51)
    doms = {}
    for s, a in sp.items():
        rank = scene_ranks(a["margin"], a["offsets"])
        lab_ok = a["labels"] != 255
        doms[s] = {"all": lab_ok, "gate_0.10": lab_ok & select(rank, a["offsets"], 0.10),
                   "gate_0.05": lab_ok & select(rank, a["offsets"], 0.05)}
    for dn in ("all", "gate_0.10", "gate_0.05"):
        samp = {}
        for s, a in sp.items():
            d = doms[s][dn]
            lab, t1, t2 = a["labels"][d], a["top3"][d, 0], a["top3"][d, 1]
            err = lab != t1
            rec_ = lab == t2
            out = err & ~rec_
            mg, p1, en = a["margin"][d], a["prob"][d, 0], a["entropy"][d] / np.log(C)
            q = np.quantile(mg, [0.05, 0.25, 0.5, 0.75, 0.95])
            stats.append({"dataset": ds, "split": s, "domain": dn, "voxels": int(d.sum()),
                          "E0_accuracy_voxel": float(1 - err.mean()), "E0_error_rate_voxel": float(err.mean()),
                          "top2_recoverable_rate_voxel": float(rec_.mean()),
                          "recoverable_share_of_errors": float(rec_.sum() / max(err.sum(), 1)),
                          "outside_top2_share_of_errors": float(out.sum() / max(err.sum(), 1)),
                          "KEEP_target_fraction": float((~err).mean()), "SWITCH_target_fraction": float(rec_.mean()),
                          "outside_top2_fraction": float(out.mean()),
                          "margin_mean": float(mg.mean()), **{f"margin_q{int(100 * p)}": float(v) for p, v in
                                                              zip([0.05, 0.25, 0.5, 0.75, 0.95], q)},
                          "p_top1_mean": float(p1.mean()), "entropy_norm_mean": float(en.mean())})
            for qn, qv in (("margin", mg), ("p_top1", p1)):
                h = np.histogram(qv, hb)[0].astype(np.float64)
                for lo, hi, v in zip(hb[:-1], hb[1:], h / max(h.sum(), 1)):
                    hist.append({"dataset": ds, "split": s, "domain": dn, "quantity": qn, "bin_lo": lo, "bin_hi": hi,
                                 "fraction": v})
            k = min(sample, len(mg))
            ii = rng.choice(len(mg), k, replace=False)
            samp[s] = {"margin": mg[ii], "p_top1": p1[ii], "entropy_norm": en[ii]}
            lab_cnt = np.bincount(lab, minlength=C)
            err_cnt = np.bincount(lab[err], minlength=C)
            rec_cnt = np.bincount(lab[rec_], minlength=C)
            for c, n in enumerate(names):
                per_class.append({"dataset": ds, "split": s, "domain": dn, "class": n, "voxels": int(lab_cnt[c]),
                                  "share": float(lab_cnt[c] / max(lab_cnt.sum(), 1)),
                                  "E0_error_rate": float(err_cnt[c] / lab_cnt[c]) if lab_cnt[c] else None,
                                  "recoverable_errors_as_true_class": int(rec_cnt[c])})
            pc = np.bincount(t1 * C + t2, minlength=C * C)
            prc = np.bincount((t1 * C + t2)[rec_], minlength=C * C)
            for pid in np.flatnonzero(pc):
                i, j = divmod(int(pid), C)
                pairs.append({"dataset": ds, "split": s, "domain": dn, "pair": f"{names[i]}->{names[j]}",
                              "voxels": int(pc[pid]), "share": float(pc[pid] / pc.sum()),
                              "recoverable_voxels": int(prc[pid]),
                              "recoverable_share": float(prc[pid] / max(prc.sum(), 1))})
        for f in ("margin", "p_top1", "entropy_norm"):
            ks, w1 = _ks_w1(samp["train"][f], samp["validation"][f])
            dists.append({"dataset": ds, "domain": dn, "quantity": f, "KS": ks, "W1": w1})
        pt = pd.DataFrame([p for p in pairs if p["domain"] == dn])
        for col, nm in (("voxels", "candidate_pair_distribution"), ("recoverable_voxels", "recoverable_pair_distribution")):
            piv = pt.pivot_table(index="pair", columns="split", values=col, aggfunc="sum", fill_value=0)
            dists.append({"dataset": ds, "domain": dn, "quantity": nm, "JS_divergence_nats": _js(piv.get("train", 0),
                                                                                              piv.get("validation", 0))})
        pcd = pd.DataFrame([p for p in per_class if p["domain"] == dn])
        piv = pcd.pivot_table(index="class", columns="split", values="voxels", aggfunc="sum", fill_value=0)
        dists.append({"dataset": ds, "domain": dn, "quantity": "label_class_distribution",
                      "JS_divergence_nats": _js(piv["train"], piv["validation"])})
    # geometry (context) feature shift on a deterministic subsample of labelled voxels
    geo = []
    cman = load_json(cf.cache_dir(ds, "train") / "manifest.json")
    fn = cman["feature_names"]
    gidx = [i for i, n in enumerate(fn) if n.startswith(("g16_", "g32_", "col"))]
    X = {}
    for s, a in sp.items():
        d = doms[s]["all"]
        pick = np.sort(rng.choice(np.flatnonzero(d), min(sample // 2, int(d.sum())), replace=False))
        parts = []
        for si, sc in enumerate(a["scenes"]):
            lo, hi = a["offsets"][si], a["offsets"][si + 1]
            loc = pick[(pick >= lo) & (pick < hi)] - lo
            Z = np.load(cf.cache_dir(ds, s) / f"{sc}_context.npy", mmap_mode="r")
            parts.append(np.asarray(Z[loc][:, gidx], np.float64))
        X[s] = np.concatenate(parts)
    from scipy.stats import ks_2samp
    for k, i in enumerate(gidx):
        tr, va = X["train"][:, k], X["validation"][:, k]
        sd = tr.std() + 1e-12
        geo.append({"dataset": ds, "feature": fn[i], "train_mean": float(tr.mean()), "val_mean": float(va.mean()),
                    "SMD": float((va.mean() - tr.mean()) / sd), "KS": float(ks_2samp(tr, va).statistic)})
    return (pd.DataFrame(stats), pd.DataFrame(dists), pd.DataFrame(per_class), pd.DataFrame(pairs),
            pd.DataFrame(geo), pd.DataFrame(hist))
