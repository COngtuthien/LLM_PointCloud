"""Tasks 09-13 — Top-k ambiguity, predictive uncertainty, calibration, selective-prediction thresholds
and THEORETICAL oracle refinement, computed on VALIDATION predictions only (held-out never used).

All statistics are exact full-resolution (raw-point) statistics obtained by weighting every voxel
with its raw-label counts W[v, c] (see src/analysis/common.py). Probabilities are recomputed as
softmax(fp16 logits -> fp32). Natural logarithms; normalised entropy = H / ln(C).

Outputs: results/analysis/uncertainty/<ds>_<model>.json (+ _curves.npz, _examples.csv).
Usage: python -m src.analysis.uncertainty_analysis [--runs Toronto3D/RandLANet ...]
"""
from __future__ import annotations

import argparse
import csv
import time

import numpy as np
from scipy.optimize import minimize_scalar

from src.analysis.common import (ANA, RUNS, class_names, confusion_w, derive, exp_dir, load_json,
                                 load_run_split, metrics_cm, save_json)
from src.datasets.dataset_info import IGNORE, SPLIT_TRAIN  # noqa: F401
from src.utils.common import PROJECT_ROOT

OUT = ANA / "uncertainty"
BUDGETS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
MARGIN_T = [0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50]
CONF_T = [0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
NENT_T = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
SUCCESS = [0.25, 0.50, 0.75, 0.90, 1.00]
N_BINS_CAL = 15
RANDOM_SEED = 0
UB = "THEORETICAL UPPER BOUND - NOT ACTUAL LLM PERFORMANCE"
# classes that are not separable from XYZ geometry alone (Toronto-3D road markings are painted, i.e. a
# colour/intensity class lying in the road plane); oracle variants excluding corrections TO these classes
# are reported as a sensitivity analysis.
NON_GEOMETRIC = {"Toronto3D": ["Road_marking"], "ParisLille3D": []}


# ----------------------------------------------------------------------------- weighted helpers

def weighted_auc_ap(score, pos, neg):
    """AUROC (ties = 1/2) and average precision for detecting `pos` (errors) by larger `score`."""
    u, inv = np.unique(score, return_inverse=True)
    P = np.bincount(inv, weights=pos)[::-1]
    N = np.bincount(inv, weights=neg)[::-1]
    before = np.cumsum(P) - P
    auc = float((N * (before + 0.5 * P)).sum() / (P.sum() * N.sum()))
    tp, fp = np.cumsum(P), np.cumsum(N)
    prec = tp / np.maximum(tp + fp, 1e-12)
    ap = float((P * prec).sum() / P.sum())
    return auc, ap


def risk_coverage(score, n_tot, n_err, grid=np.linspace(0.0, 1.0, 201)):
    """Selective risk when abstaining on the most uncertain points first (score high = uncertain)."""
    u, inv = np.unique(score, return_inverse=True)  # ascending: most certain first
    Wg = np.bincount(inv, weights=n_tot)
    Eg = np.bincount(inv, weights=n_err)
    cw, ce = np.cumsum(Wg), np.cumsum(Eg)
    tot = cw[-1]
    cov = cw / tot
    risk = ce / np.maximum(cw, 1e-12)
    aurc = float((Wg / tot * risk).sum())
    r = ce[-1] / tot
    aurc_opt = float(r + (1 - r) * np.log(max(1 - r, 1e-12)))
    gi = np.interp(grid, cov, risk, left=risk[0], right=risk[-1])
    return {"AURC": aurc, "AURC_optimal": aurc_opt, "E_AURC": aurc - aurc_opt}, np.stack([grid, gi])


def calibration(conf, n_tot, n_cor, nb=N_BINS_CAL):
    edges = np.linspace(0, 1, nb + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, nb - 1)
    w = np.bincount(b, weights=n_tot, minlength=nb)
    c = np.bincount(b, weights=conf * n_tot, minlength=nb)
    a = np.bincount(b, weights=n_cor, minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        mc, acc = c / w, a / w
    tot = w.sum()
    gap = np.abs(acc - mc)
    ece = float(np.nansum(w / tot * gap))
    big = w >= 1e-4 * tot
    mce = float(np.nanmax(gap[big])) if big.any() else float("nan")
    oc = float(np.nansum(w / tot * np.clip(mc - acc, 0, None)))  # overconfidence part of ECE
    return {"ECE": ece, "MCE": mce, "ECE_overconfidence_part": oc, "bins": {"edges": edges, "weight": w / tot,
                                                                          "mean_conf": mc, "accuracy": acc}}


def nll_brier(P, W):
    tot = W.sum()
    lp = np.log(np.clip(P, 1e-12, None))
    nll = float(-(W * lp).sum() / tot)
    s2 = (P.astype(np.float64) ** 2).sum(1)
    brier = float(((W * (s2[:, None] - 2 * P + 1)).sum()) / tot)
    return nll, brier


def softmax_T(logits, T):
    z = logits.astype(np.float32) / T
    z -= z.max(1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(1, keepdims=True)
    return z


# ----------------------------------------------------------------------------- analysis

class RunAnalysis:
    def __init__(self, ds, m, pred_dir=None, split="validation"):
        """pred_dir: optional alternative prediction export (Stage 03); its saved top-3 ranking (torch.topk of
        the fp32 logits, official convention) is then used instead of re-ranking the fp16 softmax."""
        self.ds, self.m = ds, m
        self.names = class_names(ds)
        self.C = len(self.names)
        R = load_run_split(ds, m, split, with_logits=True, pred_dir=pred_dir)
        keep = R["W"].sum(1) > 0  # voxels without labelled raw points carry no weight
        self.R = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in R.items()}
        self.W, self.P = self.R["W"], self.R["P"]
        self.D = derive(self.P, self.W, order=self.R.get("top3_saved"))
        self.tot = float(self.W.sum())
        self.E = float(self.D["n_err"].sum())
        self.cm = confusion_w(self.W, self.D["pred"], self.C)
        self.base = metrics_cm(self.cm)
        D = self.D
        self.scores = {"confidence": 1.0 - D["conf"], "margin": 1.0 - D["margin"], "entropy": D["nentropy"]}
        rk = [np.argsort(np.argsort(s, kind="stable"), kind="stable") for s in self.scores.values()]
        self.scores["combined_rank"] = (rk[0] + rk[1] + rk[2]).astype(np.float64)
        rng = np.random.default_rng(RANDOM_SEED)
        self.scores["random"] = rng.random(len(self.W))
        self.order = {k: np.argsort(-s, kind="stable") for k, s in self.scores.items()}

    # ---------------------------------------------------------------- Task 09
    def topk(self):
        D, tot, E = self.D, self.tot, self.E
        r2, r3 = D["n_rank2"].sum(), D["n_rank3"].sum()
        out = {"top1_acc": D["n_cor"].sum() / tot, "top2_acc": (D["n_cor"].sum() + r2) / tot,
               "top3_acc": (D["n_cor"].sum() + r2 + r3) / tot, "n_points": tot, "n_errors": E,
               "error_rate": E / tot,
               "conditional_on_error": {"gt_rank2": r2 / E, "gt_within_top2": r2 / E, "gt_rank3": r3 / E,
                                        "gt_within_top3": (r2 + r3) / E, "gt_outside_top3": 1 - (r2 + r3) / E}}
        # per class
        C, W, t3 = self.C, self.W, D["top3"]
        per = {}
        for c in range(C):
            sup = W[:, c].sum()
            h1 = W[t3[:, 0] == c, c].sum()
            h2 = h1 + W[t3[:, 1] == c, c].sum()
            h3 = h2 + W[t3[:, 2] == c, c].sum()
            err = sup - h1
            row = self.cm[c].astype(float).copy()
            row[c] = 0
            comp = np.argsort(-row)[:3]
            per[self.names[c]] = {"support": sup, "top1_acc": h1 / sup, "top2_acc": h2 / sup, "top3_acc": h3 / sup,
                                  "errors": err, "top2_recovery_among_errors": (h2 - h1) / err if err else None,
                                  "top3_recovery_among_errors": (h3 - h1) / err if err else None,
                                  "competitors": [{"class": self.names[j], "share_of_class_errors": row[j] / err if err else 0}
                                                  for j in comp if row[j] > 0]}
        out["per_class"] = per
        # confused (true, pred) pairs and recoverable (pred, true=rank2) pairs
        pairs = []
        for a in range(C):
            for b in range(C):
                if a != b and self.cm[a, b] > 0:
                    pairs.append({"true": self.names[a], "pred": self.names[b], "points": int(self.cm[a, b]),
                                  "share_of_all_errors": self.cm[a, b] / E,
                                  "share_of_true_class": self.cm[a, b] / self.cm[a].sum()})
        out["confused_pairs"] = sorted(pairs, key=lambda d: -d["points"])
        rec = np.zeros((C, C))
        np.add.at(rec, (t3[:, 0], t3[:, 1]), D["n_rank2"])
        rp = [{"pred_top1": self.names[a], "true_top2": self.names[b], "points": rec[a, b],
               "share_of_all_errors": rec[a, b] / E} for a in range(C) for b in range(C) if rec[a, b] > 0]
        out["recoverable_top2_pairs"] = sorted(rp, key=lambda d: -d["points"])
        und = {}
        for d in pairs:
            k = " / ".join(sorted([d["true"], d["pred"]]))
            und[k] = und.get(k, 0) + d["points"]
        out["confused_unordered_pairs"] = sorted([{"pair": k, "points": v, "share_of_all_errors": v / E}
                                                  for k, v in und.items()], key=lambda d: -d["points"])
        return out

    def patterns(self):
        D = self.D
        conf, mg, p3 = D["conf"], D["margin"], D["p3"]
        p1 = conf
        groups = {
            "high_conf_ge0.9": conf >= 0.9, "mid_conf_0.6_0.9": (conf >= 0.6) & (conf < 0.9),
            "low_conf_lt0.6": conf < 0.6,
            "two_way_margin_lt0.1_p3_lt0.05": (mg < 0.1) & (p3 < 0.05),
            "three_way_p3_ge0.15_p1mp3_lt0.3": (p3 >= 0.15) & ((p1 - p3) < 0.3),
        }
        out = {}
        for k, msk in groups.items():
            n = D["n_tot"][msk].sum()
            e = D["n_err"][msk].sum()
            r2 = D["n_rank2"][msk].sum()
            r3 = D["n_rank3"][msk].sum()
            out[k] = {"share_points": n / self.tot, "share_of_all_errors": e / self.E, "error_rate": e / n if n else None,
                      "correct_points": n - e, "error_points": e,
                      "top2_recovery_among_errors": r2 / e if e else None,
                      "top3_recovery_among_errors": (r2 + r3) / e if e else None}
        # confidence bins
        edges = [0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001]
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            msk = (conf >= lo) & (conf < hi)
            n, e = D["n_tot"][msk].sum(), D["n_err"][msk].sum()
            r2, r3 = D["n_rank2"][msk].sum(), D["n_rank3"][msk].sum()
            bins.append({"conf_lo": lo, "conf_hi": min(hi, 1.0), "share_points": n / self.tot,
                         "share_of_all_errors": e / self.E, "error_rate": e / n if n else None,
                         "top2_recovery_among_errors": r2 / e if e else None,
                         "top3_recovery_among_errors": (r2 + r3) / e if e else None})
        return {"groups": out, "confidence_bins": bins,
                "definitions": {"high_conf": "max prob >= 0.9", "low_conf": "max prob < 0.6",
                                "two_way": "p1-p2 < 0.1 and p3 < 0.05",
                                "three_way": "p3 >= 0.15 and p1-p3 < 0.3"}}, groups

    def examples(self, groups, path):
        rng = np.random.default_rng(RANDOM_SEED)
        D, R = self.D, self.R
        rows = []
        for g, msk in groups.items():
            for cor_flag in (True, False):
                sel = msk & ((D["n_err"] == 0) if cor_flag else (D["n_cor"] == 0))
                idx = np.flatnonzero(sel)
                if len(idx) == 0:
                    continue
                for v in rng.choice(idx, size=min(3, len(idx)), replace=False):
                    t3 = D["top3"][v]
                    rows.append({"pattern": g, "correct": cor_flag, "scene": R["scenes"][int(R["scene"][v])],
                                 "voxel_index": int(R["sub_index"][v]),
                                 "x": float(R["xyz"][v, 0]), "y": float(R["xyz"][v, 1]), "z": float(R["xyz"][v, 2]),
                                 "true_majority": self.names[int(self.W[v].argmax())], "raw_points": int(D["n_tot"][v]),
                                 "top1": self.names[t3[0]], "p1": round(float(self.P[v, t3[0]]), 4),
                                 "top2": self.names[t3[1]], "p2": round(float(self.P[v, t3[1]]), 4),
                                 "top3": self.names[t3[2]], "p3": round(float(self.P[v, t3[2]]), 4)})
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return len(rows)

    # ---------------------------------------------------------------- Task 10
    def uncertainty(self, curves):
        D = self.D
        out = {}
        for k in ("confidence", "margin", "entropy", "combined_rank"):
            auc, ap = weighted_auc_ap(self.scores[k], D["n_err"], D["n_cor"])
            rc, grid = risk_coverage(self.scores[k], D["n_tot"], D["n_err"])
            out[k] = {"AUROC_error_detection": auc, "AUPRC_error_detection": ap, **rc}
            curves[f"rc_{k}"] = grid
        out["error_base_rate"] = self.E / self.tot
        # distributions (weighted histograms), error-rate vs score
        for name, x, rng_ in (("conf", D["conf"], (0, 1)), ("margin", D["margin"], (0, 1)),
                              ("nentropy", D["nentropy"], (0, 1))):
            e = np.linspace(*rng_, 51)
            curves[f"hist_{name}_correct"] = np.histogram(x, e, weights=D["n_cor"])[0] / D["n_cor"].sum()
            curves[f"hist_{name}_error"] = np.histogram(x, e, weights=D["n_err"])[0] / D["n_err"].sum()
            curves[f"hist_{name}_edges"] = e
            e20 = np.linspace(*rng_, 21)
            hw = np.histogram(x, e20, weights=D["n_tot"])[0]
            he = np.histogram(x, e20, weights=D["n_err"])[0]
            curves[f"errrate_{name}"] = np.stack([e20[:-1], e20[1:], hw / self.tot,
                                                  np.where(hw > 0, he / np.maximum(hw, 1), np.nan)])
        per = {}
        for c in range(self.C):
            w = self.W[:, c].astype(np.float64)
            corr = (D["pred"] == c)
            wc, we = w * corr, w * (~corr)
            per[self.names[c]] = {
                "mean_conf": float((w * D["conf"]).sum() / w.sum()),
                "mean_margin": float((w * D["margin"]).sum() / w.sum()),
                "mean_nentropy": float((w * D["nentropy"]).sum() / w.sum()),
                "mean_conf_correct": float((wc * D["conf"]).sum() / wc.sum()) if wc.sum() else None,
                "mean_conf_error": float((we * D["conf"]).sum() / we.sum()) if we.sum() else None,
                "mean_nentropy_error": float((we * D["nentropy"]).sum() / we.sum()) if we.sum() else None}
        out["per_class_by_true_label"] = per
        for k, nm in (("conf", "conf"), ("margin", "margin"), ("nentropy", "nentropy")):
            x = D[nm]
            out[f"mean_{k}_correct"] = float((x * D["n_cor"]).sum() / D["n_cor"].sum())
            out[f"mean_{k}_error"] = float((x * D["n_err"]).sum() / D["n_err"].sum())
        return out

    # ---------------------------------------------------------------- Task 11
    def calibration(self, curves):
        D = self.D
        cal = calibration(D["conf"], D["n_tot"], D["n_cor"])
        nll, brier = nll_brier(self.P, self.W)
        curves["reliability"] = np.stack([cal["bins"]["edges"][:-1], cal["bins"]["edges"][1:], cal["bins"]["weight"],
                                          cal["bins"]["mean_conf"], cal["bins"]["accuracy"]])
        out = {"ECE_15": cal["ECE"], "MCE_15": cal["MCE"], "ECE_overconfidence_part": cal["ECE_overconfidence_part"],
               "NLL": nll, "Brier": brier, "mean_confidence": float((D["conf"] * D["n_tot"]).sum() / self.tot),
               "accuracy": 1 - self.E / self.tot}
        # class-wise (by predicted class): mean confidence vs precision
        pc = {}
        for c in range(self.C):
            msk = D["pred"] == c
            n = D["n_tot"][msk].sum()
            if n:
                pc[self.names[c]] = {"mean_conf": float((D["conf"][msk] * D["n_tot"][msk]).sum() / n),
                                     "precision": float(D["n_cor"][msk].sum() / n), "share": float(n / self.tot)}
        out["by_predicted_class"] = pc
        # temperature scaling: fit on the first half (along the principal axis) of every validation window,
        # evaluate on the second half -> spatially separated calibration/evaluation subsets
        man = load_json(PROJECT_ROOT / "datasets/processed" / self.ds / "split_manifest.json")
        half = np.zeros(len(self.W), bool)
        for si, s in enumerate(self.R["scenes"]):
            sp = man["scenes"][s]["split_protocol"]
            ax, org = np.array(sp["principal_axis_xy"]), np.array(sp["axis_origin_xy_local"])
            a, b = sp["val_t_interval"]
            msk = self.R["scene"] == si
            t = (self.R["xyz"][msk, :2].astype(np.float64) - org) @ ax
            half[msk] = t < (a + b) / 2
        L, W = self.R["logits"], self.W
        cal_i, ev_i = np.flatnonzero(half), np.flatnonzero(~half)

        def nll_T(T, idx):
            Pt = softmax_T(L[idx], T)
            return float(-(W[idx] * np.log(np.clip(Pt, 1e-12, None))).sum() / W[idx].sum())

        res = minimize_scalar(lambda lt: nll_T(np.exp(lt), cal_i), bounds=(np.log(0.2), np.log(10)), method="bounded",
                              options={"xatol": 1e-3})
        T = float(np.exp(res.x))
        ts = {"temperature": T, "fit_subset": "first half of each validation window along the scene principal axis",
              "eval_subset": "second half", "fit_points": float(W[cal_i].sum()), "eval_points": float(W[ev_i].sum())}
        for tag, Tv in (("before", 1.0), ("after", T)):
            Pe = softmax_T(L[ev_i], Tv)
            de = derive(Pe, W[ev_i])
            c = calibration(de["conf"], de["n_tot"], de["n_cor"])
            n_, b_ = nll_brier(Pe, W[ev_i])
            auc, _ = weighted_auc_ap(1 - de["margin"], de["n_err"], de["n_cor"])
            ts[tag] = {"ECE_15": c["ECE"], "MCE_15": c["MCE"], "NLL": n_, "Brier": b_,
                       "accuracy": float(de["n_cor"].sum() / de["n_tot"].sum()), "AUROC_margin": auc}
            curves[f"reliability_ts_{tag}"] = np.stack([c["bins"]["edges"][:-1], c["bins"]["mean_conf"],
                                                        c["bins"]["accuracy"], c["bins"]["weight"]])
        out["temperature_scaling"] = ts
        return out

    # ---------------------------------------------------------------- Task 12/13
    def oracle_cm(self, sel, k, exclude=()):
        """Confusion matrix after an ideal oracle corrects every selected error whose true class is
        within the top-k candidates (THEORETICAL UPPER BOUND). Corrections to `exclude` classes are skipped."""
        D, C = self.D, self.C
        cm = self.cm.copy()
        v = np.flatnonzero(sel)
        pred = D["pred"][v]
        ex = np.array([self.names.index(e) for e in exclude], np.int64)
        for j in range(1, k):
            cj = D["top3"][v, j]
            w = self.W[v, cj].astype(np.float64) * ~np.isin(cj, ex)
            moved = np.bincount(cj * C + pred, weights=w, minlength=C * C).reshape(C, C)
            fixed = np.bincount(cj, weights=w, minlength=C)
            cm = cm - np.rint(moved).astype(np.int64)
            cm[np.arange(C), np.arange(C)] += np.rint(fixed).astype(np.int64)
        return cm

    def simulated_cm(self, sel, k, s):
        """Expected confusion matrix for a hypothetical candidate-restricted reasoner with success rate s:
        if the true class is among the top-k candidates it is chosen with probability s, otherwise one of
        the other candidates uniformly; if the true class is absent, a uniformly random candidate is chosen.
        Selected points that were initially correct can therefore be damaged. SIMULATION, NOT MEASURED."""
        C = self.C
        v = np.flatnonzero(sel)
        A = self.W[v].astype(np.float64)
        T = self.D["top3"][v, :k]
        cm = self.cm.astype(np.float64) - confusion_w(self.W[v], self.D["pred"][v], C)
        inK = np.zeros((len(v), C), bool)
        for j in range(k):
            inK[np.arange(len(v)), T[:, j]] = True
        for c in range(C):
            a = A[:, c]
            if a.sum() == 0:
                continue
            ic = inK[:, c]
            cm[c, c] += s * a[ic].sum()
            for j in range(k):
                tj = T[:, j]
                wj = np.where(ic, (1 - s) / (k - 1), 1.0 / k) * a * (tj != c)
                cm[c] += np.bincount(tj, weights=wj, minlength=C)
        return cm

    def eval_selection(self, sel, with_oracle=True):
        D = self.D
        n = D["n_tot"][sel].sum()
        e = D["n_err"][sel].sum()
        r2 = D["n_rank2"][sel].sum()
        r3 = D["n_rank3"][sel].sum()
        out = {"selected_points": n, "selected_pct": 100 * n / self.tot, "selected_voxels": int(sel.sum()),
               "error_rate_selected": e / n if n else None, "errors_captured_pct": 100 * e / self.E,
               "top2_recovery_among_selected_errors": r2 / e if e else None,
               "top3_recovery_among_selected_errors": (r2 + r3) / e if e else None,
               "recoverable_errors_top2": r2, "recoverable_errors_top3": r2 + r3,
               "correct_points_selected": n - e}
        if with_oracle:
            for k in (2, 3):
                mk = metrics_cm(self.oracle_cm(sel, k))
                out[f"oracle_top{k}_OA"] = mk["OA"]
                out[f"oracle_top{k}_mIoU"] = mk["mIoU"]
                out[f"oracle_top{k}_dOA_pp"] = 100 * (mk["OA"] - self.base["OA"])
                out[f"oracle_top{k}_dmIoU_pp"] = 100 * (mk["mIoU"] - self.base["mIoU"])
                out[f"oracle_top{k}_corrected_points"] = r2 if k == 2 else r2 + r3
                out[f"oracle_top{k}_errors_recovered_pct"] = 100 * (r2 if k == 2 else r2 + r3) / self.E
                ex = NON_GEOMETRIC[self.ds]
                if ex:
                    mx = metrics_cm(self.oracle_cm(sel, k, ex))
                    out[f"oracle_top{k}_dOA_pp_excl_nongeom"] = 100 * (mx["OA"] - self.base["OA"])
                    out[f"oracle_top{k}_dmIoU_pp_excl_nongeom"] = 100 * (mx["mIoU"] - self.base["mIoU"])
        return out

    def budget_mask(self, key, frac):
        o = self.order[key]
        cum = np.cumsum(self.D["n_tot"][o])
        kk = int(np.searchsorted(cum, frac * self.tot) + 1)
        m = np.zeros(len(o), bool)
        m[o[:kk]] = True
        return m

    def selection(self):
        D = self.D
        rows = []
        for t in MARGIN_T:
            rows.append({"policy": "threshold", "score": "margin", "rule": f"p1-p2 < {t}", "param": t,
                         **self.eval_selection(D["margin"] < t)})
        for t in CONF_T:
            rows.append({"policy": "threshold", "score": "confidence", "rule": f"max prob < {t}", "param": t,
                         **self.eval_selection(D["conf"] < t)})
        for t in NENT_T:
            rows.append({"policy": "threshold", "score": "entropy", "rule": f"H/lnC > {t}", "param": t,
                         **self.eval_selection(D["nentropy"] > t)})
        rows.append({"policy": "threshold", "score": "combined", "rule": "margin < 0.1 OR H/lnC > 0.3", "param": None,
                     **self.eval_selection((D["margin"] < 0.1) | (D["nentropy"] > 0.3))})
        rows.append({"policy": "threshold", "score": "combined", "rule": "max prob < 0.7 AND margin < 0.2",
                     "param": None, **self.eval_selection((D["conf"] < 0.7) & (D["margin"] < 0.2))})
        for key in ("margin", "confidence", "entropy", "combined_rank", "random"):
            for b in BUDGETS:
                rows.append({"policy": "budget", "score": key, "rule": f"top {int(b * 100)}% most uncertain"
                             if key != "random" else f"random {int(b * 100)}% (seed {RANDOM_SEED})", "param": b,
                             **self.eval_selection(self.budget_mask(key, b))})
        allsel = np.ones(len(self.W), bool)
        rows.append({"policy": "global", "score": "all", "rule": "all points (global oracle)", "param": 1.0,
                     **self.eval_selection(allsel)})
        return rows

    def per_class_oracle(self):
        out = {}
        pol = {"global": np.ones(len(self.W), bool), "margin_5pct": self.budget_mask("margin", 0.05),
               "margin_10pct": self.budget_mask("margin", 0.10), "margin_20pct": self.budget_mask("margin", 0.20),
               "random_10pct": self.budget_mask("random", 0.10)}
        for name, sel in pol.items():
            for k in (2, 3):
                mk = metrics_cm(self.oracle_cm(sel, k))
                out[f"{name}_top{k}"] = {c: {"IoU_before": self.base["IoU"][i], "IoU_after": mk["IoU"][i],
                                             "dIoU_pp": 100 * (mk["IoU"][i] - self.base["IoU"][i])}
                                         for i, c in enumerate(self.names)}
        return out

    def simulation(self):
        rows = []
        pol = {"global": np.ones(len(self.W), bool), "margin_5pct": self.budget_mask("margin", 0.05),
               "margin_10pct": self.budget_mask("margin", 0.10), "margin_20pct": self.budget_mask("margin", 0.20)}
        for name, sel in pol.items():
            for k in (2, 3):
                for s in SUCCESS:
                    mk = metrics_cm(self.simulated_cm(sel, k, s))
                    rows.append({"selection": name, "k": k, "success_rate": s, "OA": mk["OA"], "mIoU": mk["mIoU"],
                                 "dOA_pp": 100 * (mk["OA"] - self.base["OA"]),
                                 "dmIoU_pp": 100 * (mk["mIoU"] - self.base["mIoU"])})
        return rows


def train_vs_val_topk(ds, m):
    """Voxel-level (sub-resolution, majority label) top-k on the training region vs validation region."""
    out = {}
    for split in ("train", "validation"):
        d = exp_dir(ds, m) / "predictions" / split
        man = load_json(d / "manifest.json")
        h = np.zeros(3)
        n = 0
        for s in man["files"]:
            lab = np.load(d / f"{s}_labels.npy").astype(np.int64)
            t3 = np.load(d / f"{s}_top3_idx.npy").astype(np.int64)
            mk = lab != IGNORE
            hit = t3[mk] == lab[mk, None]
            h += np.cumsum(hit, 1).astype(bool).sum(0)
            n += mk.sum()
        out[split] = {"top1_acc": h[0] / n, "top2_acc": h[1] / n, "top3_acc": h[2] / n, "n_voxels": n}
    return out


def run(ds, m):
    t0 = time.time()
    A = RunAnalysis(ds, m)
    curves = {}
    res = {"dataset": ds, "model": m, "split": "validation", "resolution": "full (raw points, exact via voxel weights)",
           "probabilities": "softmax of exported fp16 logits (fp32)", "label": UB + " (oracle sections only)",
           "baseline": {k: A.base[k] for k in ("OA", "mIoU", "mAcc", "macro_F1")}, "baseline_IoU": A.base["IoU"],
           "class_names": A.names, "non_geometric_classes": NON_GEOMETRIC[ds]}
    res["topk"] = A.topk()
    pat, groups = A.patterns()
    res["patterns"] = pat
    res["n_examples"] = A.examples(groups, OUT / f"{ds}_{m}_examples.csv")
    res["uncertainty"] = A.uncertainty(curves)
    res["calibration"] = A.calibration(curves)
    res["selection"] = A.selection()
    res["per_class_oracle"] = A.per_class_oracle()
    res["simulation"] = A.simulation()
    res["simulation_note"] = ("Hypothetical candidate-restricted reasoner with assumed success rate; expected "
                              "confusion matrices; NOT measured LLM performance.")
    res["train_vs_val_topk_voxel_level"] = train_vs_val_topk(ds, m)
    res["seconds"] = time.time() - t0
    save_json(OUT / f"{ds}_{m}.json", res)
    np.savez_compressed(OUT / f"{ds}_{m}_curves.npz", **curves)
    print(ds, m, f"{res['seconds']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for ds, m in RUNS:
        if args.runs and f"{ds}/{m}" not in args.runs:
            continue
        run(ds, m)


if __name__ == "__main__":
    main()
