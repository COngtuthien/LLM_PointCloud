"""Stage 06C — quality of the GPT self-reported switch scores (descriptive; nothing is fitted on the pilot).

Scores are self-reported numbers, not logits. Questions: diversity, saturation, within-group (dataset, directed pair,
binary GT target) variation = the part an E2-Smooth group mean cannot reproduce, and whether that variation relates
to anything E2 / the backbone does not already encode.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.ugl_net.common import SEEDS
from src.ugl_net.llm_teacher.pilot_evaluation import auroc


def distribution(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    a = df[df.t_answered]
    groups = [("all answered", a)] + [(f"role={r}", g) for r, g in a.groupby("role")] + \
             [("target=SWITCH (GT=Top-2)", a[a.y_switch]), ("target=KEEP (GT=Top-1)", a[a.y_keep]),
              ("teacher correct", a[a.t_correct]), ("teacher wrong", a[~a.t_correct]),
              ("E2 (majority) correct", a[a.e2ok_maj]), ("E2 (majority) wrong", a[~a.e2ok_maj])]
    for ds in sorted(df.dataset.unique()):
        for name, g in groups:
            s = g[g.dataset == ds].t_score.dropna()
            if not len(s):
                continue
            vc = s.round(3).value_counts()
            rows.append({"dataset": ds, "group": name, "n": len(s), "min": s.min(), "q10": s.quantile(.1),
                         "q25": s.quantile(.25), "median": s.median(), "mean": s.mean(), "q75": s.quantile(.75),
                         "q90": s.quantile(.9), "max": s.max(), "sd": s.std(ddof=1) if len(s) > 1 else np.nan,
                         "distinct_values": int(vc.size), "most_common_value": float(vc.index[0]),
                         "most_common_share": float(vc.iloc[0] / len(s)),
                         "saturated_share(<=0.05|>=0.95)": float(((s <= 0.05) | (s >= 0.95)).mean())})
    return pd.DataFrame(rows)


def within_group(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Variance decomposition over (dataset, pair, GT target) among answered, GT-in-Top-2 responses (the population
    from which training targets would come). eta2 = share explained by group means (what E2-Smooth reproduces)."""
    a = df[df.t_answered & df.in_top2].copy()
    a["y"] = a.y_switch.astype(int)
    a["grp"] = a.dataset + "|" + a.pair + "|" + a.y.astype(str)
    gm = a.groupby("grp").t_score.transform("mean")
    gs = a.groupby("grp").t_score.transform("size")
    a["dev"] = a.t_score - gm
    out = {}
    rows = []
    for ds, g in a.groupby("dataset"):
        tot = ((g.t_score - g.t_score.mean()) ** 2).sum()
        within = (g.dev ** 2).sum()
        multi = g[gs[g.index] >= 3]
        rows.append({"dataset": ds, "n": len(g), "groups": g.grp.nunique(), "groups_n>=3": multi.grp.nunique(),
                     "total_var": tot / max(len(g) - 1, 1), "within_group_sd": float(np.sqrt(within / max(len(g) - 1, 1))),
                     "eta2_group_means": 1 - within / tot if tot else np.nan,
                     "within_group_sd_groups_n>=3": float(multi.dev.std(ddof=1)) if len(multi) > 1 else np.nan,
                     "share_zero_deviation": float((g.dev.abs() < 1e-9).mean())})
        # does the within-group deviation relate to E2 error / backbone confidence?
        e2err = np.abs(g.y - g.e2p_mean)
        for name, x in (("|y - p_E2| (E2 error magnitude)", e2err), ("p_Top2 (backbone)", g.p_top2),
                        ("margin (backbone)", g.margin), ("p_E2 mean", g.e2p_mean)):
            # orient deviation toward the target: positive = teacher more confident in the true answer than group
            dev_t = np.where(g.y == 1, g.dev, -g.dev)
            rho, p = spearmanr(dev_t, x) if len(g) > 3 else (np.nan, np.nan)
            out.setdefault(ds, {})[name] = {"spearman": float(rho), "p": float(p), "n": int(len(g))}
    return pd.DataFrame(rows), out


def versus_e2(df: pd.DataFrame) -> pd.DataFrame:
    """Discrimination of GT=Top-2 vs GT=Top-1 on the SAME answered GT-in-Top-2 anchors, plus rank correlations and
    descriptive calibration. The 'no-fit average' just averages the two scores (nothing estimated on the pilot)."""
    rows = []
    for (ds, role), g in df[df.t_answered & df.in_top2].groupby(["dataset", "role"]):
        y = g.y_switch.values.astype(bool)
        r = {"dataset": ds, "role": role, "n": len(g), "n_switch": int(y.sum()),
             "AUROC_teacher": auroc(g.t_score.values, y), "AUROC_E2_mean": auroc(g.e2p_mean.values, y),
             "AUROC_p_top2": auroc(g.p_top2.values, y),
             "AUROC_no_fit_average(teacher,E2)": auroc((g.t_score.values + g.e2p_mean.values) / 2, y)}
        for k, s in enumerate(SEEDS):
            r[f"AUROC_E2_seed{s}"] = auroc(g[f"e2p_{s}"].values, y)
        for name, x in (("E2_mean", g.e2p_mean), ("p_top2", g.p_top2), ("margin", g.margin)):
            r[f"spearman_teacher_vs_{name}"] = float(spearmanr(g.t_score, x)[0]) if len(g) > 3 else np.nan
        r["Brier_teacher"] = float(np.mean((g.t_score - y) ** 2))
        r["Brier_E2_mean"] = float(np.mean((g.e2p_mean - y) ** 2))
        r["ECE5_teacher"] = ece(g.t_score.values, y)
        r["ECE5_E2_mean"] = ece(g.e2p_mean.values, y)
        # within E2-uncertain anchors (where extra information would matter)
        u = np.abs(g.e2p_mean.values - 0.5) < 0.3
        r["n_E2_uncertain(|p-0.5|<0.3)"] = int(u.sum())
        r["AUROC_teacher_E2_uncertain"] = auroc(g.t_score.values[u], y[u]) if u.sum() else None
        r["AUROC_E2_E2_uncertain"] = auroc(g.e2p_mean.values[u], y[u]) if u.sum() else None
        rows.append(r)
    return pd.DataFrame(rows)


def ece(p, y, bins=5):
    e = np.clip(np.floor(p * bins).astype(int), 0, bins - 1)
    out = 0.0
    for b in range(bins):
        m = e == b
        if m.any():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


def reliability(df: pd.DataFrame, bins=5) -> pd.DataFrame:
    rows = []
    g0 = df[df.t_answered & df.in_top2]
    for ds, g in g0.groupby("dataset"):
        for src, p in (("teacher", g.t_score.values), ("E2 mean", g.e2p_mean.values)):
            e = np.clip(np.floor(p * bins).astype(int), 0, bins - 1)
            for b in range(bins):
                m = e == b
                rows.append({"dataset": ds, "source": src, "bin": f"[{b / bins:.1f},{(b + 1) / bins:.1f})", "n": int(m.sum()),
                             "mean_score": float(p[m].mean()) if m.any() else np.nan,
                             "observed_switch_rate": float(g.y_switch.values[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)
