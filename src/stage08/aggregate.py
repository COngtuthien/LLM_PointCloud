"""S13-S16 — aggregation of the saved Stage 08 job results into analysis tables (CPU only, no inference).

Checkpoint-selection categories (predefined, one checkpoint per training run in every main aggregate):
  validation_best   best.pth (historical validation-selected checkpoint)                       -> PRIMARY
  first50_best      best_upto_e050.pth (dynamic) or best.pth when its epoch <= 50 (all other runs)
  final             last.pth (last trained epoch)
  epoch50           epoch050.pth (dynamic) or last.pth when it was saved at epoch 50
Initial (untrained) snapshots are diagnostics only and never enter rankings. Multiple checkpoints of one run are never
counted as independent replicates; the three refinement seeds share one frozen backbone per dataset.
Exploratory rankings (Tables B/C, metric-specific maxima) are post-hoc views of held-out results, not prospective
model selection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.stage08.common import (DATASETS_, LABEL, MAIN_ORDER, OUT8, R8, REFINERS, SUPPLEMENTARY, TAB8,
                                canonical_op, class_names, load_json, save_json)
from src.stage08.evaluate import job_path, tiles_path

BOOT_B = 2000
BOOT_SEED = 20261213
METRICS = ["mIoU", "OA", "mAcc", "macro_F1", "macro_precision", "macro_recall", "weighted_F1"]


# ------------------------------------------------------------------ loading
def load_inventory():
    inv = load_json(R8 / "STAGE08_CHECKPOINT_INVENTORY.json")
    return inv["checkpoints"], inv["states"]


def job(ds, jid):
    return load_json(job_path(ds, jid))


def base_job_id(r):
    return f"BASE|{r['dataset']}|{r['method']}|{'best' if r['category'] == 'validation_best' else 'last'}"


def flat(meta, split, op, met, names):
    d = dict(meta)
    d.update(split=split, op=op)
    for k in METRICS:
        d[k] = met.get(k)
    vl = met.get("voxel_level") or {}
    d["voxel_mIoU"], d["voxel_OA"] = vl.get("mIoU"), vl.get("OA")
    d["top2_coverage"] = met.get("top2_coverage")
    d["mIoU_7class_excl_Road_marking"] = met.get("mIoU_7class_excl_Road_marking")
    for n in names:
        pc = met["per_class"][n]
        for k in ("IoU", "precision", "recall", "F1", "support", "TP", "FP", "FN"):
            d[f"{k}__{n}"] = pc.get(k)
    rf = met.get("refinement") or {}
    for k in ("switched_voxels", "switch_rate_voxels", "beneficial_raw", "harmful_raw", "wrong_to_wrong_raw",
              "net_corrected_raw", "switch_precision", "switch_coverage", "remaining_candidate_selection_errors_raw",
              "errors_outside_top2_raw", "selected_voxels"):
        d[k] = rf.get(k)
    return d


def checkpoint_long():
    rows, states = load_inventory()
    out, missing = [], []
    for r in rows:
        if not r["eligible"] or r["kind"] == "other":
            continue
        ds = r["dataset"]
        names = class_names(ds)
        jid = base_job_id(r) if r["kind"] == "baseline" else f"REF|{r['state_id']}"
        j = job(ds, jid)
        if not j or j.get("status") != "COMPLETED":
            missing.append((r["checkpoint_id"], jid))
            continue
        meta = {"checkpoint_id": r["checkpoint_id"], "method": r["method"], "dataset": ds, "seed": r["seed"],
                "category": r["category"], "epoch": r.get("saved_epoch"), "updates": r.get("optimizer_updates"),
                "state_id": r.get("state_id"), "job_id": jid, "kind": r["kind"],
                "hist_val_mIoU": r.get("hist_val_mIoU"), "hist_best_epoch": r.get("hist_best_epoch"),
                "diagnostic_only": r["category"] == "initial_untrained"}
        for split, sd in j["splits"].items():
            for op, met in sd["settings"].items():
                out.append(flat(meta, split, op, met, names))
    for ds in DATASETS_:   # E0 = PointNet++ R2 (frozen refinement backbone) and R2 of last.pth
        names = class_names(ds)
        for n in ("best", "last"):
            j = job(ds, f"R2|{ds}|PointNet2_MSG|{n}")
            if not j:
                missing.append((f"R2 {ds} {n}", "R2"))
                continue
            meta = {"checkpoint_id": f"{'E0' if n == 'best' else 'E0_last'}|{ds}|s42|{n}.pth(R2)",
                    "method": "E0" if n == "best" else "E0_last", "dataset": ds, "seed": 42,
                    "category": "validation_best" if n == "best" else "final", "epoch": j["saved_epoch"],
                    "updates": None, "state_id": None, "job_id": j["job_id"], "kind": "r2", "hist_val_mIoU": None,
                    "hist_best_epoch": None, "diagnostic_only": False}
            for split, sd in j["splits"].items():
                out.append(flat(meta, split, "none", sd["settings"]["none"], names))
    df = pd.DataFrame(out)
    return df, missing


def derive_groups(df):
    """Adds boolean columns grp_<category> for the four predefined per-run checkpoint categories."""
    df = df.copy()
    for g in ("validation_best", "first50_best", "final", "epoch50"):
        df[f"grp_{g}"] = False
    key = ["method", "dataset", "seed"]
    for _, g in df[df.split == "heldout"].groupby(key):
        cats = dict(zip(g.category, g.checkpoint_id))
        ep = dict(zip(g.checkpoint_id, g.epoch))
        sel = {"validation_best": cats.get("validation_best"), "final": cats.get("final")}
        if "best_within_50" in cats:
            sel["first50_best"] = cats["best_within_50"]
        elif cats.get("validation_best") and (ep.get(cats["validation_best"]) or 999) <= 50:
            sel["first50_best"] = cats["validation_best"]
        if "epoch_050" in cats:
            sel["epoch50"] = cats["epoch_050"]
        elif cats.get("final") and ep.get(cats["final"]) == 50:
            sel["epoch50"] = cats["final"]
        for grp, cid in sel.items():
            if cid:
                df.loc[df.checkpoint_id == cid, f"grp_{grp}"] = True
    return df


def canonical(df, split="heldout", include_e1_gated=True):
    """One row per checkpoint at the method's canonical operating point."""
    m = df.split == split
    ref = df.method.isin(REFINERS + SUPPLEMENTARY)
    can = df.apply(lambda r: r.op == (canonical_op(r.method) if r.method in REFINERS + SUPPLEMENTARY else "none"), axis=1)
    out = df[m & can].copy()
    if include_e1_gated:
        e1g = df[m & (df.method == "E1") & (df.op == "P")].copy()
        e1g["method"] = "E1_gated"
        out = pd.concat([out, e1g])
    out["is_refiner"] = out.method.isin(REFINERS + SUPPLEMENTARY + ["E1_gated"])
    return out.reset_index(drop=True)


def with_validation(df, op_mode="canonical"):
    """Held-out rows joined with the SAME checkpoint/operating point on validation (Stage 08 recomputation)."""
    h = canonical(df, "heldout")
    v = canonical(df, "validation")
    cols = ["checkpoint_id", "method"] + METRICS + [c for c in df.columns if c.startswith("IoU__")]
    vv = v[cols].rename(columns={c: f"val_{c}" for c in cols if c not in ("checkpoint_id", "method")})
    out = h.merge(vv, on=["checkpoint_id", "method"], how="left")
    out["gap_mIoU_pp"] = 100 * (out["val_mIoU"] - out["mIoU"])
    out["gap_OA_pp"] = 100 * (out["val_OA"] - out["OA"])
    return out


# ------------------------------------------------------------------ statistics
def seed_stats(g, col):
    x = g[col].astype(float).values
    s = g.seed.values
    if len(x) == 0:
        return {}
    i_best, i_worst = int(np.nanargmax(x)), int(np.nanargmin(x))
    return {"n": len(x), "mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if len(x) > 1 else None,
            "median": float(np.median(x)), "min": float(np.min(x)), "max": float(np.max(x)),
            "range": float(np.max(x) - np.min(x)), "best_seed": int(s[i_best]), "worst_seed": int(s[i_worst]),
            "values": dict(zip([int(a) for a in s], [float(a) for a in x]))}


def multi_seed_table(cv, group="validation_best"):
    rows = []
    sub = cv[cv[f"grp_{group}"]] if f"grp_{group}" in cv else cv
    for (ds, m), g in sub.groupby(["dataset", "method"]):
        r = {"dataset": ds, "method": m, "group": group, "n_seeds": len(g)}
        for col in ("mIoU", "OA", "mAcc", "macro_F1", "val_mIoU", "gap_mIoU_pp"):
            if col in g:
                st = seed_stats(g, col)
                for k in ("mean", "sd", "median", "min", "max", "range", "best_seed", "worst_seed"):
                    r[f"{col}_{k}"] = st.get(k)
        rows.append(r)
    return pd.DataFrame(rows)


def load_tiles(ds, jid):
    p = tiles_path(ds, jid)
    if not p.exists():
        return None
    z = np.load(p)
    return {k: z[k] for k in z.files}


def tile_stack(cv, ds, method, op):
    """(S, T, C, C) tile confusions of the validation_best checkpoints of `method` (seed order)."""
    g = cv[(cv.dataset == ds) & (cv.method == method) & cv.grp_validation_best].sort_values("seed")
    out = []
    for _, r in g.iterrows():
        t = load_tiles(ds, r.job_id)
        out.append(t[op if r.kind == "refinement" else "none"])
    return np.stack(out) if out else None, list(g.seed)


def bootstrap_diff(TA, TB, B=BOOT_B, seed=BOOT_SEED):
    """Spatial-tile paired bootstrap of mean-over-seeds mIoU/OA difference A - B (pp). TA (Sa,T,C,C), TB (Sb,T,C,C)."""
    from src.stage08.metrics import miou_from_cms, oa_from_cms
    rng = np.random.default_rng(seed)
    T = TA.shape[1]
    C2 = TA.shape[2] * TA.shape[3]
    fa = TA.reshape(TA.shape[0], T, C2).astype(np.float64)
    fb = TB.reshape(TB.shape[0], T, C2).astype(np.float64)
    C = TA.shape[2]
    dm, do = np.empty(B), np.empty(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, T, T), minlength=T).astype(np.float64)
        ca = np.einsum("t,stk->sk", w, fa).reshape(-1, C, C)
        cb = np.einsum("t,stk->sk", w, fb).reshape(-1, C, C)
        dm[b] = 100 * (np.nanmean(miou_from_cms(ca)) - np.nanmean(miou_from_cms(cb)))
        do[b] = 100 * (np.nanmean(oa_from_cms(ca)) - np.nanmean(oa_from_cms(cb)))
    obs_a = TA.sum(1)
    obs_b = TB.sum(1)
    est_m = 100 * (np.nanmean(miou_from_cms(obs_a)) - np.nanmean(miou_from_cms(obs_b)))
    est_o = 100 * (np.nanmean(oa_from_cms(obs_a)) - np.nanmean(oa_from_cms(obs_b)))
    return {"diff_mIoU_pp": est_m, "ci95_mIoU_pp": [float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))],
            "diff_OA_pp": est_o, "ci95_OA_pp": [float(np.percentile(do, 2.5)), float(np.percentile(do, 97.5))],
            "tiles": T, "B": B, "p_le_0_mIoU": float((dm <= 0).mean())}


COMPARISONS = [("E0", "PointNet2_MSG"), ("E1", "E0"), ("E1_gated", "E0"), ("E2", "E0"), ("E2", "E1"),
               ("E3_CPAR", "E2"), ("E4_Rule", "E3_CPAR"), ("E4_LG_CPAR", "E3_CPAR"), ("E4_LG_CPAR", "E4_Rule"),
               ("E5_Dynamic", "E2"), ("E5_Dynamic", "E3_CPAR"), ("E6_Dynamic_Rule", "E5_Dynamic"),
               ("E6_Dynamic_LG", "E5_Dynamic"), ("E6_Dynamic_LG", "E6_Dynamic_Rule"), ("E6_Dynamic_LG", "E4_LG_CPAR")]


def comparisons(cv, op_of=None, boot=True):
    """Paired held-out differences (validation_best checkpoints, canonical operating points)."""
    rows = []
    for ds in DATASETS_:
        for a, b in COMPARISONS:
            ga = cv[(cv.dataset == ds) & (cv.method == a) & cv.grp_validation_best].set_index("seed")
            gb = cv[(cv.dataset == ds) & (cv.method == b) & cv.grp_validation_best].set_index("seed")
            if ga.empty or gb.empty:
                continue
            r = {"dataset": ds, "A": a, "B": b}
            for col in ("mIoU", "OA", "mAcc", "macro_F1"):
                if len(gb) == 1:   # single-model reference (baselines / E0): difference per seed of A
                    d = 100 * (ga[col] - gb[col].iloc[0])
                else:
                    common = ga.index.intersection(gb.index)
                    d = 100 * (ga.loc[common, col] - gb.loc[common, col])
                r[f"d_{col}_mean_pp"] = float(d.mean())
                r[f"d_{col}_sd_pp"] = float(d.std(ddof=1)) if len(d) > 1 else None
                if col == "mIoU":
                    r["per_seed_d_mIoU_pp"] = {int(k): float(v) for k, v in d.items()}
                    r["wins"], r["ties"], r["losses"] = int((d > 0.05).sum()), int((d.abs() <= 0.05).sum()), int((d < -0.05).sum())
            r["paired"] = len(gb) > 1 and len(ga) > 1
            if boot:
                opa = canonical_op(a) if a in REFINERS else ("P" if a == "E1_gated" else None)
                opb = canonical_op(b) if b in REFINERS else ("P" if b == "E1_gated" else None)
                TA, _ = tile_stack(cv, ds, "E1" if a == "E1_gated" else a, opa)
                TB, _ = tile_stack(cv, ds, "E1" if b == "E1_gated" else b, opb)
                if TA is not None and TB is not None:
                    r["bootstrap"] = bootstrap_diff(TA, TB)
            rows.append(r)
    return rows


def spearman(x, y):
    from scipy.stats import kendalltau, spearmanr
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None, None
    return float(spearmanr(x[ok], y[ok])[0]), float(kendalltau(x[ok], y[ok])[0])


def write_table(df, name, caption, floatfmt=4):
    """CSV + Markdown + LaTeX (no optional dependencies)."""
    TAB8.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB8 / f"{name}.csv", index=False)

    def fmt(v):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "N/A"
        if isinstance(v, (float, np.floating)):
            return f"{v:.{floatfmt}f}"
        return str(v)
    cols = list(df.columns)
    md = [f"**{name}** — {caption}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        md.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    (TAB8 / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")  # noqa: E731
    tex = [r"\begin{table}[t]", r"\centering", r"\small", f"\\caption{{{esc(caption)}}}", f"\\label{{tab:{name}}}",
           r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule", " & ".join(esc(c) for c in cols) + r" \\",
           r"\midrule"]
    for _, r in df.iterrows():
        tex.append(" & ".join(esc(fmt(r[c])) for c in cols) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB8 / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    return df


def pm(mean, sd, scale=100, nd=2):
    if mean is None or (isinstance(mean, float) and not np.isfinite(mean)):
        return "N/A"
    s = f"{scale * mean:.{nd}f}"
    if sd is not None and np.isfinite(sd):
        s += f" ± {scale * sd:.{nd}f}"
    return s


def save_summary(obj):
    save_json(R8 / "STAGE08_SUMMARY.json", obj)


def method_order(ms):
    order = MAIN_ORDER + ["E1_gated", "E0_last", "E2_CrossFit"]
    return sorted(ms, key=lambda m: order.index(m) if m in order else 99)


def label(m):
    return LABEL.get(m, m)


__all__ = ["checkpoint_long", "derive_groups", "canonical", "with_validation", "multi_seed_table", "comparisons",
           "write_table", "pm", "spearman", "bootstrap_diff", "tile_stack", "load_tiles", "OUT8"]
