"""Stage 12 figures (PNG 600 dpi, PDF, SVG + source CSV). Colours follow the entity in every figure."""
from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.stage11.figures import AXIS, GRID, INK, INK2, SERIES, style  # noqa: E402,F401
from src.stage12.common import DS_LABEL, RES  # noqa: E402

FIGD = RES / "figures"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#9dc8f7", "#1b64be", "#0b2f5e"])
DIV = LinearSegmentedColormap.from_list("div", ["#a3401a", "#f47230", "#f2f2f2", "#257de0", "#123f78"])


def save(fig, name, data, where=None):
    d = where or FIGD
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(d / f"{name}.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight")
    fig.savefig(d / f"{name}_preview.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    (d / "data").mkdir(exist_ok=True)
    cols = list(dict.fromkeys(k for r in data for k in r))
    with open(d / "data" / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(data)
    return name


def prior_heatmap(ds, bank):
    style()
    pairs, G = list(bank["entries"]), bank["group_ids"]
    R = np.array([bank["entries"][p]["ratings"] for p in pairs], float)
    P = np.array([bank["entries"][p]["prior"] for p in pairs], float)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 0.17 * len(pairs) + 1.5), sharey=True)
    for a, M, cm, lim, t in ((ax[0], R, SEQ, (0, 4), "LLM rating (0-4)"), (ax[1], P, DIV, (-1, 1), "normalised prior P")):
        im = a.imshow(M, cmap=cm, vmin=lim[0], vmax=lim[1], aspect="auto")
        a.set_xticks(range(len(G)), [g.replace("_", " ") for g in G], rotation=55, ha="right", fontsize=6)
        a.set_yticks(range(len(pairs)), [p.replace("__", " / ").replace("_", " ") for p in pairs], fontsize=6)
        a.grid(False)
        a.set_title(t)
        fig.colorbar(im, ax=a, fraction=0.04, pad=0.02)
        if M is R:
            for i in range(len(pairs)):
                for j in range(len(G)):
                    a.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=5, color="white" if M[i, j] > 2 else INK)
    fig.suptitle(f"LLM class-pair relevance bank - {DS_LABEL[ds]}", fontsize=9)
    fig.tight_layout()
    save(fig, f"LLM_prior_{ds}", [{"pair": p, **{f"rating_{g}": r for g, r in zip(G, R[i])},
                                   **{f"prior_{g}": r for g, r in zip(G, P[i])}} for i, p in enumerate(pairs)], RES / "prior_bank")


# ---------------------------------------------------------------- result figures (called by report.build_all)
C_E0, C_E1, C_NO, C_FULL = "#9a9a9a", SERIES[3], SERIES[1], SERIES[0]
MCOL = {"E0": C_E0, "E1": C_E1, "E3_CPAR": C_NO, "LG": C_FULL}
MARK = {42: "o", 123: "s", 2027: "^"}
DSL = list(DS_LABEL.values())


def _sub(rows, **kw):
    return [r for r in rows if all(r.get(k.replace("_", " ") if k.replace("_", " ") in r else k) == v for k, v in kw.items())]


def fig_ablation(T, split="held-out"):
    style()
    ids = [c for c in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8") if _sub(T["per"], config=c, split=split)]
    if not ids:
        return None
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 0.27 * len(ids) * 2 + 1.7), sharey=True)
    data = []
    for i, ds in enumerate(DSL):
        for j, k in enumerate(("mIoU", "OA")):
            a = ax[i, j]
            a.axvline(0, color=INK2, lw=0.8)
            for y, c in enumerate(ids):
                R = _sub(T["per"], config=c, split=split, dataset=ds)
                v = [r[f"Δ{k} vs Full"] for r in R]
                rest = [abs(r[f"Δ{k} vs Full"]) for q in ids if q != "A5" for r in _sub(T["per"], config=q, split=split, dataset=ds)]
                if c == "A5" and v and max(map(abs, v)) > 1.5 * max(rest or [0]):   # far outside the other variants: printed, not plotted
                    a.text(0.02, y, f"off scale: {np.mean(v):+.2f} (seeds " + ", ".join(f"{x:+.2f}" for x in v) + ")", transform=a.get_yaxis_transform(), va="center", fontsize=6, color=INK2)
                    data += [{"dataset": ds, "config": c, "metric": k, "seed": r["seed"], "delta_pp": r[f"Δ{k} vs Full"]} for r in R]
                    continue
                for r in R:
                    a.scatter(r[f"Δ{k} vs Full"], y, s=16, marker=MARK[r["seed"]], color="#9dc8f7", edgecolor="white", linewidth=0.4, zorder=2)
                    data.append({"dataset": ds, "config": c, "metric": k, "seed": r["seed"], "delta_pp": r[f"Δ{k} vs Full"]})
                if len(v) == 3:
                    a.errorbar(np.mean(v), y, xerr=np.std(v, ddof=1), fmt="D", ms=4, color=C_FULL, elinewidth=1.2, capsize=2, zorder=3)
            a.set_title(f"{ds}: Δ{k}")
            a.set_yticks(range(len(ids)), [next(r["variant"] for r in T["per"] if r["config"] == c) for c in ids])
            if i:
                a.set_xlabel("variant − LG-CPAR Full (pp)")
    ax[0, 0].set_ylim(len(ids) - 0.5, -0.5)
    h = [plt.Line2D([], [], ls="", marker=m, color="#9dc8f7", label=f"seed {s}") for s, m in MARK.items()] + \
        [plt.Line2D([], [], ls="", marker="D", color=C_FULL, label="mean ± SD")]
    fig.legend(handles=h, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Component ablation, {split} (left of zero: worse than Full)", fontsize=9)
    fig.tight_layout()
    return save(fig, f"Fig12_01_ablation_{split.replace('-', '')}", data)


def fig_sens(T, which, split="validation"):
    style()
    cols = ("mIoU", "OA") if which != "beta" else ("mIoU", "OA", "Correction Rate", "Regression Rate")
    R = [r for r in T[which] if r["split"] == split]
    if not [r for r in R if r["seed"] == "mean"]:
        return None
    default = {"alpha": 0.35, "gamma": 0.30, "beta": 0.05}[which]
    fig, ax = plt.subplots(2, len(cols), figsize=(3.6 * len(cols) if len(cols) == 2 else 9.6, 4.4), squeeze=False, sharex=True)
    data = []
    for i, ds in enumerate(DSL):
        for j, k in enumerate(cols):
            a = ax[i, j]
            for s, m in MARK.items():
                q = [r for r in R if r["dataset"] == ds and r["seed"] == s]
                a.plot([r[which] for r in q], [r[k] for r in q], color="#c2c2c2", lw=0.8, marker=m, ms=3, zorder=1)
            q = [r for r in R if r["dataset"] == ds and r["seed"] == "mean"]
            e = [r for r in R if r["dataset"] == ds and r["seed"] == "SD"]
            a.errorbar([r[which] for r in q], [r[k] for r in q], yerr=[r[k] for r in e], color=C_FULL, lw=2, marker="o", ms=5,
                       capsize=2.5, elinewidth=1, zorder=3)
            a.axvline(default, color=INK2, lw=0.8, ls=":")
            a.set_title(f"{ds}: {k} (%)")
            if i:
                a.set_xlabel({"alpha": "α (learned modulation)", "gamma": "γ (LLM prior)", "beta": "β (gate budget)"}[which])
            data += [{"dataset": ds, which: r[which], "metric": k, "mean": r[k], "sd": x[k]} for r, x in zip(q, e)]
    h = [plt.Line2D([], [], color=C_FULL, marker="o", lw=2, label="mean ± SD (3 seeds)")] + \
        [plt.Line2D([], [], color="#c2c2c2", marker=m, lw=0.8, ms=3, label=f"seed {s}") for s, m in MARK.items()] + \
        [plt.Line2D([], [], color=INK2, ls=":", label="default")]
    fig.legend(handles=h, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    return save(fig, f"Fig12_02_sensitivity_{which}_{split.replace('-', '')}", data)


def fig_class(T, ds, split="held-out"):
    from src.stage12.agg import FAM_LABEL, class_mean
    M = class_mean(T["cls"], split, "fixed backbone (seed 42)")
    ms = [m for m in ("E0", "E1", "E3_CPAR", "LG") if any(k[0] == ds and k[1] == FAM_LABEL[m] for k in M)]
    if len(ms) < 4:
        return []
    names = [k[2] for k in M if k[0] == ds and k[1] == FAM_LABEL["LG"]]
    style()
    out = []
    for key, tag, sel in (("IoU", "IoU", ms), ("ΔIoU vs E0", "delta_IoU", ms[1:])):
        fig, a = plt.subplots(figsize=(7.2, 2.7))
        w = 0.8 / len(sel)
        data = []
        for j, m in enumerate(sel):
            v = [M[(ds, FAM_LABEL[m], n)].get(key, (np.nan, np.nan)) for n in names]
            a.bar(np.arange(len(names)) + (j - (len(sel) - 1) / 2) * w, [x[0] for x in v], w * 0.92, color=MCOL[m],
                  yerr=[x[1] or 0 for x in v] if m != "E0" else None, error_kw={"elinewidth": 0.7, "ecolor": INK2, "capsize": 1.5}, label=FAM_LABEL[m])
            data += [{"dataset": ds, "class": n, "method": FAM_LABEL[m], "mean": x[0], "sd_head_seeds": x[1]} for n, x in zip(names, v)]
        a.axhline(0, color=INK2, lw=0.8)
        a.set_xticks(range(len(names)), [n.replace("_", " ") for n in names])
        a.set_ylabel(f"{key} ({'%' if key == 'IoU' else 'pp'})")
        a.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        a.set_title(f"{ds}, {split}: seed-42 backbone, mean ± SD of three head seeds")
        fig.tight_layout()
        out.append(save(fig, f"Fig12_03_class_{tag}_{ds.split('-')[0]}_{split.replace('-', '')}", data))
    return out


def fig_confusion(S, dsid, split="heldout"):
    from src.stage12.agg import FAM_LABEL, confusion
    from src.stage12.common import class_names
    C = {m: confusion(S, dsid, split, m) for m in ("E0", "E1", "E3_CPAR", "LG")}
    if any(v is None for v in C.values()):
        return []
    style()
    n = [x.replace("_", " ") for x in class_names(dsid)]
    N = {m: 100 * sum(v) / np.maximum(sum(v).sum(1, keepdims=True), 1) for m, v in C.items()}
    out = []

    def panel(a, M, cm, lo, hi, title, d, first):
        im = a.imshow(M, cmap=cm, vmin=lo, vmax=hi)
        a.grid(False)
        a.set_title(title, fontsize=8)
        a.set_xticks(range(len(n)), n, rotation=60, ha="right", fontsize=6)
        a.set_yticks(range(len(n)), n if first else [""] * len(n), fontsize=6)
        a.set_xlabel("predicted")
        if first:
            a.set_ylabel("ground truth")
        for i in range(len(n)):
            for j in range(len(n)):
                if abs(M[i, j]) >= (0.05 if d else 0.5):
                    a.text(j, i, f"{M[i, j]:+.1f}" if d else f"{M[i, j]:.0f}", ha="center", va="center", fontsize=4.6,
                           color="white" if abs(M[i, j]) > 0.6 * hi else INK)
        return im
    rows = lambda D: [{"panel": k, "true": n[i], "predicted": n[j], "value": float(M[i, j])} for k, M in D.items()  # noqa: E731
                      for i in range(len(n)) for j in range(len(n))]
    fig, ax = plt.subplots(1, 4, figsize=(11.5, 3.5))
    for k, m in enumerate(N):
        im = panel(ax[k], N[m], SEQ, 0, 100, FAM_LABEL[m].replace(" (Without LLM)", "\n(Without LLM)"), False, k == 0)
    fig.colorbar(im, ax=ax, fraction=0.012, pad=0.01, label="row %")
    out.append(save(fig, f"Fig12_04_confusion_{dsid}_{split}", rows(N)))
    D = {"Full − E0": N["LG"] - N["E0"], "Full − E1": N["LG"] - N["E1"], "Full − w/o LLM Prior": N["LG"] - N["E3_CPAR"]}
    lim = max(np.abs(v).max() for v in D.values())
    fig, ax = plt.subplots(1, 3, figsize=(9.2, 3.5))
    for k, (t, M) in enumerate(D.items()):
        im = panel(ax[k], M, DIV, -lim, lim, t, True, k == 0)
    fig.colorbar(im, ax=ax, fraction=0.016, pad=0.01, label="difference (pp of row)")
    out.append(save(fig, f"Fig12_05_confusion_delta_{dsid}_{split}", rows(D)))
    return out


def fig_transitions(T, split="held-out"):
    ids = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]
    R = [r for r in T["tr"] if r["split"] == split and r["level"] == "raw point" and r["scope"] == "scene" and r["family"][0] == "i"]
    ids = [c for c in ids if len([r for r in R if r["config"] == c]) == 6]
    if not ids:
        return None
    style()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 0.3 * len(ids) + 1.4), sharey=True)
    data = []
    for a, ds in zip(ax, DSL):
        for y, c in enumerate(ids):
            q = [r for r in R if r["config"] == c and r["dataset"] == ds]
            k, i, net = (np.mean([r[x] for r in q]) / 1e3 for x in ("corrected", "introduced", "net"))
            a.barh(y, k, 0.62, color=SERIES[0], label="corrected" if y == 0 else None)
            a.barh(y, -i, 0.62, color=SERIES[7], label="introduced" if y == 0 else None)
            a.scatter(net, y, s=18, color=INK, zorder=3, label="net" if y == 0 else None)
            data.append({"dataset": ds, "config": c, "corrected_k": k, "introduced_k": i, "net_k": net})
        a.axvline(0, color=INK2, lw=0.8)
        a.set_title(ds)
        a.set_xlabel("raw points (thousands, mean of 3 seeds)")
    ax[0].set_yticks(range(len(ids)), [next(r["method"] for r in R if r["config"] == c) for c in ids])
    ax[0].invert_yaxis()
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    return save(fig, f"Fig12_06_transitions_{split.replace('-', '')}", data)


def fig_oracle(T, split="held-out"):
    R = [r for r in T["orc"] if r["split"] == split and "LG-CPAR mIoU" in r]
    if len(R) < 12:
        return None
    style()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    data = []
    for a, ds in zip(ax, DSL):
        g = [r for r in R if r["dataset"] == ds and r["scope"] == "gate 5 %"]
        al = [r for r in R if r["dataset"] == ds and r["scope"] == "all voxels"]
        v = [("E0 backbone", [r["E0 mIoU"] for r in g], C_E0), ("LG-CPAR Full", [r["LG-CPAR mIoU"] for r in g], C_FULL),
             ("voxel oracle, 5 % gate", [r["voxel oracle mIoU"] for r in g], "#9dc8f7"),
             ("voxel oracle, all voxels", [r["voxel oracle mIoU"] for r in al], "#cfe3fa")]
        for y, (l, x, c) in enumerate(v):
            a.barh(y, np.mean(x), 0.62, color=c, xerr=np.std(x, ddof=1), error_kw={"elinewidth": 0.8, "ecolor": INK2, "capsize": 2})
            a.text(np.mean(x) + np.std(x, ddof=1) + 0.4, y, f"{np.mean(x):.1f}", va="center", fontsize=7)
            data.append({"dataset": ds, "bar": l, "mean_mIoU": np.mean(x), "sd": np.std(x, ddof=1)})
        a.set_xlim(50, 100)
        a.set_title(ds)
        a.set_xlabel("mIoU (%), axis starts at 50")
    ax[0].set_yticks(range(4), [x[0] for x in v])
    ax[0].invert_yaxis()
    fig.suptitle(f"Top-2 oracle (uses ground truth; analytic bound), {split}", fontsize=9)
    fig.tight_layout()
    return save(fig, f"Fig12_07_oracle_{split.replace('-', '')}", data)


def fig_pairs(T, split="held-out", k=8):
    R = [r for r in T["pairs"] if r["split"] == split and r["config"] == "A0" and r["seeds"] >= 1]
    if not R:
        return None
    style()
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.9))
    data = []
    for a, ds in zip(ax, DSL):
        q = [r for r in R if r["dataset"] == ds][:k]
        for y, r in enumerate(q):
            a.barh(y, r["corrected (sum)"] / 1e3, 0.62, color=SERIES[0], label="corrected" if y == 0 else None)
            a.barh(y, -r["introduced (sum)"] / 1e3, 0.62, color=SERIES[7], label="introduced" if y == 0 else None)
            a.scatter(r["net (sum)"] / 1e3, y, s=16, color=INK, zorder=3, label="net" if y == 0 else None)
            data.append({"dataset": ds, "top1": r["Top-1"], "top2": r["Top-2"], "corrected": r["corrected (sum)"],
                         "introduced": r["introduced (sum)"], "net": r["net (sum)"]})
        a.axvline(0, color=INK2, lw=0.8)
        a.set_yticks(range(len(q)), [f"{r['Top-1']} → {r['Top-2']}".replace("_", " ") for r in q], fontsize=6.5)
        a.invert_yaxis()
        a.set_title(ds)
        a.set_xlabel("raw points (thousands, sum of 3 seeds)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"LG-CPAR Full: switches with the largest net effect, {split}", fontsize=9)
    fig.tight_layout()
    return save(fig, f"Fig12_08_pairs_{split.replace('-', '')}", data)


def all_figures(S, T):
    from src.stage12.common import DATASETS_
    out = [fig_ablation(T), fig_ablation(T, "validation")]
    for w in ("alpha", "gamma", "beta"):
        out += [fig_sens(T, w), fig_sens(T, w, "held-out")]
    for ds in DSL:
        out += fig_class(T, ds)
    for d in DATASETS_:
        out += fig_confusion(S, d) + fig_confusion(S, d, "validation")
    out += [fig_transitions(T), fig_oracle(T), fig_pairs(T)]
    return [x for x in out if x]
