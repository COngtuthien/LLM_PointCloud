"""S18 — publication figures (PNG 300 dpi + PDF) from the saved Stage 08 tables. Colour encodes the method FAMILY
(previous work grey, E0 dark grey, E1/E2 blue, static CPAR orange, dynamic CPAR aqua, supplementary violet); every
bar/point is also labelled on its axis, so identity never relies on colour alone. Truncated axes are marked in the
axis label. Qualitative point-cloud renders are written to outputs/stage08/qualitative_private (never synced).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.stage08 import aggregate as A  # noqa: E402
from src.stage08.common import (DATASETS_, DS_LABEL, FIG8, FIGP8, LABEL, MAIN_ORDER, OUT8, R8, REFINERS,  # noqa: E402
                                class_names, load_json)

FAM = {"PointNet2_MSG": "#9c9c9c", "DGCNN": "#9c9c9c", "RandLANet": "#9c9c9c", "KPConv": "#9c9c9c", "E0": "#4d4d4d",
       "E1": "#84b9f3", "E1_gated": "#84b9f3", "E2": "#1b64be", "E3_CPAR": "#f8a77a", "E4_Rule": "#f47230",
       "E4_LG_CPAR": "#b8501d", "E5_Dynamic": "#7fdcc7", "E6_Dynamic_Rule": "#00b894", "E6_Dynamic_LG": "#007a62",
       "E2_CrossFit": "#6a4ce2", "E0_last": "#4d4d4d"}
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
N = {"n": 0}


def save(fig, name):
    FIG8.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG8 / f"{name}.png", dpi=300)
    fig.savefig(FIG8 / f"{name}.pdf")
    plt.close(fig)
    N["n"] += 1


def lab(m):
    return LABEL.get(m, m).replace(" (PointNet++ R2)", "\n(PN++ R2)").replace(" (suppl.)", "\n(suppl.)")


def bar_metric(vb, ds, col, ax, title, methods=MAIN_ORDER):
    g = vb[vb.dataset == ds]
    ms = [m for m in methods if m in set(g.method)]
    means = [100 * g[g.method == m][col].mean() for m in ms]
    sds = [100 * g[g.method == m][col].std(ddof=1) if (g.method == m).sum() > 1 else 0 for m in ms]
    x = np.arange(len(ms))
    ax.bar(x, means, color=[FAM[m] for m in ms], width=0.7, edgecolor="white", linewidth=1.0)
    ax.errorbar(x, means, yerr=sds, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    for i, m in enumerate(ms):
        v = 100 * g[g.method == m][col].values
        if len(v) > 1:
            ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, s=9, color=INK, zorder=3, linewidths=0)
    lo = min(means) - max(2.0, 0.6 * (max(means) - min(means)))
    ax.set_ylim(lo, max(means) + 0.25 * (max(means) - lo))
    for i, v in enumerate(means):
        ax.text(i, v + (ax.get_ylim()[1] - lo) * 0.02 + sds[i], f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(x, [lab(m) for m in ms], rotation=60, ha="right", fontsize=7)
    ax.set_ylabel(f"held-out {col} (%) — axis truncated at {lo:.1f}")
    ax.set_title(title, fontsize=9, loc="left")


def make_all(out):
    df, cv = out["df"], out["cv"]
    vb = cv[cv.grp_validation_best & ~cv.diagnostic_only]
    for i, ds in enumerate(DATASETS_):
        fig, ax = plt.subplots(figsize=(7.2, 3.2))
        bar_metric(vb, ds, "mIoU", ax, f"{DS_LABEL[ds]} held-out mIoU (validation-selected checkpoint; mean ± SD, dots = seeds)")
        save(fig, f"F{1 + i:02d}_{ds}_heldout_mIoU")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, ds in zip(axs, DATASETS_):
        bar_metric(vb, ds, "OA", ax, f"{DS_LABEL[ds]} held-out OA")
    save(fig, "F03_heldout_OA")
    # F04 per-seed delta vs E0
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.0), sharey=False)
    for ax, ds in zip(axs, DATASETS_):
        g = vb[vb.dataset == ds]
        e0 = g[g.method == "E0"].mIoU.iloc[0]
        ms = [m for m in REFINERS if m in set(g.method)]
        for j, m in enumerate(ms):
            v = 100 * (g[g.method == m].mIoU.values - e0)
            ax.scatter(np.full(len(v), j), v, color=FAM[m], s=22, edgecolor=INK, linewidths=0.4, zorder=3)
            ax.plot([j - 0.25, j + 0.25], [v.mean()] * 2, color=INK, lw=1.2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(len(ms)), [lab(m) for m in ms], rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("Δ held-out mIoU vs E0 (pp)")
        ax.set_title(f"{DS_LABEL[ds]}: per-seed change vs E0 (bar = mean)", fontsize=9, loc="left")
    save(fig, "F04_seed_variability_delta_E0")
    # F05/F06 best seed / best checkpoint vs prospective mean
    T = out["T"]
    for name, key, title in (("F05_best_seed", "T09_tableB_best_heldout_seed", "highest held-out seed (exploratory)"),
                             ("F06_best_checkpoint", "T10_tableC_best_heldout_checkpoint", "highest held-out checkpoint (exploratory)")):
        tb = T[key]
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
        for ax, ds in zip(axs, DATASETS_):
            t = tb[(tb.dataset == ds) & tb.method.isin(REFINERS)]
            ms = list(t.method)
            mean = [100 * vb[(vb.dataset == ds) & (vb.method == m)].mIoU.mean() for m in ms]
            best = list(100 * t.heldout_mIoU)
            x = np.arange(len(ms))
            ax.bar(x - 0.18, mean, 0.36, color="#b6d5f8", label="validation-selected (seed mean)", edgecolor="white")
            ax.bar(x + 0.18, best, 0.36, color="#1b64be", label=title, edgecolor="white")
            lo = min(mean + best) - 1
            ax.set_ylim(lo, max(mean + best) + 0.6)
            ax.set_xticks(x, [lab(m) for m in ms], rotation=60, ha="right", fontsize=7)
            ax.set_ylabel(f"held-out mIoU (%) — truncated at {lo:.1f}")
            ax.set_title(DS_LABEL[ds], fontsize=9, loc="left")
        axs[0].legend(fontsize=7, frameon=False, loc="upper left")
        save(fig, name)
    # F07 val vs held-out scatter (method means) + F08 rank bump
    t17 = T["T17_generalization"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, ds in zip(axs, DATASETS_):
        t = t17[t17.dataset == ds]
        for _, r in t.iterrows():
            ax.scatter(100 * r.val_mIoU_mean, 100 * r.heldout_mIoU_mean, color=FAM[r.method], s=30, edgecolor=INK, linewidths=0.4)
            ax.annotate(LABEL.get(r.method, r.method), (100 * r.val_mIoU_mean, 100 * r.heldout_mIoU_mean), fontsize=6,
                        xytext=(3, 2), textcoords="offset points", color=INK2)
        rho = t.spearman_methods.iloc[0]
        ax.set_xlabel("validation mIoU (%)")
        ax.set_ylabel("held-out mIoU (%)")
        ax.set_title(f"{DS_LABEL[ds]} (Spearman ρ = {rho:.2f})", fontsize=9, loc="left")
    save(fig, "F07_validation_vs_heldout")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, ds in zip(axs, DATASETS_):
        t = t17[t17.dataset == ds]
        for _, r in t.iterrows():
            ax.plot([0, 1], [r.val_rank, r.heldout_rank], color=FAM[r.method], lw=1.6, marker="o", ms=4)
            ax.text(-0.04, r.val_rank, LABEL.get(r.method, r.method), ha="right", va="center", fontsize=6.5)
            ax.text(1.04, r.heldout_rank, LABEL.get(r.method, r.method), ha="left", va="center", fontsize=6.5)
        ax.invert_yaxis()
        ax.set_xticks([0, 1], ["validation rank", "held-out rank"])
        ax.set_xlim(-0.6, 1.6)
        ax.grid(False)
        ax.set_yticks([])
        ax.set_title(DS_LABEL[ds], fontsize=9, loc="left")
    save(fig, "F08_method_ranking")
    # F09 epoch vs held-out mIoU
    tr = cv[~cv.diagnostic_only & cv.method.isin(REFINERS)]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    mk = {"validation_best": "o", "final": "s", "epoch_050": "D", "best_within_50": "^", "best_within_100": "v",
          "final_budget": "x"}
    for ax, ds in zip(axs, DATASETS_):
        t = tr[tr.dataset == ds]
        for _, r in t.iterrows():
            ax.scatter(r.epoch, 100 * r.mIoU, marker=mk.get(r.category, "o"), color=FAM[r.method], s=16,
                       edgecolor=INK, linewidths=0.3)
        ax.set_xlabel("saved epoch")
        ax.set_ylabel("held-out mIoU (%)")
        ax.set_title(f"{DS_LABEL[ds]}: checkpoint epoch vs held-out (o best, ■ last)", fontsize=9, loc="left")
    save(fig, "F09_epoch_vs_heldout")
    # F10 per-class heatmaps
    for ds in DATASETS_:
        t = T[f"T18_per_class_IoU_{ds}"]
        t = t[t.method != "support (raw pts)"]
        M = 100 * t[class_names(ds)].astype(float).values
        fig, ax = plt.subplots(figsize=(1.0 + 0.62 * M.shape[1], 0.6 + 0.26 * M.shape[0]))
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6,
                            color="white" if M[i, j] > 60 else INK)
        ax.set_xticks(range(M.shape[1]), class_names(ds), rotation=40, ha="right")
        ax.set_yticks(range(M.shape[0]), [LABEL.get(m, m) for m in t.method])
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.03, label="IoU (%)")
        ax.set_title(f"{DS_LABEL[ds]} held-out per-class IoU (seed mean)", fontsize=9, loc="left")
        save(fig, f"F10_per_class_IoU_{ds}")
    # F11 confusion matrices E0 vs E2 (row-normalised)
    for ds in DATASETS_:
        nm = class_names(ds)
        e0 = np.asarray(out["refs"][ds]["splits"]["heldout"]["E0"]["confusion_matrix"], float)
        g = vb[(vb.dataset == ds) & (vb.method == "E2")]
        cms = [np.asarray(A.job(ds, r.job_id)["splits"]["heldout"]["settings"]["P"]["confusion_matrix"], float)
               for _, r in g.iterrows()]
        e2 = np.mean(cms, 0)
        fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
        for ax, (cm, tt) in zip(axs, ((e0, "E0 (row-normalised, %)"), (e2, "E2 seed mean (row-normalised, %)"))):
            Mn = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(Mn, cmap="Blues", vmin=0, vmax=100)
            for i in range(len(nm)):
                for j in range(len(nm)):
                    if Mn[i, j] >= 0.5:
                        ax.text(j, i, f"{Mn[i, j]:.0f}", ha="center", va="center", fontsize=5.5,
                                color="white" if Mn[i, j] > 60 else INK)
            ax.set_xticks(range(len(nm)), nm, rotation=60, ha="right", fontsize=6)
            ax.set_yticks(range(len(nm)), nm, fontsize=6)
            ax.grid(False)
            ax.set_title(tt, fontsize=8, loc="left")
            ax.set_xlabel("predicted")
        D = (e2 - e0) / 1e3
        v = np.abs(D).max()
        axs[2].imshow(D, cmap="RdBu_r", vmin=-v, vmax=v)
        for i in range(len(nm)):
            for j in range(len(nm)):
                if abs(D[i, j]) >= 0.05 * v:
                    axs[2].text(j, i, f"{D[i, j]:+.0f}", ha="center", va="center", fontsize=5.5)
        axs[2].set_xticks(range(len(nm)), nm, rotation=60, ha="right", fontsize=6)
        axs[2].set_yticks(range(len(nm)), nm, fontsize=6)
        axs[2].grid(False)
        axs[2].set_title("E2 − E0 (thousand raw points)", fontsize=8, loc="left")
        save(fig, f"F11_confusion_{ds}")
    # F12 OA-mIoU trade-off
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, ds in zip(axs, DATASETS_):
        g = vb[vb.dataset == ds].groupby("method")[["mIoU", "OA"]].mean()
        for m, r in g.iterrows():
            if m not in MAIN_ORDER:
                continue
            ax.scatter(100 * r.OA, 100 * r.mIoU, color=FAM[m], s=30, edgecolor=INK, linewidths=0.4)
            ax.annotate(LABEL.get(m, m), (100 * r.OA, 100 * r.mIoU), fontsize=6, xytext=(3, 2), textcoords="offset points")
        ax.set_xlabel("held-out OA (%)")
        ax.set_ylabel("held-out mIoU (%)")
        ax.set_title(DS_LABEL[ds], fontsize=9, loc="left")
    save(fig, "F12_OA_mIoU_tradeoff")
    # F13 beneficial vs harmful
    t22 = T["T22_switches"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, ds in zip(axs, DATASETS_):
        t = t22[(t22.dataset == ds) & (t22.op == "P")]
        x = np.arange(len(t))
        ax.bar(x, t.beneficial_raw / 1e3, color="#1b64be", label="beneficial", edgecolor="white")
        ax.bar(x, -t.harmful_raw / 1e3, color="#ec4647", label="harmful", edgecolor="white")
        ax.scatter(x, t.net_corrected_raw / 1e3, color=INK, s=14, zorder=3, label="net")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, [lab(m) for m in t.method], rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("raw points (thousands)")
        ax.set_title(f"{DS_LABEL[ds]}: switches at P (5 %, 0.5)", fontsize=9, loc="left")
    axs[0].legend(fontsize=7, frameon=False)
    save(fig, "F13_beneficial_harmful")
    # F14 candidate pairs (E2)
    t23 = T["T23_candidate_pairs"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, ds in zip(axs, DATASETS_):
        t = t23[(t23.dataset == ds) & (t23.method == "E2")].sort_values("gated_voxels", ascending=False).head(10)
        y = np.arange(len(t))[::-1]
        ax.barh(y, t.beneficial_raw / 1e3, color="#1b64be", label="beneficial")
        ax.barh(y, -t.harmful_raw / 1e3, color="#ec4647", label="harmful")
        ax.set_yticks(y, [f"{a}→{b}" for a, b in zip(t.top1, t.top2)], fontsize=6.5)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlabel("raw points (thousands), E2 seed mean")
        ax.set_title(f"{DS_LABEL[ds]}: 10 most gated pairs (top1→top2)", fontsize=9, loc="left")
    axs[0].legend(fontsize=7, frameon=False)
    save(fig, "F14_candidate_pairs_E2")
    # F15 Toronto Road / Road_marking
    t21 = T["T21_toronto_seven_class"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    ms = list(t21.method)
    x = np.arange(len(ms))
    axs[0].bar(x - 0.2, 100 * t21.IoU_Road_marking, 0.4, color="#1b64be", label="Road_marking IoU")
    axs[0].bar(x + 0.2, 100 * t21.mIoU7, 0.4, color="#9dc8f7", label="7-class mIoU (excl. RM)")
    axs[0].set_xticks(x, [lab(m) for m in ms], rotation=60, ha="right", fontsize=7)
    axs[0].set_ylabel("%")
    axs[0].legend(fontsize=7, frameon=False)
    axs[0].set_title("Toronto-3D held-out: Road_marking vs rest", fontsize=9, loc="left")
    p = t23[(t23.dataset == "Toronto3D") & (((t23.top1 == "Road") & (t23.top2 == "Road_marking")) |
                                             ((t23.top1 == "Road_marking") & (t23.top2 == "Road")))]
    for k, (d1, d2) in enumerate((("Road", "Road_marking"), ("Road_marking", "Road"))):
        q = p[(p.top1 == d1) & (p.top2 == d2)]
        xx = np.arange(len(q))
        axs[1].bar(xx + (k - 0.5) * 0.4, q.net_raw / 1e3, 0.4, label=f"switch {d1}→{d2} (net)",
                   color="#f47230" if k else "#1b64be")
        axs[1].set_xticks(xx, [lab(m) for m in q.method], rotation=60, ha="right", fontsize=7)
    axs[1].axhline(0, color=INK2, lw=0.8)
    axs[1].set_ylabel("net corrected raw points (thousands)")
    axs[1].legend(fontsize=7, frameon=False)
    save(fig, "F15_toronto_road_marking")
    # F16 / F17 static vs dynamic and rule vs GPT (per-seed paired differences)
    for name, pairs, title in (("F16_static_vs_dynamic", [("E5_Dynamic", "E3_CPAR"), ("E6_Dynamic_Rule", "E4_Rule"),
                                                          ("E6_Dynamic_LG", "E4_LG_CPAR")], "dynamic − static"),
                               ("F17_rule_vs_gpt", [("E4_LG_CPAR", "E4_Rule"), ("E6_Dynamic_LG", "E6_Dynamic_Rule"),
                                                    ("E4_LG_CPAR", "E3_CPAR"), ("E6_Dynamic_LG", "E5_Dynamic")], "paired difference")):
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.0))
        for ax, ds in zip(axs, DATASETS_):
            for j, (a, b) in enumerate(pairs):
                ga = vb[(vb.dataset == ds) & (vb.method == a)].set_index("seed")
                gb = vb[(vb.dataset == ds) & (vb.method == b)].set_index("seed")
                d = 100 * (ga.mIoU - gb.mIoU)
                dv = 100 * (ga.val_mIoU - gb.val_mIoU)
                ax.scatter(np.full(len(d), j - 0.12), d, color="#1b64be", s=18, label="held-out" if j == 0 else None)
                ax.scatter(np.full(len(dv), j + 0.12), dv, color="#9c9c9c", s=18, marker="s", label="validation" if j == 0 else None)
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_xticks(range(len(pairs)), [f"{LABEL[a]}\n− {LABEL[b]}" for a, b in pairs], fontsize=6.5)
            ax.set_ylabel("Δ mIoU (pp), per seed")
            ax.set_title(f"{DS_LABEL[ds]}: {title}", fontsize=9, loc="left")
        axs[0].legend(fontsize=7, frameon=False)
        save(fig, name)
    # F18 oracle
    t25, t26 = T["T25_oracle_potential"], T["T26_oracle_gap"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, ds in zip(axs, DATASETS_):
        o = t25[t25.dataset == ds].set_index("restriction")
        e0 = 100 * o.E0_mIoU.iloc[0]
        g = t26[(t26.dataset == ds) & (t26.oracle == "budget_0.05")]
        cats = ["E0"] + list(g.method) + ["Oracle 5 %", "Oracle unrestr."]
        vals = [e0] + list(100 * g.method_mIoU) + [100 * o.loc["budget_0.05", "voxel_oracle_mIoU"],
                                                    100 * o.loc["unrestricted", "voxel_oracle_mIoU"]]
        cols = [FAM["E0"]] + [FAM.get(m, "#999") for m in g.method] + ["#d9d9d9", "#bdbdbd"]
        ax.bar(range(len(cats)), vals, color=cols, edgecolor="white")
        lo = e0 - 2
        ax.set_ylim(lo, max(vals) + 1)
        ax.set_xticks(range(len(cats)), [lab(c) for c in cats], rotation=60, ha="right", fontsize=7)
        ax.set_ylabel(f"held-out mIoU (%) — truncated at {lo:.1f}")
        ax.set_title(f"{DS_LABEL[ds]}: Oracle diagnostics (light bars = NOT models)", fontsize=9, loc="left")
    save(fig, "F18_oracle")
    # F19-F21 efficiency
    eff = load_json(R8 / "EFFICIENCY.json")
    if eff:
        n = 0
        for xkey, xl, name in (("params", "refinement parameters (log)", "F19_params_vs_mIoU"),
                               ("latency", "cached refinement head time on held-out (s)", "F20_latency_vs_mIoU")):
            fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
            for ax, ds in zip(axs, DATASETS_):
                for h in eff["datasets"][ds]["heads"]:
                    m = h["method"]
                    y = 100 * vb[(vb.dataset == ds) & (vb.method == m)].mIoU.mean()
                    x = h["parameters_total"] if xkey == "params" else h["head_seconds_mean"]
                    ax.scatter(x, y, color=FAM.get(m, "#999"), s=30, edgecolor=INK, linewidths=0.4)
                    ax.annotate(LABEL.get(m, m), (x, y), fontsize=6, xytext=(3, 2), textcoords="offset points")
                if xkey == "params":
                    ax.set_xscale("log")
                ax.set_xlabel(xl)
                ax.set_ylabel("held-out mIoU (%)")
                ax.set_title(DS_LABEL[ds], fontsize=9, loc="left")
            save(fig, name)
            n += 1
        dm = out.get("decision")
        if dm is not None:
            fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
            for ax, ds in zip(axs, DATASETS_):
                d = dm[dm.dataset == ds]
                for _, r in d.iterrows():
                    ax.scatter(r.end_to_end_seconds, 100 * r.mIoU, color=FAM.get(r.method, "#999"), s=34 if r.pareto else 16,
                               edgecolor=INK if r.pareto else "none", linewidths=0.8)
                    ax.annotate(LABEL.get(r.method, r.method) + (" ★" if r.pareto else ""), (r.end_to_end_seconds, 100 * r.mIoU),
                                fontsize=6, xytext=(3, 2), textcoords="offset points")
                ax.set_xlabel("end-to-end held-out inference (s, one-time caches incl.)")
                ax.set_ylabel("held-out mIoU (%)")
                ax.set_title(f"{DS_LABEL[ds]}: accuracy–cost (★ Pareto-efficient)", fontsize=9, loc="left")
            save(fig, "F21_pareto")
    qualitative(out)
    return N["n"]


def qualitative(out):
    """Fixed rule: per dataset, the 2 tiles with the largest net benefit and the 2 with the largest net harm of
    E2 seed 42 (P). Restricted geometry -> outputs/stage08/qualitative_private only."""
    from src.analysis.common import voxel_counts
    from src.stage08.evaluate import apply_op, pred_path
    cv = out["cv"]
    FIGP8.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("tab10")
    for ds in DATASETS_:
        nm = class_names(ds)
        z = np.load(OUT8 / ds / "predictions" / "E0_structural_heldout.npz")
        top3, rank, off, tile = z["top3"].astype(np.int64), z["uncertainty_rank"], z["offsets"], z["tile"]
        r = cv[(cv.dataset == ds) & (cv.method == "E2") & (cv.seed == 42) & cv.grp_validation_best].iloc[0]
        prob = np.load(pred_path(ds, r.job_id, "heldout"))["switch_prob"].astype(np.float32)

        class C_:
            pass
        ctx = C_()
        ctx.top1, ctx.top2 = top3[:, 0], top3[:, 1]
        from src.ugl_net.uncertainty_gate import select
        ctx.sel = {b: select(rank, off, b) for b in (0.02, 0.05, 0.10)}
        final, _ = apply_op(ctx, prob, "P", ds)
        xyz, W, lab = [], [], []
        for s in load_json(OUT8 / "feature_cache" / ds / "heldout" / "manifest.json")["scenes"]:
            vc = voxel_counts(ds, "heldout", s)
            xyz.append(vc["xyz"])
            W.append(vc["W"])
            lab.append(vc["sub_labels"])
        xyz, W, lab = np.concatenate(xyz), np.concatenate(W), np.concatenate(lab)
        ar = np.arange(len(W))
        S = final != ctx.top1
        net = np.where(S, W[ar, ctx.top2] - W[ar, ctx.top1], 0)
        tn = np.bincount(tile, weights=net)
        sel = list(np.argsort(-tn)[:2]) + list(np.argsort(tn)[:2])
        rows = []
        for k, t in enumerate(sel):
            m = tile == t
            fig, axs = plt.subplots(1, 4, figsize=(12, 3.2))
            for ax, (v, tt) in zip(axs, ((lab, "ground truth (voxel majority)"), (ctx.top1, "E0"), (final, "E2 s42 (P)"))):
                vv = np.where(v[m] == 255, -1, v[m])
                ax.scatter(xyz[m, 0], xyz[m, 1], c=[cmap(i % 10) if i >= 0 else (0.8, 0.8, 0.8) for i in vv], s=0.3,
                           linewidths=0)
                ax.set_title(tt, fontsize=8)
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
            ch = S[m]
            good = ch & (W[m][np.arange(m.sum()), ctx.top2[m]] > W[m][np.arange(m.sum()), ctx.top1[m]])
            axs[3].scatter(xyz[m, 0], xyz[m, 1], c="#e0e0e0", s=0.2, linewidths=0)
            axs[3].scatter(xyz[m][good, 0], xyz[m][good, 1], c="#1b64be", s=2, label="beneficial switch")
            axs[3].scatter(xyz[m][ch & ~good, 0], xyz[m][ch & ~good, 1], c="#ec4647", s=2, label="harmful / neutral switch")
            axs[3].set_aspect("equal")
            axs[3].set_xticks([])
            axs[3].set_yticks([])
            axs[3].legend(fontsize=6, frameon=False, loc="lower right")
            axs[3].set_title(f"switches (net {tn[t]:+.0f} raw pts)", fontsize=8)
            handles = [plt.Line2D([], [], marker="o", ls="", color=cmap(i), label=n) for i, n in enumerate(nm)]
            fig.legend(handles=handles, fontsize=6, ncol=len(nm), loc="lower center", frameon=False)
            kind = "success" if k < 2 else "failure"
            fig.suptitle(f"{DS_LABEL[ds]} held-out 25 m tile {t} ({kind}; fixed selection rule)", fontsize=9)
            fig.savefig(FIGP8 / f"Q_{ds}_{kind}_{k}_tile{t}.png", dpi=200)
            plt.close(fig)
            rows.append({"dataset": ds, "tile": int(t), "kind": kind, "net_raw": float(tn[t]), "voxels": int(m.sum())})
        pd.DataFrame(rows).to_csv(FIGP8 / f"selection_{ds}.csv", index=False)
