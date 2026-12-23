"""Stage 06C figures (PNG + PDF). Exploratory and oracle results are labelled as such in the figure titles.
Palette: validated categorical slots (blue, orange, aqua, yellow) + neutral greys; values are direct-labelled and every
figure has a table (results/ugl_net_stage06c/tables)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
G1, G2, INK, INK2 = "#c9c9c9", "#8a8a8a", "#222222", "#555555"
DSC = {"Toronto3D": BLUE, "ParisLille3D": ORANGE}
DSN = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": G2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 9, "axes.titlecolor": INK})


def _clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color="#ececec", lw=0.6)
        ax.set_axisbelow(True)


def _save(fig, d, name):
    fig.tight_layout()
    fig.savefig(d / f"{name}.png", dpi=200)
    fig.savefig(d / f"{name}.pdf")
    plt.close(fig)


def f01_agreement(T, d):
    c = T["P02_complementarity_matrix"]
    c = c[(c.role == "pilot_natural") & (c.E2_reference == "3-seed mean (descriptive)")]
    cats = [("A_T1_E1", "A both right", BLUE), ("B_T1_E0", "B GPT right / E2 wrong", AQUA),
            ("C_T0_E1", "C GPT wrong / E2 right", ORANGE), ("D_T0_E0", "D both wrong", YELLOW),
            ("E_abst_E1", "E abstain / E2 right", G1), ("F_abst_E0", "F abstain / E2 wrong", G2)]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    for i, (_, r) in enumerate(c.iterrows()):
        left = 0
        for k, lab, col in cats:
            v = r[k]
            ax.barh(i, v, left=left, color=col, edgecolor="white", lw=1)
            if v >= 4:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", color=INK, fontsize=7)
            left += v
    ax.set_yticks(range(len(c)))
    ax.set_yticklabels([DSN[x] for x in c.dataset])
    ax.set_xlabel("natural pilot anchors (3-seed mean counts)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=col) for _, _, col in cats], labels=[l for _, l, _ in cats],
              ncol=3, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    ax.set_title("GPT vs E2 outcome categories (E2 evaluated in-sample on its own training voxels)")
    _clean(ax, "x")
    _save(fig, d, "F01_teacher_E2_agreement")


def f02_b_vs_c(T, d):
    c = T["P02_complementarity_matrix"]
    c = c[c.E2_reference == "3-seed mean (descriptive)"]
    roles = ["pilot_natural", "pilot_label_balanced", "prompt_development"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, ds in zip(axes, ["Toronto3D", "ParisLille3D"]):
        q = c[c.dataset == ds].set_index("role").reindex(roles)
        x = np.arange(len(roles))
        ax.bar(x - 0.18, q.B_T1_E0, 0.34, color=AQUA, label="B: GPT corrects an E2 error")
        ax.bar(x + 0.18, q.C_T0_E1, 0.34, color=ORANGE, label="C: GPT corrupts an E2 success")
        for xi, b, cc in zip(x, q.B_T1_E0, q.C_T0_E1):
            ax.text(xi - 0.18, b + 0.2, f"{b:.1f}", ha="center", fontsize=7)
            ax.text(xi + 0.18, cc + 0.2, f"{cc:.1f}", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(["natural", "balanced", "prompt-dev"])
        ax.set_title(DSN[ds])
        _clean(ax)
    axes[0].set_ylabel("anchors (3-seed mean)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Complementary corrections vs harmful overrides (answered responses only)", fontsize=9)
    _save(fig, d, "F02_complementary_vs_harmful")


def f03_matched(T, d):
    m = T["P03_matched_subsets"]
    m = m[(m.role == "pilot_natural") & m.population.isin(["all samples", "GPT non-abstained", "GPT abstained",
                                                           "GPT high strength (>= 0.8)", "GPT low strength (< 0.8)"])]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9))
    for ax, ds in zip(axes, ["Toronto3D", "ParisLille3D"]):
        q = m[m.dataset == ds].reset_index(drop=True)
        y = np.arange(len(q))[::-1]
        for col, lab, c, mk in (("E0_acc", "E0", G2, "s"), ("E2_acc_mean", "E2 (in-sample)", BLUE, "o"),
                                ("GPT_acc", "GPT", ORANGE, "D")):
            ax.scatter(q[col] * 100, y, color=c, marker=mk, s=26, label=lab, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{p} (n={n})" for p, n in zip(q.population, q.n)])
        ax.set_xlabel("anchor accuracy (%)")
        ax.set_title(DSN[ds])
        _clean(ax, "x")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("Matched subsets, natural pilot (GPT 'all samples' = historical abstain->Top-1 policy)", fontsize=9)
    _save(fig, d, "F03_matched_subset_accuracy")


def f04_hybrid(T, d):
    p = T["P05_teacher_strength_policies"]
    b = T["P04_hybrid_E2_fallback"]
    p = p[p.role == "pilot_natural"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    for ax, ds in zip(axes, ["Toronto3D", "ParisLille3D"]):
        e2 = b[(b.dataset == ds) & (b.role == "pilot_natural") & (b.policy == "E2 conditional")].accuracy.iloc[0]
        h0 = b[(b.dataset == ds) & (b.role == "pilot_natural") & (b.policy == "Hybrid-0: E2 fallback")]
        for pol, col, mk in (("Hybrid-1: strength >= t", BLUE, "o"), ("Hybrid-2: disagree & strength >= t", ORANGE, "s")):
            q = p[(p.dataset == ds) & (p.policy == pol)]
            ax.plot(q.teacher_usage_rate * 100, q.accuracy * 100, marker=mk, color=col, lw=1.5, ms=4, label=pol)
        ax.scatter(h0.teacher_usage_rate * 100, h0.accuracy * 100, color=AQUA, marker="D", s=30, zorder=4,
                   label="Hybrid-0 (E2 fallback)")
        ax.axhline(e2 * 100, color=G2, lw=1, ls="--")
        ax.text(ax.get_xlim()[1], e2 * 100, " E2", va="center", fontsize=7, color=INK2)
        ax.set_xlabel("teacher decision used (% of anchors)")
        ax.set_title(DSN[ds])
        _clean(ax)
    axes[0].set_ylabel("accuracy (%)")
    axes[0].legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.suptitle("EXPLORATORY hybrid policies on the historical natural pilot (thresholds not validated)", fontsize=9)
    _save(fig, d, "F04_hybrid_coverage_accuracy")


def f05_oracle(T, d):
    o = T["P06_complementarity_oracle"]
    o = o[o.role == "pilot_natural"]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    x = np.arange(len(o))
    ax.bar(x - 0.18, o.E2_acc * 100, 0.34, color=BLUE, label="E2 (in-sample)")
    ax.bar(x + 0.18, o.oracle_acc * 100, 0.34, color=G2, label="E2 + GPT oracle")
    for xi, a, b in zip(x, o.E2_acc * 100, o.oracle_acc * 100):
        ax.text(xi - 0.18, a + 1, f"{a:.1f}", ha="center", fontsize=7)
        ax.text(xi + 0.18, b + 1, f"{b:.1f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([DSN[v] for v in o.dataset])
    ax.set_ylim(0, 105)
    ax.set_ylabel("anchor accuracy (%)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_title("GROUND-TRUTH COMPLEMENTARITY ORACLE — NOT DEPLOYABLE", fontsize=8)
    _clean(ax)
    _save(fig, d, "F05_oracle_headroom")


def f06_pairs(T, d):
    p = T["P07_class_pairs"]
    p = p[(p.population == "assessment (natural + balanced)") & (p.n >= 10)].copy()
    p["label"] = p.dataset.map({"Toronto3D": "T", "ParisLille3D": "P"}) + " " + p.pair + "  (n=" + p.n.astype(str) + ")"
    p = p.sort_values("net")
    fig, ax = plt.subplots(figsize=(6.4, 0.26 * len(p) + 1.6))
    y = np.arange(len(p))
    ax.barh(y, p.B_complementary, color=AQUA, label="B (GPT right, E2 wrong)")
    ax.barh(y, -p.C_harmful, color=ORANGE, label="C (GPT wrong, E2 right), shown negative")
    right = float(p.B_complementary.max()) + 0.3
    for yi, n, a in zip(y, p.net, p.coverage):
        ax.text(right, yi, f"net {n:+.1f} · coverage {a:.0%}", va="center", fontsize=6.5, color=INK2)
    ax.set_xlim(-float(p.C_harmful.max()) - 0.5, right + 3.2)
    ax.axvline(0, color=G2, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(p.label, fontsize=6.5)
    ax.set_xlabel("anchors (3-seed mean)")
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax.set_title("Directed pairs with n >= 10 (EXPLORATORY)\nT = Toronto-3D, P = Paris-Lille-3D; natural + balanced")
    _clean(ax, "x")
    _save(fig, d, "F06_pair_complementarity")


def f06b_pair_heatmap(T, d):
    """Diverging heatmap of net complementarity (B - C) per directed pair (Top-1 row, Top-2 column); grey = 0,
    aqua = GPT adds corrections, orange = GPT corrupts E2 successes. Cells show net and n."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    p = T["P07_class_pairs"]
    p = p[p.population == "assessment (natural + balanced)"].copy()
    p[["t1", "t2"]] = p.pair.str.split("->", expand=True)
    cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#e6e6e6", AQUA])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    fig.subplots_adjust(wspace=0.5)
    lim = max(1.0, p.net.abs().max())
    for ax, ds in zip(axes, ["Toronto3D", "ParisLille3D"]):
        q = p[p.dataset == ds]
        cls = sorted(set(q.t1) | set(q.t2))
        M = np.full((len(cls), len(cls)), np.nan)
        N = np.zeros_like(M)
        for _, r in q.iterrows():
            M[cls.index(r.t1), cls.index(r.t2)] = r.net
            N[cls.index(r.t1), cls.index(r.t2)] = r.n
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim))
        for i in range(len(cls)):
            for j in range(len(cls)):
                if N[i, j]:
                    ax.text(j, i, f"{M[i, j]:+.1f}\nn={int(N[i, j])}", ha="center", va="center", fontsize=5, color=INK)
        ax.set_xticks(range(len(cls)))
        ax.set_xticklabels(cls, rotation=60, ha="right", fontsize=6)
        ax.set_yticks(range(len(cls)))
        ax.set_yticklabels(cls, fontsize=6)
        ax.set_xlabel("Top-2 candidate")
        ax.set_ylabel("Top-1 candidate")
        ax.set_title(DSN[ds])
    fig.colorbar(im, ax=axes, shrink=0.7, label="net B - C (3-seed mean)")
    fig.suptitle("EXPLORATORY pair complementarity (natural + balanced; most cells n < 10 = not interpretable)", fontsize=9)
    fig.savefig(d / "F06b_pair_complementarity_heatmap.png", dpi=200, bbox_inches="tight")
    fig.savefig(d / "F06b_pair_complementarity_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def f07_scores(df, d):
    a = df[df.t_answered & df.in_top2]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, ds in zip(axes, ["Toronto3D", "ParisLille3D"]):
        q = a[a.dataset == ds]
        ax.hist(q[q.y_keep].t_score, bins=bins, color=BLUE, alpha=0.85, label="GT = Top-1 (KEEP)")
        ax.hist(q[q.y_switch].t_score, bins=bins, color=ORANGE, alpha=0.85, label="GT = Top-2 (SWITCH)")
        ax.set_title(f"{DSN[ds]} (n={len(q)}, {q.t_score.nunique()} distinct values)")
        ax.set_xlabel("GPT self-reported switch_score")
        _clean(ax)
    axes[0].set_ylabel("responses")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Teacher score distribution (answered, GT in Top-2; all roles)", fontsize=9)
    _save(fig, d, "F07_teacher_score_distribution")


def f08_score_vs_e2(df, d):
    a = df[df.t_answered & df.in_top2]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    rng = np.random.default_rng(0)
    for ax, ds in zip(axes, ["Toronto3D", "ParisLille3D"]):
        q = a[a.dataset == ds]
        j = rng.uniform(-0.012, 0.012, len(q))
        for m, col, lab in ((q.y_keep, BLUE, "GT = Top-1"), (q.y_switch, ORANGE, "GT = Top-2")):
            ax.scatter(q.e2p_mean[m], q.t_score[m] + j[m.values], s=12, color=col, alpha=0.8, label=lab,
                       edgecolor="white", lw=0.4)
        ax.set_xlabel("E2 switch probability (3-seed mean, in-sample)")
        ax.set_title(DSN[ds])
        _clean(ax, "both")
    axes[0].set_ylabel("GPT switch_score (jittered)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Teacher score vs E2 score on the same anchors", fontsize=9)
    _save(fig, d, "F08_teacher_vs_E2_score")


def f09_evidence(T, d):
    f = T["P11_evidence_frequency"]
    codes = [c for c in f.columns if c.isupper()]
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 4.0), sharey=True)
    for ax, ds in zip(axes, ["Toronto3D", "ParisLille3D"]):
        q = f[f.dataset == ds].set_index("group")
        y = np.arange(len(codes))
        for k, (g, col) in enumerate((("teacher correct", AQUA), ("teacher wrong", ORANGE), ("abstained", G2))):
            ax.barh(y + (k - 1) * 0.27, q.loc[g, codes] * 100, 0.26, color=col,
                    label=f"{g} (n={int(q.loc[g, 'n'])})")
        ax.set_yticks(y)
        ax.set_yticklabels(codes, fontsize=6.5)
        ax.set_xlabel("responses mentioning the code (%)")
        ax.set_title(DSN[ds])
        _clean(ax, "x")
        ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.suptitle("Evidence-code frequency by outcome (codes are self-reported tags, not verified attributes)", fontsize=9)
    _save(fig, d, "F09_evidence_codes_by_outcome")


def f10_density(T, d):
    t = T["P13_supervision_density"]
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    for ds in ["Toronto3D", "ParisLille3D"]:
        q = t[t.dataset == ds]
        ax.plot(q.accepted_targets, q.hits_per_step_measured_mean, marker="o", color=DSC[ds], lw=1.6, ms=4)
        ax.text(q.accepted_targets.iloc[-1], q.hits_per_step_measured_mean.iloc[-1], f"  {DSN[ds]}", va="center",
                fontsize=7, color=INK)
    ax.set_xlabel("accepted teacher targets in the cache")
    ax.set_ylabel("KD hits per step (of 65,536)")
    ax.set_title("Measured with the real E2 sampler (hypothetical caches)")
    _clean(ax)
    _save(fig, d, "F10_supervision_density")


def f11_cost(T, d):
    e = T["P12_eligibility_simulation"]
    e = e[e.role == "pilot_natural"]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    labels, vals, cols = [], [], []
    for ds in ["Toronto3D", "ParisLille3D"]:
        for pol, col in (("A", BLUE), ("B", ORANGE)):
            q = e[(e.dataset == ds) & e.policy.str.startswith(pol)].iloc[0]
            labels.append(f"{DSN[ds]}\npolicy {pol}")
            vals.append(q.cost_per_eligible_usd if np.isfinite(q.cost_per_eligible_usd) else np.nan)
            cols.append(col)
    x = np.arange(len(vals))
    ax.bar(x, [v if np.isfinite(v) else 0 for v in vals], color=cols)
    for xi, v in zip(x, vals):
        ax.text(xi, (v if np.isfinite(v) else 0) * 1.15 + 1e-4, "none" if not np.isfinite(v) else f"${v:.4f}",
                ha="center", fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("USD per eligible target (log)")
    ax.set_title("Cost per useful teacher target (A: any correct; B: corrects E2)")
    _clean(ax)
    _save(fig, d, "F11_cost_per_useful_target")


def make_all(df, T, d):
    d.mkdir(parents=True, exist_ok=True)
    for fn in (lambda: f01_agreement(T, d), lambda: f02_b_vs_c(T, d), lambda: f03_matched(T, d),
               lambda: f04_hybrid(T, d), lambda: f05_oracle(T, d), lambda: f06_pairs(T, d), lambda: f06b_pair_heatmap(T, d),
               lambda: f07_scores(df, d),
               lambda: f08_score_vs_e2(df, d), lambda: f09_evidence(T, d), lambda: f10_density(T, d),
               lambda: f11_cost(T, d)):
        fn()
