"""Stage 06D reports, tables (T01-T16, CSV/MD/TeX) and figures (F01-F08) from saved artifacts only.
No API client, no network. Sample-level data stays private; figures are aggregate (no point-cloud geometry rendered,
Paris-Lille-3D is CC BY-NC-ND)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.ugl_net.common import DATASETS_, OUT, PROJECT_ROOT, load_json, run_dir, save_json, sha256_file  # noqa: E402
from src.ugl_net.stage06_07_report import save_table  # noqa: E402
from src.utils.common import now  # noqa: E402

R = PROJECT_ROOT / "results/ugl_net_stage06d"
LOGS = PROJECT_ROOT / "research_logs/ugl_net_stage06d"
D06 = OUT / "stage06d"
DSN = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
G1, G2, INK, INK2 = "#c9c9c9", "#8a8a8a", "#222222", "#555555"
DSC = {"Toronto3D": BLUE, "ParisLille3D": ORANGE}
METH = ["E0", "E2_Historical", "E2_CrossFit", "GPT_Direct", "Hybrid_0", "Control_nonLLM"]
MLAB = {"E0": "E0", "E2_Historical": "E2-Historical (in-sample)", "E2_CrossFit": "E2-CrossFit", "GPT_Direct": "GPT-Direct",
        "Hybrid_0": "Hybrid-0", "Control_nonLLM": "Non-LLM control"}
LIMIT = ("REFINEMENT-HEAD-OUT-OF-SAMPLE evaluation: the frozen PointNet++ backbone was trained on the whole original "
         "training split (pilot tiles included); not a fully out-of-sample evaluation of the segmentation system.")
plt.rcParams.update({"font.size": 8, "axes.edgecolor": G2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 9, "axes.titlecolor": INK})


def gather():
    g = {"rec": load_json(R / "reconciliation.json", {}), "quality": load_json(LOGS / "CROSSFIT_QUALITY.json", {}),
         "leak": load_json(LOGS / "LEAKAGE_AUDIT.json", {}), "ev": load_json(R / "primary_evaluation.json", {}),
         "budget": load_json(LOGS / "BUDGET_SUMMARY.json", {}), "next": load_json(R / "RECOMMENDED_NEXT_EXPERIMENT.json", {}),
         "extra": load_json(R / "stage06d_extra_analyses.json", {}), "sec": load_json(LOGS / "S15_secondary.json", {}),
         "status": load_json(LOGS / "EXECUTION_STATUS.json", {}), "proto_sha": load_json(R / "FROZEN_STAGE06D_PROTOCOL.sha256.json", {}),
         "s13": load_json(LOGS / "S13_reconciliation.json", {}), "s11": load_json(LOGS / "S11_readiness.json", {})}
    g["part"] = {ds: load_json(D06 / "partitions" / ds / "partition_summary.json", {}) for ds in DATASETS_}
    g["man"] = {ds: load_json(D06 / "manifests" / ds / "manifest_summary.json", {}) for ds in DATASETS_}
    return g


def pct(x, nd=1):
    return "n/a" if x is None else f"{100 * x:.{nd}f} %"


def fnum(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


# ============================================================================ tables
def tables(g):
    T = {}
    T["T01_historical_metric_reconciliation"] = save_table(R, pd.DataFrame(g["rec"].get("rows", [])),
                                                           "T01_historical_metric_reconciliation",
                                                           "Stage 06 / 06C figures reproduced from per-anchor records")
    rows = []
    for ds, p in g["part"].items():
        if p:
            rows.append({"dataset": DSN[ds], "tile_m": p["tile_m"], "buffer_m": p["buffer_m"], "pilot_tiles": p["pilot_tiles"],
                         "pilot_blocks_20m": p["pilot_blocks"], "buffer_blocks_touched": p["buffer_blocks_touched"],
                         "training_blocks": p["training_blocks"], "pilot_voxels": p["pilot_voxels"],
                         "buffer_voxels": p["buffer_voxels"], "original_pool": p["original_pool_voxels"],
                         "crossfit_pool": p["crossfit_pool_voxels"], "excluded_pool": p["excluded_pool_voxels"],
                         "crossfit_share": p["crossfit_pool_share_of_original"],
                         "k32_radius_q999_m": p["context_support"]["k32_radius_m"],
                         "max_class_weight_change": p["class_weight_max_abs_diff_vs_historical"]})
    T["T02_spatial_partition"] = save_table(R, pd.DataFrame(rows), "T02_spatial_partition",
                                            "Spatial partition of the original training split (40 m pilot tiles, 20 m blocks)")
    rows = []
    for ds, a in (g["leak"].get("per_dataset") or {}).items():
        for k, v in a["violations"].items():
            rows.append({"dataset": DSN[ds], "check": k, "violations": v})
        rows.append({"dataset": DSN[ds], "check": "sampler draws replayed (50 epochs)", "violations": a["sampler_replay"]["draws"]})
        rows.append({"dataset": DSN[ds], "check": "min L-inf distance primary anchor -> supervised voxel (m)",
                     "violations": round(a["min_linf_distance_primary_to_supervised_m"], 3)})
    T["T03_label_isolation_audit"] = save_table(R, pd.DataFrame(rows), "T03_label_isolation_audit",
                                                "Sampler-level leakage audit (0 = no violation)")
    rows, rows5 = [], []
    for ds, q in g["quality"].items():
        rows.append({"run": f"E2-CrossFit_{DSN[ds]}_seed42", "epochs": q["epochs"], "updates": q["updates"],
                     "best_epoch": q["best_epoch"], "hist_best_epoch": q["historical_best_epoch"], "stop": q["stop_reason"],
                     "train_pool_voxels": q["train_pool_voxels"], "hist_train_pool_voxels": q["hist_train_pool_voxels"],
                     "trainable_params": q["trainable_parameters"], "final_train_loss": q["final_train_loss"],
                     "hist_final_train_loss": q["hist_final_train_loss"], "quality_check": "PASS" if q["passed"] else "FAIL",
                     "failed_checks": ", ".join(k for k, v in q["checks"].items() if not v) or "-"})
        r = {"dataset": DSN[ds], "E0_mIoU": q["E0_mIoU"], "hist_E2_mIoU": q["historical_mIoU"], "CrossFit_mIoU": q["crossfit_mIoU"],
             "drop_pp": q["drop_pp"], "hist_OA": q["historical_OA"], "CrossFit_OA": q["crossfit_OA"],
             "hist_switch_rate_b05": q["hist_switch_rate_b05_best"], "CrossFit_switch_rate_b05": q["switch_rate_b05_best"]}
        for c, v in q["IoU_crossfit"].items():
            r[f"IoU_{c}_dpp"] = 100 * (v - q["IoU_historical"][c])
        rows5.append(r)
    T["T04_crossfit_training"] = save_table(R, pd.DataFrame(rows), "T04_crossfit_training", "E2-CrossFit training inventory")
    T["T05_validation_hist_vs_crossfit"] = save_table(R, pd.DataFrame(rows5), "T05_validation_hist_vs_crossfit",
                                                      "Original validation: historical E2 seed42 vs E2-CrossFit (5 % budget; IoU deltas in pp)")
    rows = []
    for ds, m in g["man"].items():
        if not m:
            continue
        for pr, (a, b) in m["pair_share_pool_vs_primary_top8"].items():
            rows.append({"dataset": DSN[ds], "pair": pr, "pool_share": a, "primary_share": b})
        rows.append({"dataset": DSN[ds], "pair": "margin quartiles (pool | primary)",
                     "pool_share": str(m["margin_quartiles_pool"]), "primary_share": str(m["margin_quartiles_primary"])})
        rows.append({"dataset": DSN[ds], "pair": "primary / secondary / blocks / scenes / pairs",
                     "pool_share": "", "primary_share": f"{m['primary']} / {m['secondary']} / {m['primary_blocks']} / "
                                                         f"{m['primary_scenes']} / {m['primary_pairs']}"})
    T["T06_pilot_population"] = save_table(R, pd.DataFrame(rows), "T06_pilot_population",
                                           "Primary pilot vs the pilot-tile uncertainty pool (label-free; one anchor per 5 m cell)")
    E = {ds: v.get("evaluation") for ds, v in g["ev"].items() if v.get("evaluation")}
    rows = [{"dataset": DSN[ds], "n": e["n"], **e["status_counts"], "valid_rate": e["valid_rate"], "answered": e["answered"],
             "coverage": e["coverage"], "abstention_rate": e["abstention_rate"], "gt_outside_top2": e["gt_outside_top2"]}
            for ds, e in E.items()]
    T["T07_validity_abstention"] = save_table(R, pd.DataFrame(rows), "T07_validity_abstention",
                                              "GPT response validity and abstention (primary pilot)")
    rows = []
    for ds, e in E.items():
        for m in METH:
            rows.append({"dataset": DSN[ds], "method": MLAB[m], "correct": str(e["correct"][m]), "n": e["n"],
                         "accuracy": e["accuracy"][m], "accuracy_gated5": e["accuracy_gated5"].get(m),
                         "switch_rate": e["switch_rates"][m]})
        ma = e["matched_answered"]
        rows.append({"dataset": DSN[ds], "method": "GPT (answered only)", "correct": str(round(ma["GPT"] * ma["n"])),
                     "n": ma["n"], "accuracy": ma["GPT"]})
        rows.append({"dataset": DSN[ds], "method": "E2-CrossFit (same answered)",
                     "correct": str(round(ma["E2_CrossFit"] * ma["n"])), "n": ma["n"], "accuracy": ma["E2_CrossFit"]})
    T["T08_matched_accuracy"] = save_table(R, pd.DataFrame(rows), "T08_matched_accuracy",
                                           "Primary pilot anchor accuracy (conditional; gated = 5 % training-split gate, reported apart)")
    rows = [{"dataset": DSN[ds], **{k: e["complementarity"][k] for k in ("A", "B", "C", "D", "abstain_E2CF_correct",
                                                                          "abstain_E2CF_wrong", "not_well_formed", "B_minus_C")},
             "B_per_request": e["complementarity"]["B_per_request"], "C_over_B": e["complementarity"]["C_over_B"]}
            for ds, e in E.items()]
    T["T09_complementarity_matrix"] = save_table(R, pd.DataFrame(rows), "T09_complementarity_matrix",
                                                 "GPT vs E2-CrossFit on answered anchors (A..D) and abstention categories")
    rows = [{"dataset": DSN[ds], "policy": p, **e["overrides"][k]} for ds, e in E.items()
            for p, k in (("Hybrid-0 (GPT overrides)", "GPT_vs_E2CF"), ("Non-LLM control", "Control_vs_E2CF"))]
    T["T10_overrides"] = save_table(R, pd.DataFrame(rows), "T10_overrides", "Overrides of E2-CrossFit: beneficial / harmful / net")
    rows = [{"dataset": DSN[ds], "k_overrides": e["overrides"]["k"], "net_Hybrid0": e["net_hybrid"], "net_control": e["net_control"],
             "advantage": e["net_hybrid"] - e["net_control"], "control_accuracy": e["accuracy"]["Control_nonLLM"],
             "random_mean_net": e["random_matched"]["mean_net"], "random_share_ge_hybrid": e["random_matched"]["share_ge_hybrid"]}
            for ds, e in E.items()]
    T["T11_non_llm_control"] = save_table(R, pd.DataFrame(rows), "T11_non_llm_control",
                                          "Frozen probability-only control (smallest |p-0.5| flipped, matched count) and random diagnostic")
    rows = [{"dataset": DSN[ds], "diff_mean_pp": e["bootstrap"]["mean_pp"], "ci_low_pp": e["bootstrap"]["ci_low_pp"],
             "ci_high_pp": e["bootstrap"]["ci_high_pp"], "blocks": e["bootstrap"]["blocks"], "reps": e["bootstrap"]["reps"],
             "seed": e["bootstrap"]["seed"], "sufficient_blocks": e["bootstrap"]["sufficient_blocks"]} for ds, e in E.items()]
    T["T12_confidence_intervals"] = save_table(R, pd.DataFrame(rows), "T12_confidence_intervals",
                                               "Hybrid-0 minus E2-CrossFit accuracy, 20 m block bootstrap (95 % percentile)")
    rows = []
    for ds, e in E.items():
        c = e["complementarity"]
        for p in sorted(set(c["B_pairs"]) | set(c["C_pairs"])):
            rows.append({"dataset": DSN[ds], "pair": p, "B": c["B_pairs"].get(p, 0), "C": c["C_pairs"].get(p, 0)})
    T["T13_pair_diversity"] = save_table(R, pd.DataFrame(rows, columns=["dataset", "pair", "B", "C"]), "T13_pair_diversity",
                                         "Directed candidate pairs of complementary (B) and harmful (C) GPT decisions")
    rows = []
    for ds, v in g["ev"].items():
        for k, c in (v.get("criteria") or {}).items():
            rows.append({"dataset": DSN[ds], "criterion": k, "value": c["value"], "threshold": c["threshold"], "result": c["result"]})
        rows.append({"dataset": DSN[ds], "criterion": "VERDICT", "value": "", "threshold": "", "result": v["verdict"]})
    T["T14_acceptance"] = save_table(R, pd.DataFrame(rows), "T14_acceptance", "Pre-declared acceptance criteria (per dataset)")
    b = g["budget"]
    rows = [{"entry": k, **v} for k, v in (b.get("stage06d_entries") or {}).items()]
    if b:
        rows.append({"entry": "Stage 06D total", "actual_usd": b["stage06d_spent_usd"], "status": "",
                     "reserved_usd": b["stage06d_committed_usd"]})
        rows.append({"entry": "historical (Stage 06/07)", "actual_usd": b["historical_spend_usd"]})
        rows.append({"entry": "cumulative", "actual_usd": b["cumulative_spend_usd"]})
        rows.append({"entry": "remaining safe application budget", "actual_usd": b["remaining_safe_application_budget_usd"]})
    T["T15_api_cost"] = save_table(R, pd.DataFrame(rows), "T15_api_cost", "Actual API cost (application ledger)")
    nx = g["next"]
    rows = [{"dataset": DSN[ds], "verdict": v, "decision": nx.get("decision")} for ds, v in (nx.get("per_dataset") or {}).items()]
    T["T16_final_decision"] = save_table(R, pd.DataFrame(rows), "T16_final_decision",
                                         f"Final dataset-specific decision (outcome {nx.get('outcome')})")
    return T


# ============================================================================ figures
def _clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color="#ececec", lw=0.6)
        ax.set_axisbelow(True)


def _save(fig, name):
    d = R / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(d / f"{name}.png", dpi=200)
    fig.savefig(d / f"{name}.pdf")
    plt.close(fig)


def figures(g):
    # F01 partition (aggregate only: no geometry rendered)
    P = {ds: p for ds, p in g["part"].items() if p}
    if P:
        fig, ax = plt.subplots(figsize=(6.2, 2.4))
        cats = [("E2-CrossFit training pool", "crossfit_pool_voxels", BLUE), ("pilot tiles", "pilot_pool_voxels", ORANGE),
                ("buffer (excluded)", "buffer_pool_voxels", G1)]
        for i, (ds, p) in enumerate(P.items()):
            left = 0.0
            for lab, k, c in cats:
                w = p[k] / p["original_pool_voxels"]
                ax.barh(i, w, left=left, color=c, edgecolor="white", lw=1.5, height=0.55, label=lab if i == 0 else None)
                if w > 0.06:
                    ax.text(left + w / 2, i, f"{100 * w:.1f} %", ha="center", va="center", color="white" if c != G1 else INK,
                            fontsize=7.5)
                left += w
        ax.set_yticks(range(len(P)), [f"{DSN[d]}\n{P[d]['pilot_tiles']} tiles / {P[d]['pilot_blocks']} blocks" for d in P])
        ax.set_xlim(0, 1)
        ax.set_xlabel("share of the original E2 uncertainty pool (10 % gate)")
        ax.set_title("Spatial partition of the original training split (aggregate; no geometry rendered)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3, frameon=False)
        _clean(ax, "x")
        _save(fig, "F01_spatial_partition")
    # F02 learning curves
    if g["quality"]:
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
        for ax, ds in zip(axs, DATASETS_):
            for exp, c, lab in (("E2", G2, "historical E2 seed42 (in-sample pool)"), ("E2_CrossFit", DSC[ds], "E2-CrossFit seed42")):
                h = pd.read_csv(run_dir(exp, ds, 42) / "training_history.csv")
                ax.plot(h.epoch, 100 * h.val_mIoU, color=c, lw=2, label=lab)
            ax.axhline(100 * g["quality"][ds]["E0_mIoU"], color=INK2, lw=1, ls=":", label="E0")
            ax.set_title(DSN[ds])
            ax.set_xlabel("epoch")
            ax.set_ylabel("validation mIoU (%), 5 % budget")
            _clean(ax)
        for ax in axs:
            ax.legend(frameon=False, fontsize=6.5, loc="lower right")
        _save(fig, "F02_crossfit_learning_curves")
        # F03 per-class IoU delta
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
        for ax, ds in zip(axs, DATASETS_):
            q = g["quality"][ds]
            cl = list(q["IoU_crossfit"])
            d = [100 * (q["IoU_crossfit"][c] - q["IoU_historical"][c]) for c in cl]
            ax.barh(range(len(cl)), d, color=[DSC[ds] if x >= 0 else G2 for x in d], height=0.6)
            ax.set_yticks(range(len(cl)), cl)
            ax.axvline(0, color=INK2, lw=0.8)
            ax.set_xlabel("IoU change, CrossFit - historical (pp)")
            ax.set_title(f"{DSN[ds]}: mIoU {100 * q['historical_mIoU']:.2f} -> {100 * q['crossfit_mIoU']:.2f}")
            _clean(ax, "x")
        _save(fig, "F03_hist_vs_crossfit_validation")
    E = {ds: v["evaluation"] for ds, v in g["ev"].items() if v.get("evaluation")}
    if not E:
        return
    # F04 matched accuracy
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    x = np.arange(len(METH))
    w = 0.38
    for i, (ds, e) in enumerate(E.items()):
        v = [100 * e["accuracy"][m] for m in METH]
        b = ax.bar(x + (i - 0.5) * w, v, w, color=DSC[ds], edgecolor="white", lw=1, label=DSN[ds])
        for r, val in zip(b, v):
            ax.text(r.get_x() + r.get_width() / 2, val + 1, f"{val:.0f}", ha="center", fontsize=6.5, color=INK2)
    ax.set_xticks(x, [MLAB[m] for m in METH], fontsize=7)
    ax.set_ylabel("anchor accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title("New refinement-head-out-of-sample pilot (120 anchors / dataset); E2-Historical is in-sample")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _clean(ax)
    _save(fig, "F04_matched_pilot_accuracy")
    # F05 B vs C
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for i, (ds, e) in enumerate(E.items()):
        c = e["complementarity"]
        for j, (k, col) in enumerate((("B", AQUA), ("C", ORANGE))):
            ax.bar(i * 3 + j, c[k], color=col, label={"B": "B: GPT right, E2-CrossFit wrong",
                                                      "C": "C: GPT wrong, E2-CrossFit right"}[k] if i == 0 else None)
            ax.text(i * 3 + j, c[k] + 0.2, str(c[k]), ha="center", fontsize=8)
    ax.axhline(6, color=INK2, ls=":", lw=1)
    ax.text(-0.4, 6.2, "acceptance threshold B >= 6", fontsize=6.5, color=INK2)
    ax.set_ylim(0, 7.5)
    ax.set_xticks([i * 3 + 0.5 for i in range(len(E))], [DSN[d] for d in E])
    ax.set_ylabel("anchors")
    ax.set_title("Complementary vs harmful GPT decisions")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1)
    _clean(ax)
    _save(fig, "F05_B_vs_C")
    # F06 abstention / status
    fig, ax = plt.subplots(figsize=(5.4, 2.0))
    cols = {"VALID": BLUE, "ABSTAIN": YELLOW}
    for i, (ds, e) in enumerate(E.items()):
        left = 0
        for s, n in sorted(e["status_counts"].items(), key=lambda t: ["VALID", "ABSTAIN"].index(t[0]) if t[0] in cols else 9):
            ax.barh(i, n, left=left, color=cols.get(s, G2), edgecolor="white", lw=1.5, height=0.55,
                    label=s if i == 0 or s not in cols else None)
            if n >= 25:
                ax.text(left + n / 2, i, f"{s} {n}", ha="center", va="center", fontsize=7, color="white" if s == "VALID" else INK)
            left += n
    ax.set_yticks(range(len(E)), [DSN[d] for d in E])
    ax.set_xlabel("primary anchors")
    ax.set_title("Teacher response status (abstention -> E2-CrossFit in Hybrid-0)")
    _clean(ax, "x")
    _save(fig, "F06_teacher_abstention")
    # F07 pair complementarity
    fig, axs = plt.subplots(1, len(E), figsize=(7.2, 2.8))
    axs = np.atleast_1d(axs)
    for ax, (ds, e) in zip(axs, E.items()):
        c = e["complementarity"]
        prs = sorted(set(c["B_pairs"]) | set(c["C_pairs"]), key=lambda p: -(c["B_pairs"].get(p, 0) + c["C_pairs"].get(p, 0)))[:8]
        y = np.arange(len(prs))
        ax.barh(y - 0.2, [c["B_pairs"].get(p, 0) for p in prs], 0.4, color=AQUA, label="B")
        ax.barh(y + 0.2, [c["C_pairs"].get(p, 0) for p in prs], 0.4, color=ORANGE, label="C")
        ax.set_yticks(y, prs, fontsize=6.5)
        ax.invert_yaxis()
        ax.set_title(DSN[ds])
        ax.set_xlabel("anchors")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        mx = max([c["B_pairs"].get(p, 0) for p in prs] + [c["C_pairs"].get(p, 0) for p in prs] + [1])
        ax.set_xlim(0, mx * 1.6)
        _clean(ax, "x")
        if not prs:
            ax.text(0.5, 0.5, "no override disagreements", transform=ax.transAxes, ha="center", color=INK2)
    axs[0].legend(frameon=False, fontsize=7, loc="center right")
    fig.suptitle("Directed pairs of B (GPT right, E2-CrossFit wrong) and C (GPT wrong, E2-CrossFit right)", fontsize=8.5)
    _save(fig, "F07_pair_complementarity")
    # F08 cost and yield
    b = g["budget"]
    ent = b.get("stage06d_entries") or {}
    if ent:
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
        ks = list(ent)
        axs[0].bar(range(len(ks)), [ent[k]["actual_usd"] for k in ks], color=[DSC["Toronto3D"] if "Toronto" in k else DSC["ParisLille3D"] for k in ks])
        for i, k in enumerate(ks):
            axs[0].text(i, ent[k]["actual_usd"] + 0.003, f"{ent[k]['actual_usd']:.3f}", ha="center", fontsize=7)
        axs[0].set_xticks(range(len(ks)), [k.replace("s06d_", "").replace("_", "\n") for k in ks], fontsize=6.5)
        axs[0].set_ylabel("USD (actual)")
        axs[0].set_title(f"Stage 06D spend {b['stage06d_spent_usd']:.3f} / cap {b['stage_cap_usd']:.2f} USD")
        _clean(axs[0])
        dsl = [ds for ds in E if f"s06d_primary_{ds}" in ent]
        v = [E[ds]["complementarity"]["B"] / ent[f"s06d_primary_{ds}"]["actual_usd"] if ent[f"s06d_primary_{ds}"]["actual_usd"] else 0
             for ds in dsl]
        axs[1].bar(range(len(dsl)), v, color=[DSC[d] for d in dsl])
        for i, val in enumerate(v):
            axs[1].text(i, val + 0.5, f"{val:.0f}", ha="center", fontsize=7)
        axs[1].set_xticks(range(len(dsl)), [DSN[d] for d in dsl])
        axs[1].set_ylabel("complementary targets (B) per USD")
        axs[1].set_title("Useful-target yield (primary pilot)")
        _clean(axs[1])
        _save(fig, "F08_cost_and_yield")


# ============================================================================ reports
def _w(name, lines):
    (R / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _mdt(name):
    p = R / "tables" / f"{name}.md"
    return p.read_text(encoding="utf-8").split("\n", 2)[2] if p.exists() else "_not available_"


def reports(g):
    rec, q, la, ev, b, nx = g["rec"], g["quality"], g["leak"], g["ev"], g["budget"], g["next"]
    fs = g["status"].get("final_status") or "(set at S18)"
    hdr = lambda t: [f"# {t}", "", f"Generated {now()} from saved artifacts. {LIMIT}", ""]  # noqa: E731
    # reconciliation
    L = hdr("Stage 06D — historical metric reconciliation")
    for ds, o in (rec.get("per_dataset") or {}).items():
        L += [f"## {DSN[ds]}", "",
              f"* Discrepancy A: Stage 06 'candidate disambiguation accuracy' = {pct(o['gpt_acc_answered_gt_in_top2'])} "
              f"(n = {o['answered_gt_in_top2_n']}: answered natural-pilot anchors whose ground truth is Top-1 or Top-2; stored "
              f"{pct(o['stage06_stored_candidate_accuracy'])}, reproduced: {o['stage06_reproduced']}). Stage 06C 'matched "
              f"non-abstained' = {pct(o['gpt_acc_answered_all'])} (n = {o['answered_n']}: all answered anchors, the "
              f"{o['gt_outside_top2_among_answered']} with ground truth outside the Top-2 counted wrong).",
              f"* Discrepancy B: raw gap E2_in-sample - E2_validation = {100 * o['E2_in_sample']:.1f} - "
              f"{100 * o['E2_validation_matched']:.1f} = {o['raw_gap_pp']:.1f} pp (stored {o['stage06c_stored_raw_gap_pp']:.2f}); "
              f"inflation = raw gap - (E0_in-sample - E0_validation) = {o['raw_gap_pp']:.1f} - "
              f"{100 * (o['E0_in_sample'] - o['E0_validation_matched']):.1f} = {o['inflation_did_pp']:.1f} pp "
              f"(stored {o['stage06c_stored_inflation_pp']:.2f}; reproduced: {o['inflation_reproduced']}).", ""]
    L += ["## Conclusion", "", rec.get("explanation_A", ""), "", rec.get("explanation_B", ""), "",
          f"Errata required: **{rec.get('errata_required')}**. Historical reports were not modified.", "", _mdt("T01_historical_metric_reconciliation")]
    _w("HISTORICAL_METRIC_RECONCILIATION.md", L)
    # partition
    L = hdr("Stage 06D — spatial partition") + [
        "Inside the ORIGINAL TRAINING split only (validation and held-out L002 / Lille2 untouched). Blocks are 20 m "
        "(bootstrap and diversity unit); pilot regions are 40 m tiles (2 x 2 blocks) chosen by a seeded permutation of "
        "tiles that hold >= 200 voxels of the original 10 % uncertainty pool and no historical teacher-pilot anchor, "
        "until >= 15 % of the original pool is reserved. Buffer: 5 m (L-infinity) around pilot tiles, >= the 99.9 % "
        "quantile of the k = 32 neighbour radius; the 2 m / 5 m context columns align with the tiles. Pilot sampling is "
        "label-free: seeded uniform order over original-pool voxels in pilot tiles, first voxel per 5 m cell, historical "
        "anchors and their 5 m cells excluded.", "", _mdt("T02_spatial_partition"), "", _mdt("T06_pilot_population"), "",
        "No geometry figure is published (Paris-Lille-3D CC BY-NC-ND); F01 is an aggregate bar chart."]
    _w("SPATIAL_PARTITION_REPORT.md", L)
    L = hdr("Stage 06D — label isolation") + [
        f"Audit passed: **{la.get('passed')}**.", "", _mdt("T03_label_isolation_audit"), ""]
    for ds, a in (la.get("per_dataset") or {}).items():
        L += [f"## {DSN[ds]}", ""] + [f"* {k}: {v}" for k, v in a["audited_components"].items()] + \
             [f"* disclosed — {k}: {v}" for k, v in a["disclosed_exposures"].items()] + [""]
    _w("LABEL_ISOLATION_REPORT.md", L)
    L = hdr("Stage 06D — E2-CrossFit training") + [
        "Two runs only (seed 42, seed-42 initialisation identical to historical E2 seed42), historical E2 architecture, "
        "loss and optimizer (AdamW 1e-3 / 1e-4, cosine horizon 200, batch 16 x 4096, 500 steps / epoch, bf16, clip 1.0), "
        "matched budget 50 epochs = 25,000 updates (historical E2 seed42 also stopped at 50 epochs), no extension. "
        "Training pool = original 10 % gate (ranked over the full training split) minus pilot tiles and buffer; class "
        "weights and feature normalisation refitted on the permitted region; best checkpoint by original validation mIoU "
        "(5 % budget); final-budget checkpoint kept separately (final_budget.pth).", "",
        "Pre-declared quality check: all updates, finite losses, parameter count, frozen backbone, zero pilot / buffer "
        "voxels in the pool, recomputed class weights, initial state equal to historical E2 seed42, validation mIoU drop "
        "<= 2 pp, no collapse below E0.", "", _mdt("T04_crossfit_training"), "", _mdt("T05_validation_hist_vs_crossfit")]
    _w("CROSSFIT_TRAINING_REPORT.md", L)
    E = {ds: v.get("evaluation") for ds, v in ev.items()}
    L = hdr("Stage 06D — final teacher pilot") + [
        f"Frozen protocol sha256 `{g['proto_sha'].get('sha256')}` (private git commit {str(g['proto_sha'].get('remote_private_git_commit'))[:12]}). "
        "Teacher: gpt-6.1-terra, reasoning low, frozen Stage 06 prompt / schema / payload allowlist, store=false, Batch API. "
        "Primary population: 120 anchors / dataset from pilot tiles (natural, label-free). Conditional evaluation is primary.", "",
        _mdt("T07_validity_abstention"), "", _mdt("T08_matched_accuracy"), "", _mdt("T12_confidence_intervals")]
    for ds, v in ev.items():
        if not v.get("evaluation"):
            L += ["", f"{DSN[ds]}: {v.get('reason')}"]
    _w("FINAL_TEACHER_PILOT_REPORT.md", L)
    L = hdr("Stage 06D — complementarity") + [
        "A = GPT right & E2-CrossFit right; B = GPT right & E2-CrossFit wrong; C = GPT wrong & E2-CrossFit right; D = both "
        "wrong (answered anchors). B / request uses all primary anchors. Exact integer counts (one E2-CrossFit seed).", "",
        _mdt("T09_complementarity_matrix"), "", _mdt("T10_overrides"), "", _mdt("T11_non_llm_control"), "", _mdt("T13_pair_diversity")]
    _w("COMPLEMENTARITY_REPORT.md", L)
    L = hdr("Stage 06D — acceptance decision") + [
        "Criteria pre-declared in configs/ugl_net/stage06d.yaml and frozen in FROZEN_STAGE06D_PROTOCOL.json before any "
        "Stage 06D teacher response; evaluated per dataset, never pooled.", "", _mdt("T14_acceptance"), "",
        f"Outcome **{nx.get('outcome')}** — {nx.get('decision')}. Final status: **{fs}**.", "", "## Recorded deviations", "",
        *[f"* {d}" for d in DEVIATIONS]]
    _w("ACCEPTANCE_DECISION.md", L)
    L = hdr("Stage 06D — API cost") + ([
        f"* Historical (Stage 06/07): {b['historical_spend_usd']:.4f} USD", f"* Stage 06D: {b['stage06d_spent_usd']:.4f} USD "
        f"(cap {b['stage_cap_usd']:.2f})", f"* Cumulative: {b['cumulative_spend_usd']:.4f} USD",
        f"* Outstanding reservations: {b['outstanding_reservations_usd']:.4f} USD",
        f"* Remaining safe application budget: {b['remaining_safe_application_budget_usd']:.4f} USD (of 4.50, reserve 0.20)",
        "", "Pricing re-checked 2026-12-13 on the provider pricing page: Batch 0.50 / 2.50 USD per 1M input / output "
        "tokens (unchanged). Application-side ledger; not the provider balance. No automatic reload, no credit purchase.",
        "", _mdt("T15_api_cost")] if b else ["no ledger summary"])
    _w("API_COST_REPORT.md", L)
    alt = nx.get("non_llm_alternative")
    L = hdr("Stage 06D — final research recommendation") + [
        f"Outcome **{nx.get('outcome')}**: {nx.get('decision')}.", "", f"Per dataset: {nx.get('per_dataset')}.", ""]
    if nx.get("e3_bplus_proposal"):
        p = nx["e3_bplus_proposal"]
        L += ["## Proposed E3-B+ (not authorized, not executed)", "", f"Datasets: {p['datasets']}; seeds {p['seeds']}; runs {p['runs']}.",
              ""] + [f"* {x}" for x in p["design"]] + ["", p["baseline_note"], ""]
    if alt:
        L += ["## Primary non-LLM alternative (proposal only)", "", f"**{alt['name']}**", "", alt["mechanism"], "",
              f"Evidence: {alt['evidence']}. Status: {alt['status']}.", ""]
    L += [f"Further paid experiments: {nx.get('further_paid_experiments')}. Nothing is launched automatically."]
    _w("FINAL_RESEARCH_RECOMMENDATION.md", L)


DEVIATIONS = [
    "Protocol commit order: FROZEN_STAGE06D_PROTOCOL.json was frozen and committed in a private git repository on the "
    "server (commit 26b21b69) before the first paid request; the commit in the Windows research repository (318d6e0) "
    "was made about one minute after the Toronto primary batch was submitted, before any response was read. The file "
    "is byte-identical (same sha256).",
    "S05 smoke step failed once on restart (an already-completed smoke run did not reload data); the wrapper was fixed "
    "before training and before the protocol was frozen; the frozen code hashes include the fix.",
    "Toronto E2-CrossFit: the validation-selected checkpoint is epoch 1 (flat validation curve, within 0.2 pp over 50 "
    "epochs); used as frozen, not retuned. The final-budget checkpoint is kept separately.",
    "Primary anchors are one per 5 m cell, so the directed-pair mix is cell-weighted rather than voxel-weighted (T06)."]


def summary(g):
    E = {ds: v.get("evaluation") for ds, v in g["ev"].items()}
    s = {"stage": "stage06d", "generated": now(), "final_status": g["status"].get("final_status"),
         "evaluation_type": "REFINEMENT-HEAD-OUT-OF-SAMPLE", "limitation": LIMIT,
         "protocol_sha256": g["proto_sha"].get("sha256"), "reconciliation_errata_required": g["rec"].get("errata_required"),
         "leakage_audit_passed": g["leak"].get("passed"),
         "crossfit": {ds: {k: q[k] for k in ("crossfit_mIoU", "historical_mIoU", "drop_pp", "epochs", "updates", "best_epoch", "passed")}
                      for ds, q in g["quality"].items()},
         "pilot": {ds: ({"n": e["n"], "valid_rate": e["valid_rate"], "abstention_rate": e["abstention_rate"],
                         "accuracy": e["accuracy"], "matched_answered": e["matched_answered"],
                         "complementarity": {k: e["complementarity"][k] for k in ("A", "B", "C", "D", "B_minus_C", "C_over_B", "n_B_pairs")},
                         "hybrid_gain_pp": e["hybrid_gain_pp"], "net_hybrid": e["net_hybrid"], "net_control": e["net_control"],
                         "ci": [e["bootstrap"]["ci_low_pp"], e["bootstrap"]["ci_high_pp"]], "blocks": e["bootstrap"]["blocks"]}
                        if e else None) for ds, e in E.items()},
         "verdicts": {ds: v.get("verdict") for ds, v in g["ev"].items()},
         "criteria": {ds: {k: c["result"] for k, c in (v.get("criteria") or {}).items()} for ds, v in g["ev"].items()},
         "outcome": g["next"].get("outcome"), "decision": g["next"].get("decision"),
         "budget": {k: g["budget"].get(k) for k in ("historical_spend_usd", "stage06d_spent_usd", "cumulative_spend_usd",
                                                    "outstanding_reservations_usd", "remaining_safe_application_budget_usd")},
         "secondary": g["sec"], "extra": g["extra"], "deviations": DEVIATIONS}
    save_json(R / "STAGE06D_SUMMARY.json", s)
    return s


def final_reports(g, s):
    """English and Vietnamese summary reports (A-I)."""
    E = {ds: v.get("evaluation") for ds, v in g["ev"].items()}
    q, b = g["quality"], g["budget"]

    def row(lab, f):
        return f"| {lab} | " + " | ".join(f(E.get(ds)) if E.get(ds) else "n/a" for ds in DATASETS_) + " |"
    acc = lambda m: (lambda e: f"{e['correct'][m]}/{e['n']} ({100 * e['accuracy'][m]:.1f} %)")  # noqa: E731
    D = [row("Primary samples", lambda e: str(e["n"])),
         row("Valid responses", lambda e: f"{round(e['valid_rate'] * e['n'])}/{e['n']} ({100 * e['valid_rate']:.1f} %)"),
         row("Abstention rate", lambda e: f"{e['abstentions']}/{e['n']} ({100 * e['abstention_rate']:.1f} %)"),
         row("E0 accuracy", acc("E0")), row("Historical E2 accuracy (in-sample)", acc("E2_Historical")),
         row("E2-CrossFit accuracy", acc("E2_CrossFit")), row("GPT direct accuracy", acc("GPT_Direct")),
         row("Matched GPT accuracy (answered)", lambda e: f"{pct(e['matched_answered']['GPT'])} (n={e['matched_answered']['n']})"),
         row("Matched E2-CrossFit accuracy (answered)", lambda e: f"{pct(e['matched_answered']['E2_CrossFit'])} (n={e['matched_answered']['n']})"),
         row("Hybrid-0 accuracy", acc("Hybrid_0")), row("Matched non-LLM accuracy", acc("Control_nonLLM")),
         row("B (GPT right / E2-CrossFit wrong)", lambda e: str(e["complementarity"]["B"])),
         row("C (GPT wrong / E2-CrossFit right)", lambda e: str(e["complementarity"]["C"])),
         row("Net complementary benefit B - C", lambda e: str(e["complementarity"]["B_minus_C"])),
         row("Hybrid-0 - E2-CrossFit, 95 % block CI", lambda e: f"{e['bootstrap']['mean_pp']:+.1f} pp [{e['bootstrap']['ci_low_pp']:+.1f}, "
                                                                f"{e['bootstrap']['ci_high_pp']:+.1f}] ({e['bootstrap']['blocks']} blocks)")]
    C = [f"| {DSN[ds]} | {v['epochs']} | {v['updates']:,} | {100 * v['historical_mIoU']:.2f} % | {100 * v['crossfit_mIoU']:.2f} % |"
         for ds, v in q.items()]
    crit = []
    for ds, v in g["ev"].items():
        crit.append(f"**{DSN[ds]}: {v['verdict']}** — " + "; ".join(f"{k}: {c['result']}" for k, c in (v.get("criteria") or {}).items()))
    en = [f"# Stage 06D — final report", "", f"Final status: **{s['final_status']}**. {LIMIT}", "",
          "## A. Historical reconciliation", "", g["rec"].get("explanation_A", ""), "", g["rec"].get("explanation_B", ""), "",
          f"Errata required: {g['rec'].get('errata_required')}.", "", "## B. Spatial partition", "", _mdt("T02_spatial_partition"), "",
          f"Leakage audit passed: {g['leak'].get('passed')}.", "", "## C. E2-CrossFit training", "",
          "| Dataset | Epochs | Optimizer updates | Historical E2 mIoU | CrossFit mIoU |", "|---|---|---|---|---|", *C, "",
          "## D. Final GPT pilot", "", "| Metric | Toronto | Paris |", "|---|---|---|", *D, "", "## E. Acceptance criteria", "",
          *[c + "\n" for c in crit], "## F. Financial summary", "",
          *([f"Historical {b['historical_spend_usd']:.4f} USD; Stage 06D {b['stage06d_spent_usd']:.4f} USD; cumulative "
             f"{b['cumulative_spend_usd']:.4f} USD; outstanding {b['outstanding_reservations_usd']:.4f} USD; remaining safe "
             f"{b['remaining_safe_application_budget_usd']:.4f} USD."] if b else []), "",
          "## G. Research decision", "", f"Outcome {s['outcome']}: {s['decision']}.", "", "## H. Limitations", "",
          f"* {LIMIT}", "* 120 anchors per dataset, one E2-CrossFit seed: exact counts, not seed-averaged; practical "
          "go/no-go thresholds, not significance tests.", "* Primary anchors are drawn one per 5 m cell, so the pair mix is "
          "cell-weighted rather than voxel-weighted (T06).", "* Context features near tile borders use neighbouring geometry "
          "and frozen predictions (label-free).", "* The pilot remains exploratory in the wider research process.", "",
          "## Deviations", "", *[f"* {d}" for d in DEVIATIONS], "", "## I. Artifacts", "", "results/ugl_net_stage06d/ (reports, tables T01-T16, figures F01-F08, frozen protocol); "
          "private: outputs/ugl_net/stage06d/ and outputs/ugl_net/E2_CrossFit/ on the remote HDD."]
    _w("STAGE06D_FINAL_REPORT_EN.md", en)
    vn_d = [x.replace("Primary samples", "Số mẫu chính").replace("Valid responses", "Phản hồi hợp lệ")
            .replace("Abstention rate", "Tỷ lệ từ chối trả lời").replace("Historical E2 accuracy (in-sample)", "Độ chính xác E2 lịch sử (trong mẫu)")
            .replace("E2-CrossFit accuracy", "Độ chính xác E2-CrossFit").replace("GPT direct accuracy", "Độ chính xác GPT trực tiếp")
            .replace("Matched GPT accuracy (answered)", "GPT khớp mẫu (đã trả lời)")
            .replace("Matched E2-CrossFit accuracy (answered)", "E2-CrossFit khớp mẫu (đã trả lời)")
            .replace("Hybrid-0 accuracy", "Độ chính xác Hybrid-0").replace("Matched non-LLM accuracy", "Đối chứng không-LLM")
            .replace("E0 accuracy", "Độ chính xác E0").replace("Net complementary benefit B - C", "Lợi ích bổ sung ròng B - C")
            for x in D]
    vn = [f"# Stage 06D — báo cáo cuối", "", f"Trạng thái cuối: **{s['final_status']}**.", "",
          "Đây là đánh giá NGOÀI MẪU ĐỐI VỚI ĐẦU TINH CHỈNH (refinement head); backbone PointNet++ đóng băng đã được huấn "
          "luyện trên toàn bộ tập train gốc (kể cả vùng pilot), nên không phải đánh giá ngoài mẫu hoàn toàn của hệ thống.", "",
          "## A. Đối soát số liệu lịch sử", "", g["rec"].get("explanation_A", ""), "", g["rec"].get("explanation_B", ""), "",
          f"Cần đính chính (erratum): {g['rec'].get('errata_required')}.", "", "## B. Phân vùng không gian", "",
          _mdt("T02_spatial_partition"), "", f"Kiểm toán rò rỉ nhãn đạt: {g['leak'].get('passed')}.", "",
          "## C. Huấn luyện E2-CrossFit", "", "| Bộ dữ liệu | Epoch | Số cập nhật | mIoU E2 lịch sử | mIoU CrossFit |",
          "|---|---|---|---|---|", *C, "", "## D. Pilot GPT cuối cùng", "", "| Chỉ số | Toronto | Paris |", "|---|---|---|",
          *vn_d, "", "## E. Tiêu chí chấp nhận", "", *[c + "\n" for c in crit], "## F. Tài chính", "",
          *([f"Lịch sử {b['historical_spend_usd']:.4f} USD; Stage 06D {b['stage06d_spent_usd']:.4f} USD; lũy kế "
             f"{b['cumulative_spend_usd']:.4f} USD; còn giữ chỗ {b['outstanding_reservations_usd']:.4f} USD; ngân sách an toàn "
             f"còn lại {b['remaining_safe_application_budget_usd']:.4f} USD."] if b else []), "",
          "## G. Quyết định nghiên cứu", "", f"Kết cục {s['outcome']}: {s['decision']}.", "", "## H. Hạn chế", "",
          "* Backbone đã thấy vùng pilot khi huấn luyện; chỉ đầu tinh chỉnh là ngoài mẫu.",
          "* 120 neo/bộ dữ liệu, một seed E2-CrossFit: số đếm chính xác, ngưỡng thực dụng chứ không phải kiểm định ý nghĩa.",
          "* Mẫu chính lấy một neo cho mỗi ô 5 m, nên phân bố cặp lớp có trọng số theo ô.", "",
          "## Sai lệch thủ tục (đã ghi nhận)", "", *[f"* {d}" for d in DEVIATIONS], "", "## I. Tệp kết quả", "", "results/ugl_net_stage06d/ (báo cáo, bảng T01–T16, hình F01–F08, giao thức đóng băng); dữ "
          "liệu riêng tư ở outputs/ugl_net/stage06d/ trên ổ HDD máy chủ."]
    _w("STAGE06D_FINAL_REPORT.md", vn)


def main():
    for d in (R / "tables", R / "figures"):
        d.mkdir(parents=True, exist_ok=True)
    g = gather()
    tables(g)
    figures(g)
    reports(g)
    s = summary(g)
    final_reports(g, s)
    return s


if __name__ == "__main__":
    print(json.dumps(main().get("verdicts"), indent=1))
