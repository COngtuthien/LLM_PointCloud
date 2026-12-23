"""Stage 05B tables (C01–C15), figures (BF01–BF14), reports and manifests from outputs/ugl_net/stage05b/analysis.

Everything is computed from saved analysis files; no number is typed by hand. Reports are written in English and
Vietnamese (STAGE05B_FINAL_REPORT.md). Oracle results always carry ORACLE_LABEL.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from src.ugl_net.calibration import OUT_B, RESULTS_B, load_b_cfg
from src.ugl_net.common import DATASETS_, PROJECT_ROOT, SEEDS, class_names, load_json, save_json, sha256_file
from src.ugl_net.error_diagnostics import ORACLE_LABEL
from src.utils.common import now

A = OUT_B / "analysis"
TAB = RESULTS_B / "tables"
FIG = RESULTS_B / "figures"
MAN = RESULTS_B / "manifests"
DSN = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
# validated categorical palette (dataviz reference instance, light mode): blue, orange, aqua, violet; grey = E0
COL = {"b2": "#257de0", "b5": "#f47230", "b10": "#00b894", "violet": "#6a4ce2", "grey": "#8c8c8c", "red": "#ec4647",
       "E1": "#8c8c8c", "E2o": "#f47230", "E2c": "#00b894", "head": "#257de0"}
BCOL = {"0.02": COL["b2"], "0.05": COL["b5"], "0.1": COL["b10"]}
STR = {"budget": str, "threshold": str}


# ----------------------------------------------------------------------------- io helpers
def rd(name):
    return pd.read_csv(A / name, dtype=STR, low_memory=False)


def md_table(df, nd=4):
    def f(v):
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return "–"
            return f"{v:.{nd}f}" if abs(v) < 1e5 else f"{v:,.0f}"
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f(v) for v in r) + " |")
    return "\n".join(lines)


def tex_table(df, caption, label, nd=4):
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")  # noqa
    f = lambda v: ("--" if not np.isfinite(v) else f"{v:.{nd}f}") if isinstance(v, (float, np.floating)) else esc(v)  # noqa
    out = [r"\begin{table}[t]", r"\centering\scriptsize", rf"\caption{{{esc(caption)}}}", rf"\label{{tab:{label}}}",
           r"\begin{tabular}{" + "l" * len(df.columns) + "}", r"\toprule",
           " & ".join(esc(c) for c in df.columns) + r" \\", r"\midrule"]
    out += [" & ".join(f(v) for v in r) + r" \\" for r in df.itertuples(index=False)]
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def save_table(df, name, caption, nd=4, full=None):
    TAB.mkdir(parents=True, exist_ok=True)
    (full if full is not None else df).to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.md").write_text(f"**{name}** — {caption}\n\n" + md_table(df, nd) + "\n")
    (TAB / f"{name}.tex").write_text(tex_table(df, caption, name, nd) + "\n")
    return df


def pp(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.{nd}f}"


def f4(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def msd(m, s, nd=4, sign=False):
    if m is None or not np.isfinite(m):
        return "n/a"
    a = f"{m:+.{nd}f}" if sign else f"{m:.{nd}f}"
    return a if s is None or not np.isfinite(s) else f"{a} ± {s:.{nd}f}"


def bkey(b):
    return "all" if b in ("all", None) else str(float(b))


class R:
    """Loaded analysis + helpers."""

    def __init__(self):
        self.cfg = load_b_cfg()
        self.grid = rd("grid_per_seed.csv")
        self.agg = rd("grid_aggregate.csv")
        self.sel = load_json(A / "selection.json")
        self.repro = pd.read_csv(A / "reproduction.csv")
        self.inv = pd.read_csv(A / "partition_inventory.csv")
        self.po = pd.read_csv(A / "probability_only_control.csv", dtype={"domain": str})
        self.mc = pd.read_csv(A / "matched_count.csv")
        self.comp = pd.read_csv(A / "switch_composition.csv")
        self.pairs = pd.read_csv(A / "class_pairs.csv")
        self.rm = pd.read_csv(A / "road_marking.csv", dtype=STR)
        self.orc = pd.read_csv(A / "oracle_headroom.csv", dtype={"budget": str})
        self.sh = {k: pd.read_csv(A / f"shift_{k}.csv") for k in ("stats", "dists", "per_class", "pairs", "geo", "hist")}
        self.tinv = pd.read_csv(A / "teacher_inventory.csv")
        self.tpairs = pd.read_csv(A / "teacher_pair_distribution.csv")
        self.tpools = load_json(A / "teacher_pools.json")
        self.tschema = load_json(A / "teacher_payload_schema.json")

    def cal(self, ds):
        s = self.sel[ds]
        return bkey(s["budget"]), f"{s['threshold']:.2f}"

    def configs(self, ds):
        b, t = self.cal(ds)
        return [("E0", "E0", "none", "KEEP_ALL"), ("E1", "E1", "all", "0.50"), ("E1 + gate 5 %", "E1", "0.05", "0.50"),
                ("E2 original (5 %, 0.50)", "E2", "0.05", "0.50"),
                (f"E2 calibrated ({float(b) * 100:.0f} %, {t})", "E2", b, t)]

    def row(self, ds, exp, b, t, sub):
        q = self.agg[(self.agg.dataset == ds) & (self.agg.experiment == exp) & (self.agg.budget == b)
                     & (self.agg.threshold == t) & (self.agg.subset == sub) & (self.agg.rule.isin([">=", "keep"]))]
        return q.iloc[0]

    def seeds(self, ds, exp, b, t, sub):
        q = self.grid[(self.grid.dataset == ds) & (self.grid.experiment == exp) & (self.grid.budget == b)
                      & (self.grid.threshold == t) & (self.grid.subset == sub) & (self.grid.rule.isin([">=", "keep"]))]
        return q.sort_values("seed")


# ----------------------------------------------------------------------------- tables
def build_tables(r: R):
    T = {}
    # C01 reproduction
    g = r.repro.groupby(["dataset", "experiment", "setting", "rule"], sort=False)
    c01 = g.agg(seeds=("seed", "count"), stored_mIoU_mean=("stored_mIoU", "mean"),
                reproduced_mIoU_mean=("reproduced_mIoU", "mean"), max_abs_dmIoU=("abs_diff_mIoU", "max"),
                max_abs_dOA=("abs_diff_OA", "max"),
                max_abs_dcorrected=("reproduced_corrected", lambda s: float(np.max(np.abs(
                    s - r.repro.loc[s.index, "stored_corrected"])))),
                max_abs_dswitched=("reproduced_switched_voxels", lambda s: float(np.max(np.abs(
                    s - r.repro.loc[s.index, "stored_switched_voxels"])))),
                max_score_diff_vs_stage05_routine=("max_abs_score_diff_vs_stage05_routine", "max"),
                max_score_diff_vs_stored_fp16=("max_abs_score_diff_vs_stored_fp16", "max"),
                scores_exactly_0_5=("voxels_score_exactly_0.5", "sum")).reset_index()
    c01["dataset"] = c01.dataset.map(DSN)
    T["C01"] = save_table(c01, "C01_original_result_reproduction",
                          "Re-applied Stage 05 checkpoints vs stored Stage 05 metrics (full validation)", 6)
    # C02 subsets
    rows = []
    for ds in DATASETS_:
        names = class_names(ds)
        part = load_json(OUT_B / "partition" / f"{ds}.json")
        for sub in ("calibration", "assessment", "buffer"):
            q = r.inv[(r.inv.dataset == ds) & (r.inv.subset == sub)]
            raw = q[[f"raw_{n}" for n in names]].sum()
            tot = raw.sum()
            share = {n: 100 * raw[f"raw_{n}"] / tot for n in names}
            rr = {"dataset": DSN[ds], "subset": sub, "voxels": int(q.voxels.sum()),
                  "voxel_share_%": 100 * q.voxels.sum() / r.inv[r.inv.dataset == ds].voxels.sum(),
                  "valid_raw_points": int(q.raw_points_labelled.sum()), "E0_raw_errors": int(q.E0_raw_errors.sum())}
            if sub != "buffer":
                e0 = r.row(ds, "E0", "none", "KEEP_ALL", sub)
                rr.update(E0_mIoU=float(e0.mIoU_mean), E0_OA=float(e0.OA_mean))
            else:
                rr.update(E0_mIoU=np.nan, E0_OA=np.nan)
            rr["poorly_represented_(<0.1%)"] = ", ".join(n for n in names if 0 < share[n] < 0.1) or "–"
            rr["missing"] = ", ".join(n for n in names if share[n] == 0) or "–"
            rr["min_calib_assess_distance_m"] = min(part["min_distance_calibration_assessment_m"])
            rr.update({f"{n}_%": share[n] for n in names})
            rows.append(rr)
    c02 = pd.DataFrame(rows)
    T["C02"] = save_table(c02[[c for c in c02.columns if not c.endswith("_%") or c == "voxel_share_%"]],
                          "C02_subset_inventory", "Spatial calibration / diagnostic-assessment subsets of the "
                          "validation split (buffer = neither); per-class shares in the CSV", 4, full=c02)
    # C03 grid
    a = r.agg[(r.agg.rule == ">=") & (r.agg.experiment.isin(["E1", "E2"]))].copy()
    cols = ["dataset", "experiment", "budget", "threshold", "subset", "mIoU_mean", "mIoU_sd", "dmIoU_pp_mean",
            "OA_mean", "dOA_pp_mean", "corrected_mean", "corrupted_mean", "net_corrected_mean", "HCR_mean",
            "switch_precision_mean", "switch_rate_raw_mean"]
    full = a[cols].copy()
    full["dataset"] = full.dataset.map(DSN)
    piv = []
    for ds in DATASETS_:
        for sub in ("calibration", "assessment"):
            q = a[(a.dataset == ds) & (a.subset == sub) & (a.experiment == "E2")]
            p = q.pivot(index="threshold", columns="budget", values="dmIoU_pp_mean").add_prefix("dmIoU_b")
            o = q.pivot(index="threshold", columns="budget", values="dOA_pp_mean").add_prefix("dOA_b")
            x = p.join(o).reset_index()
            x.insert(0, "subset", sub)
            x.insert(0, "dataset", DSN[ds])
            piv.append(x)
    T["C03"] = save_table(pd.concat(piv), "C03_threshold_budget_grid",
                          "E2 threshold x budget grid (pp vs E0 of the same subset, mean of 3 seeds); "
                          "CSV = every E1/E2 configuration on calibration, assessment and full", 3, full=full)
    # C04 three-seed aggregate
    rows = []
    for ds in DATASETS_:
        for lab, exp, b, t in r.configs(ds):
            for sub in ("calibration", "assessment", "full"):
                s = r.seeds(ds, exp, b, t, sub)
                rr = {"dataset": DSN[ds], "method": lab, "subset": sub}
                for m in ("mIoU", "OA"):
                    v = s[m].to_numpy(float)
                    if exp == "E0":
                        rr.update({f"{m}_seed{sd}": v[0] for sd in SEEDS})
                        rr.update({f"{m}_mean": v[0], f"{m}_sd": np.nan, f"{m}_min": v[0], f"{m}_max": v[0]})
                    else:
                        rr.update({f"{m}_seed{sd}": vv for sd, vv in zip(s.seed, v)})
                        rr.update({f"{m}_mean": v.mean(), f"{m}_sd": v.std(ddof=1), f"{m}_min": v.min(),
                                   f"{m}_max": v.max()})
                rows.append(rr)
    c04 = pd.DataFrame(rows)
    T["C04"] = save_table(c04[["dataset", "method", "subset", "mIoU_seed42", "mIoU_seed123", "mIoU_seed2027",
                               "mIoU_mean", "mIoU_sd", "mIoU_min", "mIoU_max", "OA_mean", "OA_sd"]],
                          "C04_three_seed_aggregate", "Per-seed and aggregate results (E0 is one fixed backbone: "
                          "no SD)", 4, full=c04)
    # C05 selected operating point
    rows = []
    for ds in DATASETS_:
        s = r.sel[ds]
        b, t = r.cal(ds)
        rr = {"dataset": DSN[ds], "decision": s["status"], "budget": float(b), "threshold": float(t),
              "primary_feasible": s["n_primary_feasible"], "candidates": s["n_candidates"],
              "same_as_original": s.get("same_as_original")}
        for sub in ("calibration", "assessment", "full"):
            q = r.row(ds, "E2", b, t, sub)
            rr[f"{sub}_dmIoU_pp"] = q.dmIoU_pp_mean
            rr[f"{sub}_dmIoU_sd"] = q.dmIoU_pp_sd
            rr[f"{sub}_dOA_pp"] = q.dOA_pp_mean
            rr[f"{sub}_dOA_sd"] = q.dOA_pp_sd
        rows.append(rr)
    T["C05"] = save_table(pd.DataFrame(rows), "C05_selected_operating_points",
                          "Pre-declared selection on the calibration subset; frozen setting evaluated on the "
                          "assessment subset and (descriptively) on the full validation split", 3)
    # C06 / C07 methods comparison & correction statistics
    rows6, rows7 = [], []
    for ds in DATASETS_:
        for lab, exp, b, t in r.configs(ds):
            for sub in ("calibration", "assessment", "full"):
                q = r.row(ds, exp, b, t, sub)
                rows6.append({"dataset": DSN[ds], "subset": sub, "method": lab,
                              "mIoU": msd(q.mIoU_mean, q.mIoU_sd), "OA": msd(q.OA_mean, q.OA_sd),
                              "dmIoU_pp": q.dmIoU_pp_mean, "dOA_pp": q.dOA_pp_mean, "corrected": q.corrected_mean,
                              "corrupted": q.corrupted_mean, "net": q.net_corrected_mean, "HCR_%": 100 * q.HCR_mean,
                              "switch_precision": q.switch_precision_mean})
                rows7.append({"dataset": DSN[ds], "subset": sub, "method": lab, "C2C": q.C2C_mean,
                              "C2I_corrupted": q.C2I_mean, "I2C_corrected": q.I2C_mean, "I2I": q.I2I_mean,
                              "net": q.net_corrected_mean, "ECR_%": 100 * q.ECR_mean, "HCR_%": 100 * q.HCR_mean,
                              "switch_precision": q.switch_precision_mean,
                              "switch_rate_voxels_%": 100 * q.switch_rate_voxels_mean,
                              "switch_rate_raw_%": 100 * q.switch_rate_raw_mean,
                              "selected_voxels_%": q.selected_voxel_pct_mean, "selected_raw_%": q.selected_raw_pct_mean,
                              "switched_voxels": q.switched_voxels_mean})
    T["C06"] = save_table(pd.DataFrame(rows6), "C06_original_vs_calibrated_E2",
                          "E0, E1, original and calibrated E2 (raw-point metrics; mean ± SD over 3 seeds)", 3)
    T["C07"] = save_table(pd.DataFrame(rows7), "C07_correction_statistics",
                          "Correction accounting (labelled raw points; mean of 3 seeds); C2I = harmful, I2C = "
                          "beneficial; switch precision = I2C / raw points in switched voxels", 3)
    # C08 per-class IoU
    rows = []
    for ds in DATASETS_:
        for sub in ("full", "assessment"):
            cf = r.configs(ds)
            e0 = r.row(ds, "E0", "none", "KEEP_ALL", sub)
            for n in class_names(ds):
                rr = {"dataset": DSN[ds], "subset": sub, "class": n, "E0": e0[f"IoU_{n}_mean"]}
                for lab, exp, b, t in cf[1:]:
                    q = r.row(ds, exp, b, t, sub)
                    rr[f"d_{lab.split(' (')[0]}_pp"] = 100 * (q[f"IoU_{n}_mean"] - e0[f"IoU_{n}_mean"])
                rows.append(rr)
    T["C08"] = save_table(pd.DataFrame(rows), "C08_per_class_IoU", "Per-class IoU of E0 and change (pp) of each "
                          "method (mean of 3 seeds)", 3)
    # C09 class pairs
    p = r.pairs[(r.pairs.subset == "full") & (r.pairs.gate == 0.05)].copy()
    minr = r.cfg["diagnostics"]["min_pair_raw_points"]
    p["low_count"] = p.candidate_raw_points < minr
    p = p.sort_values(["dataset", "candidate_raw_points"], ascending=[True, False])
    keep = ["dataset", "pair", "voxels", "candidate_raw_points", "top1_correct", "top2_correct", "outside_top2",
            "mean_margin_voxel", "E2 original_switched_voxels", "E2 original_beneficial", "E2 original_harmful",
            "E2 original_net", "E2 original_switch_precision", "E2 original_remaining_recoverable",
            "E2 original_pair_only_dmIoU_pp", "E2 calibrated_net", "E2 calibrated_remaining_recoverable",
            "recoverable_outside_gate", "low_count"]
    c09 = p[keep].copy()
    c09["dataset"] = c09.dataset.map(DSN)
    c09.columns = [c.replace("E2 original_", "E2o_").replace("E2 calibrated_", "E2c_") for c in c09.columns]
    T["C09"] = save_table(c09[~c09.low_count].groupby("dataset").head(12), "C09_directed_candidate_pairs",
                          f"Directed E0 candidate pairs (top-1 -> top-2) inside the 5 % gate, full validation, "
                          f"mean of 3 seeds; pairs with < {minr} raw points flagged low-count (CSV)", 3, full=c09)
    # C10 Road_marking
    q = r.rm[~r.rm.config.str.startswith("E2 curve")].copy()
    num = [c for c in q.columns if c not in ("dataset", "config", "experiment", "seed", "budget", "threshold", "subset")]
    q[num] = q[num].astype(float)
    c10 = q.groupby(["subset", "config"], sort=False)[num].mean().reset_index()
    c10 = c10[c10.subset.isin(["full", "assessment", "calibration"])]
    c10s = c10[["subset", "config", "mIoU_8class", "mean_IoU_excl_Road_marking_7class", "OA", "IoU_Road_marking",
                "precision_Road_marking", "recall_Road_marking", "Road_switched_to_Road_marking_corrupted",
                "Road_marking_recovered_from_Road"]]
    T["C10"] = save_table(c10s, "C10_Road_marking_analysis", "Toronto-3D Road_marking decomposition (official "
                          "8-class mIoU; the 7-class mean is a supplementary diagnostic only)", 4, full=c10)
    # C11 probability-only control
    po = r.po[(r.po.subset == "assessment")].groupby(["dataset", "domain", "target", "signal"], sort=False)[
        ["AUROC", "AUPRC", "prevalence"]].mean().reset_index()
    po["dataset"] = po.dataset.map(DSN)
    show = po[po.domain.isin(["0.05", "all"]) & (po.target == "beneficial")]
    T["C11"] = save_table(show, "C11_probability_only_control",
                          "Raw-weighted AUROC / AUPRC on the assessment subset (heads: mean of 3 seeds); MD shows "
                          "the beneficial-switch target, CSV all targets, domains and subsets", 3,
                          full=r.po.groupby(["dataset", "subset", "domain", "target", "signal", "family"], sort=False)[
                              ["AUROC", "AUPRC", "prevalence", "positive_weight", "negative_weight"]].mean().reset_index())
    mc = r.mc.groupby(["dataset", "config", "subset", "rule"], sort=False)[
        ["k_switched_full", "dmIoU_pp", "dOA_pp", "corrected", "corrupted", "net_corrected", "switch_precision"]]
    mcs = mc.mean().join(mc.std(ddof=1)[["dmIoU_pp"]].rename(columns={"dmIoU_pp": "dmIoU_sd"})).reset_index()
    mcs["dataset"] = mcs.dataset.map(DSN)
    T["C11b"] = save_table(mcs[mcs.subset != "calibration"], "C11b_matched_count_comparison",
                           "E2 vs probability-only rules switching the same number of voxels inside the same gate "
                           "(k from E2, label-free); mean of 3 seeds", 3, full=mcs)
    # C12 oracle
    o = r.orc.copy()
    o["dataset"] = o.dataset.map(DSN)
    T["C12"] = save_table(o[o.subset.isin(["full", "assessment"])].drop(columns=["label"]),
                          "C12_oracle_headroom", ORACLE_LABEL + " — voxel-label Top-2 oracle (achievable decision "
                          "space) and unconstrained raw-point oracle (not achievable by a voxel-level model)", 4,
                          full=o)
    # C13 distribution shift
    st = r.sh["stats"].copy()
    st["dataset"] = st.dataset.map(DSN)
    T["C13"] = save_table(st[["dataset", "split", "domain", "voxels", "E0_error_rate_voxel", "top2_recoverable_rate_voxel",
                              "outside_top2_share_of_errors", "SWITCH_target_fraction", "margin_q50", "p_top1_mean",
                              "entropy_norm_mean"]], "C13_train_validation_shift",
                          "Training cache (IN-SAMPLE backbone predictions) vs validation cache; voxel-level, labelled "
                          "voxels; gates use each split's own scene-wise ranking", 4, full=st)
    d = r.sh["dists"].copy()
    d["dataset"] = d.dataset.map(DSN)
    save_table(d, "C13b_shift_distances", "KS / Wasserstein-1 (1 M-voxel subsamples) and Jensen-Shannon divergences "
               "(nats) between training and validation caches", 4)
    # C14 teacher inventory
    ti = r.tinv.copy()
    ti["dataset"] = ti.dataset.map(DSN)
    T["C14"] = save_table(ti, "C14_teacher_sample_inventory", "Proposed local pilot inventory (training split only; "
                          "label composition shown for planning only and never placed in a payload)", 3)
    # C15 protocol
    c15 = pd.DataFrame(E3_PROTOCOL_ROWS, columns=["element", "E2 control (existing)", "future E3", "matched"])
    T["C15"] = save_table(c15, "C15_E2_E3_matched_protocol", "Proposed matched E2 / E3 comparison protocol "
                          "(proposal only; E3 not implemented)")
    return T


E3_PROTOCOL_ROWS = [
    ("backbone", "frozen PointNet++ MSG seed 42 (sha256 recorded)", "same checkpoint", "yes"),
    ("cached inputs", "multipass_r2 feature + context caches", "same caches", "yes"),
    ("student", "UGL-Net refiner (Context Branch 64-D + Top-2 head)", "identical architecture", "yes"),
    ("seeds / initial states", "42, 123, 2027 (initial_state_sha256 recorded)", "same seeds, same initial states", "yes"),
    ("training population", "scene-wise 10 % lowest-margin labelled training voxels", "same voxels", "yes"),
    ("supervision", "ground-truth KEEP/SWITCH (masked weighted BCE)", "same + LLM-derived soft targets on the same "
     "voxels (only intended difference)", "intended difference"),
    ("class weighting", "1/sqrt(freq) of training labels", "same weights", "yes"),
    ("optimizer / schedule", "AdamW 1e-3, wd 1e-4, cosine 200, bf16, clip 1.0", "same", "yes"),
    ("update budget", "500 steps x 65,536 voxels / epoch, min 50 epochs", "same number of optimizer updates", "yes"),
    ("checkpoint selection", "validation mIoU at the 5 % budget", "same rule", "yes"),
    ("operating point A", "original E2 (5 %, 0.50)", "same (5 %, 0.50)", "matched decision policy"),
    ("operating point B", "calibrated E2 (Stage 05B rule)", "re-calibrated with the SAME pre-declared rule and the "
     "same calibration subset, once", "matched calibration opportunity"),
    ("inference cost", "frozen backbone + context + head; no LLM at inference", "same (teacher used only in training)",
     "yes"),
    ("auxiliary attributes (if any)", "none", "if E3 adds attribute heads, a non-LLM auxiliary control (same heads, "
     "rule/geometry-derived targets) is required", "control required"),
    ("final reporting", "held-out L002 / Lille2 untouched", "one final held-out evaluation after E3 is frozen", "yes"),
]


# ----------------------------------------------------------------------------- figures
def build_figures(r: R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2,
                         "legend.frameon": False, "axes.titlesize": 9})
    FIG.mkdir(parents=True, exist_ok=True)
    made = []

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(FIG / f"{name}.png", dpi=300)
        fig.savefig(FIG / f"{name}.pdf")
        plt.close(fig)
        made.append(name)

    a = r.agg[(r.agg.rule == ">=") & (r.agg.experiment == "E2")].copy()
    a["thr"] = a.threshold.astype(float)
    budgets = ["0.02", "0.05", "0.1"]
    mk = {"0.02": "o", "0.05": "s", "0.1": "^"}

    # BF01 / BF02 threshold curves
    for key, lab, name in (("dmIoU_pp", "ΔmIoU vs E0 of the same subset (pp)", "BF01_threshold_vs_mIoU"),
                           ("dOA_pp", "ΔOA vs E0 of the same subset (pp)", "BF02_threshold_vs_OA")):
        fig, axs = plt.subplots(2, 2, figsize=(8, 6), sharex=True)
        for i, ds in enumerate(DATASETS_):
            cb, ct = r.cal(ds)
            for j, sub in enumerate(("calibration", "assessment")):
                ax = axs[i, j]
                for b in budgets:
                    q = a[(a.dataset == ds) & (a.subset == sub) & (a.budget == b)].sort_values("thr")
                    m, s = q[f"{key}_mean"].to_numpy(float), q[f"{key}_sd"].to_numpy(float)
                    ax.plot(q.thr, m, color=BCOL[b], marker=mk[b], ms=3, label=f"E2 gate {float(b) * 100:.0f} %")
                    ax.fill_between(q.thr, m - s, m + s, color=BCOL[b], alpha=0.15, lw=0)
                ax.axhline(0, color="#555555", lw=1)
                q = a[(a.dataset == ds) & (a.subset == sub) & (a.budget == cb) & (a.threshold == ct)]
                ax.plot(q.thr, q[f"{key}_mean"], marker="*", ms=12, color="black", ls="none",
                        label="selected on calibration")
                ax.set_title(f"{DSN[ds]} — {sub} subset")
                ax.set_ylabel(lab)
                if i == 1:
                    ax.set_xlabel("SWITCH decision threshold (score ≥ t)")
        axs[0, 0].legend(fontsize=7)
        fig.suptitle("E2 threshold sweep (mean ± SD, 3 seeds); E0 = 0 line", fontsize=9)
        save(fig, name)

    # BF03 corrections vs threshold
    fig, axs = plt.subplots(2, 2, figsize=(8, 6), sharex=True)
    for i, ds in enumerate(DATASETS_):
        for j, sub in enumerate(("calibration", "assessment")):
            ax = axs[i, j]
            for b in budgets:
                q = a[(a.dataset == ds) & (a.subset == sub) & (a.budget == b)].sort_values("thr")
                ax.plot(q.thr, q.corrected_mean / 1e3, color=BCOL[b], marker=mk[b], ms=3,
                        label=f"corrected, {float(b) * 100:.0f} %")
                ax.plot(q.thr, q.corrupted_mean / 1e3, color=BCOL[b], ls="--", label=f"corrupted, {float(b) * 100:.0f} %")
            ax.set_title(f"{DSN[ds]} — {sub} subset")
            ax.set_ylabel("labelled raw points (thousands)")
            if i == 1:
                ax.set_xlabel("SWITCH decision threshold")
    axs[0, 0].legend(fontsize=6, ncol=2)
    fig.suptitle("Beneficial (solid) and harmful (dashed) switches, E2, mean of 3 seeds", fontsize=9)
    save(fig, "BF03_threshold_vs_corrections")

    # BF04 Pareto
    from src.ugl_net.calibration import pareto_mask
    fig, axs = plt.subplots(2, 2, figsize=(8, 6.5))
    for i, ds in enumerate(DATASETS_):
        cb, ct = r.cal(ds)
        cal_q = a[(a.dataset == ds) & (a.subset == "calibration")].copy()
        cal_q["budget_f"] = cal_q.budget.astype(float)
        nd = pareto_mask(cal_q.reset_index(drop=True))
        nd_keys = set(zip(cal_q.budget[nd], cal_q.threshold[nd]))
        for j, sub in enumerate(("calibration", "assessment")):
            ax = axs[i, j]
            e1 = r.agg[(r.agg.dataset == ds) & (r.agg.subset == sub) & (r.agg.experiment == "E1") & (r.agg.rule == ">=")]
            ax.scatter(e1.dOA_pp_mean, e1.dmIoU_pp_mean, s=10, color=COL["grey"], alpha=0.5, label="E1 (all budgets)")
            for b in budgets:
                q = a[(a.dataset == ds) & (a.subset == sub) & (a.budget == b)]
                ax.scatter(q.dOA_pp_mean, q.dmIoU_pp_mean, s=14, color=BCOL[b], marker=mk[b],
                           label=f"E2 {float(b) * 100:.0f} %")
                ndq = q[[(bb, tt) in nd_keys for bb, tt in zip(q.budget, q.threshold)]]
                ax.scatter(ndq.dOA_pp_mean, ndq.dmIoU_pp_mean, s=60, facecolors="none", edgecolors="black", lw=0.8,
                           label="non-dominated on calibration" if b == "0.02" else None)
            ax.axhline(0, color="#555555", lw=1)
            ax.axvline(0, color="#555555", lw=1)
            ax.plot(0, 0, "kx", ms=8, label="E0")
            for lab, (exp, b, t), m in (("E1 original", ("E1", "all", "0.50"), "D"),
                                        ("E2 original", ("E2", "0.05", "0.50"), "P"),
                                        ("E2 calibrated", ("E2", cb, ct), "*")):
                q = r.row(ds, exp, b, t, sub)
                ax.plot(q.dOA_pp_mean, q.dmIoU_pp_mean, marker=m, ms=10, color="black", ls="none")
                ax.annotate(lab, (q.dOA_pp_mean, q.dmIoU_pp_mean), textcoords="offset points", xytext=(5, 4), fontsize=7)
            ax.set_title(f"{DSN[ds]} — {sub} subset" + (" (selection data)" if sub == "calibration" else
                                                         " (diagnostic only)"))
            ax.set_xlabel("ΔOA (pp)")
            ax.set_ylabel("ΔmIoU (pp)")
    axs[0, 0].legend(fontsize=6, loc="lower left")
    fig.suptitle("mIoU–OA trade-off; non-dominated set computed on calibration (mIoU, OA, HCR, budget)", fontsize=9)
    save(fig, "BF04_mIoU_OA_pareto")

    # BF05 budget vs performance
    fig, axs = plt.subplots(2, 2, figsize=(8, 5.5), sharex=True)
    for i, ds in enumerate(DATASETS_):
        cb, ct = r.cal(ds)
        for j, key in enumerate(("dmIoU_pp", "dOA_pp")):
            ax = axs[i, j]
            for t, c in (("0.50", COL["E2o"]), (ct, COL["E2c"])):
                for sub, ls in (("calibration", "-"), ("assessment", "--")):
                    q = a[(a.dataset == ds) & (a.subset == sub) & (a.threshold == t)].sort_values("budget")
                    q = q.assign(bf=q.budget.astype(float) * 100).sort_values("bf")
                    ax.errorbar(q.bf, q[f"{key}_mean"], yerr=q[f"{key}_sd"], color=c, ls=ls, marker="o", ms=4,
                                capsize=2, label=f"t = {t}, {sub}")
            ax.axhline(0, color="#555555", lw=1)
            ax.set_title(f"{DSN[ds]} — {key.replace('_pp', '')}")
            ax.set_ylabel(f"{key.replace('_pp', '')} vs E0 (pp)")
            if i == 1:
                ax.set_xlabel("selection budget (% of voxels per scene)")
            ax.set_xticks([2, 5, 10])
    axs[0, 0].legend(fontsize=6)
    save(fig, "BF05_budget_vs_performance")

    # BF06 seeds
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    subc = {"calibration": COL["b2"], "assessment": COL["b5"], "full": COL["violet"]}
    for ax, ds in zip(axs, DATASETS_):
        cf = r.configs(ds)[1:]
        for k, (lab, exp, b, t) in enumerate(cf):
            for o, sub in enumerate(("calibration", "assessment", "full")):
                s = r.seeds(ds, exp, b, t, sub)
                x = k + (o - 1) * 0.22
                ax.scatter([x] * len(s), s.dmIoU_pp, color=subc[sub], s=16, label=sub if k == 0 else None)
                ax.hlines(s.dmIoU_pp.mean(), x - 0.08, x + 0.08, color="black", lw=1.5)
        ax.axhline(0, color="#555555", lw=1)
        ax.set_xticks(range(len(cf)))
        ax.set_xticklabels([c[0].replace(" (", "\n(") for c in cf], fontsize=6)
        ax.set_ylabel("ΔmIoU vs E0 (pp)")
        ax.set_title(DSN[ds])
    axs[0].legend(fontsize=7)
    fig.suptitle("Three-seed robustness (dots = seeds, bar = mean); E0 is one fixed backbone", fontsize=9)
    save(fig, "BF06_three_seed_robustness")

    # BF07 per-class
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, ds in zip(axs, DATASETS_):
        names = class_names(ds)
        cb, ct = r.cal(ds)
        e0 = r.row(ds, "E0", "none", "KEEP_ALL", "full")
        x = np.arange(len(names))
        for k, (lab, b, t, c) in enumerate((("E2 original", "0.05", "0.50", COL["E2o"]),
                                            ("E2 calibrated", cb, ct, COL["E2c"]))):
            q = r.row(ds, "E2", b, t, "full")
            d = [100 * (q[f"IoU_{n}_mean"] - e0[f"IoU_{n}_mean"]) for n in names]
            ax.bar(x + (k - 0.5) * 0.38, d, 0.36, color=c, label=lab)
        ax.axhline(0, color="#555555", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=7)
        ax.set_ylabel("ΔIoU vs E0 (pp)")
        ax.set_title(f"{DSN[ds]} — full validation (descriptive)")
    axs[0].legend(fontsize=7)
    save(fig, "BF07_per_class_IoU_difference")

    # BF08 pair heatmaps
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    div = LinearSegmentedColormap.from_list("bgr", ["#ec4647", "#efefef", "#257de0"])
    seq = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])
    fig, axs = plt.subplots(2, 2, figsize=(9, 8))
    p = r.pairs[(r.pairs.subset == "full") & (r.pairs.gate == 0.05)]
    for i, ds in enumerate(DATASETS_):
        names = class_names(ds)
        C = len(names)
        for j, (col, title, cmap) in enumerate((("E2 original_net", "net corrected raw points, E2 original", div),
                                                ("E2 original_remaining_recoverable",
                                                 "top-2-recoverable raw points left unswitched", seq))):
            M = np.full((C, C), np.nan)
            q = p[p.dataset == ds]
            for t1, t2, v in zip(q.top1, q.top2, q[col]):
                M[names.index(t1), names.index(t2)] = v
            ax = axs[i, j]
            if j == 0:
                lim = np.nanmax(np.abs(M)) or 1
                im = ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim))
            else:
                im = ax.imshow(M, cmap=cmap)
            for (y, x), v in np.ndenumerate(M):
                if np.isfinite(v) and abs(v) >= 500:
                    ax.text(x, y, f"{v / 1e3:.1f}k", ha="center", va="center", fontsize=5.5)
            ax.set_xticks(range(C))
            ax.set_xticklabels(names, rotation=50, ha="right", fontsize=6)
            ax.set_yticks(range(C))
            ax.set_yticklabels(names, fontsize=6)
            ax.set_xlabel("E0 top-2 (candidate)")
            ax.set_ylabel("E0 top-1")
            ax.set_title(f"{DSN[ds]}: {title}", fontsize=8)
            ax.grid(False)
            fig.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle("Directed candidate pairs inside the 5 % gate (full validation, mean of 3 seeds)", fontsize=9)
    save(fig, "BF08_class_pair_heatmap")

    # BF09 Road_marking
    q = r.rm.copy()
    if len(q):
        num = ["precision_Road_marking", "recall_Road_marking", "mIoU_8class", "mean_IoU_excl_Road_marking_7class", "OA"]
        q[num] = q[num].astype(float)
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
        cb, ct = r.cal("Toronto3D")
        for cfgn, c in (("E2 curve b=0.05", COL["b5"]), (f"E2 curve b={float(cb)}", COL["b2"])):
            cv = q[(q.subset == "full") & (q.config == cfgn)].groupby("threshold")[num].mean().reset_index()
            if not len(cv):
                continue
            cv["t"] = cv.threshold.astype(float)
            cv = cv.sort_values("t")
            axs[0].plot(cv.recall_Road_marking, cv.precision_Road_marking, marker="o", ms=3, color=c,
                        label=f"E2 thresholds 0.30–0.99, gate {float(cfgn.split('=')[1]) * 100:.0f} %")
            e0m = float(q[(q.subset == "full") & (q.config == "E0")].mIoU_8class.iloc[0])
            e07 = float(q[(q.subset == "full") & (q.config == "E0")].mean_IoU_excl_Road_marking_7class.iloc[0])
            axs[1].plot(cv.t, 100 * (cv.mIoU_8class - e0m), color=c, label=f"8-class mIoU, gate {float(cfgn.split('=')[1]) * 100:.0f} %")
            axs[1].plot(cv.t, 100 * (cv.mean_IoU_excl_Road_marking_7class - e07), color=c, ls="--",
                        label=f"7-class mean (excl. Road_marking), gate {float(cfgn.split('=')[1]) * 100:.0f} %")
        for lab, m in (("E0", "x"), ("E1", "D"), ("E2 original", "P"), ("E2 calibrated", "*")):
            z = q[(q.subset == "full") & (q.config == lab)][num].mean()
            axs[0].plot(z.recall_Road_marking, z.precision_Road_marking, marker=m, color="black", ms=8, ls="none")
            axs[0].annotate(lab, (z.recall_Road_marking, z.precision_Road_marking), textcoords="offset points",
                            xytext=(4, 4), fontsize=7)
        axs[0].set_xlabel("Road_marking recall (raw points)")
        axs[0].set_ylabel("Road_marking precision")
        axs[0].set_title("Toronto-3D Road_marking precision–recall (full validation)")
        axs[0].legend(fontsize=6)
        axs[1].axhline(0, color="#555555", lw=1)
        axs[1].set_xlabel("SWITCH decision threshold")
        axs[1].set_ylabel("change vs E0 (pp)")
        axs[1].set_title("Official 8-class mIoU vs 7-class diagnostic mean")
        axs[1].legend(fontsize=6)
        save(fig, "BF09_Road_marking_tradeoff")

    # BF10 probability-only vs head
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.5))
    sigs = [("p_top2 (Stage 05 probability-only)", "p_top2", COL["grey"]),
            ("negative_margin", "−margin", "#bdbdbd"), ("top2_conditional p2/(p1+p2)", "p2/(p1+p2)", "#5f5f5f"),
            ("E1 head", "E1 head", COL["b2"]), ("E2 head", "E2 head", COL["E2o"]),
            ("E2 head [ctx_neutral probe]", "E2, context neutralised", COL["violet"])]
    doms = ["0.02", "0.05", "0.1", "all"]
    for i, ds in enumerate(DATASETS_):
        ax = axs[0, i]
        q = r.po[(r.po.dataset == ds) & (r.po.subset == "assessment") & (r.po.target == "beneficial")]
        q = q.groupby(["domain", "signal"])["AUROC"].mean()
        w = 0.13
        for k, (s, lab, c) in enumerate(sigs):
            ax.bar(np.arange(4) + (k - 2.5) * w, [q.get((d, s), np.nan) for d in doms], w * 0.92, color=c, label=lab)
        ax.axhline(0.5, color="#555555", lw=1)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["gate 2 %", "gate 5 %", "gate 10 %", "all voxels"])
        ax.set_ylim(0.4, 1.0)
        ax.set_ylabel("AUROC (beneficial vs harmful switch)")
        ax.set_title(f"{DSN[ds]} — assessment subset")
        ax = axs[1, i]
        m = r.mc[(r.mc.dataset == ds) & (r.mc.subset == "assessment")].groupby(["config", "rule"])["dmIoU_pp"]
        mm, ss = m.mean(), m.std(ddof=1)
        rules = ["E2", "probability-only (p_top2)", "probability-only (negative_margin)"]
        rc = [COL["E2o"], COL["grey"], "#bdbdbd"]
        for k, cfgn in enumerate(["E2 original", "E2 calibrated"]):
            for kk, (ru, c) in enumerate(zip(rules, rc)):
                ax.bar(k + (kk - 1) * 0.27, mm.get((cfgn, ru), np.nan), 0.25, yerr=ss.get((cfgn, ru), np.nan),
                       color=c, capsize=2, label=ru if k == 0 else None)
        ax.axhline(0, color="#555555", lw=1)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["original E2 gate/threshold", "calibrated E2 gate/threshold"])
        ax.set_ylabel("ΔmIoU vs E0 (pp), assessment")
        ax.set_title("same number of switched voxels (k from E2)")
    axs[0, 0].legend(fontsize=6, ncol=2)
    axs[1, 0].legend(fontsize=6)
    save(fig, "BF10_probability_only_vs_head")

    # BF11 oracle
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, ds in zip(axs, DATASETS_):
        o = r.orc[(r.orc.dataset == ds) & (r.orc.subset == "full") & (r.orc.budget != "all")]
        x = np.arange(len(o))
        e2 = o["E2_same_budget_thr0.5_mIoU"].astype(float)
        ax.bar(x - 0.27, 100 * (e2 - o.E0_mIoU), 0.25, color=COL["E2o"], label="E2 (same budget, t = 0.50) — measured")
        ax.bar(x, o.oracle_voxel_minus_E0_pp, 0.25, color="white", edgecolor=COL["violet"], hatch="///",
               label="voxel-label Top-2 oracle — THEORETICAL")
        ax.bar(x + 0.27, o.oracle_rawpoint_minus_E0_pp, 0.25, color="white", edgecolor="#9887ef", hatch="..",
               label="raw-point oracle — THEORETICAL, not achievable")
        ax.set_xticks(x)
        ax.set_xticklabels([f"gate {float(b) * 100:.0f} %" for b in o.budget])
        ax.set_ylabel("ΔmIoU vs E0 (pp), full validation")
        ax.set_title(DSN[ds])
    axs[0].legend(fontsize=6)
    fig.suptitle(ORACLE_LABEL, fontsize=9, color="#b00000")
    save(fig, "BF11_oracle_headroom")

    # BF12 train vs validation margins
    h = r.sh["hist"]
    fig, axs = plt.subplots(2, 2, figsize=(8, 5.5), sharex=True)
    for i, ds in enumerate(DATASETS_):
        for j, dn in enumerate(("all", "gate_0.10")):
            ax = axs[i, j]
            for sp, c in (("train", COL["b2"]), ("validation", COL["b5"])):
                q = h[(h.dataset == ds) & (h.domain == dn) & (h.split == sp) & (h.quantity == "margin")]
                ax.step(q.bin_lo, q.fraction, where="post", color=c, label=f"{sp}{' (in-sample)' if sp == 'train' else ''}")
            ax.set_yscale("log" if dn == "all" else "linear")
            ax.set_title(f"{DSN[ds]} — {'all labelled voxels' if dn == 'all' else 'scene-wise 10 % gate'}")
            ax.set_ylabel("fraction of voxels")
            if i == 1:
                ax.set_xlabel("E0 margin p_top1 − p_top2")
    axs[0, 0].legend(fontsize=7)
    save(fig, "BF12_train_vs_validation_uncertainty")

    # BF13 teacher sample distribution
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.6))
    tp = r.tpairs[r.tpairs.subset_type != "generation_pool_anchors"]
    tc = {"prompt_development": COL["b2"], "pilot_natural": COL["b5"], "pilot_label_balanced": COL["violet"]}
    for ax, ds in zip(axs, DATASETS_):
        q = tp[tp.dataset == ds].pivot_table(index="pair", columns="subset_type", values="samples", aggfunc="sum",
                                             fill_value=0)
        q = q.loc[q.sum(1).sort_values(ascending=False).index[:15]][::-1]
        left = np.zeros(len(q))
        for st, c in tc.items():
            if st in q:
                ax.barh(range(len(q)), q[st], left=left, color=c, label=st, edgecolor="white", lw=1)
                left += q[st].to_numpy()
        ax.set_yticks(range(len(q)))
        ax.set_yticklabels(q.index, fontsize=6)
        ax.set_xlabel("samples")
        ax.set_title(f"{DSN[ds]} — 15 most frequent pairs in the pilot")
    axs[0].legend(fontsize=6)
    save(fig, "BF13_teacher_sample_distribution")

    # BF14 switch rate vs net corrected
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, ds in zip(axs, DATASETS_):
        for b in budgets:
            for sub, fc in (("calibration", BCOL[b]), ("assessment", "none")):
                q = a[(a.dataset == ds) & (a.subset == sub) & (a.budget == b)]
                ax.scatter(100 * q.switch_rate_raw_mean, q.net_corrected_mean / 1e3, s=16, marker=mk[b],
                           facecolors=fc, edgecolors=BCOL[b], label=f"{float(b) * 100:.0f} %, {sub}")
        ax.axhline(0, color="#555555", lw=1)
        ax.set_xlabel("actual switch rate (% of labelled raw points in the subset)")
        ax.set_ylabel("net corrected raw points (thousands)")
        ax.set_title(DSN[ds])
    axs[0].legend(fontsize=6, ncol=2)
    fig.suptitle("E2 switch rate vs net corrections (filled = calibration, open = assessment; mean of 3 seeds)",
                 fontsize=9)
    save(fig, "BF14_switch_rate_vs_net_corrected")
    return made


def main():
    from src.ugl_net import stage05b_texts as tx
    RESULTS_B.mkdir(parents=True, exist_ok=True)
    r = R()
    build_tables(r)
    figs = build_figures(r)
    S = tx.summarize(r)
    tx.write_reports(r, S, figs)
    tx.write_json(r, S, figs)
    print(f"STAGE05B_REPORT_DONE status={S['status']} figures={len(figs)} -> {RESULTS_B}")
    return S


if __name__ == "__main__":
    main()
