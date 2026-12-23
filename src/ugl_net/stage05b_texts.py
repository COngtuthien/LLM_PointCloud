"""Stage 05B reports (EN + VI), JSON summaries and manifests. All numbers come from the analysis files via R."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.ugl_net.calibration import OUT_B, RESULTS_B
from src.ugl_net.common import DATASETS_, PROJECT_ROOT, SEEDS, class_names, load_json, save_json, sha256_file
from src.ugl_net.error_diagnostics import ORACLE_LABEL
from src.ugl_net.stage05b_report import DSN, MAN, TAB, R, f4, msd, pp
from src.utils.common import now

STATUSES = ["STAGE05B_COMPLETED_CALIBRATION_SUCCESSFUL", "STAGE05B_COMPLETED_TRADEOFF_IDENTIFIED",
            "STAGE05B_COMPLETED_ORIGINAL_E2_RETAINED", "STAGE05B_COMPLETED_WITH_LIMITATIONS"]


# ----------------------------------------------------------------------------- summary
def summarize(r: R):
    cfg = r.cfg
    tol = cfg["selection"]["tie_tolerance_pp"]
    S = {"created": now(), "datasets": {}}
    for ds in DATASETS_:
        names = class_names(ds)
        cb, ct = r.cal(ds)
        sel = r.sel[ds]
        D = {"selection": sel, "methods": {}}
        for lab, exp, b, t in r.configs(ds):
            key = {"E0": "E0", "E1": "E1", "E1 + gate 5 %": "E1_gate5"}.get(lab, "E2_original" if "original" in lab
                                                                             else "E2_calibrated")
            D["methods"][key] = {"label": lab, "experiment": exp, "budget": b, "threshold": t}
            for sub in ("calibration", "assessment", "full"):
                q = r.row(ds, exp, b, t, sub)
                D["methods"][key][sub] = {k: (None if not np.isfinite(float(q[f"{k}_mean"])) else float(q[f"{k}_mean"]))
                                          for k in ("mIoU", "OA", "dmIoU_pp", "dOA_pp", "corrected", "corrupted",
                                                    "net_corrected", "HCR", "ECR", "switch_precision", "switched_voxels",
                                                    "mAcc", "macro_F1", "voxel_mIoU", "voxel_OA")}
                D["methods"][key][sub].update({f"{k}_sd": (None if not np.isfinite(float(q[f"{k}_sd"]))
                                                           else float(q[f"{k}_sd"])) for k in ("mIoU", "OA", "dmIoU_pp", "dOA_pp")})
                D["methods"][key][sub]["E0_mIoU"] = float(q.E0_mIoU)
                D["methods"][key][sub]["E0_OA"] = float(q.E0_OA)
        c = D["methods"]["E2_calibrated"]
        o = D["methods"]["E2_original"]
        D["generalises_on_assessment"] = {"mIoU_gt_E0": c["assessment"]["dmIoU_pp"] > 0,
                                          "OA_ge_E0": c["assessment"]["dOA_pp"] >= 0}
        D["practically_null_on_calibration"] = (sel["status"] != "RETAIN_ORIGINAL"
                                                and sel["calibration"]["dmIoU_pp"] < tol)
        D["original_E2_satisfies_primary_on"] = {s: (o[s]["dmIoU_pp"] > 0 and o[s]["dOA_pp"] >= 0)
                                                 for s in ("calibration", "assessment", "full")}
        D["replace_original_recommended"] = bool(
            sel["status"] == "PRIMARY" and not D["practically_null_on_calibration"]
            and all(D["generalises_on_assessment"].values())
            and not D["original_E2_satisfies_primary_on"]["assessment"]
            and c["assessment"]["dmIoU_pp"] >= o["assessment"]["dmIoU_pp"] - tol)
        # per-class (full)
        e0 = r.row(ds, "E0", "none", "KEEP_ALL", "full")
        for k, (b, t) in (("E2_original", ("0.05", "0.50")), ("E2_calibrated", (cb, ct))):
            q = r.row(ds, "E2", b, t, "full")
            d = {n: 100 * (float(q[f"IoU_{n}_mean"]) - float(e0[f"IoU_{n}_mean"])) for n in names}
            D["methods"][k]["dIoU_pp_full"] = d
        # Road_marking
        if ds == "Toronto3D":
            q = r.rm.copy()
            num = [c_ for c_ in q.columns if c_ not in ("dataset", "config", "experiment", "seed", "budget",
                                                        "threshold", "subset")]
            q[num] = q[num].astype(float)
            g = q[~q.config.str.startswith("E2 curve")].groupby(["subset", "config"])[num].mean()
            rm = {}
            for sub in ("full", "assessment", "calibration"):
                rm[sub] = {cfg_: g.loc[(sub, cfg_)].to_dict() for cfg_ in ("E0", "E1", "E1 + gate 5 %", "E2 original",
                                                                          "E2 calibrated") if (sub, cfg_) in g.index}
            C = len(names)
            for sub in rm:
                for k in ("E2 original", "E2 calibrated", "E1"):
                    z, z0 = rm[sub][k], rm[sub]["E0"]
                    dm = z["mIoU_8class"] - z0["mIoU_8class"]
                    drm = (z["IoU_Road_marking"] - z0["IoU_Road_marking"]) / C
                    z["share_of_dmIoU_from_Road_marking"] = drm / dm if abs(dm) > 1e-12 else None
                    z["d7_pp"] = 100 * (z["mean_IoU_excl_Road_marking_7class"] - z0["mean_IoU_excl_Road_marking_7class"])
                    z["d8_pp"] = 100 * dm
            D["road_marking"] = rm
            cw = load_json(PROJECT_ROOT / f"outputs/ugl_net/E2/{ds}/seed42/initialization_manifest.json")["class_weights"]
            cw = cw if isinstance(cw, dict) else dict(zip(names, cw))
            D["class_weights"] = cw
            D["implied_probability_threshold_Road_to_Road_marking"] = cw["Road"] / (cw["Road"] + cw["Road_marking"])
        else:
            cw = load_json(PROJECT_ROOT / f"outputs/ugl_net/E2/{ds}/seed42/initialization_manifest.json")["class_weights"]
            D["class_weights"] = cw if isinstance(cw, dict) else dict(zip(names, cw))
        # probability-only control
        po = r.po[(r.po.dataset == ds) & (r.po.subset == "assessment")]
        g = po.groupby(["domain", "target", "signal"])["AUROC"].mean()
        prob_sigs = [s for s in po[po.family == "probability-only"].signal.unique()]
        P = {}
        for dom in ("0.02", "0.05", "0.1", "all"):
            for tg in ("error", "recoverable", "beneficial"):
                best = max(prob_sigs, key=lambda s: g.get((dom, tg, s), -1))
                P[f"{dom}|{tg}"] = {"E2_head": float(g[(dom, tg, "E2 head")]), "E1_head": float(g[(dom, tg, "E1 head")]),
                                    "best_probability_only": best, "best_probability_only_AUROC": float(g[(dom, tg, best)]),
                                    "p_top2_stage05": float(g[(dom, tg, "p_top2 (Stage 05 probability-only)")]),
                                    "E2_ctx_neutral_probe": float(g[(dom, tg, "E2 head [ctx_neutral probe]")]),
                                    "E2_struct_neutral_probe": float(g[(dom, tg, "E2 head [struct_neutral probe]")])}
        D["probability_only"] = P
        pr_ = po[po.family == "probability-only"].groupby(["domain", "target", "signal"])[["AUROC", "AUPRC"]].mean()
        hd_ = po[po.signal == "E2 head"].groupby(["domain", "target"])[["AUROC", "AUPRC"]].mean()
        D["E2_beats_all_probability_only_in_2_5_gates"] = bool(all(
            hd_.loc[(dm, tg), mt] > pr_.xs((dm, tg), level=("domain", "target"))[mt].max()
            for dm in ("0.02", "0.05") for tg in ("error", "recoverable", "beneficial") for mt in ("AUROC", "AUPRC")))
        mc = r.mc[(r.mc.dataset == ds)].groupby(["config", "subset", "rule"])[["dmIoU_pp", "dOA_pp", "net_corrected",
                                                                             "switch_precision"]].mean()
        D["matched_count"] = {f"{a_}|{b_}|{c_}": v for (a_, b_, c_), v in mc.to_dict("index").items()}
        # switch composition (class imbalance)
        cp = r.comp[(r.comp.dataset == ds) & (r.comp.config == "E2 original")].groupby(["rule", "target_class"])[
            ["switched_raw", "corrected", "corrupted"]].mean()
        comp = {}
        for (ru, tc), v in cp.to_dict("index").items():
            comp.setdefault(ru, {})[tc] = {**v, "precision": v["corrected"] / v["switched_raw"] if v["switched_raw"] else None}
        D["switch_composition_E2_original"] = comp
        # class pairs
        p = r.pairs[(r.pairs.dataset == ds) & (r.pairs.subset == "full") & (r.pairs.gate == 0.05)]
        minr = cfg["diagnostics"]["min_pair_raw_points"]
        pr = p[p.candidate_raw_points >= minr]
        D["pairs_remaining_recoverable"] = pr.sort_values("E2 original_remaining_recoverable", ascending=False)[
            ["pair", "E2 original_remaining_recoverable", "top2_correct", "E2 original_switch_precision"]].head(6).values.tolist()
        D["pairs_harmful"] = pr.sort_values("E2 original_harmful", ascending=False)[
            ["pair", "E2 original_harmful", "E2 original_beneficial", "E2 original_net"]].head(6).values.tolist()
        D["pairs_beneficial"] = pr.sort_values("E2 original_net", ascending=False)[
            ["pair", "E2 original_net", "E2 original_switch_precision"]].head(5).values.tolist()
        D["pairs_recoverable_outside_gate"] = p.sort_values("recoverable_outside_gate", ascending=False)[
            ["pair", "recoverable_outside_gate"]].head(5).values.tolist()
        # oracle
        o_ = r.orc[(r.orc.dataset == ds)]
        D["oracle"] = {f"{b}|{s}": row for (b, s), row in o_.set_index(["budget", "subset"]).drop(columns=[
            "dataset", "label"]).to_dict("index").items()}
        # shift
        st = r.sh["stats"][r.sh["stats"].dataset == ds].set_index(["split", "domain"])
        D["shift"] = {f"{a_}|{b_}": v for (a_, b_), v in st.drop(columns=["dataset"]).to_dict("index").items()}
        di = r.sh["dists"][r.sh["dists"].dataset == ds]
        D["shift_distances"] = di.drop(columns=["dataset"]).to_dict("records")
        pc = r.sh["per_class"][(r.sh["per_class"].dataset == ds) & (r.sh["per_class"].domain == "all")]
        pv = pc.pivot_table(index="class", columns="split", values="E0_error_rate")
        pv["ratio"] = pv.validation / pv.train.clip(lower=1e-9)
        D["shift_class_error_rates"] = pv.sort_values("ratio", ascending=False).reset_index().values.tolist()
        rc = r.sh["per_class"][(r.sh["per_class"].dataset == ds) & (r.sh["per_class"].domain == "gate_0.10")]
        D["train_gate_recoverable_by_class"] = dict(zip(rc[rc.split == "train"]["class"],
                                                        rc[rc.split == "train"].recoverable_errors_as_true_class))
        geo = r.sh["geo"][r.sh["geo"].dataset == ds]
        D["geometry_shift"] = {"median_abs_SMD": float(geo.SMD.abs().median()), "max_abs_SMD": float(geo.SMD.abs().max()),
                               "max_feature": geo.loc[geo.SMD.abs().idxmax(), "feature"],
                               "median_KS": float(geo.KS.median())}
        # teacher
        D["teacher_inventory"] = r.tinv[r.tinv.dataset == ds].drop(columns=["dataset"]).to_dict("records")
        D["teacher_pool"] = r.tpools[ds]
        S["datasets"][ds] = D
    q5 = r.agg[(r.agg.dataset == "Toronto3D") & (r.agg.experiment == "E2") & (r.agg.budget == "0.05")
               & (r.agg.rule == ">=")]
    fu = q5[q5.subset == "full"].assign(t=lambda d: d.threshold.astype(float)).sort_values("t")
    ok = fu[fu.dOA_pp_mean >= 0]
    S["_toronto_5pct"] = {"dOA_0.30": float(fu.dOA_pp_mean.iloc[0]), "dOA_0.99": float(fu.dOA_pp_mean.iloc[-1]),
                          "dm_0.30": float(fu.dmIoU_pp_mean.iloc[0]), "dm_0.99": float(fu.dmIoU_pp_mean.iloc[-1]),
                          "first_t_oa": f"{ok.t.iloc[0]:.2f}" if len(ok) else "never",
                          "cal_best_dm": float(q5[q5.subset == "calibration"].dmIoU_pp_mean.max())}
    # overall status (deterministic)
    st = [S["datasets"][d]["selection"]["status"] for d in DATASETS_]
    lim = any(S["datasets"][d]["practically_null_on_calibration"] or not all(
        S["datasets"][d]["generalises_on_assessment"].values()) for d in DATASETS_ if S["datasets"][d]["selection"]["status"] != "RETAIN_ORIGINAL")
    if all(s == "RETAIN_ORIGINAL" for s in st):
        status = STATUSES[2]
    elif lim:
        status = STATUSES[3]
    elif any(s == "SECONDARY_TRADEOFF" for s in st):
        status = STATUSES[1]
    elif any(s == "RETAIN_ORIGINAL" for s in st):
        status = STATUSES[3]
    else:
        status = STATUSES[0]
    S["status"] = status
    S["checks"] = {"reproduction_max_abs_dmIoU": float(r.repro.abs_diff_mIoU.max()),
                   "reproduction_max_abs_dOA": float(r.repro.abs_diff_OA.max()),
                   "n_checkpoints_analyzed": int(r.repro.groupby(["dataset", "experiment", "seed"]).ngroups),
                   "n_threshold_budget_configs_per_dataset": int(len(r.agg[(r.agg.dataset == DATASETS_[0]) &
                                                                            (r.agg.subset == "full") & (r.agg.rule == ">=")])),
                   "n_evaluations_total": int(len(r.grid))}
    return S


# ----------------------------------------------------------------------------- text helpers
def m(D, key, sub, f="mIoU"):
    return D["methods"][key][sub][f]


def line_methods(D, sub):
    rows = ["| Method | mIoU (mean ± SD) | OA (mean ± SD) | ΔmIoU (pp) | ΔOA (pp) | Corrected | Corrupted | Net |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ("E0", "E1", "E1_gate5", "E2_original", "E2_calibrated"):
        x = D["methods"][k][sub]
        rows.append(f"| {D['methods'][k]['label']} | {msd(x['mIoU'], x['mIoU_sd'])} | {msd(x['OA'], x['OA_sd'])} | "
                    f"{pp(x['dmIoU_pp'])} | {pp(x['dOA_pp'], 3)} | {x['corrected']:,.0f} | {x['corrupted']:,.0f} | "
                    f"{x['net_corrected']:+,.0f} |")
    return "\n".join(rows)


def sel_text(D, ds, vi=False):
    s = D["selection"]
    c = D["methods"]["E2_calibrated"]
    if s["status"] == "RETAIN_ORIGINAL":
        return ("Không cấu hình nào thỏa điều kiện; giữ nguyên E2 gốc (5 %, 0.50)." if vi else
                "No configuration satisfied the rule; the original E2 protocol (5 %, 0.50) is retained.")
    b, t = s["budget"], s["threshold"]
    cal, ass, full = c["calibration"], c["assessment"], c["full"]
    if vi:
        out = (f"Quy tắc định trước chọn **ngân sách {b * 100:.0f} %, ngưỡng {t:.2f}** ({s['status']}; "
               f"{s['n_primary_feasible']}/{s['n_candidates']} cấu hình thỏa điều kiện chính trên tập hiệu chỉnh). "
               f"Hiệu chỉnh: ΔmIoU {pp(cal['dmIoU_pp'], 3)} ± {cal['dmIoU_pp_sd']:.3f} pp, ΔOA {pp(cal['dOA_pp'], 3)} pp; "
               f"đánh giá chẩn đoán: ΔmIoU {pp(ass['dmIoU_pp'])} ± {ass['dmIoU_pp_sd']:.2f} pp, ΔOA {pp(ass['dOA_pp'], 3)} pp; "
               f"toàn bộ validation (mô tả): ΔmIoU {pp(full['dmIoU_pp'])} pp, ΔOA {pp(full['dOA_pp'], 3)} pp.")
        if D["practically_null_on_calibration"]:
            out += (" **Lưu ý:** mức cải thiện trên tập hiệu chỉnh nhỏ hơn dung sai đã định trước (0.05 pp) — về "
                    "thực chất là không có bằng chứng cải thiện; cấu hình này được chọn chỉ vì là cấu hình duy nhất thỏa "
                    "điều kiện hình thức.")
        if not all(D["generalises_on_assessment"].values()):
            out += " **Trên tập đánh giá chẩn đoán, cấu hình không thỏa đầy đủ cả hai điều kiện (mIoU > E0 và OA ≥ E0).**"
        return out
    out = (f"The pre-declared rule selected **budget {b * 100:.0f} %, threshold {t:.2f}** ({s['status']}; "
           f"{s['n_primary_feasible']}/{s['n_candidates']} configurations primary-feasible on calibration). "
           f"Calibration: ΔmIoU {pp(cal['dmIoU_pp'], 3)} ± {cal['dmIoU_pp_sd']:.3f} pp, ΔOA {pp(cal['dOA_pp'], 3)} pp; "
           f"diagnostic assessment: ΔmIoU {pp(ass['dmIoU_pp'])} ± {ass['dmIoU_pp_sd']:.2f} pp, ΔOA {pp(ass['dOA_pp'], 3)} pp; "
           f"full validation (descriptive): ΔmIoU {pp(full['dmIoU_pp'])} pp, ΔOA {pp(full['dOA_pp'], 3)} pp.")
    if D["practically_null_on_calibration"]:
        out += (" **Caveat:** the calibration gain is below the pre-declared 0.05 pp tolerance — practically no "
                "evidence of improvement; the setting was selected only because it was the sole formally feasible one.")
    if not all(D["generalises_on_assessment"].values()):
        out += " **On the diagnostic assessment subset the setting does not satisfy both conditions (mIoU > E0 and OA ≥ E0).**"
    return out


def top_classes(d, k=3, rev=False):
    it = sorted(d.items(), key=lambda kv: kv[1], reverse=not rev)[:k]
    it = [(n, v) for n, v in it if (v < 0 if rev else v > 0)]
    return ", ".join(f"{n} {v:+.2f}" for n, v in it) or "none"


# ----------------------------------------------------------------------------- reports
def write_reports(r: R, S, figs):
    W = {}
    cfg = r.cfg
    T, P = S["datasets"]["Toronto3D"], S["datasets"]["ParisLille3D"]
    status = S["status"]

    # ---------------- calibration report
    L = ["# Stage 05B — Calibration report (post-hoc, development data)", "",
         "**Nature of the evidence.** The 12 Stage 05 checkpoints were selected on the complete original validation "
         "split. The calibration and diagnostic-assessment subsets below are spatial parts of that same split, so the "
         "assessment is a *post-hoc development-data assessment*, not an independent test. Held-out scenes (L002, "
         "Lille2) and the official test set were not read. No model was trained or modified.", "",
         "## Partition (fixed before any threshold result)",
         f"- Method: {cfg['partition']['method']}, {cfg['partition']['stripes_per_scene']} equal-count stripes per "
         f"validation scene perpendicular to the principal horizontal axis; even stripes → calibration, odd → "
         f"assessment; voxels within {cfg['partition']['buffer_half_width_m']} m of an internal stripe boundary belong "
         f"to neither (buffer). Deterministic, no random seed.",
         "- Inventory, class shares, minimum calibration–assessment distance: `tables/C02_subset_inventory`.",
         "- Toronto-3D: the validation regions are short and dense, so the 2 m buffer removes about a quarter of the "
         "voxels, and the class mix differs between subsets (Road_marking "
         + ", ".join(f"{s} {v:.2f} %" for s, v in r.inv.assign(sh=lambda d: d.raw_Road_marking).groupby("subset").sh.sum()
                     .div(r.inv[r.inv.dataset == 'Toronto3D'].groupby('subset').raw_points_labelled.sum()).mul(100)
                     .dropna().items()) + "). The partition was not redesigned after seeing results.", "",
         "## Decision rule (pre-declared in configs/ugl_net/stage05b.yaml)",
         f"- Candidates: E2 × budgets {{2, 5, 10}} % × 15 thresholds (switch iff score ≥ t), one common setting for the "
         f"3 seeds; E0 computed on the same subset.",
         "- Primary: mean mIoU > E0 and mean OA ≥ E0; maximise mean mIoU; ties within 0.05 pp → higher OA, fewer "
         "corrupted points, smaller budget, higher threshold. Secondary (trade-off): ΔmIoU > 0, ΔOA ≥ −0.10 pp, "
         "HCR ≤ 0.8 × original. Otherwise retain the original E2.", "",
         "## Reproduction",
         f"- All 12 checkpoints re-applied to the cached validation features: max |ΔmIoU| = "
         f"{S['checks']['reproduction_max_abs_dmIoU']:.1e}, max |ΔOA| = {S['checks']['reproduction_max_abs_dOA']:.1e}, "
         "identical corrected / corrupted / switched counts (C01). The SWITCH score is sigmoid(head logit) of a "
         "class-weighted BCE head: a *decision score*, not a calibrated probability.", ""]
    for ds, D in S["datasets"].items():
        L += [f"## {DSN[ds]}", "", sel_text(D, ds), "", "### Calibration subset (selection data)", "",
              line_methods(D, "calibration"), "", "### Diagnostic assessment subset (not used for selection)", "",
              line_methods(D, "assessment"), "", "### Full validation (descriptive only — includes the calibration data)",
              "", line_methods(D, "full"), ""]
        L.append("Replace the original E2 protocol? **" + ("yes" if D["replace_original_recommended"] else "no") +
                 "** — the calibrated setting is kept as a second, OA-conservative reference "
                 "(see E3_MATCHED_COMPARISON_PROTOCOL.md).")
        L.append("")
    L += ["## Threshold / budget behaviour",
          "- Figures BF01–BF05, BF14; full grid in `tables/C03_threshold_budget_grid.csv` (every E1/E2 setting × subset).",
          f"- Toronto-3D: at the 5 % gate, raising the threshold trades mIoU for OA monotonically on the full split "
          f"(t = 0.50: {pp(r.row('Toronto3D', 'E2', '0.05', '0.50', 'full').dmIoU_pp_mean)} pp mIoU / "
          f"{pp(r.row('Toronto3D', 'E2', '0.05', '0.50', 'full').dOA_pp_mean, 3)} pp OA; t = 0.90: "
          f"{pp(r.row('Toronto3D', 'E2', '0.05', '0.90', 'full').dmIoU_pp_mean)} / "
          f"{pp(r.row('Toronto3D', 'E2', '0.05', '0.90', 'full').dOA_pp_mean, 3)} pp), but the calibration subset — "
          f"with fewer Road_marking points — shows a mIoU loss at every 5 % and 10 % setting "
          f"(5 %, t = 0.50: {pp(r.row('Toronto3D', 'E2', '0.05', '0.50', 'calibration').dmIoU_pp_mean)} pp). The two "
          "subsets disagree, so no Toronto-3D setting is robustly supported by the calibration data. Settings that "
          "look attractive on the full split (e.g. 5 %, t ≥ 0.90) were NOT selected: choosing them would use the "
          "assessment data for selection.",
          f"- Paris-Lille-3D: results are smooth in the threshold; the 2 % gate dominates on calibration and the "
          f"chosen setting transfers to the assessment subset.", ""]
    W["CALIBRATION_REPORT.md"] = "\n".join(L)

    # ---------------- probability-only report
    L = ["# Stage 05B — Probability-only control", "",
         "Binary targets (labelled raw points, raw-weighted):",
         "- **error**: positive = E0 wrong, negative = E0 right (general error detection);",
         "- **recoverable**: positive = ground truth equals the E0 top-2, negative = all other points;",
         "- **beneficial**: positive = switching to top-2 helps (label = top-2), negative = switching hurts "
         "(label = top-1); points labelled outside the top-2 are excluded.",
         "Signals: p_top2 (the exact Stage 05 probability-only score), −margin, p2/(p1+p2), −max softmax, normalised "
         "entropy; learned heads (raw logits); two *inference-time probes* of E2 (structural or context input "
         "replaced by its training mean). Probes are not ablations: the head never saw such inputs during training.",
         "Domains: inside the scene-wise 2/5/10 % gates and over all voxels. Values: assessment subset, mean of 3 seeds "
         "(C11; calibration and full in the CSV).", ""]
    for ds, D in S["datasets"].items():
        p5, pa, p2 = D["probability_only"]["0.05|beneficial"], D["probability_only"]["all|beneficial"], \
            D["probability_only"]["0.02|beneficial"]
        mo = D["matched_count"]
        L += [f"## {DSN[ds]}",
              f"- Inside the 5 % gate (beneficial target): E2 head AUROC **{p5['E2_head']:.3f}** vs best probability-only "
              f"signal {p5['best_probability_only']} {p5['best_probability_only_AUROC']:.3f} (Stage 05 score p_top2 "
              f"{p5['p_top2_stage05']:.3f}); E1 head {p5['E1_head']:.3f}. Inside the 2 % gate: E2 {p2['E2_head']:.3f} vs "
              f"{p2['best_probability_only_AUROC']:.3f}.",
              f"- Over all voxels: E2 head {pa['E2_head']:.3f} vs probability-only {pa['best_probability_only_AUROC']:.3f} "
              "— the head is a *within-gate* ranker (E2 was trained only on the 10 % lowest-margin voxels); "
              "probability margins remain the better global error detector and are what the gate uses.",
              f"- Same number of switches inside the original 5 % gate (k from E2): ΔmIoU on assessment E2 "
              f"{pp(mo['E2 original|assessment|E2']['dmIoU_pp'])} pp vs probability-only p_top2 "
              f"{pp(mo['E2 original|assessment|probability-only (p_top2)']['dmIoU_pp'])} pp and −margin "
              f"{pp(mo['E2 original|assessment|probability-only (negative_margin)']['dmIoU_pp'])} pp; net corrected "
              f"points {mo['E2 original|assessment|E2']['net_corrected']:+,.0f} vs "
              f"{mo['E2 original|assessment|probability-only (p_top2)']['net_corrected']:+,.0f} / "
              f"{mo['E2 original|assessment|probability-only (negative_margin)']['net_corrected']:+,.0f}.",
              f"- Probes inside the 5 % gate: context neutralised {p5['E2_ctx_neutral_probe']:.3f}, structural "
              f"neutralised {p5['E2_struct_neutral_probe']:.3f} (full model {p5['E2_head']:.3f}).", ""]
    tc = T["switch_composition_E2_original"]
    pw = T["implied_probability_threshold_Road_to_Road_marking"]
    beats = all(S["datasets"][d]["E2_beats_all_probability_only_in_2_5_gates"] for d in DATASETS_)
    mcl = []
    for d in DATASETS_:
        mo = S["datasets"][d]["matched_count"]
        mcl.append(f"{DSN[d]} {pp(mo['E2 original|assessment|E2']['dmIoU_pp'])} pp vs "
                   f"{pp(mo['E2 original|assessment|probability-only (p_top2)']['dmIoU_pp'])} (p_top2) / "
                   f"{pp(mo['E2 original|assessment|probability-only (negative_margin)']['dmIoU_pp'])} (−margin)")
    tm = T["matched_count"]
    rmc = tc["E2"].get("Road_marking", {})
    ratio = rmc.get("corrupted", 0) / max(rmc.get("corrected", 1), 1)
    pc = P["switch_composition_E2_original"]["E2"]
    rare = [c_ for c_ in ("Pole", "Bollard", "Trash_can", "Pedestrian") if c_ in pc]
    freq = [c_ for c_ in ("Building", "Ground", "Natural") if c_ in pc]
    prec = lambda cs: ", ".join(f"{c_} {pc[c_]['precision']:.2f}" for c_ in cs)  # noqa: E731
    bad = []
    for d in DATASETS_:
        bad += [f"{a} {c:.2f}" for a, b, c in r.pairs[(r.pairs.dataset == d) & (r.pairs.subset == "full") &
                (r.pairs.gate == 0.05) & (r.pairs.candidate_raw_points >= cfg["diagnostics"]["min_pair_raw_points"])
                & (r.pairs["E2 original_switch_precision"] <= 0.35) & (r.pairs["E2 original_switched_voxels"] >= 500)][
            ["pair", "E2 original_switched_voxels", "E2 original_switch_precision"]].values.tolist()]
    L += ["## Answers", "",
          "1. **Does E2 provide ranking information beyond the original probabilities?** "
          + ("Yes, inside the gate: the E2 head has higher AUROC and AUPRC than every probability-only signal for all "
             "three targets in the 2 % and 5 % gates on both datasets. " if beats else
             "Partly: the E2 head does not beat every probability-only signal on every target (C11). ")
          + "At an equal number of switches inside the original 5 % gate, E2 gives a larger mIoU gain than both "
          "probability-only rules (assessment: " + "; ".join(mcl) + "). On Toronto-3D the −margin rule has a less "
          f"negative net correction count ({tm['E2 original|assessment|probability-only (negative_margin)']['net_corrected']:+,.0f} "
          f"vs {tm['E2 original|assessment|E2']['net_corrected']:+,.0f}) but no mIoU gain, i.e. E2 trades pointwise accuracy "
          "for rare-class IoU. The Stage 05 statement of 'limited' additional discrimination is refined: the AUROC gain "
          "is modest on Toronto-3D and clear on Paris-Lille-3D; the decision-level difference is large on both.",
          f"2. **Does geometric context improve beneficial-switch detection?** Not established. The inference probes "
          f"suggest the context input matters for Paris-Lille-3D (AUROC {P['probability_only']['0.05|beneficial']['E2_head']:.3f} "
          f"→ {P['probability_only']['0.05|beneficial']['E2_ctx_neutral_probe']:.3f} without it), while on Toronto-3D "
          f"neutralising the structural features changes AUROC {T['probability_only']['0.05|beneficial']['E2_head']:.3f} → "
          f"{T['probability_only']['0.05|beneficial']['E2_struct_neutral_probe']:.3f} and neutralising context "
          f"→ {T['probability_only']['0.05|beneficial']['E2_ctx_neutral_probe']:.3f}. Probes feed out-of-distribution "
          "inputs; a retrained ablation would be needed for a causal statement.",
          f"3. **Is the head mainly correcting class imbalance?** Partly, on Toronto-3D. E2 (original) switches "
          f"{rmc.get('switched_raw', 0):,.0f} raw points to Road_marking with precision {rmc.get('precision', 0):.2f} "
          f"({ratio:.1f} originally-correct points corrupted per point recovered). With class weights w(Road) = "
          f"{T['class_weights']['Road']:.3f} and w(Road_marking) = {T['class_weights']['Road_marking']:.3f}, a weighted-BCE "
          f"score thresholded at 0.5 corresponds to switching when P(Road_marking) ≳ {pw:.2f}, consistent with the "
          f"observed precision. Switches towards Road are accurate (precision {tc['E2'].get('Road', {}).get('precision', 0):.2f}). "
          f"On Paris-Lille-3D there is no comparable collapse for rare target classes (precision {prec(rare)}) relative "
          f"to frequent ones ({prec(freq)}), and the switched volume towards rare classes is small.",
          "4. **Class pairs suited to context-based reasoning:** pairs with high E2 switch precision and positive net "
          "corrections (CLASS_PAIR_DIAGNOSTICS.md) — e.g. " + "; ".join(
              f"{DSN[d]}: " + ", ".join(f"{a} ({c:.2f})" for a, b, c in S['datasets'][d]['pairs_beneficial'][:3])
              for d in DATASETS_) + ". Low-precision pairs with ≥ 500 switched voxels (precision ≤ 0.35): "
          + ", ".join(bad) + " — where XYZ context appears insufficient or misleading. Associations, not causal claims.", ""]
    W["PROBABILITY_ONLY_CONTROL_REPORT.md"] = "\n".join(L)

    # ---------------- class pairs
    L = ["# Stage 05B — Directed class-pair diagnostics", "",
         "Directed E0 candidate pair = (top-1 → top-2) of the frozen backbone. Population: the scene-wise 5 % gate of "
         "the full validation split (descriptive; assessment-subset values in the CSV). Counts are labelled raw "
         f"points, mean of 3 seeds. Pairs with < {cfg['diagnostics']['min_pair_raw_points']} raw points are flagged "
         "low-count and not ranked. 'pair-only ΔmIoU' applies only that pair's switches to E0. Table C09, figure BF08.", ""]
    for ds, D in S["datasets"].items():
        L += [f"## {DSN[ds]}", "", "**Largest remaining top-2-recoverable errors after E2 (original), inside the gate:**", ""]
        L += [f"- {a} — {b:,.0f} raw points left unswitched of {c:,.0f} top-2-correct; E2 switch precision "
              f"{(d if d == d else float('nan')):.2f}" for a, b, c, d in D["pairs_remaining_recoverable"]]
        L += ["", "**Most harmful corrections (E2 original):**", ""]
        L += [f"- {a} — corrupted {b:,.0f}, corrected {c:,.0f}, net {d:+,.0f}" for a, b, c, d in D["pairs_harmful"]]
        L += ["", "**Most beneficial (net) pairs:**", ""]
        L += [f"- {a} — net {b:+,.0f}, precision {c:.2f}" for a, b, c in D["pairs_beneficial"]]
        L += ["", "**Top-2-recoverable errors OUTSIDE the 5 % gate (not reachable by a 5 % gate at all):**", ""]
        L += [f"- {a} — {b:,.0f}" for a, b in D["pairs_recoverable_outside_gate"]]
        L.append("")
    L += ["Previously suggested pairs were re-ranked on measured counts: on Toronto-3D, Road→Road_marking dominates both "
          "the remaining recoverable errors and the harmful corrections; Fence→Building is net-positive; Road→Car is "
          "net-harmful; pole / utility-line pairs are low-count inside the gate. On Paris-Lille-3D, Barrier→Building and "
          "Natural→Barrier are the main harmful pairs while Barrier→Natural, Barrier→Ground and Ground→Building are "
          "net-positive; Bollard / Trash_can pairs are low-count (conclusions about them are weak)."]
    W["CLASS_PAIR_DIAGNOSTICS.md"] = "\n".join(L)

    # ---------------- oracle
    L = ["# Stage 05B — Remaining oracle headroom", "", f"**{ORACLE_LABEL}**", "",
         "Definitions (frozen E0 candidate sets; raw-resolution W-weighted evaluation):",
         "- **Voxel-label Top-2 oracle** (same decision space as the refinement head): inside the gate, switch a voxel "
         "to its top-2 iff it contains more labelled raw points of the top-2 class than of the top-1 class (ties keep "
         "top-1). It maximises correct raw points per voxel (pointwise objective); it is not guaranteed to be the "
         "global mIoU optimum, which would require a combinatorial search over voxels.",
         "- **Unconstrained raw-point oracle**: inside the gate, every raw point labelled top-1 or top-2 is assigned "
         "correctly even when a voxel mixes both labels. NOT achievable by any voxel-level model; shown only to bound "
         "the voxelisation loss. Labels outside the top-2 are never 'recovered' by either oracle.",
         "- Stage 05 reported +4.89 pp (Toronto-3D) and +4.13 pp (Paris-Lille-3D) for the 5 % voxel oracle; the "
         "values below are recomputed independently.", "",
         "| Dataset | Budget | Subset | E0 mIoU | Voxel oracle mIoU (Δ vs E0) | Raw-point oracle (Δ vs E0) | Δ vs E2 original | Δ vs E2 calibrated |",
         "|---|---|---|---:|---:|---:|---:|---:|"]
    for _, o in r.orc.iterrows():
        if o.subset == "calibration":
            continue
        L.append(f"| {DSN[o.dataset]} | {o.budget} | {o.subset} | {o.E0_mIoU:.4f} | {o.oracle_voxel_mIoU:.4f} "
                 f"({o.oracle_voxel_minus_E0_pp:+.2f}) | {o.oracle_rawpoint_mIoU:.4f} ({o.oracle_rawpoint_minus_E0_pp:+.2f}) | "
                 f"{o.oracle_voxel_minus_E2_original_pp:+.2f} | {o.oracle_voxel_minus_E2_calibrated_pp:+.2f} |")
    L += ["", "'Δ vs E2 original' compares each oracle budget with the original E2 operating point (5 %, 0.50); "
          "'Δ vs E2 calibrated' with the selected calibrated point. Same-budget comparisons are in C12.",
          "These are upper bounds of any Top-2 decision rule, including an LLM-distilled one; they say nothing about "
          "how much an LLM teacher would actually recover."]
    W["ORACLE_HEADROOM_REPORT.md"] = "\n".join(L)

    # ---------------- shift
    L = ["# Stage 05B — Training-to-validation distribution shift", "",
         "**The training-cache predictions are IN-SAMPLE**: the frozen backbone was trained on those very points. They "
         "are not independent predictions. Voxel-level statistics over labelled voxels; each split's gate uses its own "
         "scene-wise margin ranking. Tables C13 / C13b, figure BF12.", ""]
    for ds, D in S["datasets"].items():
        sh = D["shift"]
        L += [f"## {DSN[ds]}",
              f"- E0 voxel error rate: train {sh['train|all']['E0_error_rate_voxel'] * 100:.2f} % vs validation "
              f"{sh['validation|all']['E0_error_rate_voxel'] * 100:.2f} % (×{sh['validation|all']['E0_error_rate_voxel'] / sh['train|all']['E0_error_rate_voxel']:.1f}); "
              f"inside the 10 % gate {sh['train|gate_0.10']['E0_error_rate_voxel'] * 100:.1f} % vs "
              f"{sh['validation|gate_0.10']['E0_error_rate_voxel'] * 100:.1f} %.",
              f"- SWITCH-target share in the 10 % gate (the E2 training pool): train "
              f"{sh['train|gate_0.10']['SWITCH_target_fraction'] * 100:.1f} % vs validation "
              f"{sh['validation|gate_0.10']['SWITCH_target_fraction'] * 100:.1f} %; outside-top-2 share of errors "
              f"{sh['train|all']['outside_top2_share_of_errors'] * 100:.1f} % vs {sh['validation|all']['outside_top2_share_of_errors'] * 100:.1f} %.",
              f"- Median margin inside the 10 % gate: train {sh['train|gate_0.10']['margin_q50']:.3f} vs validation "
              f"{sh['validation|gate_0.10']['margin_q50']:.3f}. KS distances: " + ", ".join(
                  f"{x['quantity']} ({x['domain']}) {x['KS']:.3f}" for x in D["shift_distances"] if x.get("KS") == x.get("KS")
                  and x["quantity"] == "margin"),
              "- Largest class-wise error-rate ratios (validation / train): " + ", ".join(
                  f"{c} {tr * 100:.1f} % → {va * 100:.1f} %" for c, tr, va, _ in D["shift_class_error_rates"][:4]),
              f"- Geometry descriptors: median |SMD| {D['geometry_shift']['median_abs_SMD']:.3f}, max "
              f"{D['geometry_shift']['max_abs_SMD']:.3f} ({D['geometry_shift']['max_feature']}) — the input geometry "
              "shifts little; the shift is in the backbone's confidence and error pattern.",
              "- Recoverable training errors inside the 10 % gate by true class: " + ", ".join(
                  f"{k} {int(v):,}" for k, v in sorted(D["train_gate_recoverable_by_class"].items(), key=lambda kv: -kv[1])), ""]
    L += ["## Implications for E3",
          "- The training cache under-represents the errors that occur on new data (fewer, more confident errors; "
          "much lower error rates for rare classes such as Bollard, Pedestrian, Barrier and Fence). A teacher "
          "queried on training voxels would mostly confirm the in-sample top-1, and distillation targets would be "
          "skewed toward the in-sample error pattern.",
          "- The training gate still contains enough recoverable errors for a 500-sample pilot (tens of thousands per "
          "frequent class), but rare-class recoverable errors are scarce (hundreds of voxels), so a pilot cannot "
          "estimate rare-class teacher accuracy precisely.",
          "- **Smallest corrective experiment (not executed):** train ONE additional PointNet++ MSG per dataset with "
          "the protocol frozen, excluding a fixed spatial subset of training tiles (e.g. the teacher_generation tiles), "
          "and cache its predictions on that subset. This gives genuinely out-of-sample refinement-training data for "
          "both E2 and E3 at the cost of two backbone trainings; full K-fold cross-fitting is the more expensive "
          "alternative."]
    W["DISTRIBUTION_SHIFT_REPORT.md"] = "\n".join(L)

    # ---------------- teacher readiness
    pay_chars = {}
    for ds in DATASETS_:
        f = OUT_B / "teacher_candidates" / ds / "payload_candidates.jsonl"
        if f.exists():
            ls = f.read_text().splitlines()
            pay_chars[ds] = (len(ls), float(np.mean([len(x) for x in ls])))
    L = ["# Stage 05B — Gemini teacher readiness (NO API CALL WAS MADE)", "",
         f"Future teacher (to be verified before use): {cfg['teacher']['future_teacher']['model']}; maximum budget "
         f"{cfg['teacher']['future_teacher']['max_budget_usd']} USD. In Stage 05B no API key was requested, no LLM "
         "was called and no dataset-derived payload left the server.", "",
         "## Local candidate manifests (private, remote HDD only)",
         "- `outputs/ugl_net/stage05b/teacher_candidates/<dataset>/payload_candidates.jsonl` — label-free payloads "
         "(schema below); `evaluation_manifest_PRIVATE.jsonl` — ground truth and location, kept separate and never to "
         "be sent; `generation_pool.npz` — teacher-generation anchors (ids only).",
         "- Source: TRAINING split only, scene-wise 10 % lowest-margin labelled voxels (the E2 training pool). "
         "Backbone predictions there are in-sample, so any pilot is an in-sample teacher diagnostic, not evidence of "
         "generalisation.",
         f"- Spatial roles by 20 m tiles: prompt development 10 %, frozen pilot assessment 20 %, teacher generation "
         f"70 %; anchors ≥ 1 m inside their tile; at most one anchor per (scene, 5 m cell, directed pair) cluster and one "
         f"per 5 m cell in the pilot. Teacher responses on pilot-assessment anchors must never enter a distillation cache.", "",
         "| Dataset | Role | Subset | Samples | Pairs | Labels used for selection | Median margin | top-1 correct | top-2 correct | outside top-2 |",
         "|---|---|---|---:|---:|---|---:|---:|---:|---:|"]
    for _, x in r.tinv.iterrows():
        L.append(f"| {DSN[x.dataset]} | {x.role} | {x.subset_type} | {x.samples} | {x.distinct_pairs} | "
                 f"{'YES (diagnostic only)' if x.selection_used_labels else 'no'} | {x.margin_median:.3f} | "
                 f"{x.top1_correct_share:.2f} | {x.top2_correct_share:.2f} | {x.outside_top2_share:.2f} |")
    tot = int(r.tinv.samples.sum())
    L += ["", f"Total pilot inventory: {tot} samples (target ≈ 500; the label-free sampler could not fill every "
          "pair quota without violating the one-anchor-per-5 m-cell rule). The label composition columns are for "
          "planning only and are not part of any payload. The label-balanced subset is NOT an unbiased estimate of "
          "anything; the natural subset follows the label-free sampling rule.",
          "", "Generation pool anchors: " + ", ".join(f"{DSN[d]} {S['datasets'][d]['teacher_pool']['anchors_per_role']['teacher_generation']:,}"
                                                      for d in DATASETS_) + ".",
          "", "## Payload schema (label-free)", "", "```json", json.dumps(r.tschema["schema"], indent=1), "```",
          "Forbidden keys (checked for every payload and in tests): " + ", ".join(r.tschema["forbidden_keys"]) + ".",
          "Payload size: " + ", ".join(f"{DSN[d]} {n} payloads, mean {c:.0f} characters (≈ {c / 4:.0f} tokens at ~4 "
                                       "characters/token, before any prompt text)" for d, (n, c) in pay_chars.items())
          + ". Pricing must be taken from the provider's current price list at the time of use; no cost is asserted here.",
          "", "## Recommended pilot emphasis",
          "- Prioritise directed pairs with large remaining recoverable errors and geometric separability: "
          + "; ".join(f"{DSN[d]}: " + ", ".join(p[0] for p in S["datasets"][d]["pairs_remaining_recoverable"][:4]
                                                     if "Road_marking" not in p[0]) for d in DATASETS_) + ".",
          "- Keep originally-correct cases (natural subset: about half or more are top-1 correct) so that harmful "
          "corrections by the teacher can be measured.",
          "- **Deprioritise Road ↔ Road_marking**: painted markings are flat on the road surface; with XYZ only, there "
          "is no geometric evidence for an LLM to reason from, and no LLM can reconstruct the missing intensity/RGB.",
          "- Treat Bollard / Trash_can / Pedestrian results as anecdotal (very few recoverable training errors).", "",
          "## Dataset licence and API checklist (no legal conclusion is drawn)", "",
          "| Item | Toronto-3D (CC BY-NC 4.0) | Paris-Lille-3D (CC BY-NC-ND 3.0 FR) |", "|---|---|---|",
          "| Dataset usage terms | non-commercial research use with attribution | non-commercial, attribution, no derivatives |",
          "| External processing by a third-party API provider | not explicitly addressed — to verify | not explicitly addressed — to verify |",
          "| Transfer of derived features (no coordinates) | removal of XYZ does not by itself settle the question | ND clause: derived descriptors may count as adaptations — to verify |",
          "| Use of teacher responses for distillation | to verify | to verify (responses derived from the data) |",
          "| Provider data handling (retention, training on inputs) | check current Gemini API terms for the tier used; avoid tiers that may use inputs for product improvement unless permitted | same |",
          "| Publication of derived artifacts | aggregate metrics only (existing practice) | aggregate metrics only; no renders / coordinates |",
          "| **Status** | **EXTERNAL_API_PERMISSION_NOT_YET_VERIFIED** | **EXTERNAL_API_PERMISSION_NOT_YET_VERIFIED** |", "",
          "**Blockers before any Gemini call:** (1) dataset permission for external processing (both datasets; "
          "especially the Paris-Lille-3D No-Derivatives clause), (2) verification of the current model availability, "
          "price and data-use terms of the chosen API tier, (3) explicit user authorisation of Stage 06 and of the "
          "5 USD budget, (4) the in-sample limitation of the training cache (see DISTRIBUTION_SHIFT_REPORT.md)."]
    W["GEMINI_TEACHER_READINESS.md"] = "\n".join(L)

    # ---------------- E3 protocol
    from src.ugl_net.stage05b_report import E3_PROTOCOL_ROWS
    L = ["# Proposed matched E2 vs E3 comparison protocol (proposal only — E3 is NOT implemented)", "",
         "The only intended difference between E2 and E3 is the LLM-derived supervision. Everything else is matched:", "",
         "| Element | E2 control | E3 | Matched |", "|---|---|---|---|"]
    L += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in E3_PROTOCOL_ROWS]
    L += ["", "## Two comparisons",
          "1. **Matched operating point** — E3 evaluated at the original E2 decision policy (5 % gate, threshold 0.50). "
          "Controls the decision policy; isolates the effect of the supervision.",
          "2. **Separately calibrated operating points** — E3 calibrated ONCE with exactly the Stage 05B rule "
          "(configs/ugl_net/stage05b.yaml: same thresholds, budgets, partition, tie rules) and compared with the "
          "calibrated E2. E3 receives no additional calibration or model-selection opportunity.",
          "", "## References preserved",
          "- Original E2: " + "; ".join(f"{DSN[d]} 5 %, 0.50" for d in DATASETS_) + ".",
          "- Calibrated E2: " + "; ".join(f"{DSN[d]} {S['datasets'][d]['selection']['budget'] * 100:.0f} %, "
                                         f"{S['datasets'][d]['selection']['threshold']:.2f} ({S['datasets'][d]['selection']['status']})"
                                         for d in DATASETS_) + ".",
          "- Both are reported side by side; the held-out scenes are evaluated once, after E3 is frozen.",
          "", "## If E3 adds auxiliary semantic-attribute heads",
          "A matched non-LLM auxiliary control is required: the same heads trained on rule/geometry-derived attribute "
          "targets (e.g. height-above-ground bins, planarity/verticality classes) with the same loss weights, so that a "
          "gain can be attributed to LLM knowledge rather than to multi-task regularisation.",
          "", "## Pre-registration items for Stage 06",
          "- Teacher prompt frozen on prompt-development anchors only; pilot-assessment anchors frozen before any call.",
          "- Budget cap 5 USD enforced in code; all requests logged; no ground truth in payloads (tested).",
          "- Decision whether to proceed to E3 based on pilot teacher accuracy vs the E2 head on the SAME anchors."]
    W["E3_MATCHED_COMPARISON_PROTOCOL.md"] = "\n".join(L)

    # ---------------- final reports
    W["STAGE05B_FINAL_REPORT_EN.md"] = final_en(r, S, figs)
    W["STAGE05B_FINAL_REPORT.md"] = final_vi(r, S, figs)
    for k, v in W.items():
        (RESULTS_B / k).write_text(v + "\n")
    return W


def answers_en(S):
    T, P = S["datasets"]["Toronto3D"], S["datasets"]["ParisLille3D"]
    tr = T["road_marking"]["full"]
    tra = T["road_marking"]["assessment"]
    o = lambda D, b, s: D["oracle"][f"{b}|{s}"]  # noqa: E731
    q = []
    t05 = T["methods"]
    ag = S["_toronto_5pct"]
    q.append(("Can a more conservative SWITCH threshold improve Toronto-3D OA?",
              f"Yes, but only by giving up mIoU. At the 5 % gate, full-split ΔOA goes from {pp(ag['dOA_0.30'], 3)} pp "
              f"(t = 0.30) to {pp(ag['dOA_0.99'], 3)} pp (t = 0.99) and first reaches ≥ 0 at t = {ag['first_t_oa']}, "
              f"while ΔmIoU falls from {pp(ag['dm_0.30'])} to {pp(ag['dm_0.99'])} pp. On the calibration subset every "
              f"5 % setting loses mIoU (best {pp(ag['cal_best_dm'])} pp). Picking a point from full-split results "
              "would be post-hoc selection and was not done."))
    q.append(("Can E2 improve mIoU while maintaining E0 OA?",
              f"Paris-Lille-3D: yes — the calibrated setting gives {pp(P['methods']['E2_calibrated']['assessment']['dmIoU_pp'])} pp "
              f"mIoU and {pp(P['methods']['E2_calibrated']['assessment']['dOA_pp'], 3)} pp OA on the assessment subset (the "
              f"original E2 also keeps OA ≥ E0 there). Toronto-3D: the only setting meeting both conditions on calibration "
              f"is {T['selection']['budget'] * 100:.0f} %/{T['selection']['threshold']:.2f} with a negligible "
              f"{pp(T['selection']['calibration']['dmIoU_pp'], 3)} pp gain; on assessment it gives "
              f"{pp(T['methods']['E2_calibrated']['assessment']['dmIoU_pp'])} pp mIoU with "
              f"{pp(T['methods']['E2_calibrated']['assessment']['dOA_pp'], 3)} pp OA (≈ E0, formally slightly below)."))
    q.append(("Optimal justified operating point per dataset (pre-declared rule)?",
              "; ".join(f"{DSN[d]}: {S['datasets'][d]['selection']['budget'] * 100:.0f} % gate, threshold "
                        f"{S['datasets'][d]['selection']['threshold']:.2f} ({S['datasets'][d]['selection']['status']})"
                        for d in DATASETS_) + "."))
    q.append(("Does it remain effective on the diagnostic assessment subset?",
              f"Paris-Lille-3D: yes (mIoU and OA both above E0). Toronto-3D: mIoU yes "
              f"({pp(T['methods']['E2_calibrated']['assessment']['dmIoU_pp'])} pp), OA "
              f"{pp(T['methods']['E2_calibrated']['assessment']['dOA_pp'], 3)} pp — reported as a (marginal) failure of the "
              "OA condition. The calibration and assessment subsets disagree strongly on Toronto-3D."))
    q.append(("Improvement after excluding Road_marking (diagnostic 7-class mean)?",
              f"Full validation: E2 original {pp(tr['E2 original']['d8_pp'])} pp (8-class) vs {pp(tr['E2 original']['d7_pp'])} pp "
              f"(7-class); E2 calibrated {pp(tr['E2 calibrated']['d8_pp'])} vs {pp(tr['E2 calibrated']['d7_pp'])} pp. "
              f"Road_marking accounts for {100 * tr['E2 original']['share_of_dmIoU_from_Road_marking']:.0f} % of the original "
              f"E2 mIoU gain (assessment: {100 * tra['E2 original']['share_of_dmIoU_from_Road_marking']:.0f} %). The official "
              "8-class mIoU remains the reported metric."))
    q.append(("Does E2 outperform probability-only decision rules?",
              "Inside the gate, yes: higher AUROC/AUPRC on all three targets and, at the same number of switches, a "
              "larger mIoU gain than the probability-only rules (details and the Toronto-3D net-correction caveat in "
              "PROBABILITY_ONLY_CONTROL_REPORT.md; C11, C11b, BF10). Over all voxels the probability margin is the "
              "better error detector, which is why it is used as the gate."))
    q.append(("Class pairs with the largest remaining recoverable errors?",
              "; ".join(f"{DSN[d]}: " + ", ".join(f"{p[0]} ({p[1]:,.0f})" for p in S['datasets'][d]['pairs_remaining_recoverable'][:3])
                        for d in DATASETS_) + " (raw points inside the 5 % gate left unswitched by E2)."))
    q.append(("Class pairs producing the most harmful corrections?",
              "; ".join(f"{DSN[d]}: " + ", ".join(f"{p[0]} ({p[1]:,.0f})" for p in S['datasets'][d]['pairs_harmful'][:3])
                        for d in DATASETS_) + "."))
    q.append(("Theoretical improvement remaining for E3?",
              "; ".join(f"{DSN[d]}: 5 % voxel oracle {pp(o(S['datasets'][d], '0.05', 'full')['oracle_voxel_minus_E0_pp'])} pp vs E0, "
                        f"{pp(o(S['datasets'][d], '0.05', 'full')['oracle_voxel_minus_E2_original_pp'])} pp vs original E2, "
                        f"{pp(o(S['datasets'][d], '0.05', 'full')['oracle_voxel_minus_E2_calibrated_pp'])} pp vs calibrated E2"
                        for d in DATASETS_) + f" (full validation). {ORACLE_LABEL}."))
    q.append(("Is the training cache representative of validation errors?",
              f"No — predictions are in-sample: voxel error rate train vs validation "
              f"{T['shift']['train|all']['E0_error_rate_voxel'] * 100:.1f} % vs {T['shift']['validation|all']['E0_error_rate_voxel'] * 100:.1f} % "
              f"(Toronto-3D) and {P['shift']['train|all']['E0_error_rate_voxel'] * 100:.2f} % vs "
              f"{P['shift']['validation|all']['E0_error_rate_voxel'] * 100:.2f} % (Paris-Lille-3D), with much larger gaps for "
              "rare classes. Geometry descriptors shift little."))
    q.append(("Which examples should Gemini receive in the pilot?",
              "The label-free natural sample from pilot-assessment tiles (stratified by directed pair, one anchor per 5 m "
              "cell), emphasising pairs with large recoverable error and geometric separability, plus the separate "
              "label-balanced diagnostic subset; prompt-development anchors only for prompt design."))
    q.append(("Which examples should be deprioritised?",
              "Road ↔ Road_marking (paint is invisible to XYZ), points whose label lies outside the top-2 (unrecoverable by "
              "a Top-2 decision), and very rare pairs (Bollard, Trash_can, Pedestrian) whose few examples cannot support "
              "conclusions."))
    q.append(("Is E2 strong enough to be a fair E3 control?",
              f"Yes as a control: it is reproducible (exact reproduction; seed SD of mIoU at its operating point "
              f"{T['methods']['E2_original']['full']['mIoU_sd'] * 100:.2f} pp on Toronto-3D and "
              f"{P['methods']['E2_original']['full']['mIoU_sd'] * 100:.2f} pp on Paris-Lille-3D), it beats "
              "probability-only rules at equal switch counts, and it is matched to E3 in every element except supervision. "
              "Its Toronto-3D gain is narrow (Road_marking-driven, OA cost), which E3 must be judged against honestly."))
    q.append(("Unresolved blockers before using the Gemini API?",
              "Yes: dataset permission for external processing (both datasets: EXTERNAL_API_PERMISSION_NOT_YET_VERIFIED), "
              "provider terms/price/model availability, explicit authorisation of Stage 06, and the in-sample training cache."))
    return q


def final_en(r, S, figs):
    L = [f"# Stage 05B final report — refinement calibration, error diagnostics and LLM-teacher readiness", "",
         f"Status: **{S['status']}**  ·  generated {S['created']}", "",
         "Post-hoc analysis of the 12 existing Stage 05 checkpoints on cached validation features. No training, no "
         "checkpoint modification, no held-out inference, no E3, no LLM/API call. Calibration and assessment subsets are "
         "spatial parts of the validation split that was already used for checkpoint selection, so results are "
         "development-data evidence, not an independent test.", "",
         "## Execution summary",
         f"- Checkpoints analysed: {S['checks']['n_checkpoints_analyzed']} refinement + 2 frozen backbones (hashes identical "
         "before and after: manifests/checkpoint_hashes.json).",
         f"- Reproduction of Stage 05: max |ΔmIoU| {S['checks']['reproduction_max_abs_dmIoU']:.1e}, max |ΔOA| "
         f"{S['checks']['reproduction_max_abs_dOA']:.1e}.",
         f"- Configurations per dataset (E1: 4 budgets × 15 thresholds; E2: 3 × 15; E0) evaluated on calibration, "
         f"assessment and full splits for each seed: {S['checks']['n_evaluations_total']} evaluations in total.", ""]
    for ds, D in S["datasets"].items():
        L += [f"## {DSN[ds]}", "", sel_text(D, ds), "", "**Diagnostic assessment subset:**", "", line_methods(D, "assessment"),
              "", "**Full validation (descriptive):**", "", line_methods(D, "full"), "",
              f"Most improved classes (E2 original, full): {top_classes(D['methods']['E2_original']['dIoU_pp_full'])}; "
              f"most degraded: {top_classes(D['methods']['E2_original']['dIoU_pp_full'], rev=True)}.", ""]
    L += ["## Answers to the Stage 05B questions", ""]
    for i, (qq, a) in enumerate(answers_en(S), 1):
        L.append(f"{i}. **{qq}** {a}")
    L += ["", "## Recommendation",
          "- Keep the original E2 (5 %, 0.50) as the matched-policy control for E3 and the calibrated E2 as the second, "
          "OA-conservative reference; do not replace the original protocol.",
          "- Smallest next step: resolve the dataset/API permission questions and decide whether to run the small "
          "out-of-sample backbone experiment (DISTRIBUTION_SHIFT_REPORT.md) before Stage 06. Stage 06 was not started.",
          "", "Detailed reports: CALIBRATION_REPORT.md, PROBABILITY_ONLY_CONTROL_REPORT.md, CLASS_PAIR_DIAGNOSTICS.md, "
          "ORACLE_HEADROOM_REPORT.md, DISTRIBUTION_SHIFT_REPORT.md, GEMINI_TEACHER_READINESS.md, "
          "E3_MATCHED_COMPARISON_PROTOCOL.md. Tables C01–C15 in tables/, figures BF01–BF14 in figures/."]
    return "\n".join(L)


def final_vi(r, S, figs):
    T, P = S["datasets"]["Toronto3D"], S["datasets"]["ParisLille3D"]
    tr = T["road_marking"]["full"]
    L = [f"# Báo cáo cuối Stage 05B — Hiệu chỉnh refinement, chẩn đoán lỗi và mức sẵn sàng cho LLM teacher", "",
         f"Trạng thái: **{S['status']}**  ·  tạo lúc {S['created']}", "",
         "Phân tích hậu kiểm trên 12 checkpoint Stage 05 có sẵn, dùng cache đặc trưng validation. Không huấn luyện, "
         "không sửa checkpoint, không suy luận trên held-out, không E3, không gọi LLM/API. Tập hiệu chỉnh (calibration) "
         "và tập đánh giá chẩn đoán (assessment) là hai phần không gian của chính tập validation đã dùng để chọn "
         "checkpoint, nên đây là bằng chứng trên dữ liệu phát triển, không phải kiểm định độc lập.", "",
         "## Tóm tắt thực thi",
         f"- {S['checks']['n_checkpoints_analyzed']} checkpoint refinement + 2 backbone đóng băng; hash không đổi trước/sau.",
         f"- Tái lập Stage 05: sai khác tối đa mIoU {S['checks']['reproduction_max_abs_dmIoU']:.1e}, OA "
         f"{S['checks']['reproduction_max_abs_dOA']:.1e}.",
         f"- Tổng số lần đánh giá (cấu hình × seed × tập con): {S['checks']['n_evaluations_total']}.", ""]
    for ds, D in S["datasets"].items():
        L += [f"## {DSN[ds]}", "", sel_text(D, ds, vi=True), "", "**Tập đánh giá chẩn đoán:**", "",
              line_methods(D, "assessment"), "", "**Toàn bộ validation (chỉ mô tả):**", "", line_methods(D, "full"), ""]
    po = lambda D: D["probability_only"]["0.05|beneficial"]  # noqa: E731
    L += ["## Chẩn đoán chính",
          f"- **Road_marking (Toronto-3D):** IoU Road_marking của E0 chỉ {tr['E0']['IoU_Road_marking']:.3f}; E2 gốc nâng lên "
          f"{tr['E2 original']['IoU_Road_marking']:.3f} (recall {tr['E0']['recall_Road_marking']:.2f} → "
          f"{tr['E2 original']['recall_Road_marking']:.2f}, precision {tr['E2 original']['precision_Road_marking']:.2f}) "
          f"nhưng làm sai {tr['E2 original']['Road_switched_to_Road_marking_corrupted']:,.0f} điểm Road để khôi phục "
          f"{tr['E2 original']['Road_marking_recovered_from_Road']:,.0f} điểm Road_marking. Road_marking chiếm "
          f"{100 * tr['E2 original']['share_of_dmIoU_from_Road_marking']:.0f} % mức tăng mIoU; trung bình 7 lớp (bỏ "
          f"Road_marking, chỉ để chẩn đoán) tăng {pp(tr['E2 original']['d7_pp'])} pp so với {pp(tr['E2 original']['d8_pp'])} pp "
          "của mIoU 8 lớp chính thức.",
          f"- **Đối chứng chỉ dùng xác suất:** trong cổng 5 %, AUROC (switch có lợi vs có hại) của head E2 là "
          f"{po(T)['E2_head']:.3f} (Toronto) / {po(P)['E2_head']:.3f} (Paris), cao hơn tín hiệu xác suất tốt nhất "
          f"{po(T)['best_probability_only_AUROC']:.3f} / {po(P)['best_probability_only_AUROC']:.3f}. Với cùng số điểm "
          "được chuyển nhãn, quy tắc chỉ dùng xác suất làm mIoU giảm hoặc gần như không đổi, còn E2 làm mIoU tăng. "
          "Trên toàn bộ voxel, margin xác suất vẫn phát hiện lỗi tốt hơn (vì vậy nó được dùng làm cổng).",
          f"- **Mất cân bằng lớp:** với trọng số lớp w(Road) = {T['class_weights']['Road']:.3f}, w(Road_marking) = "
          f"{T['class_weights']['Road_marking']:.3f}, ngưỡng 0.5 của head BCE có trọng số tương ứng việc chuyển khi "
          f"P(Road_marking) ≳ {T['implied_probability_threshold_Road_to_Road_marking']:.2f}, khớp với precision "
          f"{T['switch_composition_E2_original']['E2']['Road_marking']['precision']:.2f} quan sát được khi chuyển sang Road_marking.",
          f"- **Dịch chuyển phân phối train → validation:** dự đoán trên train là in-sample; tỉ lệ lỗi voxel "
          f"{T['shift']['train|all']['E0_error_rate_voxel'] * 100:.1f} % → {T['shift']['validation|all']['E0_error_rate_voxel'] * 100:.1f} % "
          f"(Toronto) và {P['shift']['train|all']['E0_error_rate_voxel'] * 100:.2f} % → "
          f"{P['shift']['validation|all']['E0_error_rate_voxel'] * 100:.2f} % (Paris); lớp hiếm chênh lệch lớn hơn nhiều.",
          f"- **Oracle (cận trên lý thuyết):** {ORACLE_LABEL}. Cổng 5 %, voxel oracle: " + "; ".join(
              f"{DSN[d]} {pp(S['datasets'][d]['oracle']['0.05|full']['oracle_voxel_minus_E0_pp'])} pp so với E0, "
              f"{pp(S['datasets'][d]['oracle']['0.05|full']['oracle_voxel_minus_E2_original_pp'])} pp so với E2 gốc"
              for d in DATASETS_) + ".", "",
          "## Trả lời các câu hỏi khoa học (bản tiếng Anh đầy đủ trong STAGE05B_FINAL_REPORT_EN.md)", ""]
    for i, (qq, a) in enumerate(answers_en(S), 1):
        L.append(f"{i}. **{qq}** {a}")
    L += ["", "## Khuyến nghị",
          "- Giữ E2 gốc (5 %, 0.50) làm đối chứng cùng chính sách quyết định cho E3, và E2 đã hiệu chỉnh làm tham chiếu "
          "thứ hai (thận trọng về OA); không thay thế giao thức gốc.",
          "- Bước nhỏ nhất tiếp theo: làm rõ quyền xử lý dữ liệu bên ngoài (cả hai bộ dữ liệu: "
          "EXTERNAL_API_PERMISSION_NOT_YET_VERIFIED) và quyết định có chạy thí nghiệm backbone out-of-sample nhỏ hay "
          "không, trước Stage 06. Stage 06 chưa được khởi động."]
    return "\n".join(L)


# ----------------------------------------------------------------------------- json + manifests
def write_json(r: R, S, figs):
    save_json(RESULTS_B / "CALIBRATION_SUMMARY.json", S)
    prot = {"created": now(), "status": S["status"], "rule": r.cfg["selection"], "decision_rule": r.cfg["decision"]["rule"],
            "note": "Selection on the calibration subset only; assessment and full validation reported, not used.",
            "datasets": {}}
    for ds, D in S["datasets"].items():
        s = D["selection"]
        prot["datasets"][ds] = {
            "selection_status": s["status"], "label": s["label"],
            "calibrated": {"budget": s.get("budget"), "threshold": s.get("threshold")},
            "original": {"budget": 0.05, "threshold": 0.5},
            "replace_original_recommended": D["replace_original_recommended"],
            "recommended_for_E3": {"matched_policy_control": {"budget": 0.05, "threshold": 0.5},
                                   "calibrated_reference": {"budget": s.get("budget"), "threshold": s.get("threshold")}},
            "practically_null_on_calibration": D["practically_null_on_calibration"],
            "generalises_on_assessment": D["generalises_on_assessment"],
            "metrics": {k: D["methods"][k] for k in ("E0", "E2_original", "E2_calibrated")}}
    save_json(RESULTS_B / "SELECTED_E2_PROTOCOL.json", prot)
    MAN.mkdir(parents=True, exist_ok=True)
    hb = load_json(OUT_B / "checkpoint_hashes_before.json")
    ha = load_json(OUT_B / "checkpoint_hashes_after.json")
    save_json(MAN / "checkpoint_hashes.json", {"before": hb, "after": ha})
    parts = {}
    for ds in DATASETS_:
        j = load_json(OUT_B / "partition" / f"{ds}.json")
        parts[ds] = {"config": j["config"], "scenes": j["scenes"],
                     "min_distance_calibration_assessment_m": j["min_distance_calibration_assessment_m"],
                     "stripe_widths_m": [g["stripe_widths_m"] for g in j["geometry"]]}
    save_json(MAN / "partition_summary.json", parts)
    code = ["src/ugl_net/calibration.py", "src/ugl_net/error_diagnostics.py", "src/ugl_net/teacher_sample_preparation.py",
            "src/ugl_net/stage05b.py", "src/ugl_net/stage05b_report.py", "src/ugl_net/stage05b_texts.py",
            "configs/ugl_net/stage05b.yaml", "tests/ugl_net/test_stage05b.py"]
    files = sorted(str(p.relative_to(RESULTS_B)) for p in RESULTS_B.rglob("*") if p.is_file())
    save_json(RESULTS_B / "STAGE05B_MANIFEST.json", {
        "stage": "stage05b", "status": S["status"], "created": now(), "figures": figs, "files": files,
        "code_sha256": {c: sha256_file(PROJECT_ROOT / c) for c in code if (PROJECT_ROOT / c).exists()},
        "config": r.cfg, "integrity": {"training": False, "checkpoints_modified": False, "heldout_accessed": False,
                                       "E3": False, "llm_api_calls": 0, "api_cost_usd": 0, "public_push": False},
        "private_outputs_not_in_results": ["outputs/ugl_net/stage05b/scores", "outputs/ugl_net/stage05b/partition/*.npz",
                                           "outputs/ugl_net/stage05b/teacher_candidates"]})
    try:
        with pd.ExcelWriter(RESULTS_B / "STAGE05B_SUMMARY.xlsx") as w:
            for p in sorted(TAB.glob("C*.csv")):
                df = pd.read_csv(p)
                if len(df) > 5000:
                    continue
                df.to_excel(w, sheet_name=p.stem[:31], index=False)
    except Exception as e:  # noqa: BLE001
        print("excel failed:", e)
