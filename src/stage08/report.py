"""S18 — efficiency / prior / decision tables and the data-driven Stage 08 reports (Markdown).

The interpretive final reports (STAGE08_FINAL_REPORT{,_EN}.md, SCIENTIFIC_LIMITATIONS.md,
FINAL_RESEARCH_DIRECTION_OPTIONS.md) are written after inspection of these data reports and quote them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.stage08 import aggregate as A
from src.stage08.common import (DATASETS_, DS_LABEL, LABEL, MAIN_ORDER, OUT8, R8, REFINERS, TAB8, load_json)

STATIC_DESC = {"PointNet2_MSG": ("low", "none", "n/a"), "DGCNN": ("low", "none", "n/a"), "RandLANet": ("low", "none", "n/a"),
               "KPConv": ("low", "none", "n/a"), "E0": ("low (inference protocol only)", "none", "n/a"),
               "E1": ("medium (context branch + Top-2 head)", "none", "n/a"),
               "E2": ("medium (E1 + label-free margin gate)", "none", "n/a"),
               "E3_CPAR": ("higher (E2 + pair modulator)", "none", "control (neutral prior)"),
               "E4_Rule": ("higher (E2 + pair modulator + rule prior)", "none", "control (rule prior)"),
               "E4_LG_CPAR": ("higher (E2 + pair modulator + GPT prior)", "offline prior generated once (USD 0.249); "
                              "inference offline", "see LG−Rule"),
               "E5_Dynamic": ("highest (E2 + dynamic encoder + gates)", "none", "control (neutral prior)"),
               "E6_Dynamic_Rule": ("highest (dynamic + rule prior)", "none", "control (rule prior)"),
               "E6_Dynamic_LG": ("highest (dynamic + GPT prior)", "offline prior reused from Stage 07R; inference offline",
                                 "see LG−Rule")}


def _md(name):
    p = TAB8 / f"{name}.md"
    return p.read_text(encoding="utf-8") if p.exists() else f"_(table {name} missing)_\n"


def efficiency_table(out):
    eff = load_json(R8 / "EFFICIENCY.json")
    if not eff:
        return pd.DataFrame()
    rows = []
    for ds in DATASETS_:
        e = eff["datasets"][ds]
        one = e["one_time"]
        rec = e["reconstruction"]["seconds"]
        raw = e["heldout_raw_points"]
        for m in ("PointNet2_MSG", "DGCNN", "RandLANet", "KPConv"):
            j = A.job(ds, f"BASE|{ds}|{m}|best")
            if not j:
                continue
            h = j["splits"]["heldout"]
            e2e = h["inference_seconds"] + rec
            rows.append({"dataset": ds, "method": m, "parameters_total": j["n_parameters"], "trainable_historical": j["n_parameters"],
                         "frozen_backbone_parameters": 0, "head_seconds": None, "head_seconds_sd": None,
                         "backbone_or_model_seconds": h["inference_seconds"], "context_seconds": 0.0,
                         "reconstruction_seconds": rec, "end_to_end_seconds": e2e, "raw_points_per_second": raw / e2e,
                         "forward_only_points_per_second": (h.get("latency") or {}).get("points_per_second"),
                         "peak_vram_GB": h.get("peak_gpu_GB"), "forward_passes": "1 per coverage block",
                         "prior_bank_bytes": 0, "checkpoint_MB": None})
        r2 = one["backbone_r2_cache_seconds_total"]
        pn = A.job(ds, f"BASE|{ds}|PointNet2_MSG|best")["n_parameters"]
        rows.append({"dataset": ds, "method": "E0", "parameters_total": pn, "trainable_historical": 0,
                     "frozen_backbone_parameters": pn, "head_seconds": None, "head_seconds_sd": None,
                     "backbone_or_model_seconds": r2, "context_seconds": 0.0, "reconstruction_seconds": rec,
                     "end_to_end_seconds": r2 + rec, "raw_points_per_second": raw / (r2 + rec),
                     "forward_only_points_per_second": None, "peak_vram_GB": one["backbone_r2_peak_gpu_GB"],
                     "forward_passes": "8 per block (R=2 x 4 subsets)", "prior_bank_bytes": 0, "checkpoint_MB": None})
        for h in e["heads"]:
            e2e = r2 + one["context_cache_seconds"] + h["head_seconds_mean"] + rec
            rows.append({"dataset": ds, "method": h["method"], "parameters_total": pn + h["parameters_total"],
                         "trainable_historical": h["parameters_total"], "frozen_backbone_parameters": pn,
                         "head_seconds": h["head_seconds_mean"], "head_seconds_sd": h["head_seconds_std"],
                         "backbone_or_model_seconds": r2, "context_seconds": one["context_cache_seconds"],
                         "reconstruction_seconds": rec, "end_to_end_seconds": e2e, "raw_points_per_second": raw / e2e,
                         "forward_only_points_per_second": None, "peak_vram_GB": max(h["peak_vram_GB_incl_resident_data"],
                                                                                    one["backbone_r2_peak_gpu_GB"] or 0),
                         "forward_passes": "8 per block (backbone) + 1 head pass per voxel",
                         "prior_bank_bytes": h["prior_buffer_bytes"], "checkpoint_MB": h["checkpoint_file_bytes"] / 2 ** 20})
    return pd.DataFrame(rows)


def prior_table():
    rows = []
    for ds in DATASETS_:
        d = load_json(OUT8 / ds / "diagnostics" / "semantic_prior_diagnostics.json")
        if not d:
            continue
        for r in d["results"]:
            h = r["splits"]["heldout"]
            v = r["splits"]["validation"]
            row = {"dataset": ds, "method": r["experiment"], "seed": r["seed"], "family": r["family"],
                   "heldout_learned_abs": h["learned_term_abs_mean"], "heldout_semantic_abs": h["semantic_term_abs_mean"],
                   "heldout_logw_abs": h["log_w_abs_mean"], "heldout_within_pair_logw_std": h["within_pair_logw_std_mean"],
                   "val_learned_abs": v["learned_term_abs_mean"], "val_semantic_abs": v["semantic_term_abs_mean"],
                   "gate_mean": h.get("gate_overall_mean"), "gate_frac_gt_0.9": h.get("gate_frac_gt_0_9"),
                   "gate_frac_lt_0.1": h.get("gate_frac_lt_0_1")}
            for g, w in h["effective_weight_mean"].items():
                row[f"w_{g}"] = w
            iv = r.get("intervention_prior_zeroed_heldout")
            if iv:
                row["zeroed_prior_dmIoU_pp"] = iv["delta_mIoU_pp_zeroed_minus_canonical"]
                row["zeroed_prior_dOA_pp"] = iv["delta_OA_pp_zeroed_minus_canonical"]
            rows.append(row)
    return pd.DataFrame(rows)


def decision_table(out, eff):
    cv = out["cv"]
    vb = cv[cv.grp_validation_best & ~cv.diagnostic_only]
    rows, per_ds = [], []
    t22 = out["T"]["T22_switches"]
    comps = {(c["dataset"], c["A"], c["B"]): c for c in out["comparisons"]}
    for m in MAIN_ORDER:
        r = {"method": m}
        sds, gaps, rare = [], [], []
        for ds in DATASETS_:
            g = vb[(vb.dataset == ds) & (vb.method == m)]
            if g.empty:
                continue
            r[f"{ds}_mIoU"] = g.mIoU.mean()
            r[f"{ds}_OA"] = g.OA.mean()
            if len(g) > 1:
                sds.append(g.mIoU.std(ddof=1))
            gaps.append(g.gap_mIoU_pp.mean())
            sup = out["refs"][ds]["splits"]["heldout"]["class_support_raw"]
            rc = sorted([k for k, v in sup.items() if v > 0], key=lambda k: sup[k])[:3]
            rare.append(np.mean([g[f"IoU__{c}"].mean() for c in rc]))
            r[f"{ds}_rare3_classes"] = ", ".join(rc)
            h = t22[(t22.dataset == ds) & (t22.method == m) & (t22.op == ("all" if m == "E1" else "P"))]
            r[f"{ds}_harmful_raw"] = h.harmful_raw.iloc[0] if not h.empty else 0.0
            r[f"{ds}_net_raw"] = h.net_corrected_raw.iloc[0] if not h.empty else 0.0
            e = eff[(eff.dataset == ds) & (eff.method == m)] if not eff.empty else eff
            e2e = float(e.end_to_end_seconds.iloc[0]) if len(e) else np.nan
            per_ds.append({"dataset": ds, "method": m, "mIoU": g.mIoU.mean(), "OA": g.OA.mean(), "end_to_end_seconds": e2e})
        r["seed_sd_mIoU_pp_mean"] = 100 * float(np.mean(sds)) if sds else None
        r["val_minus_heldout_gap_pp_mean"] = float(np.mean(gaps))
        r["rare3_mean_IoU"] = float(np.mean(rare))
        e = eff[eff.method == m] if not eff.empty else eff
        r["extra_params_vs_backbone"] = int(e.trainable_historical.iloc[0]) if len(e) and m in REFINERS else 0
        r["head_seconds_heldout"] = float(e.head_seconds.dropna().mean()) if len(e) and e.head_seconds.notna().any() else None
        r["complexity"], r["api_dependence"], r["llm_evidence_role"] = STATIC_DESC[m]
        if m in ("E4_LG_CPAR", "E6_Dynamic_LG"):
            ru = "E4_Rule" if m == "E4_LG_CPAR" else "E6_Dynamic_Rule"
            r["LG_minus_Rule_pp"] = "; ".join(f"{ds}: {comps[(ds, m, ru)]['d_mIoU_mean_pp']:+.3f}" for ds in DATASETS_
                                              if (ds, m, ru) in comps)
        rows.append(r)
    dm = pd.DataFrame(rows)
    pd_ = pd.DataFrame(per_ds)
    pd_["pareto"] = False
    for ds in DATASETS_:   # nondominated on (mIoU up, OA up, end-to-end time down)
        d = pd_[pd_.dataset == ds]
        for i, a in d.iterrows():
            dom = ((d.mIoU >= a.mIoU) & (d.OA >= a.OA) & (d.end_to_end_seconds <= a.end_to_end_seconds) &
                   ((d.mIoU > a.mIoU) | (d.OA > a.OA) | (d.end_to_end_seconds < a.end_to_end_seconds))).any()
            pd_.loc[i, "pareto"] = not dom
    # cross-dataset nondominated on the four accuracy numbers
    acc = ["Toronto3D_mIoU", "ParisLille3D_mIoU", "Toronto3D_OA", "ParisLille3D_OA"]
    dm["nondominated_accuracy_4metrics"] = [not any(all(dm.loc[j, c] >= dm.loc[i, c] for c in acc) and
                                                    any(dm.loc[j, c] > dm.loc[i, c] for c in acc)
                                                    for j in dm.index if j != i) for i in dm.index]
    return dm, pd_


def extra_tables(out):
    T = {}
    eff = efficiency_table(out)
    if not eff.empty:
        T["T27_efficiency"] = A.write_table(eff, "T27_efficiency", "Computational efficiency on the held-out scene (seconds; "
                                            "cached refinement time is not deployment latency)", 3)
    pr = prior_table()
    if not pr.empty:
        T["T29_semantic_prior_diagnostics"] = A.write_table(pr, "T29_semantic_prior_diagnostics",
                                                            "Semantic-prior diagnostics inside the 5 % gate (validation_best)")
    dm, pd_ = decision_table(out, eff)
    out["decision"] = pd_
    T["T28_decision_matrix"] = A.write_table(dm, "T28_decision_matrix", "Final research decision matrix (held-out, "
                                             "validation_best; no aggregate score)")
    A.write_table(pd_, "T28b_pareto_per_dataset", "Per-dataset Pareto efficiency (mIoU, OA, end-to-end time)")
    return {"T": T, "efficiency": eff, "priors": pr, "decision": dm,
            "summary_extra": {"pareto_per_dataset": pd_.to_dict("records"),
                              "nondominated_accuracy": dm[dm.nondominated_accuracy_4metrics].method.tolist()}}


def _w(name, title, intro, tables):
    txt = [f"# {title}", "", intro, ""]
    for t in tables:
        txt += [_md(t), ""]
    (R8 / name).write_text("\n".join(txt), encoding="utf-8")


def write_data_reports(out, extra, summary):
    inv = load_json(R8 / "STAGE08_CHECKPOINT_INVENTORY.json")
    s = inv["summary"]
    reg = load_json(R8 / "EVALUATION_REGISTRY.json", {}).get("summary", {})
    _w("CHECKPOINT_INVENTORY_REPORT.md", "Stage 08 — checkpoint inventory",
       f"Discovered files: **{s['discovered_files']}**; eligible: **{s['eligible_files']}**; excluded: {s['excluded_files']} "
       f"({s['excluded_by_reason']}). Unique inference states: **{s['unique_states']}** "
       f"(diagnostic-only initial snapshots: {s['unique_states_diagnostic_only']}); deduplicated aliases: "
       f"{s['deduplicated_aliases']}; cross-method identical states: {len(s['cross_method_states'])}. Evaluation jobs: "
       f"{reg}. De-duplication key = dataset + architecture + sha256 of every parameter and buffer. The full per-file "
       "record (file sha256, state hash, epoch, updates, historical validation metrics, backbone / bank identity) is in "
       "STAGE08_CHECKPOINT_INVENTORY.csv/json.", ["T02_model_inventory"])
    _w("PREVIOUS_WORK_BENCHMARK.md", "Stage 08 — previous-work baselines (local re-implementations)",
       "Local re-implementations trained by this project (seed 42, XYZ only); NOT published pretrained models and NOT an "
       "official benchmark. best.pth held-out results had already been reported historically; Stage 08 reproduces them "
       "(T04) and adds last.pth (never evaluated on held-out before).", ["T04_reproduction", "T13_previous_vs_proposed"])
    _w("ALL_METHODS_COMPARISON.md", "Stage 08 — all methods, held-out",
       "Primary comparison: one validation-selected checkpoint per seed at the method's canonical operating point "
       "(E1: ungated; others: 5 % gate, 0.5). Paired differences with spatial-tile bootstrap CIs (uncertainty within ONE "
       "held-out scene, not independent replication).",
       ["T05_primary_heldout_comparison", "T16_paired_differences", "T14_static_vs_dynamic", "T15_rule_vs_gpt",
        "T24_operating_points"])
    _w("MULTI_SEED_REPORT.md", "Stage 08 — multi-seed statistics",
       "Three refinement seeds per method share one frozen backbone per dataset: SDs measure refinement-training "
       "variability only. Checkpoints of one run are never pooled as replicates.",
       ["T06_per_seed_heldout", "T07_mean_sd", "T11_T12_checkpoint_categories"])
    _w("BEST_SEED_REPORT.md", "Stage 08 — best seeds",
       "Table A is the prospective choice (best VALIDATION seed). Table B is an EXPLORATORY post-hoc maximum over held-out "
       "results and is not an unbiased estimate of prospectively selected performance.",
       ["T08_tableA_validation_selected", "T09_tableB_best_heldout_seed"])
    _w("BEST_CHECKPOINT_REPORT.md", "Stage 08 — best checkpoints (EXPLORATORY)",
       "Maxima over every eligible trained checkpoint (initial snapshots excluded). OA / F1 always belong to the same "
       "checkpoint as the ranked metric; metric-specific maxima are separate tables.",
       ["T10_tableC_best_heldout_checkpoint", "T10b_best_OA_checkpoint", "T10c_best_macroF1_checkpoint",
        "T12b_checkpoint_epoch_detail"])
    _w("GENERALIZATION_REPORT.md", "Stage 08 — validation vs held-out",
       f"Gap = validation − held-out (pp, same checkpoint, same operating point, Stage 08 recomputation). Rank "
       f"correlations: {summary.get('rank_correlation')}. Validation and held-out scenes differ in distribution, so a gap "
       "is not by itself evidence of over-fitting.", ["T17_generalization"])
    _w("PER_CLASS_REPORT.md", "Stage 08 — per-class held-out results", "Seed means of validation-selected checkpoints.",
       [f"T18_per_class_IoU_{ds}" for ds in DATASETS_] + [f"T19_per_class_PR_{ds}" for ds in DATASETS_] +
       ["T20_confusion_summary", "T21_toronto_seven_class"])
    _w("ERROR_CORRECTION_REPORT.md", "Stage 08 — beneficial and harmful switches",
       "Definitions (raw points, per switched voxel): beneficial = points labelled top-2; harmful = points labelled top-1; "
       "net = beneficial − harmful; switch precision = beneficial / labelled points in switched voxels; switch coverage = "
       "beneficial / all points recoverable by a top-2 switch. Points whose label is neither candidate are "
       "wrong-to-wrong and can never be fixed by a Top-2 decision.", ["T22_switches", "T23_candidate_pairs"])
    _w("ORACLE_ANALYSIS_REPORT.md", "Stage 08 — held-out Oracle diagnostics",
       "Ground-truth-informed DIAGNOSTICS on the frozen E0 candidates; never used by any model; not strict upper bounds "
       "of mIoU and not claimed achievable from XYZ inputs. Voxel Oracle = Stage 05B definition; raw-point Oracle cannot "
       "be implemented by one prediction per voxel.", ["T25_oracle_potential", "T26_oracle_gap"])
    _w("SEMANTIC_PRIOR_REPORT.md", "Stage 08 — semantic prior diagnostics",
       "Frozen banks only, no API. The prior-zeroed intervention is an inference-time diagnostic, not training-time causal "
       "evidence, and never replaces a canonical result.", ["T29_semantic_prior_diagnostics", "T15_rule_vs_gpt"])
    _w("COMPUTATIONAL_EFFICIENCY.md", "Stage 08 — computational efficiency",
       "Same GPU (shared RTX 3090), bf16, eval mode. End-to-end = backbone (R2 cache build or original coverage inference) "
       "+ context descriptors + refinement head + raw-point reconstruction. Cached head time alone is NOT deployment "
       "latency. All inference ran with a socket guard (no network).", ["T27_efficiency", "T28_decision_matrix"])
