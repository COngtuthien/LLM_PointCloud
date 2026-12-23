"""Stage08_Complete_Evaluation.xlsx — 26 sheets assembled ONLY from the saved Stage 08 tables / JSON artifacts
(no recomputation). Rebuilt at S18 and again at S20 (to include the final integrity verification).

Conventions written into every sheet: metric columns are fractions in [0, 1] unless the column name ends in _pp
(percentage points), _raw (raw-point counts), _seconds, _GB, _MB or _bytes. Empty cells are replaced by an explicit
"N/A: <reason>". Green cells = best value per dataset within that sheet's comparable group (sheets marked
EXPLORATORY are post-hoc maxima, never the primary result).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.stage08.common import LABEL, R8, TAB8, load_json

XLSX = R8 / "Stage08_Complete_Evaluation.xlsx"
HEAD = PatternFill("solid", fgColor="DCE6F1")
BEST = PatternFill("solid", fgColor="C6EFCE")
UNITS = ("Values are fractions in [0,1] unless the column ends in _pp (percentage points), _raw (raw points), "
         "_seconds, _GB, _MB or _bytes. Green = best per dataset within this sheet.")
POLICY = ["Checkpoint-selection policies (fixed before any Stage 08 held-out metric; FROZEN_STAGE08_PROTOCOL.json):",
          "• validation_best = best.pth chosen by VALIDATION mIoU during the historical run (PRIMARY, Track A for E2).",
          "• first50_best = best validation checkpoint within the first 50 epochs (best_upto_e050 for dynamic runs; "
          "equals validation_best for 50-epoch runs).",
          "• final = last saved checkpoint (last.pth / final_budget for CrossFit).",
          "• epoch50 = epoch-50 snapshot where saved (dynamic runs) or the final checkpoint of 50-epoch runs.",
          "• initial_untrained = epoch-0 snapshot: diagnostic only, never ranked.",
          "• Best-seed / best-checkpoint sheets (EXPLORATORY) maximise over held-out results post hoc; they are NOT "
          "unbiased estimates of prospectively selected performance.",
          "• Seed statistics: 3 refinement seeds share ONE frozen backbone per dataset (variability of the refinement "
          "head only); checkpoints of the same run are never pooled as independent replicates.",
          "• Bootstrap CIs resample 25 m tiles of ONE held-out scene per dataset: spatial uncertainty, not independent "
          "dataset replication.",
          "• L002 / Lille2 were already used for reporting historically (baselines best.pth, E0); after Stage 08 they are "
          "exposed for all methods: future confirmatory tests need an independent untouched split."]
HIGHER = ("mIoU", "OA", "mAcc", "macro_F1", "weighted_F1", "heldout_mIoU", "heldout_OA", "heldout_macro_F1",
          "mIoU_mean", "OA_mean", "net_corrected_raw", "beneficial_raw", "mIoU7", "switch_precision")
LOWER = ("harmful_raw", "end_to_end_seconds", "head_seconds")


def _csv(name):
    p = TAB8 / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def na_reason(col, row):
    c = col.lower()
    if c.endswith("_sd") or c.startswith("sd") or "_sd_" in c or c == "std":
        return "N/A: single run (n=1), SD undefined"
    if c.startswith("val_") or "validation" in c:
        return "N/A: no validation counterpart for this row"
    if any(k in c for k in ("switch", "beneficial", "harmful", "net_", "gate", "prior", "w_", "zeroed")):
        return "N/A: no refinement head / not applicable to this method"
    if "oracle" in c or "exploited" in c:
        return "N/A: denominator too small or not defined for this row"
    if "iou" in c or "precision" in c or "recall" in c or "f1" in c:
        return "N/A: class absent in ground truth and never predicted"
    if "epoch" in c or "updates" in c:
        return "N/A: not recorded in the checkpoint"
    if "seconds" in c or "vram" in c or "_gb" in c:
        return "N/A: not measured for this method (see efficiency notes)"
    return "N/A: not applicable"


def _ds_col(df):
    for c in ("dataset", "Dataset"):
        if c in df.columns:
            return c
    return None


def put(wb, title, df, note="", exploratory=False, best=True, start_note=None):
    ws = wb.create_sheet(title[:31])
    r = 1
    ws.cell(r, 1, title + ("  —  EXPLORATORY (post hoc, not primary)" if exploratory else "")).font = Font(bold=True, size=12)
    r += 1
    for line in ([note] if note else []) + [UNITS] + (start_note or []):
        ws.cell(r, 1, line).alignment = Alignment(wrap_text=False)
        r += 1
    r += 1
    if df is None or df.empty:
        ws.cell(r, 1, "N/A: the source table was not produced (see research_logs/stage08/EXECUTION_STATUS.json)")
        return ws
    df = df.copy()
    if "method" in df.columns:
        df.insert(df.columns.get_loc("method") + 1, "method_label", df["method"].map(lambda m: LABEL.get(m, m)))
    hr = r
    for j, c in enumerate(df.columns, 1):
        cell = ws.cell(hr, j, str(c))
        cell.font = Font(bold=True)
        cell.fill = HEAD
    vals = df.to_dict("records")
    for i, row in enumerate(vals):
        for j, c in enumerate(df.columns, 1):
            v = row[c]
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                v = na_reason(str(c), row)
            elif isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (np.floating, float)):
                v = float(v)
            elif isinstance(v, (np.bool_,)):
                v = bool(v)
            elif not isinstance(v, (int, str, bool)):
                v = json.dumps(v, default=str)
            cell = ws.cell(hr + 1 + i, j, v)
            if isinstance(v, float):
                cell.number_format = "0" if abs(v) >= 1000 else "0.0000"
    n = len(vals)
    ws.auto_filter.ref = f"A{hr}:{get_column_letter(len(df.columns))}{hr + n}"
    ws.freeze_panes = ws.cell(hr + 1, 1)
    for j, c in enumerate(df.columns, 1):
        w = max([len(str(c))] + [len(str(ws.cell(hr + 1 + i, j).value)) for i in range(min(n, 200))])
        ws.column_dimensions[get_column_letter(j)].width = min(max(8, w + 2), 48)
    if best:
        dsc = _ds_col(df)
        groups = df.groupby(dsc).groups if dsc else {"all": df.index}
        for col in df.columns:
            hi, lo = col in HIGHER, col in LOWER
            if not (hi or lo) or not pd.api.types.is_numeric_dtype(df[col]):
                continue
            j = list(df.columns).index(col) + 1
            for _, idx in groups.items():
                s = df.loc[idx, col].dropna()
                if s.empty:
                    continue
                tgt = s.max() if hi else s.min()
                for k in s.index[s == tgt]:
                    ws.cell(hr + 1 + list(df.index).index(k), j).fill = BEST
    return ws


def _long():
    p = TAB8 / "ALL_CHECKPOINT_RESULTS_LONG.csv"
    return pd.read_csv(p) if p.exists() else None


def _canonical(df):
    op = np.where(df.method == "E1", "all", np.where(df.kind.isin(["baseline", "r2"]), "none", "P"))
    return df[(df.op == op) | ((df.method == "E1_gated") & (df.op == "P"))]


def _cols(df):
    keep = ["checkpoint_id", "method", "dataset", "seed", "category", "epoch", "updates", "split", "op", "mIoU", "OA",
            "mAcc", "macro_F1", "macro_precision", "macro_recall", "weighted_F1", "hist_val_mIoU", "diagnostic_only"]
    return df[[c for c in keep if c in df.columns] + [c for c in df.columns if c.startswith("IoU__")]]


def write(*_unused):
    wb = Workbook()
    wb.remove(wb.active)
    s = load_json(R8 / "STAGE08_SUMMARY.json", {})
    integ = load_json(R8 / "INTEGRITY_VERIFICATION.json", {})
    proto = load_json(R8 / "FROZEN_STAGE08_PROTOCOL.sha256.json", {})
    ex = []
    for ds, ms in (s.get("main_heldout") or {}).items():
        for m, v in ms.items():
            ex.append({"dataset": ds, "method": m, "n_seeds": v["n"], "heldout_mIoU_mean": v["mIoU_mean"],
                       "heldout_mIoU_sd": v["mIoU_sd"], "heldout_OA_mean": v["OA_mean"], "heldout_OA_sd": v["OA_sd"],
                       "validation_mIoU_mean": v["val_mIoU_mean"]})
    exdf = pd.DataFrame(ex).rename(columns={"heldout_mIoU_mean": "mIoU_mean", "heldout_OA_mean": "OA_mean"})
    put(wb, "Executive Summary", exdf, "Primary result: validation-selected checkpoints, canonical operating point "
        f"(E1 ungated; other refinement heads 5 % gate, P(SWITCH) > 0.5). Protocol sha256 {proto.get('sha256')}. "
        f"Final status: {integ.get('final_status', 'pending S20')}. Stage 08 training runs 0, API spend USD 0.00.",
        start_note=POLICY)
    put(wb, "Model Inventory", _csv("T02_model_inventory"), best=False)
    inv = R8 / "STAGE08_CHECKPOINT_INVENTORY.csv"
    put(wb, "Checkpoint Inventory", pd.read_csv(inv) if inv.exists() else None, "Every discovered checkpoint file "
        "(eligible + excluded with reason); state_id = de-duplicated inference state.", best=False)
    lg = _long()
    put(wb, "All Checkpoint Results", _cols(lg) if lg is not None else None, "Every evaluated checkpoint x split x "
        "operating point (P = 5 %/0.5, S = Stage 05B secondary, b02/b10 budgets, all = ungated, none = no refinement).",
        best=False)
    put(wb, "All Seed Results", _csv("T06_per_seed_heldout"))
    for title, grp in (("Validation Best", "grp_validation_best"), ("First 50 Epochs", "grp_first50_best"),
                       ("Final Checkpoints", "grp_final")):
        d = None
        if lg is not None:
            d = _cols(_canonical(lg[(lg[grp]) & (lg.split == "heldout")]))
        put(wb, title, d, f"Held-out, canonical operating point, category {grp[4:]}.")
    put(wb, "Best Seed by mIoU", _csv("T09_tableB_best_heldout_seed"), exploratory=True)
    put(wb, "Best Checkpoint by mIoU", _csv("T10_tableC_best_heldout_checkpoint"), exploratory=True)
    put(wb, "Best OA", _csv("T10b_best_OA_checkpoint"), exploratory=True)
    put(wb, "Best Macro F1", _csv("T10c_best_macroF1_checkpoint"), exploratory=True)
    put(wb, "Mean and Std", _csv("T07_mean_sd"), "Sample SD (ddof = 1) over refinement seeds.")
    for title, ds in (("Toronto Results", "Toronto3D"), ("Paris Results", "ParisLille3D")):
        d = None
        if lg is not None:
            d = _cols(_canonical(lg[lg.grp_validation_best & (lg.split == "heldout") & (lg.dataset == ds)]))
        put(wb, title, d, f"{ds} held-out L002/Lille2, validation-selected checkpoint per seed, canonical operating "
            "point (per-class IoU columns IoU__<class>).")
    g = _csv("T17_generalization")
    g2 = _csv("T17b_generalization_all_checkpoints")
    put(wb, "Validation vs Held-Out", g if g2 is None else pd.concat([g.assign(level="method_mean"),
                                                                        g2.assign(level="checkpoint")], ignore_index=True)
        if g is not None else g2, "gap_*_pp = validation − held-out (percentage points).", best=False)
    for title, ds in (("Toronto Per-Class", "Toronto3D"), ("Paris Per-Class", "ParisLille3D")):
        a, b = _csv(f"T18_per_class_IoU_{ds}"), _csv(f"T19_per_class_PR_{ds}")
        d = None if a is None else (a.assign(table="IoU") if b is None else
                                    pd.concat([a.assign(table="IoU"), b.assign(table="precision/recall")], ignore_index=True))
        put(wb, title, d, "Seed means of validation-selected checkpoints.", best=False)
    sw = _csv("T22_switches")
    put(wb, "Beneficial Switches", sw.sort_values(["dataset", "beneficial_raw"], ascending=[True, False])
        if sw is not None else None, "Raw points relabelled from a wrong top-1 to the correct top-2.")
    put(wb, "Harmful Switches", sw.sort_values(["dataset", "harmful_raw"], ascending=[True, False])
        if sw is not None else None, "Raw points relabelled from a correct top-1 to a wrong top-2.")
    put(wb, "Class Pair Analysis", pd.concat([x for x in (_csv("T23_candidate_pairs"), _csv("T20_confusion_summary"))
                                              if x is not None], ignore_index=True)
        if _csv("T23_candidate_pairs") is not None else None, best=False)
    o1, o2 = _csv("T25_oracle_potential"), _csv("T26_oracle_gap")
    put(wb, "Oracle Results", None if o1 is None else pd.concat([o1.assign(table="potential"),
                                                                 (o2 if o2 is not None else pd.DataFrame()).assign(table="gap")],
                                                                ignore_index=True),
        "Ground-truth-informed diagnostics; NOT models; not achievable bounds.", best=False)
    put(wb, "Efficiency", _csv("T27_efficiency"), "Same shared RTX 3090, bf16, eval mode; cached head time is not "
        "deployment latency.")
    put(wb, "Prior Diagnostics", _csv("T29_semantic_prior_diagnostics"), "5 % gate population; zeroed-prior "
        "intervention is an inference-time diagnostic only.", best=False)
    fc = _csv("T28_decision_matrix")
    pdiff = _csv("T16_paired_differences")
    put(wb, "Final Comparison", None if fc is None else pd.concat([fc.assign(table="decision_matrix"),
                                                                   (pdiff if pdiff is not None else pd.DataFrame())
                                                                   .assign(table="paired_differences_pp")],
                                                                  ignore_index=True),
        "No weighted aggregate score; paired differences = A − B (pp) with 25 m tile bootstrap CI.", best=False)
    rows = []
    if integ:
        i = integ["integrity"]
        rows = [{"check": "historical files compared", "value": i["before_files"]},
                {"check": "changed historical files", "value": len(i["changed"])},
                {"check": "missing historical files after Stage 08", "value": len(i["missing_after"])},
                {"check": "integrity unchanged", "value": i["unchanged"]},
                {"check": "API ledger sha256 before", "value": integ["ledger_sha256_before"]},
                {"check": "API ledger sha256 after", "value": integ["ledger_sha256_after"]},
                {"check": "ledger unchanged", "value": integ["ledger_unchanged"]},
                {"check": "Stage 08 API spend (USD)", "value": integ["api_spend_usd_stage08"]},
                {"check": "Stage 08 training runs", "value": integ["training_runs_stage08"]},
                {"check": "protocol sha256", "value": integ["protocol_sha256"]},
                {"check": "final status", "value": integ["final_status"]}]
        rows += [{"check": f"jobs: {k}", "value": v} for k, v in integ.get("jobs", {}).items()]
    put(wb, "Evaluation Integrity", pd.DataFrame(rows) if rows else None,
        "Hashes of checkpoints, banks, teacher artifacts, protocols, metrics, splits; raw data by size+mtime.", best=False)
    assert len(wb.sheetnames) == 26, wb.sheetnames
    wb.save(XLSX)
    return XLSX
