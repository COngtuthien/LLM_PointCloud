"""Stage 10 reporting (CPU, server side, read-only on every historical artifact).

Integrates the Stage 10 measured results of the two modern baselines (PTv3, LitePT-S; single seed, validation-
selected best.pth) with the VERIFIED Stage 08 source data (results/stage08/tables/ALL_CHECKPOINT_RESULTS_LONG.csv)
of PointNet++ MSG, DGCNN, RandLA-Net, KPConv (single seed) and of the proposed sequence E0 -> E1 -> E2 -> LG-CPAR
(E4-LG-CPAR; 3 refinement seeds, canonical operating point). Every number is computed from those files - nothing is
typed by hand. Outputs: results/stage10/{tables,paper_ready,figures,report_data}, Stage10_Complete_Evaluation.xlsx,
outputs/stage10/qualitative_private (restricted geometry renders, server only).
"""
from __future__ import annotations

import json
import shutil
import sys
from collections import OrderedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.stage10.common import (DS_LABEL, OUT8, OUT9, OUT10, PROJECT_ROOT, R8, R9, R10, RUNS, class_names,  # noqa: E402
                                load_json, now, rel, save_json, sha256_file)

DSS = ["Toronto3D", "ParisLille3D"]
TAB = R10 / "tables"
PAP = R10 / "paper_ready"
FIG = R10 / "figures"
RD = R10 / "report_data"
QUAL = OUT10 / "qualitative_private"
HIST_BASE = ["PointNet2_MSG", "DGCNN", "RandLANet", "KPConv"]
NEW = ["PTv3", "LitePT"]
SEVEN = HIST_BASE + NEW + ["E4_LG_CPAR"]
ABL = ["E0", "E1", "E2", "E4_LG_CPAR"]
CANON_OP = {"E1": "all", "E2": "P", "E4_LG_CPAR": "P"}
LABEL = {"PointNet2_MSG": "PointNet++ MSG", "DGCNN": "DGCNN", "RandLANet": "RandLA-Net", "KPConv": "KPConv",
         "PTv3": "Point Transformer V3", "LitePT": "LitePT", "E4_LG_CPAR": "LG-CPAR (Proposed)",
         "E0": "E0 Structural Baseline", "E1": "E1 Context-Aware Feature Fusion",
         "E2": "E2 Uncertainty-Guided Selective Refinement"}
SHORT = {"PointNet2_MSG": "PointNet++ MSG", "DGCNN": "DGCNN", "RandLANet": "RandLA-Net", "KPConv": "KPConv",
         "PTv3": "PTv3", "LitePT": "LitePT", "E4_LG_CPAR": "LG-CPAR", "E0": "E0", "E1": "E1", "E2": "E2"}
YEAR = {"PointNet2_MSG": "2017", "DGCNN": "2019", "RandLANet": "2020", "KPConv": "2019", "PTv3": "2024",
        "LitePT": "2026", "E4_LG_CPAR": "2026 (ours)"}
VENUE = {"PointNet2_MSG": "NeurIPS 2017", "DGCNN": "ACM TOG 2019", "RandLANet": "CVPR 2020", "KPConv": "ICCV 2019",
         "PTv3": "CVPR 2024", "LitePT": "CVPR 2026", "E4_LG_CPAR": "this work"}
LLM = {m: "No" for m in HIST_BASE + NEW}
LLM["E4_LG_CPAR"] = "Yes (offline; frozen LLM-generated class-pair prior, no LLM call at inference)"
FAMILY = {**{m: "historical" for m in HIST_BASE}, **{m: "modern" for m in NEW}, "E4_LG_CPAR": "proposed",
          "E0": "historical"}
# reference palette slots 1-3 (validated all-pairs, light mode): blue / orange / aqua
FCOL = {"historical": "#257de0", "modern": "#00b894", "proposed": "#f47230"}
MARK = {"PointNet2_MSG": "o", "DGCNN": "s", "RandLANet": "^", "KPConv": "D", "PTv3": "P", "LitePT": "X",
        "E4_LG_CPAR": "*", "E0": "v"}
POS, NEG, NEUTRAL = "#2370cd", "#ec4647", "#9c9c9c"
TEXT, TEXT2 = "#191919", "#666666"
RUNMAP = {(m, d): r for _, r, m, d in RUNS}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8a8a",
                         "axes.linewidth": 0.6, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.labelcolor": TEXT,
                         "text.color": TEXT, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "svg.fonttype": "none",
                         "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.04})


def savefig(fig, name, d=FIG):
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in ("png", "pdf", "svg"):
        p = d / f"{name}.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None)
        out.append(rel(p))
    plt.close(fig)
    return out


# ------------------------------------------------------------------ tables
def fmt(v, nd=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "N/A"
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}f}"
    return str(v)


def write_table(df, name, caption, d=TAB, nd=4, bold=None, xlsx=False):
    """CSV + Markdown + LaTeX (+ XLSX). `bold`: set of (row_index, column) cells to emphasise (best values)."""
    d.mkdir(parents=True, exist_ok=True)
    bold = bold or set()
    df.to_csv(d / f"{name}.csv", index=False)
    cols = list(df.columns)
    md = [f"**{name}** — {caption}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, r in df.iterrows():
        md.append("| " + " | ".join((f"**{fmt(r[c], nd)}**" if (i, c) in bold else fmt(r[c], nd)) for c in cols) + " |")
    (d / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")  # noqa: E731
    tex = [r"\begin{table}[t]", r"\centering", r"\small", f"\\caption{{{esc(caption)}}}", f"\\label{{tab:{name}}}",
           r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule", " & ".join(esc(c) for c in cols) + r" \\",
           r"\midrule"]
    for i, r in df.iterrows():
        tex.append(" & ".join((f"\\textbf{{{esc(fmt(r[c], nd))}}}" if (i, c) in bold else esc(fmt(r[c], nd)))
                              for c in cols) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (d / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    if xlsx:
        from openpyxl.styles import Font
        with pd.ExcelWriter(d / f"{name}.xlsx", engine="openpyxl") as w:
            df.to_excel(w, index=False, sheet_name=name[:31])
            ws = w.sheets[name[:31]]
            for (i, c) in bold:
                ws.cell(row=i + 2, column=cols.index(c) + 1).font = Font(bold=True)
            for j, c in enumerate(cols, 1):
                ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = max(12, min(60, len(str(c)) + 4))
    return df


# ------------------------------------------------------------------ data
def load_all():
    D = {}
    cv = pd.read_csv(R8 / "tables" / "ALL_CHECKPOINT_RESULTS_LONG.csv", low_memory=False)
    for c in [c for c in cv.columns if c.startswith("grp_")] + ["diagnostic_only"]:
        cv[c] = cv[c].astype(str).str.lower() == "true"
    D["cv8"] = cv
    D["s10"] = pd.read_csv(R10 / "ALL_CHECKPOINT_RESULTS_LONG.csv")
    D["inv"] = load_json(OUT10 / "INVENTORY.json")
    D["jobs"] = {j["job_id"]: load_json(OUT10 / j["dataset"] / "metrics" / (j["job_id"].replace("|", "__") + ".json"))
                 for j in D["inv"]["jobs"]}
    D["eff8"] = pd.read_csv(R8 / "tables" / "T27_efficiency.csv")
    D["t05"] = pd.read_csv(R8 / "tables" / "T05_primary_heldout_comparison.csv", dtype=str)
    return D


def hist_rows(D, ds, m, split="heldout"):
    """Validation-selected canonical rows of a historical method in the Stage 08 long table."""
    cv = D["cv8"]
    op = CANON_OP.get(m, "none")
    g = cv[(cv.dataset == ds) & (cv.method == m) & (cv.split == split) & (cv.op == op) & cv.grp_validation_best
           & ~cv.diagnostic_only]
    if g.empty:
        raise RuntimeError(f"no Stage 08 rows for {ds} {m} {split}")
    return g.sort_values("seed")


def new_row(D, ds, m, split="heldout"):
    s = D["s10"]
    g = s[(s.dataset == ds) & (s.model == m) & (s.split == split) & (s.track == "A")]
    if len(g) != 1:
        raise RuntimeError(f"expected one canonical Stage 10 row for {ds} {m} {split}, got {len(g)}")
    return g


def method_stats(D, ds, m, split="heldout"):
    g = new_row(D, ds, m, split) if m in NEW else hist_rows(D, ds, m, split)
    names = class_names(ds)
    out = {"n": len(g), "seeds": [int(x) for x in g.seed]}
    for k in ("mIoU", "OA", "mAcc", "macro_F1"):
        x = g[k].astype(float).values
        out[k] = float(x.mean())
        out[k + "_sd"] = float(x.std(ddof=1)) if len(x) > 1 else None
        out[k + "_values"] = [float(v) for v in x]
    out["IoU"] = {n: float(g[f"IoU__{n}"].astype(float).mean()) for n in names}
    out["IoU_sd"] = {n: (float(g[f"IoU__{n}"].astype(float).std(ddof=1)) if len(g) > 1 else None) for n in names}
    rc = "acc__" if m in NEW else "recall__"
    out["acc"] = {n: float(g[f"{rc}{n}"].astype(float).mean()) for n in names}
    out["job_ids"] = list(g.job_id)
    return out


def check_against_t05(D, S):
    """Verify recomputed historical values against the published Stage 08 T05 table (2-decimal strings)."""
    t = D["t05"].set_index("method")
    lab8 = {"PointNet2_MSG": "PointNet++ MSG", "DGCNN": "DGCNN", "RandLANet": "RandLA-Net", "KPConv": "KPConv",
            "E0": "E0 (PointNet++ R2)", "E1": "E1", "E2": "E2", "E4_LG_CPAR": "E4-LG-CPAR"}
    res = []
    for ds in DSS:
        for m, l in lab8.items():
            for k in ("mIoU", "OA"):
                cell = t.loc[l, f"{ds} {k}"]
                pub = float(cell.split("±")[0])
                mine = round(100 * S[ds][m][k], 2)
                res.append({"dataset": ds, "method": m, "metric": k, "stage08_T05": cell, "recomputed_pct": mine,
                            "match": abs(pub - mine) < 0.006})
    bad = [r for r in res if not r["match"]]
    if bad:
        raise RuntimeError(f"recomputed historical values disagree with Stage 08 T05: {bad}")
    return res


# ------------------------------------------------------------------ bootstrap (25 m tiles, Stage 08 procedure)
def tiles_of(D, ds, m):
    from src.stage08.evaluate import tiles_path
    if m in NEW:
        jid = new_row(D, ds, m).job_id.iloc[0]
        z = np.load(OUT10 / ds / "metrics" / (jid.replace("|", "__") + "_tiles_heldout.npz"))
        return np.stack([z["none"]])
    op = CANON_OP.get(m, "none")
    out = []
    for jid in hist_rows(D, ds, m).job_id:
        z = np.load(tiles_path(ds, jid))
        out.append(z[op] if op in z.files else z["none"])
    return np.stack(out)


BOOT = [("PTv3", "E4_LG_CPAR"), ("LitePT", "E4_LG_CPAR"), ("LitePT", "PTv3"), ("PTv3", "PointNet2_MSG"),
        ("LitePT", "PointNet2_MSG"), ("PTv3", "E0"), ("LitePT", "E0"), ("E4_LG_CPAR", "E0"),
        ("PTv3", "DGCNN"), ("LitePT", "DGCNN"), ("PTv3", "RandLANet"), ("LitePT", "RandLANet")]


def bootstraps(D):
    from src.stage08.aggregate import bootstrap_diff
    rows = []
    for ds in DSS:
        for a, b in BOOT:
            TA, TB = tiles_of(D, ds, a), tiles_of(D, ds, b)
            if TA.shape[1:] != TB.shape[1:]:
                raise RuntimeError(f"tile layout differs {ds} {a} {b}: {TA.shape} {TB.shape}")
            r = bootstrap_diff(TA, TB)
            rows.append({"dataset": ds, "A": SHORT[a], "B": SHORT[b], "seeds_A": TA.shape[0], "seeds_B": TB.shape[0],
                         "d_mIoU_pp": r["diff_mIoU_pp"], "ci95_mIoU_pp": f"[{r['ci95_mIoU_pp'][0]:+.3f}, "
                                                                          f"{r['ci95_mIoU_pp'][1]:+.3f}]",
                         "d_OA_pp": r["diff_OA_pp"], "ci95_OA_pp": f"[{r['ci95_OA_pp'][0]:+.3f}, {r['ci95_OA_pp'][1]:+.3f}]",
                         "P(boot d_mIoU <= 0)": r["p_le_0_mIoU"], "tiles": r["tiles"], "bootstrap_B": r["B"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ build everything
def build(D):
    style()
    S = {ds: {m: method_stats(D, ds, m) for m in SEVEN + ["E0", "E1", "E2"]} for ds in DSS}
    SV = {ds: {m: method_stats(D, ds, m, "validation") for m in SEVEN + ["E0", "E1", "E2"]} for ds in DSS}
    t05chk = check_against_t05(D, S)
    out = {"S": S, "SV": SV, "t05_check": t05chk, "tables": {}, "figures": {}}

    # -------- Table I (paper)
    rows = []
    for m in SEVEN:
        r = OrderedDict(Method=LABEL[m], Year=YEAR[m], Venue=VENUE[m], **{"LLM usage": LLM[m]})
        for ds in DSS:
            s = S[ds][m]
            for k in ("mIoU", "OA"):
                v = f"{100 * s[k]:.2f}"
                if s[k + "_sd"] is not None:
                    v += f" ± {100 * s[k + '_sd']:.2f}"
                r[f"{DS_LABEL[ds]} {k} (%)"] = v
        r["Seeds"] = "3 (refinement seeds 42/123/2027; mean ± SD)" if m == "E4_LG_CPAR" else "1 (seed 42)"
        r["Source"] = ("Stage 10 (this stage; approximate reimplementation, validation-selected best.pth)" if m in NEW
                       else "Stage 08 (verified source table, validation-selected)")
        rows.append(r)
    t1 = pd.DataFrame(rows)
    bold = set()
    best_cells = {}
    for ds in DSS:
        for k in ("mIoU", "OA"):
            vals = {m: S[ds][m][k] for m in SEVEN}
            bm = max(vals, key=vals.get)
            best_cells[f"{ds}|{k}"] = SHORT[bm]
            bold.add((SEVEN.index(bm), f"{DS_LABEL[ds]} {k} (%)"))
    write_table(t1, "Table_I_Comparison_with_Previous_Work", "Comparison with previous work on the held-out scenes "
                "(Toronto-3D L002, Paris-Lille-3D Lille2); raw-point metrics in %, validation-selected checkpoints. "
                "Previous-work baselines: single seed; LG-CPAR: mean ± SD over 3 refinement seeds; PTv3 / LitePT are "
                "our approximate reimplementations under the shared XYZ-only protocol, not the authors' official "
                "results. Bold = best value per column.", d=PAP, bold=bold, xlsx=True)
    t1n = t1.copy()
    for ds in DSS:
        for k in ("mIoU", "OA"):
            t1n[f"{DS_LABEL[ds]} {k} best"] = [SHORT[m] == best_cells[f"{ds}|{k}"] for m in SEVEN]
    t1n.to_csv(PAP / "Table_I_Comparison_with_Previous_Work_with_best_flags.csv", index=False)
    out["best_cells"] = best_cells

    # -------- per-class IoU (seven methods + E0 reference), per-class accuracy of the new baselines
    for ds in DSS:
        names = class_names(ds)
        rows, bold = [], set()
        ms = SEVEN + ["E0"]
        for m in ms:
            r = OrderedDict(method=LABEL[m] + (" [reference]" if m == "E0" else ""), seeds=S[ds][m]["n"])
            r.update({n: 100 * S[ds][m]["IoU"][n] for n in names})
            r["mIoU"] = 100 * S[ds][m]["mIoU"]
            rows.append(r)
        df = pd.DataFrame(rows)
        for c in names + ["mIoU"]:
            bold.add((int(df[c].iloc[:7].astype(float).idxmax()), c))
        supp = {n: float(new_row(D, ds, "PTv3")[f"support__{n}"].iloc[0]) for n in names}
        df.loc[len(df)] = {"method": "support (labelled raw points)", "seeds": None, **supp, "mIoU": None}
        write_table(df, f"T10_01_per_class_IoU_{ds}", f"{DS_LABEL[ds]} held-out per-class IoU (%), validation-selected"
                    " checkpoints (LG-CPAR / E0-sequence: seed mean); bold = best of the seven methods", nd=2,
                    bold=bold, xlsx=True)
        write_table(df, f"Table_S_per_class_IoU_{ds}", f"{DS_LABEL[ds]} held-out per-class IoU (%)", d=PAP, nd=2,
                    bold=bold, xlsx=True)
        acc = pd.DataFrame([OrderedDict(method=LABEL[m], **{n: 100 * S[ds][m]["acc"][n] for n in names},
                                        mAcc=100 * S[ds][m]["mAcc"], OA=100 * S[ds][m]["OA"]) for m in SEVEN])
        write_table(acc, f"T10_02_per_class_accuracy_{ds}", f"{DS_LABEL[ds]} held-out per-class accuracy (recall, %), "
                    "mAcc and OA", nd=2, xlsx=True)

    # -------- efficiency + parameters
    eff8 = D["eff8"]
    erows = []
    for ds in DSS:
        for m in SEVEN + ["E0"]:
            if m in NEW:
                j = D["jobs"][new_row(D, ds, m).job_id.iloc[0]]
                h = j["splits"]["heldout"]
                inv = [x for x in D["inv"]["jobs"] if x["job_id"] == j["job_id"]][0]
                run = RUNMAP[(m, ds)]
                trs = [r for r in D["inv"]["runs"] if r["run_name"] == run][0]
                erows.append(OrderedDict(
                    dataset=ds, method=SHORT[m], parameters_total=j["n_parameters_total"],
                    trainable_parameters=j["n_parameters_trainable_in_training"],
                    weights_fp32_MB=j["n_parameters_total"] * 4 / 2 ** 20,
                    checkpoint_file_MB=inv["checkpoint_bytes"] / 2 ** 20,
                    heldout_inference_seconds_end_to_end=h["inference_seconds"],
                    forward_only_points_per_second=h["latency"]["points_per_second"],
                    forward_ms_per_batch=h["latency"]["ms_per_batch_mean"],
                    peak_gpu_GB_inference=h["peak_gpu_GB"], inference_precision="fp16 autocast",
                    training_hours=trs["train_hours"], training_epochs=trs["epochs_trained"],
                    training_peak_gpu_GB=trs["peak_gpu_GB"], FLOPs="N/A — not measured (no reliable comparable "
                                                                    "counter for sparse / serialized attention)",
                    source="Stage 10 job " + j["job_id"]))
            else:
                key = "E4_LG_CPAR" if m == "E4_LG_CPAR" else m
                e = eff8[(eff8.dataset == ds) & (eff8.method == key)].iloc[0]
                trh, ep, ck = None, None, None
                if m in HIST_BASE:
                    h_ = pd.read_csv(PROJECT_ROOT / "outputs/previous_work" / ds / m / "training_history.csv")
                    trh, ep = float(h_.epoch_seconds.sum() / 3600), int(h_.epoch.max())
                    ck = (PROJECT_ROOT / "outputs/previous_work" / ds / m / "checkpoints/best.pth").stat().st_size / 2 ** 20
                elif m == "E4_LG_CPAR":
                    ck = float(e.checkpoint_MB) if pd.notna(e.checkpoint_MB) else None
                erows.append(OrderedDict(
                    dataset=ds, method=SHORT[m], parameters_total=int(e.parameters_total),
                    trainable_parameters=int(e.trainable_historical),
                    weights_fp32_MB=int(e.parameters_total) * 4 / 2 ** 20, checkpoint_file_MB=ck,
                    heldout_inference_seconds_end_to_end=float(e.end_to_end_seconds),
                    forward_only_points_per_second=(float(e.forward_only_points_per_second)
                                                    if pd.notna(e.forward_only_points_per_second) else None),
                    forward_ms_per_batch=None, peak_gpu_GB_inference=float(e.peak_vram_GB),
                    inference_precision="bf16 autocast", training_hours=trh, training_epochs=ep,
                    training_peak_gpu_GB=None, FLOPs="N/A — not measured",
                    source="Stage 08 T27_efficiency" + (" (backbone R2 8 passes + context + head; cached-feature "
                                                        "pipeline)" if m in ("E4_LG_CPAR", "E0") else "")))
    eff = pd.DataFrame(erows)
    for m in HIST_BASE:   # forward ms per batch of the historical baselines from the Stage 08 BASE jobs
        for ds in DSS:
            j = load_json(OUT8 / ds / "metrics" / f"BASE__{ds}__{m}__best.json")
            eff.loc[(eff.dataset == ds) & (eff.method == SHORT[m]), "forward_ms_per_batch"] = \
                j["splits"]["heldout"]["latency"]["ms_per_batch_mean"]
    write_table(eff, "T10_03_computational_efficiency", "Computational efficiency on the held-out scene (shared RTX "
                "3090; end-to-end = coverage inference wall time incl. data pipeline; forward-only = GPU forward of "
                "30 timed batches). Different precisions (fp16 vs bf16) and batch geometries: indicative, not a "
                "controlled benchmark. FLOPs not measured.", nd=3, xlsx=True)
    par = eff[eff.dataset == "Toronto3D"][["method", "parameters_total", "trainable_parameters", "weights_fp32_MB",
                                           "checkpoint_file_MB"]].copy()
    par["parameters_M"] = par.parameters_total / 1e6
    write_table(par, "T10_04_parameter_counts", "Parameter counts (Toronto-3D heads; Paris-Lille-3D differs only in "
                "the C=9 output layer). Stage 09 checkpoint files include optimizer / scaler state.", nd=3, xlsx=True)
    out["eff"] = eff

    # -------- training configuration comparison
    cc = pd.read_csv(R9 / "CONFIG_COMPARISON.csv")
    trows = []
    for ds in DSS:
        for m in HIST_BASE + NEW:
            if m in NEW:
                run = [r for r in D["inv"]["runs"] if r["run_name"] == RUNMAP[(m, ds)]][0]
                trows.append(OrderedDict(dataset=ds, method=SHORT[m], epochs_trained=run["epochs_trained"],
                                         best_epoch=run["best_epoch"], stop_reason=run["stop_reason"],
                                         optimizer_updates=run["optimizer_updates"], training_hours=run["train_hours"],
                                         best_val_mIoU_sub=run["best_val_mIoU_subsampled"]))
            else:
                st = load_json(PROJECT_ROOT / "outputs/previous_work" / ds / m / "status.json", {})
                h_ = pd.read_csv(PROJECT_ROOT / "outputs/previous_work" / ds / m / "training_history.csv")
                trows.append(OrderedDict(dataset=ds, method=SHORT[m], epochs_trained=int(h_.epoch.max()),
                                         best_epoch=st.get("best_epoch"), stop_reason=st.get("stop_reason", "see "
                                         "results/tables/T04_training_configurations.csv"),
                                         optimizer_updates=int(h_.optimizer_updates.iloc[-1]),
                                         training_hours=float(h_.epoch_seconds.sum() / 3600),
                                         best_val_mIoU_sub=float(h_.val_mIoU.max())))
    tr = pd.DataFrame(trows)
    t04 = pd.read_csv(PROJECT_ROOT / "results/tables/T04_training_configurations.csv")
    for i, r in tr.iterrows():
        if r.method in ("PointNet++ MSG", "DGCNN", "RandLA-Net", "KPConv"):
            dsl = DS_LABEL[r.dataset]
            hit = t04[(t04.dataset == dsl) & (t04.model.str.startswith(r.method))]
            if len(hit):
                tr.loc[i, "stop_reason"] = hit.stop.iloc[0]
    write_table(cc, "T10_05_training_configuration_comparison", "Training configuration of the six previous-work "
                "baselines (Stage 09 CONFIG_COMPARISON; shared protocol, model-specific recipes)", xlsx=True)
    write_table(tr, "T10_06_training_summary_six_baselines", "Training summary of the six previous-work baselines "
                "(seed 42; development-validation sub-resolution mIoU)", nd=4, xlsx=True)

    # -------- canonical checkpoint table, all-checkpoint table, validation vs held-out
    s10 = D["s10"]
    can = []
    for ds in DSS:
        for m in NEW:
            h = new_row(D, ds, m).iloc[0]
            v = new_row(D, ds, m, "validation").iloc[0]
            j = D["jobs"][h.job_id]
            rep = j["validation_reproduction"]
            can.append(OrderedDict(dataset=ds, method=SHORT[m], run=RUNMAP[(m, ds)], checkpoint="best.pth",
                                   aliases=h.aliases, epoch=int(h.epoch), checkpoint_sha256=h.checkpoint_sha256[:16],
                                   val_mIoU_sub_training=h.val_mIoU_subsampled_training,
                                   val_mIoU_raw_stage10=v.mIoU, val_mIoU_raw_stage09=rep.get(
                                       "stage09_final_validation_full_mIoU"), reproduction=rep["status"],
                                   reproduction_max_abs_diff=rep["max_abs_diff"], heldout_mIoU=h.mIoU,
                                   heldout_OA=h.OA, heldout_mAcc=h.mAcc, heldout_macro_F1=h.macro_F1,
                                   heldout_voxel_mIoU=h.voxel_mIoU, raw_points_evaluated=h.raw_points_evaluated,
                                   raw_prediction_coverage=h.raw_prediction_coverage))
    write_table(pd.DataFrame(can), "T10_07_canonical_checkpoints", "Track A - canonical validation-selected "
                "checkpoints (selection frozen before held-out evaluation)", nd=4, xlsx=True)
    allc = s10[s10.split == "heldout"][["dataset", "model", "run_name", "checkpoint", "aliases", "epoch", "track",
                                        "val_mIoU_subsampled_training", "mIoU", "OA", "mAcc", "macro_F1",
                                        "is_best_heldout_checkpoint_EXPLORATORY"]].copy()
    vv = s10[s10.split == "validation"].set_index("job_id")
    allc.insert(8, "val_mIoU_raw", [vv.loc[j, "mIoU"] for j in s10[s10.split == "heldout"].job_id])
    allc["label"] = np.where(allc.track == "A", "CANONICAL (validation-selected)", "EXPLORATORY")
    allc = allc.sort_values(["model", "dataset", "epoch"], ascending=[False, False, True]).reset_index(drop=True)
    write_table(allc, "T10_08_all_checkpoints_exploratory", "Track B - every unique trained checkpoint state "
                "(exploratory; the best held-out checkpoint is NOT a valid selection and never replaces Track A)",
                nd=4, xlsx=True)
    vh = []
    for ds in DSS:
        for m in SEVEN + ["E0", "E1", "E2"]:
            vh.append(OrderedDict(dataset=ds, method=SHORT[m], seeds=S[ds][m]["n"], val_mIoU=SV[ds][m]["mIoU"],
                                  heldout_mIoU=S[ds][m]["mIoU"], gap_pp=100 * (SV[ds][m]["mIoU"] - S[ds][m]["mIoU"]),
                                  val_OA=SV[ds][m]["OA"], heldout_OA=S[ds][m]["OA"]))
    vh = pd.DataFrame(vh)
    write_table(vh, "T10_09_validation_vs_heldout", "Development validation vs held-out (raw-point mIoU; gap = val - "
                "held-out, pp). PTv3 / LitePT validation: Stage 10 seeded re-evaluation of best.pth.", nd=4, xlsx=True)
    rank = {}
    for ds in DSS:
        g = vh[vh.dataset == ds]
        from scipy.stats import spearmanr
        rank[ds] = float(spearmanr(g.val_mIoU, g.heldout_mIoU)[0])
    out["spearman_val_heldout_10methods"] = rank

    # -------- ablation + class deltas
    abl = []
    for ds in DSS:
        prev = None
        for m in ABL:
            s = S[ds][m]
            abl.append(OrderedDict(dataset=ds, stage=SHORT[m], method=LABEL[m], seeds=s["n"], mIoU=100 * s["mIoU"],
                                   mIoU_sd=None if s["mIoU_sd"] is None else 100 * s["mIoU_sd"],
                                   OA=100 * s["OA"], delta_vs_previous_pp=None if prev is None else 100 * (s["mIoU"] - prev),
                                   delta_vs_E0_pp=100 * (s["mIoU"] - S[ds]["E0"]["mIoU"])))
            prev = s["mIoU"]
    abl = pd.DataFrame(abl)
    write_table(abl, "Table_Ablation_E0_E1_E2_LG-CPAR", "Progressive ablation (held-out mIoU %, validation-selected; "
                "E0 single backbone, E1/E2/LG-CPAR mean ± SD over 3 refinement seeds)", d=PAP, nd=2, xlsx=True)
    cd, cdchk = [], {}
    for ds in DSS:
        names = class_names(ds)
        d = {n: 100 * (S[ds]["E4_LG_CPAR"]["IoU"][n] - S[ds]["E0"]["IoU"][n]) for n in names}
        dm = 100 * (S[ds]["E4_LG_CPAR"]["mIoU"] - S[ds]["E0"]["mIoU"])
        mean_d = float(np.mean(list(d.values())))
        cdchk[ds] = {"mean_class_delta_pp": mean_d, "delta_mIoU_pp": dm, "abs_diff": abs(mean_d - dm),
                     "consistent": abs(mean_d - dm) < 1e-9,
                     "note": "all classes present in the held-out ground truth; mIoU = arithmetic mean of class IoU "
                             "per seed, seed mean commutes with the class mean"}
        if not cdchk[ds]["consistent"]:
            raise RuntimeError(f"class-delta mean != delta mIoU for {ds}: {cdchk[ds]}")
        for n in names:
            cd.append(OrderedDict(dataset=ds, cls=n, E0_IoU=100 * S[ds]["E0"]["IoU"][n],
                                  LG_CPAR_IoU=100 * S[ds]["E4_LG_CPAR"]["IoU"][n], delta_IoU_pp=d[n],
                                  LG_CPAR_IoU_sd=100 * S[ds]["E4_LG_CPAR"]["IoU_sd"][n]))
    cd = pd.DataFrame(cd).rename(columns={"cls": "class"})
    write_table(cd, "Table_Classwise_Delta_LG-CPAR_minus_E0", "Class-wise held-out IoU change LG-CPAR − E0 "
                "(percentage points; LG-CPAR = mean over 3 seeds)", d=PAP, nd=2, xlsx=True)
    out["class_delta_check"] = cdchk
    out["ablation"] = abl
    out["class_delta"] = cd

    # -------- bootstrap
    bt = bootstraps(D)
    write_table(bt, "T10_10_paired_tile_bootstrap", "Held-out paired differences A − B (pp) with 25 m spatial-tile "
                "paired bootstrap CI (B=2000; Stage 08 procedure). Uncertainty within ONE held-out scene, not "
                "independent replication; PTv3 / LitePT single seed", nd=3, xlsx=True)
    out["bootstrap"] = bt

    figs = figures(D, S, out)
    out["figures"] = figs
    return out


# ------------------------------------------------------------------ figures
def fig_ablation(S):
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.9))
    for ax, ds in zip(axs, DSS):
        y = [100 * S[ds][m]["mIoU"] for m in ABL]
        e = [100 * (S[ds][m]["mIoU_sd"] or 0) for m in ABL]
        x = np.arange(len(ABL))
        ax.plot(x, y, color=FCOL["historical"], lw=2, zorder=2)
        ax.errorbar(x, y, yerr=e, fmt="none", ecolor=TEXT2, elinewidth=0.8, capsize=2.5, zorder=3)
        ax.scatter(x, y, s=46, color=[FCOL["historical"]] * 3 + [FCOL["proposed"]], edgecolor="white", lw=1.5,
                   zorder=4)
        for i, v in enumerate(y):
            if i == 0:   # below the first point (the line rises to the right)
                ax.annotate(f"{v:.2f}", (x[i], v), xytext=(0, -15), textcoords="offset points", ha="center",
                            fontsize=7.5)
            else:
                ax.annotate(f"{v:.2f}", (x[i], v + e[i]), xytext=(0, 5), textcoords="offset points", ha="center",
                            fontsize=7.5)
                ax.annotate(f"{v - y[i - 1]:+.2f} pp", ((x[i] + x[i - 1]) / 2, (v + y[i - 1]) / 2),
                            xytext=(7, -12), textcoords="offset points", ha="left", fontsize=7, color=TEXT2)
        ax.set_xticks(x, ["E0\nstructural", "E1\ncontext", "E2\nselective", "LG-CPAR\nproposed"])
        lo, hi = min(y) - 0.9, max(y) + 0.9
        ax.set_ylim(lo, hi)
        ax.set_xlim(-0.4, 3.4)
        ax.grid(axis="y")
        ax.set_ylabel("held-out mIoU (%)")
        ax.set_title(f"{DS_LABEL[ds]}  (total {y[-1] - y[0]:+.2f} pp vs E0)")
    fig.text(0.5, -0.05, "Mean over 3 refinement seeds (error bar = SD) for E1, E2, LG-CPAR; E0 is a single backbone. "
             "Values: held-out raw-point mIoU; step labels: change vs previous stage.", ha="center", fontsize=6.5,
             color=TEXT2)
    return fig


def fig_delta(cd, ds, lim):
    g = cd[cd.dataset == ds].iloc[::-1]
    fig, ax = plt.subplots(figsize=(3.6, 0.32 * len(g) + 0.9))
    v = g.delta_IoU_pp.values
    ax.barh(np.arange(len(g)), v, color=[POS if a >= 0 else NEG for a in v], height=0.62, zorder=2)
    ax.axvline(0, color=NEUTRAL, lw=0.9, zorder=3)
    for i, a in enumerate(v):
        ax.annotate(f"{a:+.2f}", (a, i), xytext=(3 if a >= 0 else -3, 0), textcoords="offset points",
                    ha="left" if a >= 0 else "right", va="center", fontsize=7)
    ax.set_yticks(np.arange(len(g)), [c.replace("_", " ") for c in g["class"]])
    ax.set_xlim(-lim, lim)
    ax.grid(axis="x", zorder=0)
    ax.set_xlabel("Δ IoU, LG-CPAR − E0 (percentage points)")
    dm = cd[cd.dataset == ds].delta_IoU_pp.mean()
    ax.set_title(f"{DS_LABEL[ds]} held-out: class-wise IoU change (Δ mIoU {dm:+.2f} pp)", fontsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return fig


def fig_seven(S, key, ylabel):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, ds in zip(axs, DSS):
        y = [100 * S[ds][m][key] for m in SEVEN]
        e = [100 * (S[ds][m][key + "_sd"] or 0) for m in SEVEN]
        x = np.arange(len(SEVEN))
        ax.bar(x, y, color=[FCOL[FAMILY[m]] for m in SEVEN], width=0.68, zorder=2)
        ax.errorbar(x, y, yerr=e, fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=2, zorder=3)
        for i, v in enumerate(y):
            ax.annotate(f"{v:.2f}", (i, v + e[i]), xytext=(0, 2), textcoords="offset points", ha="center",
                        fontsize=6.3)
        lo = np.floor(min(y) - 3)
        ax.set_ylim(lo, max(y) + 2.5)
        ax.set_xticks(x, [SHORT[m] for m in SEVEN], rotation=35, ha="right", rotation_mode="anchor")
        ax.grid(axis="y", zorder=0)
        ax.set_title(DS_LABEL[ds])
        ax.set_ylabel(ylabel)
    hs = [plt.Rectangle((0, 0), 1, 1, color=FCOL[f]) for f in ("historical", "modern", "proposed")]
    fig.legend(hs, ["previous work (2017-2020)", "modern baselines (our reimpl.)", "proposed (mean ± SD, 3 seeds)"],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.text(0.5, -0.13, "Truncated y-axis (does not start at 0); single-seed baselines carry no uncertainty "
             "estimate. Validation-selected checkpoints, held-out raw-point metrics.", ha="center",
             fontsize=6.3, color=TEXT2)
    return fig


def fig_params(eff):
    g = eff[eff.dataset == "Toronto3D"].copy()
    g = g[g.method.isin([SHORT[m] for m in SEVEN])]
    inv = {SHORT[m]: m for m in SEVEN}
    g["m"] = g.method.map(inv)
    g = g.sort_values("parameters_total")
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    ax.barh(np.arange(len(g)), g.parameters_total / 1e6, color=[FCOL[FAMILY[m]] for m in g.m], height=0.62, zorder=2)
    for i, (p, t) in enumerate(zip(g.parameters_total, g.trainable_parameters)):
        lab = f"{p / 1e6:.2f} M" + (f"  ({t / 1e6:.2f} M trainable)" if t != p else "")
        ax.annotate(lab, (p / 1e6, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6.8)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 300)
    ax.set_yticks(np.arange(len(g)), g.method)
    ax.set_xlabel("parameters (millions, log scale)")
    ax.grid(axis="x", zorder=0)
    ax.set_title("Model size (Toronto-3D; LG-CPAR = frozen E0 backbone + head)", fontsize=8.5)
    return fig


def fig_eff(eff, S):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    inv = {SHORT[m]: m for m in SEVEN}
    for ax, ds in zip(axs, DSS):
        g = eff[(eff.dataset == ds) & eff.method.isin(inv)]
        for _, r in g.iterrows():
            m = inv[r.method]
            ax.scatter(r.heldout_inference_seconds_end_to_end, 100 * S[ds][m]["mIoU"], s=110 if m == "E4_LG_CPAR" else 48,
                       marker=MARK[m], color=FCOL[FAMILY[m]], edgecolor="white", lw=0.8, zorder=3)
            # label placement: LG-CPAR sits at the right edge -> label left-below; PointNet++ MSG -> centred below its marker
            # on Toronto-3D (to the right it would run into the KPConv marker); everything else above-right
            off, ha = {"E4_LG_CPAR": ((-6, -11), "right")}.get(m, ((5, 5), "left"))
            if m == "PointNet2_MSG" and ds == "Toronto3D":
                off, ha = (0, -12), "center"
            ax.annotate(r.method, (r.heldout_inference_seconds_end_to_end, 100 * S[ds][m]["mIoU"]),
                        xytext=off, textcoords="offset points", fontsize=6.5, ha=ha)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.07 * (hi - lo), hi)
        ax.set_xscale("log")
        ax.set_xlabel("held-out end-to-end inference time (s, log)")
        ax.set_ylabel("held-out mIoU (%)")
        ax.grid(zorder=0)
        ax.set_title(DS_LABEL[ds])
    fig.text(0.5, -0.06, "Shared RTX 3090; PTv3 / LitePT fp16, others bf16; LG-CPAR includes the 8-pass backbone, "
             "context descriptors and head. Indicative only.", ha="center", fontsize=6.3, color=TEXT2)
    return fig


def fig_curves():
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True)
    sty = {"PTv3": ("#00b894", "-"), "LitePT": ("#00745d", "--")}
    for i, ds in enumerate(DSS):
        for m in NEW:
            run = RUNMAP[(m, ds)]
            h = pd.read_csv(OUT9 / run / "training_history.csv")
            best = load_json(OUT9 / run / "status.json")["best_epoch"]
            c, ls = sty[m]
            b = h[h.epoch == best].iloc[0]
            axs[i, 0].plot(h.epoch, 100 * h.val_mIoU, color=c, ls=ls, lw=1.4,
                           label=f"{SHORT[m]} (best ep {best}, {100 * b.val_mIoU:.2f}; {int(h.epoch.max())} ep)")
            axs[i, 0].scatter([best], [100 * b.val_mIoU], marker="D", s=30, color=c, edgecolor="white", zorder=4)
            axs[i, 1].plot(h.epoch, h.train_loss, color=c, ls=ls, lw=1.6, label=f"{SHORT[m]} train")
            axs[i, 1].plot(h.epoch, h.val_loss, color=c, ls=":", lw=1.2, label=f"{SHORT[m]} val")
        axs[i, 0].set_ylabel(f"{DS_LABEL[ds]}\ndev-val mIoU (%)")
        axs[i, 1].set_ylabel("weighted CE loss")
        lo = min(100 * pd.read_csv(OUT9 / RUNMAP[(m, ds)] / "training_history.csv").val_mIoU.quantile(0.1) for m in NEW)
        axs[i, 0].set_ylim(max(lo - 3, 0), None)
        for a in axs[i]:
            a.grid()
        axs[i, 0].legend(frameon=False, loc="lower right", fontsize=6.5)
    axs[0, 1].legend(frameon=False, ncol=2, fontsize=6.5)
    axs[1, 0].set_xlabel("epoch")
    axs[1, 1].set_xlabel("epoch")
    fig.suptitle("PTv3 / LitePT training (development validation, sub-resolution; ◆ = best.pth)", fontsize=9)
    fig.tight_layout()
    return fig


def fig_perclass(S, ds):
    names = class_names(ds)
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(names) + 1.1))
    y = np.arange(len(names))[::-1]
    off = np.linspace(-0.3, 0.3, len(SEVEN))
    for k, m in enumerate(SEVEN):
        ax.scatter([100 * S[ds][m]["IoU"][n] for n in names], y + off[k], marker=MARK[m], s=70 if m == "E4_LG_CPAR" else 28,
                   color=FCOL[FAMILY[m]], edgecolor="white", lw=0.5, label=SHORT[m], zorder=3)
    for yy in y:
        ax.axhline(yy, color="#f0f0f0", lw=6, zorder=0)
    ax.set_yticks(y, [n.replace("_", " ") for n in names])
    ax.set_xlim(0, 100)
    ax.set_xlabel("held-out IoU (%)")
    ax.grid(axis="x", zorder=1)
    ax.legend(ncol=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=6.8, handletextpad=0.2,
              columnspacing=0.8)
    ax.set_title(f"{DS_LABEL[ds]}: held-out per-class IoU of the seven compared methods (LG-CPAR: 3-seed mean)")
    return fig


def fig_cm(D):
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 7.0))
    for i, ds in enumerate(DSS):
        names = class_names(ds)
        for k, m in enumerate(NEW):
            j = D["jobs"][new_row(D, ds, m).job_id.iloc[0]]
            cm = np.asarray(j["splits"]["heldout"]["settings"]["none"]["confusion_matrix"], dtype=float)
            r = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax = axs[i, k]
            ax.imshow(100 * r, cmap="Blues", vmin=0, vmax=100)
            for a in range(len(names)):
                for b in range(len(names)):
                    v = 100 * r[a, b]
                    if v >= 0.5:
                        ax.text(b, a, f"{v:.0f}", ha="center", va="center", fontsize=5.6,
                                color="white" if v > 55 else TEXT)
            sh = [n.replace("_", " ") for n in names]
            ax.set_xticks(range(len(names)), sh, rotation=50, ha="right", fontsize=6)
            ax.set_yticks(range(len(names)), sh, fontsize=6)
            ax.set_title(f"{SHORT[m]} · {DS_LABEL[ds]} (mIoU {100 * j['splits']['heldout']['settings']['none']['mIoU']:.2f})",
                         fontsize=8)
            ax.set_xlabel("predicted", fontsize=7)
            ax.set_ylabel("ground truth", fontsize=7)
            for s in ax.spines.values():
                s.set_visible(False)
    fig.suptitle("Held-out raw-point confusion matrices (row-normalised recall, %)", fontsize=9)
    fig.tight_layout()
    return fig


def figures(D, S, out):
    F = {}
    F["Fig_Ablation_E0_E1_E2_LG-CPAR"] = savefig(fig_ablation(S), "Fig_Ablation_E0_E1_E2_LG-CPAR", PAP)
    cd = out["class_delta"]
    lim = np.ceil(cd.delta_IoU_pp.abs().max() * 1.25 + 0.5)
    out["delta_axis_limit_pp"] = float(lim)
    for ds in DSS:
        n = f"Fig_Classwise_IoU_Delta_{ds}"
        F[n] = savefig(fig_delta(cd, ds, lim), n, PAP)
    F["S01_seven_method_mIoU"] = savefig(fig_seven(S, "mIoU", "held-out mIoU (%)"), "S01_seven_method_mIoU")
    F["S02_seven_method_OA"] = savefig(fig_seven(S, "OA", "held-out OA (%)"), "S02_seven_method_OA")
    F["S03_parameter_counts"] = savefig(fig_params(out["eff"]), "S03_parameter_counts")
    F["S04_inference_efficiency"] = savefig(fig_eff(out["eff"], S), "S04_inference_efficiency")
    F["S05_training_curves_PTv3_LitePT"] = savefig(fig_curves(), "S05_training_curves_PTv3_LitePT")
    for ds in DSS:
        F[f"S06_per_class_IoU_{ds}"] = savefig(fig_perclass(S, ds), f"S06_per_class_IoU_{ds}")
    F["S07_confusion_PTv3_LitePT"] = savefig(fig_cm(D), "S07_confusion_PTv3_LitePT")
    for k in ("S01_seven_method_mIoU", "S02_seven_method_OA"):   # paper-ready copies of the supplementary bars
        for ext in ("png", "pdf", "svg"):
            shutil.copy2(FIG / f"{k}.{ext}", PAP / f"{k}.{ext}")
    return F


# ------------------------------------------------------------------ qualitative (restricted geometry; server only)
def qualitative(D):
    """Same held-out 25 m tiles as Stage 08 (its fixed rule: 2 largest net-benefit + 2 largest net-harm tiles of E2
    seed 42) plus one geometry-only tile per dataset (the tile with the most labelled voxels). Ground truth, PointNet++
    MSG, PTv3, LitePT, LG-CPAR (seed 42, operating point P). Predictions are read, never modified."""
    from src.analysis.common import voxel_counts
    from src.stage08.evaluate import apply_op, pred_path
    from src.ugl_net.uncertainty_gate import select
    QUAL.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("tab10")
    rows = []
    for ds in DSS:
        nm = class_names(ds)
        z = np.load(OUT8 / ds / "predictions" / "E0_structural_heldout.npz")
        top3, rank, off, tile = z["top3"].astype(np.int64), z["uncertainty_rank"], z["offsets"], z["tile"]
        cv = D["cv8"]
        r = cv[(cv.dataset == ds) & (cv.method == "E4_LG_CPAR") & (cv.seed == 42) & cv.grp_validation_best &
               (cv.split == "heldout") & (cv.op == "P")].iloc[0]
        prob = np.load(pred_path(ds, r.job_id, "heldout"))["switch_prob"].astype(np.float32)

        class C_:
            pass
        ctx = C_()
        ctx.top1, ctx.top2 = top3[:, 0], top3[:, 1]
        ctx.sel = {b: select(rank, off, b) for b in (0.02, 0.05, 0.10)}
        lg, _ = apply_op(ctx, prob, "P", ds)
        pn2 = np.load(OUT8 / ds / "predictions" / f"BASE__{ds}__PointNet2_MSG__best_heldout.npz")["top3"][:, 0]
        preds = {"PointNet++ MSG": pn2.astype(np.int64)}
        for m in NEW:
            jid = new_row(D, ds, m).job_id.iloc[0]
            preds[SHORT[m]] = np.load(OUT10 / ds / "predictions" / (jid.replace("|", "__") + "_heldout.npz"))["top3"][:, 0]
        preds["LG-CPAR (s42)"] = lg
        xyz, lab = [], []
        for s in load_json(OUT8 / "feature_cache" / ds / "heldout" / "manifest.json")["scenes"]:
            vc = voxel_counts(ds, "heldout", s)
            xyz.append(vc["xyz"])
            lab.append(vc["sub_labels"])
        xyz, lab = np.concatenate(xyz), np.concatenate(lab)
        for p in preds.values():
            if len(p) != len(lab):
                raise RuntimeError("prediction length differs from the held-out voxel set")
        sel8 = pd.read_csv(OUT8 / "qualitative_private" / f"selection_{ds}.csv")
        tiles = [(int(t), k) for t, k in zip(sel8.tile, sel8.kind)]
        dense = int(np.argmax(np.bincount(tile[lab != 255])))
        tiles.append((dense, "geometry_densest"))
        for t, kind in tiles:
            m = tile == t
            fig, axs = plt.subplots(1, 5, figsize=(15, 3.3))
            for ax, (title, v) in zip(axs, [("ground truth (voxel majority)", lab)] + list(preds.items())):
                vv = np.where(v[m] == 255, -1, v[m])
                ax.scatter(xyz[m, 0], xyz[m, 1], c=[cmap(i % 10) if i >= 0 else (0.8, 0.8, 0.8) for i in vv], s=0.3,
                           linewidths=0)
                if title.startswith("ground"):
                    ax.set_title(title, fontsize=8)
                else:
                    ok = lab[m] != 255
                    acc = float((v[m][ok] == lab[m][ok]).mean())
                    ax.set_title(f"{title} (voxel acc {100 * acc:.1f} %)", fontsize=8)
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
            handles = [plt.Line2D([], [], marker="o", ls="", color=cmap(i), label=n) for i, n in enumerate(nm)]
            fig.legend(handles=handles, fontsize=6, ncol=len(nm), loc="lower center", frameon=False)
            fig.suptitle(f"{DS_LABEL[ds]} held-out 25 m tile {t} ({kind}; fixed rule; identical bounds, colours, "
                         f"point size for every panel)", fontsize=9)
            f = QUAL / f"Q10_{ds}_{kind}_tile{t}.png"
            fig.savefig(f, dpi=200)
            plt.close(fig)
            rows.append({"dataset": ds, "tile": t, "kind": kind, "voxels": int(m.sum()), "file": rel(f)})
    pd.DataFrame(rows).to_csv(QUAL / "selection_stage10.csv", index=False)
    return rows


# ------------------------------------------------------------------ workbook
def workbook(D, out):
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    src = R8 / "Stage08_Complete_Evaluation.xlsx"
    dst = R10 / "Stage10_Complete_Evaluation.xlsx"
    wb = load_workbook(src)
    hist_sheets = list(wb.sheetnames)
    head = PatternFill("solid", fgColor="DCE6F1")

    def add(name, df, note, nd=4, bold_cells=()):
        ws = wb.create_sheet(name[:31])
        ws.append([note])
        ws["A1"].font = Font(italic=True)
        ws.append(list(df.columns))
        for c in ws[2]:
            c.font = Font(bold=True)
            c.fill = head
            c.alignment = Alignment(wrap_text=True)
        for _, r in df.iterrows():
            ws.append([None if (isinstance(v, float) and not np.isfinite(v)) else
                       (v.item() if isinstance(v, np.generic) else v) for v in r.values])
        for row in ws.iter_rows(min_row=3):
            for c in row:
                if isinstance(c.value, float):
                    c.number_format = "0." + "0" * nd
        for (i, col) in bold_cells:
            ws.cell(row=i + 3, column=list(df.columns).index(col) + 1).font = Font(bold=True)
        for j in range(1, len(df.columns) + 1):
            ws.column_dimensions[ws.cell(row=2, column=j).column_letter].width = 16
        ws.freeze_panes = "A3"

    rd = lambda p: pd.read_csv(p)  # noqa: E731
    readme = pd.DataFrame({"item": [
        "Workbook", "Historical sheets", "Stage 10 sheets", "Primary comparison", "Selection policy", "Units",
        "Uncertainty", "Reimplementation", "Created"], "value": [
        "Stage10_Complete_Evaluation.xlsx = Stage08_Complete_Evaluation.xlsx (unchanged sheets) + Stage 10 sheets (S10_*)",
        ", ".join(hist_sheets),
        "S10_* sheets: modern-baseline configs, Stage 09 training summary, canonical held-out results, Table I, "
        "all checkpoints, per-class IoU / accuracy, confusion matrices, efficiency, checkpoint manifest, ablation, "
        "class deltas, bootstrap, paper selection, evaluation audit",
        "S10_Table_I (seven methods; validation-selected; held-out raw-point metrics)",
        "Canonical = best.pth chosen on development validation during training, frozen before held-out evaluation "
        "(protocol sha256 in S10_Evaluation_Audit); Track B checkpoints are exploratory",
        "IoU / OA / mAcc as fractions (0-1) unless the column says % or pp",
        "Single seed for all six previous-work baselines (no SD); LG-CPAR / E1 / E2: mean ± SD over 3 refinement seeds",
        "PTv3 / LitePT are approximate reimplementations under the shared XYZ-only protocol, NOT official results",
        now()]})
    add("S10_README", readme, "Stage 10 workbook guide", nd=4)
    add("S10_Modern_Configs", rd(R9 / "CONFIG_COMPARISON.csv"), "Stage 09 configuration comparison (six baselines)")
    add("S10_Training_Summary", rd(R10 / "TRAINING_SUMMARY.csv"), "Stage 09 training summary + Stage 10 audit verdict")
    add("S10_Training_6_Baselines", rd(TAB / "T10_06_training_summary_six_baselines.csv"), "Training summary (6 baselines)")
    add("S10_Canonical_Heldout", rd(R10 / "CANONICAL_BASELINE_RESULTS.csv"), "Track A canonical held-out results "
        "(PTv3, LitePT; validation-selected best.pth)")
    add("S10_Canonical_Ckpt", rd(TAB / "T10_07_canonical_checkpoints.csv"), "Canonical checkpoint selection + "
        "validation reproduction")
    t1 = rd(PAP / "Table_I_Comparison_with_Previous_Work.csv")
    bc = []
    for ds in DSS:
        for k in ("mIoU", "OA"):
            col = f"{DS_LABEL[ds]} {k} (%)"
            bm = out["best_cells"][f"{ds}|{k}"]
            idx = [SHORT[m] for m in SEVEN].index(bm)
            bc.append((idx, col))
    add("S10_Table_I", t1, "Table I - comparison with previous work (bold = best per column)", bold_cells=bc)
    add("S10_All_Checkpoints", rd(TAB / "T10_08_all_checkpoints_exploratory.csv"), "Track B - all checkpoints "
        "(EXPLORATORY)")
    add("S10_All_Ckpt_Long", rd(R10 / "ALL_CHECKPOINT_RESULTS_LONG.csv"), "Every Stage 10 job x split, full metrics")
    for ds in DSS:
        add(f"S10_PerClass_IoU_{ds[:7]}", rd(TAB / f"T10_01_per_class_IoU_{ds}.csv"), f"{DS_LABEL[ds]} per-class IoU (%)",
            nd=2)
        add(f"S10_PerClass_Acc_{ds[:7]}", rd(TAB / f"T10_02_per_class_accuracy_{ds}.csv"),
            f"{DS_LABEL[ds]} per-class accuracy, mAcc, OA (%)", nd=2)
    cms = []
    for f in sorted((R10 / "tables").glob("confusion_heldout__*.csv")):
        c = pd.read_csv(f)
        c.insert(0, "matrix", f.stem.replace("confusion_heldout__", ""))
        cms.append(c)
        cms.append(pd.DataFrame([{}]))
    add("S10_Confusion", pd.concat(cms, ignore_index=True), "Held-out raw-point confusion matrices (rows = ground "
        "truth, columns = prediction; counts)", nd=0)
    add("S10_Efficiency", rd(TAB / "T10_03_computational_efficiency.csv"), "Computational efficiency (indicative)", nd=3)
    add("S10_Parameters", rd(TAB / "T10_04_parameter_counts.csv"), "Parameter counts", nd=3)
    add("S10_Ckpt_Manifest", rd(R10 / "CHECKPOINT_ALIAS_MANIFEST.csv"), "Checkpoint alias manifest (all discovered "
        "files)")
    add("S10_Job_Manifest", rd(R10 / "EVALUATION_JOB_MANIFEST.csv"), "Evaluation job manifest")
    add("S10_Val_vs_Heldout", rd(TAB / "T10_09_validation_vs_heldout.csv"), "Validation vs held-out")
    add("S10_Ablation", rd(PAP / "Table_Ablation_E0_E1_E2_LG-CPAR.csv"), "Progressive ablation E0 -> E1 -> E2 -> "
        "LG-CPAR (held-out mIoU %, deltas in pp)", nd=2)
    add("S10_Class_Delta", rd(PAP / "Table_Classwise_Delta_LG-CPAR_minus_E0.csv"), "Class-wise IoU change LG-CPAR - E0 "
        "(pp)", nd=2)
    add("S10_Bootstrap", rd(TAB / "T10_10_paired_tile_bootstrap.csv"), "Paired 25 m tile bootstrap (pp)", nd=3)
    sel = pd.DataFrame([
        {"artifact": "Table I", "selection": "validation-selected canonical results of seven methods",
         "file": "results/stage10/paper_ready/Table_I_Comparison_with_Previous_Work.*"},
        {"artifact": "Ablation figure", "selection": "E0 -> E1 -> E2 -> LG-CPAR (no PTv3 / LitePT)",
         "file": "results/stage10/paper_ready/Fig_Ablation_E0_E1_E2_LG-CPAR.*"},
        {"artifact": "Class-wise IoU change (Toronto-3D, 8 classes)", "selection": "LG-CPAR seed mean - E0",
         "file": "results/stage10/paper_ready/Fig_Classwise_IoU_Delta_Toronto3D.*"},
        {"artifact": "Class-wise IoU change (Paris-Lille-3D, 9 classes)", "selection": "LG-CPAR seed mean - E0",
         "file": "results/stage10/paper_ready/Fig_Classwise_IoU_Delta_ParisLille3D.*"},
        {"artifact": "Supplementary", "selection": "seven-method mIoU / OA bars, per-class IoU tables",
         "file": "results/stage10/paper_ready/S01_*, S02_*, Table_S_per_class_IoU_*"}])
    add("S10_Paper_Selection", sel, "Paper-ready result selection")
    st = load_json(R10 / "EVALUATION_STATUS.json", {})
    proto = load_json(R10 / "FROZEN_STAGE10_PROTOCOL.sha256.json", {})
    integ = load_json(R10 / "INTEGRITY_VERIFICATION.json", {})
    aud = pd.DataFrame([
        {"check": "final evaluation status", "value": st.get("final_status")},
        {"check": "jobs completed", "value": f"{st.get('jobs_completed')}/{st.get('jobs_total')}"},
        {"check": "jobs failed", "value": ", ".join(st.get("jobs_failed") or []) or "none"},
        {"check": "protocol sha256 (frozen before held-out)", "value": proto.get("sha256")},
        {"check": "protected historical files unchanged", "value": f"{integ.get('unchanged')} "
                                                                   f"({integ.get('n_before')} files)"},
        {"check": "recomputed Stage 08 values == T05", "value": all(r["match"] for r in out["t05_check"])},
        {"check": "class-delta mean == delta mIoU (Toronto)", "value": out["class_delta_check"]["Toronto3D"]["consistent"]},
        {"check": "class-delta mean == delta mIoU (Paris)", "value": out["class_delta_check"]["ParisLille3D"]["consistent"]}])
    add("S10_Evaluation_Audit", aud, "Stage 10 evaluation audit summary")
    wb.save(dst)
    return {"file": rel(dst), "historical_sheets": hist_sheets, "n_sheets": len(wb.sheetnames)}


# ------------------------------------------------------------------ HTML / notebook extract
def extract(D, out):
    """Stage 10 data in the Stage 08 report schemas (long table, confusion, histories, timing, inventory)."""
    cols8 = list(D["cv8"].columns)
    s10 = D["s10"]
    rows = []
    for _, r in s10.iterrows():
        o = {c: None for c in cols8}
        ck = r.checkpoint.replace(".pth", "")
        cat = "validation_best" if r.track == "A" else ("final" if "final.pth" in r.aliases else f"epoch{int(r.epoch)}")
        o.update(checkpoint_id=f"{r.model}|{r.dataset}|s42|{ck}", method=r.model, dataset=r.dataset, seed=42,
                 category=cat, epoch=int(r.epoch), state_id=r.model_state_sha256[:20], job_id=r.job_id,
                 kind="stage10_baseline", hist_val_mIoU=r.val_mIoU_subsampled_training, diagnostic_only=False,
                 split=r.split, op="none", mIoU=r.mIoU, OA=r.OA, mAcc=r.mAcc, macro_F1=r.macro_F1,
                 macro_precision=r.macro_precision, macro_recall=r.mAcc, weighted_F1=r.weighted_F1,
                 voxel_mIoU=r.voxel_mIoU, voxel_OA=r.voxel_OA, top2_coverage=r.top2_coverage,
                 mIoU_7class_excl_Road_marking=r.mIoU_7class_excl_Road_marking,
                 grp_validation_best=r.track == "A", grp_first50_best=False,
                 grp_final=("final.pth" in r.aliases), grp_epoch50=("epoch_050.pth" in r.aliases))
        for n in class_names(r.dataset):
            o[f"IoU__{n}"] = r[f"IoU__{n}"]
            o[f"precision__{n}"] = r[f"precision__{n}"]
            o[f"recall__{n}"] = r[f"acc__{n}"]
            o[f"F1__{n}"] = r[f"F1__{n}"]
            o[f"support__{n}"] = r[f"support__{n}"]
        j = D["jobs"][r.job_id]["splits"][r.split]["settings"]["none"]["per_class"]
        for n in class_names(r.dataset):
            for k in ("TP", "FP", "FN"):
                o[f"{k}__{n}"] = j[n][k]
        rows.append(o)
    L = pd.DataFrame(rows, columns=cols8)
    RD.mkdir(parents=True, exist_ok=True)
    L.to_csv(RD / "S10_LONG_STAGE08_SCHEMA.csv", index=False)
    cm, timing, hist, invrows = {}, {}, {}, []
    for jid, j in D["jobs"].items():
        cm[jid] = {sp: {"none": j["splits"][sp]["settings"]["none"]["confusion_matrix"]} for sp in ("heldout", "validation")}
        timing[jid] = {sp: {"inference_seconds": j["splits"][sp]["inference_seconds"],
                            "metric_seconds": j["splits"][sp]["metric_seconds"], "voxels": j["splits"][sp]["voxels"]}
                       for sp in ("heldout", "validation")}
        timing[jid].update(_n_parameters=j["n_parameters_total"], _saved_epoch=j["saved_epoch"])
    for _, run, m, ds in RUNS:
        h = pd.read_csv(OUT9 / run / "training_history.csv")
        st = load_json(OUT9 / run / "status.json")
        fin = [r for r in D["inv"]["runs"] if r["run_name"] == run][0]
        cols = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_mIoU", "val_OA", "val_mAcc", "optimizer_updates",
                "best_val_mIoU", "epoch_seconds", "train_seconds", "val_seconds", "gpu_peak_mem_gb"]
        hist[f"{ds}|{m}|42"] = {"dataset": ds, "method": m, "seed": 42, "columns": cols,
                                "rows": h[cols].astype(float).values.tolist(), "best_epoch": st["best_epoch"],
                                "stop": fin["stop_reason"], "updates": fin["optimizer_updates"]}
    for f in D["inv"]["files"]:
        invrows.append({"checkpoint_id": f"{f['run_name']}|{f['file']}", "file": f["path"], "scope": f["scope"],
                        "eligible": f["eligible"], "exclusion_reason": f.get("exclusion_reason"),
                        "epoch": f.get("epoch"), "sha256": f.get("sha256"), "state": f.get("model_state_sha256"),
                        "bytes": f["bytes"]})
    tables = {}
    for p in sorted(list(TAB.glob("T10_*.csv")) + list(PAP.glob("Table_*.csv"))):
        if p.name.endswith("_with_best_flags.csv"):
            continue
        df = pd.read_csv(p)
        tables[p.stem] = {"cols": list(df.columns), "rows": json.loads(df.to_json(orient="values")),
                          "source": rel(p)}
    for name in ("STAGE09_RUN_STATUS", "EVALUATION_SUMMARY", "CANONICAL_BASELINE_RESULTS", "EVALUATION_JOB_MANIFEST",
                 "CHECKPOINT_ALIAS_MANIFEST", "TRAINING_SUMMARY"):
        df = pd.read_csv(R10 / f"{name}.csv")
        tables["S10_" + name] = {"cols": list(df.columns), "rows": json.loads(df.to_json(orient="values")),
                                 "source": rel(R10 / f"{name}.csv")}
    S = out["S"]
    summary = {
        "created": now(),
        "S": {ds: {m: {k: v for k, v in S[ds][m].items()} for m in S[ds]} for ds in DSS},
        "SV": {ds: {m: {k: out["SV"][ds][m][k] for k in ("mIoU", "OA", "mAcc", "mIoU_sd", "n")} for m in out["SV"][ds]}
               for ds in DSS},
        "best_cells": out["best_cells"], "class_delta_check": out["class_delta_check"],
        "delta_axis_limit_pp": out["delta_axis_limit_pp"], "spearman_val_heldout_10methods":
            out["spearman_val_heldout_10methods"], "t05_check_all_match": all(r["match"] for r in out["t05_check"]),
        "figures": out["figures"], "status": load_json(R10 / "EVALUATION_STATUS.json", {}),
        "protocol": load_json(R10 / "FROZEN_STAGE10_PROTOCOL.sha256.json", {}),
        "integrity": load_json(R10 / "INTEGRITY_VERIFICATION.json", {}),
        "smoke": load_json(R10 / "SMOKE_TEST_REPORT.json", {}),
        "inventory_counts": D["inv"]["counts"], "runs": D["inv"]["runs"], "checks": D["inv"]["checks"],
        "environment": load_json(OUT10 / "ENVIRONMENT.json", {}),
        "jobs_meta": {jid: {k: j.get(k) for k in ("checkpoint", "aliases", "track", "saved_epoch", "n_parameters_total",
                                                  "validation_reproduction", "model_state_sha256_before",
                                                  "model_state_sha256_after", "parameters_unchanged", "finished")}
                      | {"heldout_coverage": j["splits"]["heldout"]["coverage"],
                         "validation_coverage": j["splits"]["validation"]["coverage"],
                         "latency": j["splits"]["heldout"]["latency"],
                         "crosscheck": j["splits"]["heldout"]["settings"]["none"].get(
                             "crosscheck_historical_full_resolution_cm_equal")}
                      for jid, j in D["jobs"].items()}}
    X = {"L": {"cols": cols8, "rows": json.loads(L.to_json(orient="values"))}, "cm": cm, "timing": timing,
         "hist": hist, "inv": invrows, "tables": tables, "summary": summary}
    save_json(RD / "STAGE10_EXTRACT.json", X)
    save_json(RD / "STAGE10_SUMMARY.json", summary)
    return rel(RD / "STAGE10_EXTRACT.json")


def main():
    D = load_all()
    out = build(D)
    info = {"figures": out["figures"]}
    if "--no-qualitative" not in sys.argv:
        try:
            info["qualitative"] = qualitative(D)
        except Exception as e:  # noqa: BLE001
            info["qualitative_error"] = repr(e)
            print("qualitative renders failed:", repr(e))
    info["workbook"] = workbook(D, out)
    info["extract"] = extract(D, out)
    save_json(RD / "REPORTING_RUN.json", {"created": now(), **{k: v for k, v in info.items() if k != "figures"}})
    print(json.dumps({k: (v if k != "figures" else len(v)) for k, v in info.items()}, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
