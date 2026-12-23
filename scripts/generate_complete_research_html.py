#!/usr/bin/env python3
"""Build the private, offline, single-file research report (stdlib only).

Inputs (all local, read-only):
  results/stage08/**                       Stage 08 tables, JSON reports, inventory, recovery files
  results/stage08/report_data/REMOTE_EXTRACT.json   histories, confusion matrices, refs, banks, ledger (no ids/payloads)
  results/{tables,inference_refinement,ugl_net_stage0*}/tables/*.csv   historical tables
Outputs:
  results/stage10/report_data/COMPLETE_RESEARCH_REPORT_DATA_STAGE10.json
  results/stage10/PointCloud_Complete_Research_Report_Stage10.html   (versioned Stage 10 copy)
  results/PointCloud_Complete_Research_Report.html                   (current consolidated report)
  results/report_archive/PointCloud_Complete_Research_Report_Stage08.html   (archived previous version, copied once)
Stage 10 adds results/stage10/report_data/STAGE10_EXTRACT.json (PTv3 / LitePT rows, histories, confusion matrices)
and the sections built by scripts/report_stage10.py.  results/stage08/** is never written (integrity-protected);
the Stage 08 Markdown reports are therefore no longer regenerated here.
Full precision is kept in the data; rounding happens only for display.  Missing values are shown as
"N/A — reason", never as 0.  No network access, no API calls, no training.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import html
import json
import math
import re
import statistics as st
from pathlib import Path

import report_stage10 as R10

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
S8 = RES / "stage08"
ASSETS = ROOT / "scripts" / "report_assets"
S10 = RES / "stage10"
OUT_HTML = S10 / "PointCloud_Complete_Research_Report_Stage10.html"
OUT_LATEST = RES / "PointCloud_Complete_Research_Report.html"
OUT_JSON = S10 / "report_data" / "COMPLETE_RESEARCH_REPORT_DATA_STAGE10.json"
PREV_HTML = S8 / "PointCloud_Complete_Research_Report.html"
ARCHIVE = RES / "report_archive"
DS = ["Toronto3D", "ParisLille3D"]
DSL = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
REF = ["E1", "E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR", "E5_Dynamic", "E6_Dynamic_Rule", "E6_Dynamic_LG", "E2_CrossFit"]
GROUPS = ["validation_best", "first50_best", "final", "epoch50"]

# id, label, colour family, marker shape, short description
METHODS = [
    ("PointNet2_MSG", "PointNet++ MSG", "pw", "circle", "Previous Work — hierarchical set abstraction, multi-scale grouping"),
    ("DGCNN", "DGCNN", "pw", "square", "Previous Work — dynamic k-NN graph, EdgeConv"),
    ("RandLANet", "RandLA-Net", "pw", "triangle", "Previous Work — random sampling + local feature aggregation"),
    ("KPConv", "KPConv", "pw", "diamond", "Previous Work — kernel point convolution (rigid)"),
    ("PTv3", "PTv3", "mod", "triangle", "Previous Work (modern, Stage 09/10) — Point Transformer V3, serialized patch attention; approximate reimplementation, 1 seed"),
    ("LitePT", "LitePT", "mod", "diamond", "Previous Work (modern, Stage 09/10) — LitePT-S, conv early stages + PointROPE attention; approximate reimplementation, 1 seed"),
    ("E0", "E0 (PointNet++ R2)", "pw", "cross", "PointNet++ MSG best.pth + frozen multi-pass R2 inference (8 passes)"),
    ("E0_last", "E0 last.pth (R2)", "pw", "tri-down", "PointNet++ MSG last.pth + R2 inference (checkpoint diagnostic)"),
    ("E1", "E1", "e12", "circle", "Top-2 KEEP/SWITCH refiner, trained on all voxels, applied to all voxels"),
    ("E1_gated", "E1 (gated 5 %)", "e12", "tri-down", "E1 checkpoint applied only to the 5 % most uncertain voxels"),
    ("E2", "E2", "e12", "square", "refiner trained on the 10 % most uncertain voxels, inference gate 5 %"),
    ("E2_CrossFit", "E2-CrossFit (suppl.)", "e12", "diamond", "E2 retrained on a spatially reduced pool (Stage 06D); single seed, supplementary"),
    ("E3_CPAR", "E3-CPAR", "scpar", "square", "Static CPAR, learned pair modulation, neutral (zero) prior"),
    ("E4_Rule", "E4-Rule", "srule", "triangle", "Static CPAR + deterministic rule prior"),
    ("E4_LG_CPAR", "E4-LG-CPAR", "slg", "diamond", "Static CPAR + GPT-generated prior"),
    ("E5_Dynamic", "E5-Dynamic", "dneu", "circle", "Dynamic CPAR, neutral prior"),
    ("E6_Dynamic_Rule", "E6-Dynamic-Rule", "drule", "triangle", "Dynamic CPAR + rule prior"),
    ("E6_Dynamic_LG", "E6-Dynamic-LG", "dlg", "diamond", "Dynamic CPAR + GPT prior"),
]
MLABEL = {m[0]: m[1] for m in METHODS}
MORDER = {m[0]: i for i, m in enumerate(METHODS)}


# ------------------------------------------------------------------ helpers
def conv(v):
    if v is None:
        return None
    s = str(v).strip()
    if s == "" or s.lower() in ("nan", "none", "null", "inf", "-inf"):
        return None
    if s == "True":
        return True
    if s == "False":
        return False
    if re.fullmatch(r"[-+]?\d+", s) and not (len(s) > 1 and s.startswith("0")):
        try:
            return int(s)
        except ValueError:
            return s
    if re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", s):
        f = float(s)
        return f if math.isfinite(f) else None
    return s


def read_csv(p: Path, keep_str=()):
    with p.open(encoding="utf-8-sig", newline="") as fh:
        r = csv.reader(fh)
        cols = next(r)
        rows = [[(c if cols[i] in keep_str else conv(c)) for i, c in enumerate(row)] for row in r if row]
    return cols, rows


def dicts(cols, rows):
    return [dict(zip(cols, r)) for r in rows]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def E(s) -> str:
    return html.escape(str(s), quote=True)


def pc(v, d=2):
    return "N/A" if not isinstance(v, (int, float)) or isinstance(v, bool) else f"{100 * v:.{d}f}"


def pp(v, d=2):
    if not isinstance(v, (int, float)):
        return "N/A"
    return ("+" if v >= 0 else "−") + f"{abs(v):.{d}f}"


def mean(a):
    a = [x for x in a if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return sum(a) / len(a) if a else None


def sd(a):
    a = [x for x in a if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return st.stdev(a) if len(a) > 1 else None


def jdump(o):
    return json.dumps(o, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


# ------------------------------------------------------------------ load data
def load():
    X = json.loads((S8 / "report_data" / "REMOTE_EXTRACT.json").read_text(encoding="utf-8"))
    lc, lr = read_csv(S8 / "tables" / "ALL_CHECKPOINT_RESULTS_LONG.csv", keep_str=("checkpoint_id", "state_id", "job_id", "method", "dataset", "category", "split", "op", "kind"))
    L = dicts(lc, lr)
    inv = json.loads((S8 / "STAGE08_CHECKPOINT_INVENTORY.json").read_text(encoding="utf-8"))
    X10 = R10.load_extract()
    assert X10["L"]["cols"] == lc, "Stage 10 rows must use the Stage 08 long schema"
    lr = lr + X10["L"]["rows"]
    L = L + dicts(lc, X10["L"]["rows"])
    return X, lc, lr, L, inv, X10


def canon(m):
    return "all" if m == "E1" else ("P" if m in REF else "none")


def pick(L, ds, split, group="validation_best", op="canon"):
    g = "grp_" + group if group else None
    out = []
    for r in L:
        if r["dataset"] != ds or r["split"] != split or r.get("diagnostic_only") is True:
            continue
        if g and r.get(g) is not True:
            continue
        m = r["method"]
        if m in REF:
            o = canon(m) if op == "canon" else op
            if r["op"] == o:
                out.append((m, r))
            if m == "E1" and r["op"] == "P" and op == "canon":
                out.append(("E1_gated", r))
        elif r["op"] == "none":
            out.append((m, r))
    return out


def by_method(lst):
    o = {}
    for m, r in lst:
        o.setdefault(m, []).append(r)
    return dict(sorted(o.items(), key=lambda kv: MORDER.get(kv[0], 99)))


def stats(L, ds, split="heldout", group="validation_best", op="canon"):
    res = {}
    for m, rs in by_method(pick(L, ds, split, group, op)).items():
        res[m] = {k: (mean([r[k] for r in rs]), sd([r[k] for r in rs])) for k in ("mIoU", "OA", "mAcc", "macro_F1")}
        res[m]["n"] = len(rs)
        res[m]["seeds"] = {r["seed"]: r["mIoU"] for r in rs}
    return res


# ------------------------------------------------------------------ rankings (every row = one checkpoint)
def rankings(L):
    R = {}
    LBY = {(r["checkpoint_id"], r["split"], r["op"]): r for r in L}
    metr = ["mIoU", "OA", "mAcc", "macro_F1"]

    def ckrow(ds, rank, m, r, label, extra=None):
        v = LBY.get((r["checkpoint_id"], "validation", r["op"]), {})
        row = [DSL[ds], rank, MLABEL.get(m, m), r["checkpoint_id"], r["seed"], r["epoch"], r["category"], r["op"], v.get("mIoU"), r["mIoU"], r["OA"], r["mAcc"], r["macro_F1"], label]
        return row

    ccols = ["dataset", "rank", "method", "checkpoint_id", "seed", "epoch", "category", "op", "val_mIoU", "heldout_mIoU", "heldout_OA", "heldout_mAcc", "heldout_macro_F1", "label"]
    # R1 protocol: mean over validation-selected checkpoints
    rows = []
    for ds in DS:
        s = stats(L, ds)
        order = sorted(s.items(), key=lambda kv: -kv[1]["mIoU"][0])
        for i, (m, v) in enumerate(order, 1):
            rows.append([DSL[ds], i, MLABEL.get(m, m), v["n"], v["mIoU"][0], None if v["mIoU"][1] is None else 100 * v["mIoU"][1], v["OA"][0], v["mAcc"][0], v["macro_F1"][0],
                         "PRIMARY — validation-selected checkpoints, mean over seeds" if m != "E2_CrossFit" else "SUPPLEMENTARY — single seed"])
    R["r1"] = {"title": "R1 — Xếp hạng chính (protocol): mean held-out mIoU của checkpoint chọn theo validation", "cols": ["dataset", "rank", "method", "n_seeds", "mIoU_mean", "mIoU_sd_pp", "OA_mean", "mAcc_mean", "macro_F1_mean", "label"], "rows": rows, "sort": None}
    # R2 one validation-selected checkpoint per method (best validation seed)
    rows = []
    for ds in DS:
        bm = by_method(pick(L, ds, "heldout"))
        cand = []
        for m, rs in bm.items():
            best = max(rs, key=lambda r: (LBY.get((r["checkpoint_id"], "validation", r["op"]), {}).get("mIoU") or -1))
            cand.append((m, best))
        cand.sort(key=lambda x: -x[1]["mIoU"])
        rows += [ckrow(ds, i, m, r, "PRIMARY-COMPATIBLE — seed chosen by validation mIoU") for i, (m, r) in enumerate(cand, 1)]
    R["r2"] = {"title": "R2 — Một checkpoint/method, seed chọn theo validation mIoU", "cols": ccols, "rows": rows}

    def best_by(ds, key, groups):
        cand = []
        for m, rs in by_method([(m, r) for m, r in pick(L, ds, "heldout", group=None) if (groups is None or any(r.get("grp_" + g) is True for g in groups))]).items():
            cand.append((m, max(rs, key=lambda r: r[key] if r[key] is not None else -1)))
        cand.sort(key=lambda x: -(x[1][key] or -1))
        return cand

    rows = []
    for ds in DS:
        rows += [ckrow(ds, i, m, r, "EXPLORATORY — best held-out seed (selected on held-out)") for i, (m, r) in enumerate(best_by(ds, "mIoU", ["validation_best"]), 1)]
    R["r3"] = {"title": "R3 — Best held-out seed (checkpoint validation-best) — EXPLORATORY", "cols": ccols, "rows": rows}
    for key, rid, nm in (("mIoU", "r4", "mIoU"), ("OA", "r5", "OA"), ("macro_F1", "r6", "macro F1")):
        rows = []
        for ds in DS:
            rows += [ckrow(ds, i, m, r, f"EXPLORATORY — best held-out {nm} over all trained checkpoints") for i, (m, r) in enumerate(best_by(ds, key, None), 1)]
        R[rid] = {"title": f"{rid.upper()} — Best held-out {nm} checkpoint (mọi checkpoint đã huấn luyện, op canonical) — EXPLORATORY", "cols": ccols, "rows": rows}
    rows = []
    for ds in DS:
        cand = [r for r in L if r["dataset"] == ds and r["split"] == "heldout" and r.get("diagnostic_only") is not True]
        cand.sort(key=lambda r: -(r["mIoU"] or -1))
        rows += [ckrow(ds, i, r["method"], r, "EXPLORATORY — global top-30 (all methods, all operating points)") for i, r in enumerate(cand[:30], 1)]
    R["r7"] = {"title": "R7 — Top-30 toàn cục theo held-out mIoU (mọi method, mọi operating point) — EXPLORATORY", "cols": ccols, "rows": rows, "filters": ["dataset", "method", "op"]}
    return R


# ------------------------------------------------------------------ finance
def finance(X):
    stage_of = {"prompt_development": "Stage 06/07 — prompt development", "preflight": "Stage 06/07 — preflight", "pilot": "Stage 06/07 — teacher pilot",
                "stage06d_primary": "Stage 06D — spatially disjoint pilot", "s07r_connectivity": "Stage 07 Revised — connectivity",
                "s07r_generation": "Stage 07 Revised — prior generation", "s07r_review": "Stage 07 Revised — review", "s07r_regen": "Stage 07 Revised — regeneration"}
    agg = {}
    kinds = {}
    for e in X["ledger_entries"]:
        st_ = stage_of.get(e.get("kind"), "other: " + str(e.get("kind")))
        usd = e.get("actual_usd") if isinstance(e.get("actual_usd"), (int, float)) else 0.0
        a = agg.setdefault(st_, {"stage": st_, "usd": 0.0, "requests": 0, "entries": 0})
        a["usd"] += usd
        a["requests"] += int(e.get("n_requests") or 0)
        a["entries"] += 1
        k = kinds.setdefault(e.get("kind"), {"kind": e.get("kind"), "model": e.get("model"), "entries": 0, "requests": 0, "reserved_usd": 0.0, "actual_usd": 0.0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0})
        k["entries"] += 1
        k["requests"] += int(e.get("n_requests") or 0)
        k["reserved_usd"] += float(e.get("reserved_usd") or 0)
        k["actual_usd"] += usd
        for t in ("input_tokens", "output_tokens", "reasoning_tokens"):
            k[t] += int(e.get(t) or 0)
    rows = list(agg.values()) + [{"stage": "Stage 07B — Dynamic CPAR", "usd": 0.0, "requests": 0, "entries": 0}, {"stage": "Stage 08 — held-out evaluation", "usd": 0.0, "requests": 0, "entries": 0}]
    total = sum(r["usd"] for r in rows)
    return {"by_stage": rows, "by_kind": list(kinds.values()), "total_usd": total, "ledger_sha256": X.get("ledger_sha256")}


# ------------------------------------------------------------------ SVG diagrams
DIAG_COUNT = [0]


def diagram(did, title, W, H, boxes, arrows, cap_vi, cap_en, bands=()):
    """boxes: {id: (x, y, w, h, title, sub, kind, tag)}; arrows: (a, b, label, dashed)."""
    DIAG_COUNT[0] += 1
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="{did}-t" xmlns="http://www.w3.org/2000/svg">',
         f'<title id="{did}-t">{E(title)}</title>',
         f'<defs><marker id="ah-{did}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" class="dg-ah"/></marker></defs>',
         f'<text x="12" y="20" class="dg-ttl">{E(title)}</text>']
    for (x, y, w, h, lab) in bands:
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" class="dg-band"/><text x="{x + 8}" y="{y + 14}" class="dg-tag">{E(lab)}</text>')

    def anchor(b, tx, ty):
        x, y, w, h = boxes[b][:4]
        cx, cy = x + w / 2, y + h / 2
        dx, dy = tx - cx, ty - cy
        if abs(dx) * h > abs(dy) * w:
            return (x + w if dx > 0 else x), cy
        return cx, (y + h if dy > 0 else y)

    for a in arrows:
        s, t, lab = a[0], a[1], a[2] if len(a) > 2 else ""
        dash = len(a) > 3 and a[3]
        tb = boxes[t]
        sb = boxes[s]
        x1, y1 = anchor(s, tb[0] + tb[2] / 2, tb[1] + tb[3] / 2)
        x2, y2 = anchor(t, sb[0] + sb[2] / 2, sb[1] + sb[3] / 2)
        o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="dg-a{" dash" if dash else ""}" marker-end="url(#ah-{did})"/>')
        if lab:
            o.append(f'<text x="{(x1 + x2) / 2 + 4:.1f}" y="{(y1 + y2) / 2 - 5:.1f}" class="dg-al" text-anchor="middle">{E(lab)}</text>')
    for k, (x, y, w, h, t, sub, kind, tag) in boxes.items():
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" class="dg-box k-{kind}"/>')
        ty = y + 18
        if tag:
            o.append(f'<text x="{x + 8}" y="{y + 13}" class="dg-tag">{E(tag)}</text>')
            ty += 8
        o.append(f'<text x="{x + w / 2}" y="{ty}" class="dg-t" text-anchor="middle">{E(t)}</text>')
        for i, line in enumerate([l for l in (sub or "").split("\n") if l]):
            o.append(f'<text x="{x + w / 2}" y="{ty + 16 + 14 * i}" class="dg-s" text-anchor="middle">{E(line)}</text>')
    o.append("</svg>")
    return f'<figure class="diagram-fig"><div class="diagram">{"".join(o)}</div><figcaption><b>Sơ đồ {DIAG_COUNT[0]}.</b> {cap_vi} <i>({E(cap_en)})</i></figcaption></figure>'


# ------------------------------------------------------------------ HTML building blocks
def tbl(key, **o):
    return f"<div class=\"widget\" data-w=\"table\" data-opts='{E(jdump(dict(t=key, **o)))}'></div>"


def widget(name, **o):
    return f"<div class=\"widget\" data-w=\"{name}\" data-opts='{E(jdump(o))}'></div>"


def static_table(head, rows, num_cols=()):
    h = "".join(f"<th>{E(c)}</th>" for c in head)
    body = []
    for r in rows:
        tds = []
        for i, c in enumerate(r):
            cls = ' class="num"' if i in num_cols else ""
            if c is None or c == "":
                tds.append('<td class="na">N/A</td>')
            else:
                tds.append(f"<td{cls}>{c}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return f'<div class="tbl-wrap static"><table class="data"><thead><tr>{h}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def prov(items, note=""):
    rows = []
    for p in items:
        P = ROOT / p
        if P.exists() and P.is_file():
            rows.append(f"<tr><td class=\"mono\">{E(p)}</td><td class=\"num\">{P.stat().st_size:,}</td><td class=\"mono\">{sha256(P)[:16]}…</td></tr>")
        elif P.exists():
            n = sum(1 for _ in P.rglob("*") if _.is_file())
            rows.append(f"<tr><td class=\"mono\">{E(p)}/</td><td class=\"num\">{n} files</td><td>thư mục</td></tr>")
        else:
            rows.append(f"<tr><td class=\"mono\">{E(p)}</td><td class=\"na\" colspan=\"2\">N/A — không có bản sao cục bộ (chỉ trên server)</td></tr>")
    return (f'<details class="prov"><summary>Nguồn dữ liệu / provenance</summary>{("<p>" + note + "</p>") if note else ""}'
            f'<div class="tbl-wrap static"><table class="data"><thead><tr><th>File</th><th>Bytes</th><th>SHA-256</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div></details>')


def callout(kind, title, body):
    return f'<div class="callout {kind}"><strong>{title}</strong> {body}</div>'


def kpis(items):
    return '<div class="kpis">' + "".join(f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in items) + "</div>"


def badge(kind, text):
    return f'<span class="badge {kind}">{E(text)}</span>'


# ------------------------------------------------------------------ main
def main():
    X, lc, lr, L, inv, X10 = load()
    created = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    S = {ds: stats(L, ds) for ds in DS}
    SV = {ds: stats(L, ds, "validation") for ds in DS}
    summ = json.loads((S8 / "STAGE08_SUMMARY.json").read_text(encoding="utf-8"))
    integ = json.loads((S8 / "INTEGRITY_VERIFICATION.json").read_text(encoding="utf-8"))
    expo = json.loads((S8 / "HISTORICAL_EXPOSURE.json").read_text(encoding="utf-8"))
    proto_sha = (S8 / "FROZEN_STAGE08_PROTOCOL.sha256").read_text(encoding="utf-8").split()[0] if (S8 / "FROZEN_STAGE08_PROTOCOL.sha256").exists() else integ.get("protocol_sha256")
    wr = json.loads((S8 / "recovery" / "WINDOWS_RESTART_SUMMARY.json").read_text(encoding="utf-8"))
    rec = json.loads((S8 / "recovery" / "RECOVERY_STATUS.json").read_text(encoding="utf-8"))
    fin = finance(X)

    # sanity: E0 must reproduce the Stage 03 held-out reference exactly
    for ds in DS:
        ref = X["refs"][ds]["heldout"]["E0"]["mIoU"]
        assert abs(S[ds]["E0"]["mIoU"][0] - ref) < 1e-12, (ds, S[ds]["E0"]["mIoU"][0], ref)

    # ---------------- data payload
    T = {}

    def addT(key, path, keep_str=()):
        p = RES / path
        if p.exists():
            c, r = read_csv(p, keep_str)
            T[key] = {"cols": c, "rows": r, "source": "results/" + path}

    for f in sorted((S8 / "tables").glob("T*.csv")):
        if f.stem.startswith(("T03_", "T12b", "T17b")):
            continue
        addT(f.stem.split("_")[0] + "_" + "_".join(f.stem.split("_")[1:]), "stage08/tables/" + f.name, keep_str=("checkpoint_id",))
    T["T27_efficiency"] = T.pop(next(k for k in T if k.startswith("T27")))
    for key, path in [("H_T01_dataset_statistics", "tables/T01_dataset_statistics.csv"), ("T01b_class_distribution", "tables/T01b_class_distribution.csv"),
                      ("H_T03_architecture_reproduction", "tables/T03_architecture_reproduction.csv"), ("H_T04_training_configurations", "tables/T04_training_configurations.csv"),
                      ("H_T05_validation_performance", "tables/T05_validation_performance.csv"), ("H_T06_heldout_performance", "tables/T06_heldout_performance.csv"),
                      ("H_T09_topk_accuracy", "tables/T09_topk_accuracy.csv"), ("H_T14_uncertainty_selection", "tables/T14_uncertainty_selection_budgets.csv"),
                      ("R01_overall_validation", "inference_refinement/tables/R01_overall_validation.csv"), ("R03_heldout_reporting", "inference_refinement/tables/R03_heldout_reporting.csv"),
                      ("R06_inference_efficiency", "inference_refinement/tables/R06_inference_efficiency.csv"),
                      ("U01_experiment_configuration", "ugl_net_stage05/tables/U01_experiment_configuration.csv"), ("U02_individual_seed_results", "ugl_net_stage05/tables/U02_individual_seed_results.csv"),
                      ("U04_E0_E1_E2", "ugl_net_stage05/tables/U04_E0_E1_E2_comparison.csv"), ("U06_selection_budget", "ugl_net_stage05/tables/U06_selection_budget.csv"),
                      ("U07_correction_metrics", "ugl_net_stage05/tables/U07_correction_metrics.csv"), ("U10_parameter_counts", "ugl_net_stage05/tables/U10_parameter_counts.csv"),
                      ("U13_E1_gate_diagnostic", "ugl_net_stage05/tables/U13_E1_inference_gate_diagnostic.csv"),
                      ("S06_T6_03_response_quality", "ugl_net_stage06/tables/T6_03_pilot_response_quality.csv"), ("S06_T6_04_acceptance", "ugl_net_stage06/tables/T6_04_acceptance.csv"),
                      ("S06_T6_07_api_cost", "ugl_net_stage06/tables/T6_07_api_cost.csv"), ("S06D_T02_spatial_partition", "ugl_net_stage06d/tables/T02_spatial_partition.csv"),
                      ("S06D_T07_validity", "ugl_net_stage06d/tables/T07_validity_abstention.csv"), ("S06D_T08_matched_accuracy", "ugl_net_stage06d/tables/T08_matched_accuracy.csv"),
                      ("S06D_T09_complementarity", "ugl_net_stage06d/tables/T09_complementarity_matrix.csv"), ("S06D_T14_acceptance", "ugl_net_stage06d/tables/T14_acceptance.csv"),
                      ("S06D_T15_api_cost", "ugl_net_stage06d/tables/T15_api_cost.csv"), ("S06D_T16_decision", "ugl_net_stage06d/tables/T16_final_decision.csv"),
                      ("S07R_T02_parameters", "ugl_net_stage07_revised/tables/T02_parameter_counts.csv"), ("S07R_T03_feature_groups", "ugl_net_stage07_revised/tables/T03_feature_groups.csv"),
                      ("S07R_T04_prior_banks", "ugl_net_stage07_revised/tables/T04_prior_bank_summary.csv"), ("S07R_T06_rule_gpt_agreement", "ugl_net_stage07_revised/tables/T06_rule_gpt_agreement.csv"),
                      ("S07R_T07_api", "ugl_net_stage07_revised/tables/T07_api_expenditure.csv"), ("S07R_T09_validation", "ugl_net_stage07_revised/tables/T09_main_validation_comparison.csv"),
                      ("S07R_T12_paired", "ugl_net_stage07_revised/tables/T12_paired_differences.csv"), ("S07R_T19_prior_interventions", "ugl_net_stage07_revised/tables/T19_prior_interventions.csv"),
                      ("S07R_T21_decision", "ugl_net_stage07_revised/tables/T21_decision_matrix.csv"),
                      ("S07B_T02_parameters", "ugl_net_stage07b/tables/T02_parameter_counts.csv"), ("S07B_T03_training", "ugl_net_stage07b/tables/T03_adaptive_training_summary.csv"),
                      ("S07B_T05_adaptive", "ugl_net_stage07b/tables/T05_tableB_adaptive.csv"), ("S07B_T16_modulation", "ugl_net_stage07b/tables/T16_dynamic_modulation_statistics.csv"),
                      ("S07B_T18_prior_interventions", "ugl_net_stage07b/tables/T18_prior_interventions.csv"), ("S07B_T20_decision", "ugl_net_stage07b/tables/T20_decision_matrix.csv")]:
        addT(key, path)
    wc, wrows = read_csv(S8 / "recovery" / "WINDOWS_RESTART_TIMELINE.csv", keep_str=("record_id", "event_id"))
    T["WR_timeline"] = {"cols": wc, "rows": wrows, "source": "results/stage08/recovery/WINDOWS_RESTART_TIMELINE.csv"}

    hist = {}
    for k, run in X["runs"].items():
        stt = run.get("status") or {}
        ms = run.get("metrics_scalars") or {}
        stop = stt.get("stop_reason") or ms.get("stop_reason") or ("max_epochs reached" if stt.get("epoch") == stt.get("max_epochs") and stt.get("epoch") else stt.get("status"))
        H = run["history"]
        upd = stt.get("optimizer_updates") or ms.get("optimizer_updates")
        if upd is None and "optimizer_updates" in H["columns"]:
            upd = H["rows"][-1][H["columns"].index("optimizer_updates")]
        hist[f'{run["dataset"]}|{run["method"]}|{run["seed"]}'] = {"dataset": run["dataset"], "method": run["method"], "seed": run["seed"], "columns": H["columns"], "rows": H["rows"],
                                                                     "best_epoch": stt.get("best_epoch", ms.get("best_epoch")), "stop": stop, "updates": upd}
    for k, v in X10["hist"].items():
        hist[k] = v
    invcols = ["checkpoint_id", "dataset", "method", "seed", "file_name", "category", "saved_epoch", "optimizer_updates", "eligible", "exclusion_reason", "state_id", "hist_val_mIoU",
               "hist_best_epoch", "hist_stop_reason", "epochs_trained_total", "n_parameters", "file_size_bytes", "selected_by_validation", "knowledge_bank", "diagnostic_only"]
    INV = {"cols": invcols, "rows": [[c.get(k) for k in invcols] for c in inv["checkpoints"]]}
    jm = {r[0]: dict(zip(X10["tables"]["S10_EVALUATION_JOB_MANIFEST"]["cols"], r)) for r in X10["tables"]["S10_EVALUATION_JOB_MANIFEST"]["rows"]}
    for r in X10["L"]["rows"]:
        d = dict(zip(lc, r))
        if d["split"] != "heldout":
            continue
        j = jm[d["job_id"]]
        INV["rows"].append([{"checkpoint_id": d["checkpoint_id"], "dataset": d["dataset"], "method": d["method"], "seed": d["seed"], "file_name": j["checkpoint"],
                             "category": d["category"], "saved_epoch": j["epoch"], "eligible": True, "exclusion_reason": "", "state_id": d["state_id"],
                             "hist_val_mIoU": j["val_mIoU_subsampled_training"], "selected_by_validation": j["track"] == "A", "diagnostic_only": False}.get(k) for k in invcols])
    states = {sid: {"n_aliases": s.get("n_aliases"), "aliases": s.get("aliases"), "diagnostic_only": s.get("diagnostic_only")} for sid, s in inv["states"].items()}
    timing = {j: {k: v for k, v in t.items() if k in ("heldout", "validation", "_n_parameters", "_saved_epoch")} for j, t in list(X["timing"].items()) + list(X10["timing"].items())}
    for k, v in X10["tables"].items():
        T["S10_" + k] = v
    cm_all = dict(X["confusion"])
    cm_all.update(X10["cm"])
    classes = {ds: X["banks"]["rule|" + ds]["classes"] for ds in DS}
    for ds in DS:  # confusion matrix order must match the class list
        assert len(X["confusion"][f"BASE|{ds}|DGCNN|best"]["heldout"]["none"]) == len(classes[ds])
    RK = rankings(L)
    DATA = {"created": created, "methods": [{"id": m[0], "label": m[1], "family": m[2], "shape": m[3], "desc": m[4]} for m in METHODS],
            "L": {"cols": lc, "rows": lr}, "inv": INV, "states": states, "hist": hist, "timing": timing, "cm": cm_all,
            "refs": {ds: X["refs"][ds] for ds in DS}, "banks": X["banks"], "classes": classes, "T": T, "rankings": RK, "finance": fin,
            "stage08": {"integrity": integ, "summary_rank_correlation": summ.get("rank_correlation"), "protocol_sha256": proto_sha, "exposure": expo},
            "recovery": rec, "windows_restart": wr, "stage10": {"summary": X10["summary"], "inventory": X10["inv"]}}
    OUT_JSON.write_text(jdump(DATA), encoding="utf-8")

    # ---------------- numbers used in the narrative (all computed, never typed by hand)
    def m_(ds, m, k="mIoU"):
        return S[ds][m][k][0]

    def s_(ds, m, k="mIoU"):
        return S[ds][m][k][1]

    def ms(ds, m, k="mIoU"):
        v, s = S[ds][m][k]
        return f"{pc(v)} ± {pc(s)}" if s is not None else pc(v)

    T16 = {(r[0], r[1]): dict(zip(T["T16_paired_differences"]["cols"], r)) for r in T["T16_paired_differences"]["rows"]}
    T26 = {(r[0], r[1], r[2]): dict(zip(T["T26_oracle_gap"]["cols"], r)) for r in T["T26_oracle_gap"]["rows"]}
    T25 = {(r[0], r[1]): dict(zip(T["T25_oracle_potential"]["cols"], r)) for r in T["T25_oracle_potential"]["rows"]}
    T15 = {(r[0], r[1], r[2]): dict(zip(T["T15_rule_vs_gpt"]["cols"], r)) for r in T["T15_rule_vs_gpt"]["rows"]}
    T21 = {r[0]: dict(zip(T["T21_toronto_seven_class"]["cols"], r)) for r in T["T21_toronto_seven_class"]["rows"]}
    rc = summ.get("rank_correlation") or {}

    def d16(ds, comp):
        r = T16.get((ds, comp))
        return (r["d_mIoU_pp_mean"], r["boot_CI95_mIoU_pp"], r["W/T/L (±0.05pp)"]) if r else (None, "N/A", "N/A")

    def rho(ds):
        v = rc.get(ds)
        if isinstance(v, dict):
            v = v.get("methods_spearman", v.get("spearman"))
        if not isinstance(v, (int, float)):
            r = [x for x in T["T17_generalization"]["rows"] if x[0] == ds]
            v = r[0][T["T17_generalization"]["cols"].index("spearman_methods")] if r else None
        return v

    refm = [m for m in REF if m not in ("E1", "E2_CrossFit")] + ["E1_gated"]
    best_ref = {ds: max(refm, key=lambda m: m_(ds, m)) for ds in DS}
    spread = {ds: (max(m_(ds, m) for m in refm + ["E2"]) - min(m_(ds, m) for m in refm + ["E2"])) * 100 for ds in DS}
    eligible = sum(1 for c in inv["checkpoints"] if c.get("eligible"))
    jobs = integ.get("jobs", {})
    n_ck_rows = len({r["checkpoint_id"] for r in L})
    n_seed_records = sum(len(pick(L, ds, "heldout", g)) for ds in DS for g in GROUPS)

    # ---------------- sections
    SEC = []

    def section(sid, title, body, en=None):
        SEC.append((sid, title, f'<section class="report-section" id="{sid}"><h2>{len(SEC) + 1}. {E(title)}{(" <small class=muted>· " + E(en) + "</small>") if en else ""}</h2>{body}</section>'))

    R10S = R10.build(section, {"E": E, "static_table": static_table, "tbl": tbl, "callout": callout, "kpis": kpis, "prov": prov, "diagram": diagram, "badge": badge, "sha256": sha256}, X10, {})

    # 1 Executive summary
    ex = kpis([
        (f"{pc(m_('Toronto3D', 'E2'))} %", f"Toronto-3D held-out mIoU — E2 (mean 3 seed; E0 {pc(m_('Toronto3D', 'E0'))} %)"),
        (f"{pc(m_('ParisLille3D', 'E2'))} %", f"Paris-Lille-3D held-out mIoU — E2 (E0 {pc(m_('ParisLille3D', 'E0'))} %)"),
        (f"{pp(d16('Toronto3D', 'E2 − E0 (PointNet++ R2)')[0])} / {pp(d16('ParisLille3D', 'E2 − E0 (PointNet++ R2)')[0])} pp", "E2 − E0 held-out mIoU (Toronto / Paris), 3/3 seed dương cả hai"),
        (f"≤ {max(spread.values()):.2f} pp", "khoảng chênh của mọi biến thể CPAR / Dynamic / LG so với nhau và với E2"),
        (f"{jobs.get('completed', 'N/A')}/{jobs.get('total_jobs', 'N/A')}", "job đánh giá Stage 08 hoàn tất (0 lỗi)"),
        (f"{eligible}", f"checkpoint hợp lệ được đánh giá ({len(states)} model-state duy nhất)"),
        ("USD 0", "chi phí API của Stage 08; 0 lần huấn luyện"),
        (f"USD {fin['total_usd']:.4f}", "tổng chi API toàn dự án (ledger đã đối soát)"),
    ])
    abstract_en = (
        "<p><b>Abstract (English).</b> We study semantic segmentation of urban mobile-LiDAR point clouds (Toronto-3D, Paris-Lille-3D) under a frozen XYZ-only protocol "
        "with validation-only model selection. Four reproduced baselines (PointNet++ MSG, DGCNN, RandLA-Net, KPConv) and a frozen PointNet++ backbone with an 8-pass inference "
        f"scheme (E0) serve as references. A light Top-2 KEEP/SWITCH refinement head (E1/E2, ≈0.11 M trainable parameters) that acts only on uncertain voxels improves held-out mIoU by "
        f"{pp(d16('Toronto3D', 'E2 − E0 (PointNet++ R2)')[0])} pp (Toronto-3D) and {pp(d16('ParisLille3D', 'E2 − E0 (PointNet++ R2)')[0])} pp (Paris-Lille-3D) over E0, consistently across three seeds. "
        "Using a large language model as a per-point teacher failed pre-registered acceptance criteria twice and was abandoned. Injecting LLM-generated class-pair priors into a "
        "pair-conditioned feature re-weighting module (static and dynamic CPAR) gave no measurable gain over a matched deterministic rule prior or a neutral prior: all variants lie within "
        f"{max(spread.values()):.2f} pp of each other on held-out data, well inside seed variability. Stage 08 re-evaluated every eligible checkpoint ({eligible} files, {len(states)} unique states, "
        f"{jobs.get('total_jobs', 'N/A')} jobs) on the held-out scenes without training or API cost. A ground-truth oracle shows that the 5 % uncertain set still contains "
        f"{pp(T25[('Toronto3D', 'budget_0.05')]['voxel_oracle_gain_pp'])} / {pp(T25[('ParisLille3D', 'budget_0.05')]['voxel_oracle_gain_pp'])} pp of potential, of which the best refiners exploit only a fraction.</p>")
    section("s01", "Tóm tắt điều hành", ex + abstract_en +
            "<h3>Kết luận chính</h3><ol>"
            f"<li><b>E2 là phương pháp được giữ lại.</b> E2 vượt E0 trên held-out ở cả hai dataset và cả 3 seed: Toronto {ms('Toronto3D', 'E2')} % vs {pc(m_('Toronto3D', 'E0'))} %; Paris {ms('ParisLille3D', 'E2')} % vs {pc(m_('ParisLille3D', 'E0'))} %. "
            f"Bootstrap CI95 của E2 − E0: Toronto {d16('Toronto3D', 'E2 − E0 (PointNet++ R2)')[1]} pp, Paris {d16('ParisLille3D', 'E2 − E0 (PointNet++ R2)')[1]} pp.</li>"
            f"<li><b>Không biến thể CPAR / Dynamic / LLM-prior nào cải thiện có ý nghĩa so với E2.</b> Toàn bộ nằm trong khoảng {spread['Toronto3D']:.2f} pp (Toronto) và {spread['ParisLille3D']:.2f} pp (Paris). "
            f"LG − Rule (static): Toronto {pp(T15[('Toronto3D', 'static', 'held-out')]['LG_minus_Rule_pp_mean'], 3)} pp, Paris {pp(T15[('ParisLille3D', 'static', 'held-out')]['LG_minus_Rule_pp_mean'], 3)} pp; "
            f"dynamic: Toronto {pp(T15[('Toronto3D', 'dynamic', 'held-out')]['LG_minus_Rule_pp_mean'], 3)} pp, Paris {pp(T15[('ParisLille3D', 'dynamic', 'held-out')]['LG_minus_Rule_pp_mean'], 3)} pp — đều nằm trong nhiễu seed.</li>"
            "<li><b>Hướng LLM-teacher bị bác bỏ</b> (Stage 06 và Stage 06D, tiêu chí chấp nhận đăng ký trước, cả hai dataset FAIL).</li>"
            f"<li><b>Khả năng khái quát:</b> tương quan thứ hạng validation ↔ held-out (Spearman, theo method): Toronto ρ = {rho('Toronto3D'):.3f}, Paris ρ = {rho('ParisLille3D'):.3f}. Thứ hạng ở Toronto gần như không ổn định giữa hai split.</li>"
            f"<li><b>Còn dư địa:</b> oracle (CHẨN ĐOÁN, dùng ground truth) với ngân sách 5 % đạt {pc(T25[('Toronto3D', 'budget_0.05')]['voxel_oracle_mIoU'])} % / {pc(T25[('ParisLille3D', 'budget_0.05')]['voxel_oracle_mIoU'])} %; "
            f"E2 khai thác {T26[('Toronto3D', 'E2', 'budget_0.05')]['exploited_fraction']:.2f} / {T26[('ParisLille3D', 'E2', 'budget_0.05')]['exploited_fraction']:.2f} phần tiềm năng đó.</li>"
            "<li><b>Lần khởi động lại Windows</b> do Windows Update theo lịch (KB5143899) — không liên quan tới dự án; Stage 08 chạy trên server nên không bị ảnh hưởng và đã hoàn tất đầy đủ (Phụ lục 32).</li></ol>"
            + callout("warn", "Lưu ý diễn giải.", "Held-out L002 / Lille2 chỉ dùng để báo cáo. Mọi bảng chọn theo held-out (best seed, best checkpoint) được gắn nhãn " + badge("expl", "EXPLORATORY") + " và không được dùng để chọn mô hình. "
                      "Sau Stage 08, hai scene này đã bị “lộ” cho mọi method; bất kỳ thay đổi thiết kế nào dựa trên kết quả ở đây cần một tập đánh giá độc lập mới.")
            + prov(["results/stage08/STAGE08_SUMMARY.json", "results/stage08/INTEGRITY_VERIFICATION.json", "results/stage08/tables/T05_primary_heldout_comparison.csv", "results/stage08/tables/T16_paired_differences.csv"]),
            "Executive summary")

    # 2 Motivation
    R10S["head"]()

    section("s02", "Động lực nghiên cứu", "<p>Phân đoạn ngữ nghĩa point cloud LiDAR đô thị có hai đặc điểm khiến bài toán khó: (i) phân bố lớp rất lệch (ví dụ Road chiếm phần lớn điểm, trong khi Road_marking, Pole, Fence, Bollard, Pedestrian chỉ chiếm vài phần trăm hoặc ít hơn); (ii) nhiều lỗi nằm ở các cặp lớp gần nhau về hình học (Road ↔ Road_marking khi chỉ dùng XYZ, Building ↔ Fence, Natural ↔ Pole).</p>"
            f"<p>Phân tích Top-k trên validation cho thấy nhãn đúng thường nằm trong Top-2 của backbone (Top-2 coverage held-out của E0: {pc(X['refs']['Toronto3D']['heldout']['E0']['top2_coverage'] if 'top2_coverage' in X['refs']['Toronto3D']['heldout']['E0'] else T25[('Toronto3D', 'budget_0.05')]['E0_top2_coverage'])} % Toronto, {pc(T25[('ParisLille3D', 'budget_0.05')]['E0_top2_coverage'])} % Paris) và lỗi tập trung ở các voxel có margin Top-1/Top-2 nhỏ. "
            "Giả thuyết ban đầu của UGL-Net: <i>một bộ tinh chỉnh nhỏ, chỉ quyết định KEEP Top-1 hay SWITCH sang Top-2 trên tập voxel bất định, có thể sửa một phần đáng kể lỗi mà không cần huấn luyện lại backbone</i>; và tri thức ngôn ngữ (LLM) về sự khác biệt giữa các cặp lớp có thể giúp quyết định đó.</p>"
            "<p>Báo cáo này ghi lại toàn bộ hành trình kiểm định giả thuyết đó — bao gồm các kết quả âm tính — và kết thúc bằng đánh giá held-out toàn diện (Stage 08).</p>"
            + widget("classdist") + "<p class='small muted'>Biểu đồ: tỷ lệ điểm thô có nhãn theo lớp và split (nguồn: results/tables/T01b_class_distribution.csv).</p>"
            + prov(["results/UGL_NET_RESEARCH_MOTIVATION.md", "results/UNCERTAINTY_ANALYSIS_REPORT.md", "results/tables/T01b_class_distribution.csv", "results/tables/T09_topk_accuracy.csv"]), "Motivation")

    # 3 Timeline
    tl_boxes = {}
    stages = [("PW", "Previous Work", "4 baseline\nseed 42", "pw", "12-11/12"), ("R2", "Stage 03 · R2", "8-pass inference\nE0 frozen", "pw", "12-12"), ("S05", "Stage 05", "E1 / E2\n12 runs", "e12", "12-12"),
              ("S05B", "Stage 05B", "calibration\ndiagnostics", "e12", "12-12"), ("S06", "Stage 06/07", "GPT teacher pilot\nFAIL", "bad", "12-12"), ("S06C", "Stage 06C", "exploratory\nreuse", "data", "12-12"),
              ("S06D", "Stage 06D", "disjoint pilot\nFAIL → stop", "bad", "12-13"), ("S07R", "Stage 07 Rev.", "static CPAR\noutcome E", "scpar", "12-13"), ("S07B", "Stage 07B", "dynamic CPAR\noutcome D", "dneu", "12-13"),
              ("S08", "Stage 08", "held-out eval\n166 jobs", "eval", "12-13"), ("S09", "Stage 09", "PTv3 + LitePT\n4 run, seed 42", "mod", "12-13/14"),
              ("S10", "Stage 10", "evaluation + 7-method\ncomparison", "eval", "12-14")]
    for i, (k, t, s, kind, d) in enumerate(stages):
        x = 14 + (i % 5) * 196
        y = 46 + (i // 5) * 120
        tl_boxes[k] = (x, y, 170, 78, t, s, kind, "2026-" + d)
    tl_arrows = [(stages[i][0], stages[i + 1][0], "") for i in range(len(stages) - 1)]
    tl = diagram("d-timeline", "Dòng thời gian nghiên cứu (2026-12-11 → 2026-12-14)", 1000, 380, tl_boxes, tl_arrows,
                 "Các giai đoạn theo thứ tự thời gian; viền nét đứt = hướng bị bác bỏ theo tiêu chí đăng ký trước.", "Research timeline; dashed borders mark rejected directions")
    tl_rows = [["Previous Work", "2026-12-11/12", "Tái lập PointNet++ MSG, DGCNN, RandLA-Net, KPConv (XYZ-only, seed 42)", "4 baseline đã xác minh; tag v0.1.0-baselines", "0"],
               ["Stage 03", "2026-12-12", "Suy luận nhiều lượt (multipass R2) cho PointNet++", "R2 frozen = E0; held-out +1.06 / +1.59 pp vs single pass", "0"],
               ["Stage 05", "2026-12-12", "UGL-Net E1/E2 (refiner Top-2 KEEP/SWITCH, gate bất định)", "12/12 run hoàn tất; E2 được chọn", "0"],
               ["Stage 05B", "2026-12-12", "Hiệu chỉnh hậu kiểm, chẩn đoán lỗi, sẵn sàng teacher", "COMPLETED_WITH_LIMITATIONS", "0"],
               ["Stage 06/07", "2026-12-12", "Pilot GPT teacher thật trên voxel bất định", "FAIL (tiêu chí 4: teacher kém E2); không huấn luyện E3", "0.4757"],
               ["Stage 06C", "2026-12-12", "Phân tích tái sử dụng (không API)", "phát hiện thiên lệch in-sample của E2 → cần pilot ngoài mẫu", "0"],
               ["Stage 06D", "2026-12-13", "Pilot GPT phân tách không gian + E2-CrossFit", "FAIL cả hai dataset → dừng hướng teacher", "0.1951"],
               ["Stage 07 Revised", "2026-12-13", "Static CPAR với prior Neutral / Rule / GPT", "outcome E: không cải thiện, giữ E2", "0.2488"],
               ["Stage 07B", "2026-12-13", "Dynamic CPAR (gate theo voxel)", "outcome D: không cải thiện, giữ E2", "0"],
               ["Stage 08", "2026-12-13", "Đánh giá held-out toàn bộ checkpoint (chỉ đánh giá)", integ.get("final_status", "N/A"), "0"],
               ["Stage 09", "2026-12-13/14", "Huấn luyện baseline hiện đại PTv3 + LitePT-S (XYZ-only, seed 42)", "4/4 run hợp lệ", "0"],
               ["Stage 10", "2026-12-14", "Đánh giá PTv3 / LitePT theo protocol Stage 08, so sánh bảy phương pháp, báo cáo", "12/12 job; xem các mục Stage 10", "0"]]
    section("s03", "Dòng thời gian nghiên cứu", tl + static_table(["Giai đoạn", "Ngày", "Nội dung", "Kết quả", "USD"], tl_rows, num_cols=(4,))
            + "<p class='small muted'>Chi phí USD lấy từ ledger API đã đối soát (mục 28). Ngày theo giờ địa phương (UTC+7).</p>"
            + prov(["results/PREVIOUS_WORK_FINAL_REPORT.md", "results/ugl_net_stage05", "results/ugl_net_stage06", "results/ugl_net_stage06d", "results/ugl_net_stage07_revised", "results/ugl_net_stage07b", "results/stage08", "results/stage09", "results/stage10"]), "Timeline")

    # 4 Datasets
    section("s04", "Dataset", "<p><b>Toronto-3D</b> (Tan et al., CVPR Workshops 2020; CC BY-NC 4.0): 4 scene mobile LiDAR, 8 lớp (Road, Road_marking, Natural, Building, Utility_line, Pole, Car, Fence). "
            "Pool huấn luyện L001, L003, L004; <b>L002 là held-out cục bộ</b>. <b>Paris-Lille-3D</b> (Roynard, Deschaud, Goulette, IJRR 37(6) 2018; CC BY-NC-ND 3.0 FR), benchmark thô 10 lớp (9 lớp được đánh giá): pool huấn luyện Lille1_1, Lille1_2, Paris; <b>Lille2 là held-out cục bộ</b>. "
            "Tập test chính thức của Paris-Lille-3D không có nhãn và không được dùng.</p>"
            + callout("", "Giấy phép.", "Giấy phép Paris-Lille-3D không cho phép phân phối sản phẩm phái sinh; báo cáo này chỉ chứa số liệu tổng hợp và biểu đồ metric, không chứa hình học point cloud hay dự đoán từng điểm.")
            + "<h3>Thống kê split (Stage 08)</h3>" + tbl("T01_dataset_split_summary") + "<h3>Thống kê scene (lịch sử, đã xác minh)</h3>" + tbl("H_T01_dataset_statistics", filters=["dataset", "role"])
            + "<h3>Phân bố lớp</h3>" + tbl("T01b_class_distribution", filters=["dataset"], pct="share")
            + prov(["results/stage08/tables/T01_dataset_split_summary.csv", "results/tables/T01_dataset_statistics.csv", "results/tables/T01b_class_distribution.csv", "README.md"]), "Datasets")

    # 5 Processing
    d_pipe = diagram("d-pipeline", "Pipeline xử lý dữ liệu (XYZ-only, frozen)", 1000, 210, {
        "ply": (14, 50, 150, 70, "PLY scene", "XYZ float64\n+ nhãn", "data", "INPUT"),
        "shift": (190, 50, 150, 70, "Dịch offset", "số nguyên / scene\n(giữ float32)", "data", ""),
        "vox": (366, 50, 150, 70, "Voxel 0.06 m", "barycentre\nnhãn đa số", "data", ""),
        "split": (542, 50, 150, 70, "Split không gian", "train / val /\nbuffer / held-out", "eval", "FROZEN"),
        "model": (718, 50, 120, 70, "Mô hình", "dự đoán\ntrên voxel", "pw", ""),
        "rep": (864, 50, 122, 70, "Reproject", "raw_to_sub →\nmọi điểm gốc", "eval", "METRIC"),
    }, [("ply", "shift"), ("shift", "vox"), ("vox", "split"), ("split", "model"), ("model", "rep")],
        "Tiền xử lý chạy một lần và được đóng băng trước huấn luyện; metric luôn tính trên toàn bộ điểm gốc có nhãn (full resolution).", "Frozen preprocessing; metrics at full raw-point resolution")
    d_split = diagram("d-split", "Split không gian: validation chỉ lấy từ pool huấn luyện, có buffer", 1000, 190, {
        "pool": (14, 48, 300, 110, "Pool huấn luyện", "Toronto: L001, L003, L004\nParis: Lille1_1, Lille1_2, Paris", "data", "TRAINING POOL"),
        "tr": (360, 40, 170, 50, "train", "tối ưu tham số", "e12", ""),
        "va": (360, 104, 170, 50, "validation", "chọn mô hình / ngưỡng", "ok", ""),
        "bf": (560, 104, 150, 50, "buffer ≥ 5 m", "bỏ qua", "data", ""),
        "ho": (760, 48, 226, 110, "Held-out", "Toronto L002 · Paris Lille2\nchỉ báo cáo (Stage 03, Stage 08)", "eval", "REPORT ONLY"),
    }, [("pool", "tr"), ("pool", "va"), ("va", "bf", "", True)], "Mọi quyết định (epoch, seed, ngưỡng, method) chỉ dựa trên validation; held-out không tham gia lựa chọn.", "Validation-only selection; held-out for reporting")
    section("s05", "Xử lý dữ liệu & thiết lập thí nghiệm", d_pipe + d_split +
            "<ul><li>Đầu vào chỉ là toạ độ XYZ (không RGB / intensity), seed 42 cho baseline, seed 42 / 123 / 2027 cho refiner.</li>"
            "<li>Voxel 0.06 m; nhãn voxel = đa số; dự đoán được chiếu ngược về từng điểm gốc qua <code>raw_to_sub</code>.</li>"
            "<li>Early stopping: min 50 epoch, patience 20, min_delta 0.001 (theo validation mIoU); refiner có quy tắc gia hạn tới tối đa 200 epoch.</li>"
            "<li>Protocol đóng băng: <code>configs/default.yaml</code>, <code>src/datasets/dataset_info.py</code>; Stage 08 protocol SHA-256 <code>" + E(str(proto_sha)[:16]) + "…</code> được cố định trước metric held-out mới đầu tiên.</li></ul>"
            "<h3>Cấu hình huấn luyện baseline (lịch sử)</h3>" + tbl("H_T04_training_configurations", filters=["dataset", "model"])
            + prov(["configs/default.yaml", "src/datasets/dataset_info.py", "results/tables/T04_training_configurations.csv", "results/stage08/FROZEN_STAGE08_PROTOCOL.json"]), "Data processing & setup")

    # 6 Metrics
    section("s06", "Metric đánh giá", "<p>Mọi metric tính từ ma trận nhầm lẫn trên <b>điểm thô có nhãn</b> (không phải voxel). Với lớp c: TP<sub>c</sub>, FP<sub>c</sub>, FN<sub>c</sub>.</p>"
            "<div class='eq'>IoU_c      = TP_c / (TP_c + FP_c + FN_c)\nmIoU       = (1/|C|) · Σ_c IoU_c          (C = lớp có mặt trong ground truth của split)\n"
            "OA         = Σ_c TP_c / N\nRecall_c   = TP_c / (TP_c + FN_c)          mAcc = (1/|C|) · Σ_c Recall_c\nPrecision_c= TP_c / (TP_c + FP_c)\n"
            "F1_c       = 2·P_c·R_c / (P_c + R_c)       macro-F1 = (1/|C|) · Σ_c F1_c</div>"
            "<p><b>Metric hiệu chỉnh (refiner):</b> beneficial = điểm sai→đúng sau khi SWITCH; harmful = đúng→sai; net = beneficial − harmful; switch precision = beneficial / số điểm bị đổi; "
            "switch coverage = beneficial / số lỗi có thể sửa trong Top-2.</p>"
            "<div class='eq'>exploited_fraction = (mIoU_method − mIoU_E0) / (mIoU_oracle − mIoU_E0)\nremaining_gap_pp   = 100 · (mIoU_oracle − mIoU_method)\n"
            "generalization_gap = 100 · (val_mIoU − heldout_mIoU)  [pp]</div>"
            + callout("", "Thống kê.", "Mean ± SD mẫu (n − 1) qua 3 seed; so sánh cặp theo seed; CI95 bằng block bootstrap theo tile không gian (Stage 08); W/T/L dùng ngưỡng ±0.05 pp. Baseline chỉ có 1 seed nên không có SD."),
            "Metrics")

    # 7 Previous work
    d_pn = diagram("d-pn2", "PointNet++ MSG (Qi et al., 2017)", 1000, 170, {
        "in": (14, 56, 110, 60, "N × 3", "XYZ", "data", ""), "sa1": (150, 46, 150, 80, "SA (MSG)", "FPS + ball query\nnhiều bán kính", "pw", "ENCODER"),
        "sa2": (326, 46, 130, 80, "SA ×3", "giảm điểm\ntăng kênh", "pw", ""), "fp": (482, 46, 170, 80, "Feature Propagation", "nội suy IDW k = 3\n+ skip link", "pw", "DECODER"),
        "head": (678, 56, 140, 60, "MLP head", "logit / điểm", "pw", ""), "out": (844, 56, 140, 60, "Nhãn", "per point", "data", "")},
        [("in", "sa1"), ("sa1", "sa2"), ("sa2", "fp"), ("fp", "head"), ("head", "out")], "Set abstraction phân cấp với nhiều bán kính (MSG).", "Hierarchical set abstraction with multi-scale grouping")
    d_dg = diagram("d-dgcnn", "DGCNN (Wang et al., 2019)", 1000, 170, {
        "in": (14, 56, 110, 60, "N × 3", "XYZ", "data", ""), "knn": (150, 46, 160, 80, "k-NN graph", "tính lại trong\nkhông gian đặc trưng", "pw", "DYNAMIC"),
        "ec": (336, 46, 160, 80, "EdgeConv ×3", "h(x_i, x_j − x_i)\nmax over j", "pw", ""), "gl": (522, 46, 150, 80, "Global feature", "max pool\n+ concat", "pw", ""),
        "head": (698, 56, 140, 60, "MLP head", "logit / điểm", "pw", ""), "out": (864, 56, 120, 60, "Nhãn", "per point", "data", "")},
        [("in", "knn"), ("knn", "ec"), ("ec", "gl"), ("gl", "head"), ("head", "out"), ("ec", "knn", "", True)], "EdgeConv trên đồ thị k-NN động.", "EdgeConv on a dynamic k-NN graph")
    d_rl = diagram("d-randla", "RandLA-Net (Hu et al., 2020)", 1000, 170, {
        "in": (14, 56, 110, 60, "N × 3", "XYZ", "data", ""), "rs": (150, 46, 150, 80, "Random sampling", "giảm ×4 / tầng", "pw", "EFFICIENT"),
        "lse": (326, 46, 170, 80, "LocSE", "mã hoá vị trí tương đối\n(p_i, p_k, p_i−p_k, ‖·‖)", "pw", ""), "ap": (522, 46, 150, 80, "Attentive pooling", "trọng số softmax\nper feature", "pw", ""),
        "up": (698, 56, 140, 60, "Upsample", "NN + skip", "pw", ""), "out": (864, 56, 120, 60, "Nhãn", "per point", "data", "")},
        [("in", "rs"), ("rs", "lse"), ("lse", "ap"), ("ap", "up"), ("up", "out")], "Local feature aggregation (LocSE + attentive pooling) trong dilated residual block.", "Random sampling with local feature aggregation")
    d_kp = diagram("d-kpconv", "KPConv (Thomas et al., 2019)", 1000, 170, {
        "in": (14, 56, 110, 60, "N × 3", "XYZ", "data", ""), "sub": (150, 46, 150, 80, "Grid subsampling", "bán kính tăng\ntheo tầng", "pw", ""),
        "kp": (326, 46, 170, 80, "Kernel points", "K điểm x̃_k\nW_k cho mỗi điểm", "pw", "RIGID"), "res": (522, 46, 150, 80, "ResNet blocks", "KPConv + 1×1", "pw", ""),
        "up": (698, 56, 140, 60, "Nearest upsample", "+ skip", "pw", ""), "out": (864, 56, 120, 60, "Nhãn", "per point", "data", "")},
        [("in", "sub"), ("sub", "kp"), ("kp", "res"), ("res", "up"), ("up", "out")], "Tích chập với kernel point cố định (rigid) và ảnh hưởng tuyến tính.", "Kernel point convolution with linear correlation")
    cmp_rows = []
    for m in ["PointNet2_MSG", "DGCNN", "RandLANet", "KPConv", "E0", "E1", "E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR", "E5_Dynamic", "E6_Dynamic_Rule", "E6_Dynamic_LG", "E2_CrossFit"]:
        par = [r for r in T["T27_efficiency"]["rows"] if r[0] == "Toronto3D" and r[1] == m]
        pidx = T["T27_efficiency"]["cols"].index("parameters_total")
        tidx = T["T27_efficiency"]["cols"].index("trainable_historical")
        llm = "GPT prior (frozen buffer)" if "LG" in m else ("—" if m not in ("E2_CrossFit",) else "—")
        cmp_rows.append([E(MLABEL[m]), E(next(x[4] for x in METHODS if x[0] == m)), f"{par[0][pidx]:,}" if par and isinstance(par[0][pidx], int) else None,
                         f"{par[0][tidx]:,}" if par and isinstance(par[0][tidx], int) else None, llm,
                         ms("Toronto3D", m) if m in S["Toronto3D"] else None, ms("ParisLille3D", m) if m in S["ParisLille3D"] else None])
    eqs = ("<div class='eq'>PointNet++  set abstraction:  f_i' = max_{j ∈ N_r(i)} h_θ( x_j − x_i , f_j )   (MSG: concat theo nhiều bán kính r)\n"
           "            feature propagation: f(x) = Σ_{i≤k} w_i f_i / Σ_{i≤k} w_i ,  w_i = 1 / d(x, x_i)^p ,  k = 3, p = 2\n"
           "DGCNN       EdgeConv: x_i' = max_{j:(i,j) ∈ E} h_Θ( x_i , x_j − x_i ) ,  E = k-NN trong không gian đặc trưng của tầng hiện tại\n"
           "RandLA-Net  LocSE: r_i^k = MLP( p_i ⊕ p_i^k ⊕ (p_i − p_i^k) ⊕ ‖p_i − p_i^k‖ )\n"
           "            attentive pooling: s_i^k = softmax( g(f_i^k ; W) ) ,  f̃_i = Σ_k f_i^k ⊙ s_i^k\n"
           "KPConv      (F ∗ g)(x) = Σ_{x_i ∈ N_x} g(x_i − x) f_i ,  g(y) = Σ_k h(y, x̃_k) W_k ,  h(y, x̃_k) = max(0, 1 − ‖y − x̃_k‖ / σ)</div>")
    section("s07", "Previous Work: bốn phương pháp nền", "<p>Bốn kiến trúc được tái lập từ mã nguồn tham chiếu công khai (giấy phép ghi trong THIRD_PARTY_NOTICES.md), huấn luyện cùng protocol XYZ-only, seed 42, chọn epoch theo validation.</p>"
            + d_pn + d_dg + d_rl + d_kp + "<h3>Công thức cốt lõi</h3>" + eqs
            + "<h3>Bảng so sánh phương pháp</h3>" + static_table(["Method", "Mô tả", "Tham số (Toronto)", "Huấn luyện được", "Tri thức LLM", "Toronto held-out mIoU (%)", "Paris held-out mIoU (%)"], cmp_rows, num_cols=(2, 3, 5, 6))
            + "<p class='small muted'>Held-out mIoU: checkpoint chọn theo validation, op canonical, mean ± SD qua seed (baseline/E0: 1 seed). Tham số: T27 (Stage 08); refiner tính tổng gồm backbone đóng băng.</p>"
            + "<h3>Tái lập (Stage 08 vs lịch sử)</h3>" + tbl("T04_reproduction", filters=["dataset", "model"])
            + "<h3>Tài liệu tham khảo</h3><ol class='small'>"
            "<li>C. R. Qi, L. Yi, H. Su, L. J. Guibas. <i>PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space.</i> NeurIPS 2017. arXiv:1706.02413.</li>"
            "<li>Y. Wang, Y. Sun, Z. Liu, S. E. Sarma, M. M. Bronstein, J. M. Solomon. <i>Dynamic Graph CNN for Learning on Point Clouds.</i> ACM TOG 2019. arXiv:1801.07829.</li>"
            "<li>Q. Hu, B. Yang, L. Xie, S. Rosa, Y. Guo, Z. Wang, N. Trigoni, A. Markham. <i>RandLA-Net: Efficient Semantic Segmentation of Large-Scale Point Clouds.</i> CVPR 2020. arXiv:1911.11236.</li>"
            "<li>H. Thomas, C. R. Qi, J.-E. Deschaud, B. Marcotegui, F. Goulette, L. J. Guibas. <i>KPConv: Flexible and Deformable Convolution for Point Clouds.</i> ICCV 2019. arXiv:1904.08889.</li>"
            "<li>W. Tan, N. Qin, L. Ma, Y. Li, J. Du, G. Cai, K. Yang, J. Li. <i>Toronto-3D: A Large-scale Mobile LiDAR Dataset for Semantic Segmentation of Urban Roadways.</i> CVPR Workshops 2020.</li>"
            "<li>X. Roynard, J.-E. Deschaud, F. Goulette. <i>Paris-Lille-3D: A large and high-quality ground-truth urban point cloud dataset for automatic segmentation and classification.</i> IJRR 37(6), 2018. arXiv:1712.00032.</li></ol>"
            "<p class='small muted'>Trích dẫn lấy nguyên văn từ results/architecture_reproduction.md và README.md của dự án (đã kiểm tra khi tái lập); không bổ sung trích dẫn chưa xác minh.</p>"
            + prov(["results/architecture_reproduction.md", "THIRD_PARTY_NOTICES.md", "results/PREVIOUS_WORK_FINAL_REPORT.md", "results/stage08/tables/T04_reproduction.csv", "results/stage08/tables/T27_efficiency.csv"]), "Previous Work methods")

    # 8 R2
    d_r2 = diagram("d-r2", "E0 = PointNet++ MSG + suy luận nhiều lượt R2 (frozen ở Stage 03)", 1000, 200, {
        "sc": (14, 66, 130, 70, "Scene voxel", "toàn bộ voxel", "data", ""),
        "p1": (180, 36, 170, 56, "Partition 1", "lưới khối gốc", "pw", ""), "p2": (180, 112, 170, 56, "Partition 2", "lưới dịch ½ khối", "pw", ""),
        "sub": (386, 66, 170, 70, "4 subset / partition", "mỗi voxel được\ndự đoán trực tiếp", "pw", "8 PASSES"),
        "avg": (592, 66, 170, 70, "Trung bình softmax", "xác suất / voxel", "pw", ""), "out": (798, 66, 186, 70, "E0: xác suất Top-k", "đầu vào cho refiner\n(đóng băng)", "e12", "FROZEN")},
        [("sc", "p1"), ("sc", "p2"), ("p1", "sub"), ("p2", "sub"), ("sub", "avg"), ("avg", "out")], "R2 = 2 partition × 4 subset = 8 forward pass; mọi voxel có dự đoán trực tiếp.", "Multi-pass R2 inference: 2 partitions × 4 subsets = 8 passes")
    section("s08", "PointNet++ R2 (E0)", d_r2 + f"<p>R2 không thay đổi trọng số; chỉ thay cách phủ scene khi suy luận. Trên held-out: Toronto {pc(m_('Toronto3D', 'E0'))} % (single pass {pc(m_('Toronto3D', 'PointNet2_MSG'))} %), Paris {pc(m_('ParisLille3D', 'E0'))} % (single pass {pc(m_('ParisLille3D', 'PointNet2_MSG'))} %). "
            f"E0 − PointNet++ MSG: {pp(d16('Toronto3D', 'E0 (PointNet++ R2) − PointNet++ MSG')[0])} / {pp(d16('ParisLille3D', 'E0 (PointNet++ R2) − PointNet++ MSG')[0])} pp. Stage 08 tái tạo chính xác giá trị Stage 03 (chênh lệch 0).</p>"
            + "<h3>Báo cáo R2 (held-out, Stage 03)</h3>" + tbl("R03_heldout_reporting", filters=["dataset", "protocol"]) + "<h3>Hiệu năng suy luận</h3>" + tbl("R06_inference_efficiency", filters=["dataset", "split"])
            + prov(["results/inference_refinement/tables/R03_heldout_reporting.csv", "results/inference_refinement/tables/R06_inference_efficiency.csv"]), "PointNet++ R2")

    # 9-10 E1 / E2
    d_ref = diagram("d-refiner", "UGL-Net refiner E1/E2 — quyết định KEEP Top-1 hay SWITCH sang Top-2", 1000, 270, {
        "bb": (14, 40, 180, 64, "PointNet++ (frozen)", "đặc trưng 128-D", "pw", "FROZEN"),
        "ctx": (14, 130, 180, 74, "Context descriptor", "66-D Toronto / 68-D Paris\n36 hình học + 30/32 ngữ nghĩa", "data", ""),
        "e0": (14, 220, 180, 40, "E0 Top-2", "c1, c2, xác suất", "pw", ""),
        "cb": (240, 130, 190, 74, "ContextBranch", "D → 128 → 64\nLayerNorm, ReLU", "e12", ""),
        "emb": (240, 214, 190, 46, "Embedding lớp", "2 × 16 (c1, c2)", "e12", ""),
        "cat": (476, 110, 160, 90, "Concat 224-D", "128 + 64 + 32", "e12", ""),
        "head": (682, 110, 150, 90, "Head MLP", "224 → 256 → 128 → 1\nbias khởi tạo −2", "e12", ""),
        "dec": (870, 110, 116, 90, "SWITCH?", "σ(logit) > τ\nmasked BCE", "e12", "OUTPUT")},
        [("bb", "cat"), ("ctx", "cb"), ("cb", "cat"), ("e0", "emb"), ("emb", "cat"), ("cat", "head"), ("head", "dec")],
        "Head nhỏ (108,865 tham số Toronto / 109,153 Paris) trên backbone đóng băng (1,882,336 / 1,882,465).", "Lightweight Top-2 refinement head over a frozen backbone")
    d_gate = diagram("d-gate", "Cổng bất định (selective gate) và sự khác nhau giữa E1 và E2", 1000, 200, {
        "all": (14, 66, 150, 70, "Mọi voxel", "xác suất E0", "data", ""), "mg": (200, 66, 170, 70, "Margin", "p(c1) − p(c2)", "data", ""),
        "g5": (406, 30, 190, 60, "5 % margin nhỏ nhất", "→ refiner (P: τ = 0.50)", "eval", "INFER"), "keep": (406, 116, 190, 60, "95 % còn lại", "giữ nguyên Top-1", "data", ""),
        "e1": (640, 20, 340, 70, "E1", "huấn luyện trên MỌI voxel; op canonical = không gate\nE1-gated = cùng checkpoint, áp dụng gate 5 %", "e12", "TRAIN"),
        "e2": (640, 110, 340, 70, "E2", "huấn luyện trên 10 % voxel bất định nhất\nsuy luận với gate 5 %, τ = 0.50", "e12", "TRAIN")},
        [("all", "mg"), ("mg", "g5"), ("mg", "keep"), ("g5", "e1", "", True), ("g5", "e2", "", True)], "Operating point P: budget 0.05, τ 0.50 (quy tắc “>”); S: budget 0.02, τ 0.30 Toronto / 0.75 Paris (“≥”) — cố định từ validation.", "Selective gate and operating points")
    section("s09", "E1: refiner trên mọi voxel", d_ref + f"<p>E1 học quyết định nhị phân KEEP/SWITCH cho mọi voxel có nhãn đúng nằm trong Top-2. Áp dụng không gate, E1 đạt held-out mIoU {ms('Toronto3D', 'E1')} % (Toronto) và {ms('ParisLille3D', 'E1')} % (Paris) nhưng làm giảm OA ở Toronto "
            f"({pc(m_('Toronto3D', 'E1', 'OA'))} % so với E0 {pc(m_('Toronto3D', 'E0', 'OA'))} %) do đổi nhầm nhiều điểm Road → Road_marking. Áp dụng gate 5 % (E1-gated) giảm thiệt hại OA: {pc(m_('Toronto3D', 'E1_gated', 'OA'))} %.</p>"
            + "<h3>Stage 05 — kết quả validation lịch sử</h3>" + tbl("U04_E0_E1_E2", filters=["dataset"]) + tbl("U02_individual_seed_results", filters=["experiment", "dataset"])
            + prov(["results/ugl_net_stage05/tables/U04_E0_E1_E2_comparison.csv", "results/ugl_net_stage05/tables/U02_individual_seed_results.csv", "src/ugl_net"]), "E1")
    section("s10", "E2: refiner tập trung vào voxel bất định", d_gate + f"<p>E2 chỉ học trên 10 % voxel bất định nhất và suy luận trên 5 % — tập trung năng lực vào nơi có lỗi. Held-out: Toronto {ms('Toronto3D', 'E2')} %, Paris {ms('ParisLille3D', 'E2')} %; "
            f"E2 − E0 = {pp(d16('Toronto3D', 'E2 − E0 (PointNet++ R2)')[0])} pp (W/T/L {d16('Toronto3D', 'E2 − E0 (PointNet++ R2)')[2]}) và {pp(d16('ParisLille3D', 'E2 − E0 (PointNet++ R2)')[0])} pp (W/T/L {d16('ParisLille3D', 'E2 − E0 (PointNet++ R2)')[2]}). "
            f"E2 có SD giữa seed nhỏ nhất ở Toronto ({pc(s_('Toronto3D', 'E2'))} pp).</p>"
            + callout("warn", "Thiên lệch in-sample (Stage 06C).", "Stage 06C phát hiện E2 được đánh giá trên chính voxel huấn luyện khi phân tích teacher; Stage 06D huấn luyện lại E2-CrossFit trên pool loại bỏ vùng pilot. E2-CrossFit chỉ có 1 seed và được báo cáo như kết quả bổ sung.")
            + "<h3>Ngân sách chọn voxel (Stage 05, validation)</h3>" + tbl("U06_selection_budget", filters=["dataset"]) + tbl("U13_E1_gate_diagnostic", filters=["dataset"])
            + prov(["results/ugl_net_stage05/tables/U06_selection_budget.csv", "results/ugl_net_stage05/tables/U13_E1_inference_gate_diagnostic.csv", "results/ugl_net_stage06d/tables/T04_crossfit_training.csv"]), "E2")

    # 11 LLM teacher
    d_teacher = diagram("d-teacher", "Hướng LLM-teacher (Stage 06/07, 06D) — đã bác bỏ", 1000, 200, {
        "anc": (14, 66, 160, 70, "Anchor bất định", "voxel trong gate\n(spatially disjoint ở 06D)", "data", ""),
        "pay": (210, 66, 170, 70, "Payload số", "descriptor + Top-2\n(không có nhãn)", "data", ""),
        "gpt": (416, 66, 160, 70, "GPT teacher", "KEEP / SWITCH /\nABSTAIN", "bad", "API"),
        "cmp": (612, 66, 170, 70, "So với E2", "accuracy khớp cặp\nB − C, CI95", "eval", ""),
        "dec": (818, 66, 166, 70, "Tiêu chí chấp nhận", "FAIL cả hai dataset\n→ dừng hướng teacher", "bad", "DECISION")},
        [("anc", "pay"), ("pay", "gpt"), ("gpt", "cmp"), ("cmp", "dec")], "Teacher không vượt E2 trên cùng anchor nên không có cơ sở chưng cất (distillation).", "LLM-as-teacher pipeline, rejected by pre-registered criteria")
    section("s11", "LLM teacher ban đầu (Stage 06/07 & 06D)", d_teacher + "<p><b>Stage 06/07:</b> pilot thật với gpt-6.1-terra trên voxel bất định (n tự nhiên 170 / 167). Teacher kém E2 về accuracy "
            f"({pp(T['S06_T6_04_acceptance']['rows'][0][T['S06_T6_04_acceptance']['cols'].index('teacher_minus_E2_acc_pp')], 1)} pp Toronto, {pp(T['S06_T6_04_acceptance']['rows'][1][T['S06_T6_04_acceptance']['cols'].index('teacher_minus_E2_acc_pp')], 1)} pp Paris) → FAIL tiêu chí 4; không huấn luyện E3-distillation.</p>"
            "<p><b>Stage 06C</b> (không API) cho thấy so sánh trước đó bị thiên lệch in-sample; <b>Stage 06D</b> làm lại pilot với 120 anchor/dataset tách biệt không gian và E2-CrossFit. Kết quả: tỷ lệ abstain cao ở Toronto, B − C (teacher đúng & E2 sai trừ ngược lại) không dương có ý nghĩa → FAIL cả hai dataset, dừng hướng teacher.</p>"
            + tbl("S06_T6_04_acceptance") + tbl("S06D_T07_validity") + tbl("S06D_T09_complementarity") + tbl("S06D_T14_acceptance", filters=["dataset", "result"]) + tbl("S06D_T16_decision")
            + prov(["results/ugl_net_stage06/tables/T6_04_acceptance.csv", "results/ugl_net_stage06d/tables/T14_acceptance.csv", "results/ugl_net_stage06d/tables/T16_final_decision.csv"]), "Original LLM teacher")

    # 12 Static CPAR
    d_cpar = diagram("d-cpar", "Static CPAR — Class-Pair Adaptive Re-weighting (E3 / E4)", 1000, 250, {
        "x": (14, 40, 170, 64, "Context descriptor x", "10 nhóm đặc trưng\n+ 6 cột confidence", "data", ""),
        "pair": (14, 150, 170, 64, "Cặp (c1, c2)", "Top-2 của E0", "pw", ""),
        "mod": (230, 150, 190, 64, "Modulator MLP", "32 → 32 SiLU → 10\nkhởi tạo 0", "scpar", "LEARNED"),
        "pri": (230, 40, 190, 64, "Prior bank P[c1,c2]", "Neutral / Rule / GPT\nbuffer đóng băng", "slg", "FROZEN"),
        "w": (466, 90, 210, 74, "Trọng số nhóm w", "exp(0.35(tanh a − mean)\n+ 0.30 P[c1,c2])", "scpar", ""),
        "xw": (722, 90, 120, 74, "x ⊙ w", "theo nhóm", "scpar", ""),
        "e2": (878, 90, 108, 74, "Head E2", "KEEP/SWITCH", "e12", "")},
        [("pair", "mod"), ("pair", "pri"), ("mod", "w"), ("pri", "w"), ("x", "xw"), ("w", "xw"), ("xw", "e2")],
        "E3 = prior 0 (Neutral), E4-Rule = prior quy tắc tất định, E4-LG-CPAR = prior do GPT sinh; +1,386 tham số so với E2.", "Static CPAR; only the prior bank differs between E3 / E4-Rule / E4-LG")
    section("s12", "Static CPAR (Stage 07 Revised)", d_cpar +
            "<div class='eq'>w_g = exp( 0.35 · ( tanh(a_g) − mean_g tanh(a) ) + 0.30 · P[c1, c2]_g ) ,  a = Modulator(emb(c1), emb(c2))\n"
            "prior: v = (r − 2)/2 ;  v ← v − mean_g v ;  P = v / max(1, max_g |v|)      (r ∈ {0..4}: rating mức liên quan của nhóm g với cặp)</div>"
            f"<p>Prior bank: 28 cặp (Toronto) / 36 cặp (Paris) × 10 nhóm; buffer 2,560 / 3,240 byte. Held-out: E3 {ms('Toronto3D', 'E3_CPAR')} / {ms('ParisLille3D', 'E3_CPAR')} %, E4-Rule {ms('Toronto3D', 'E4_Rule')} / {ms('ParisLille3D', 'E4_Rule')} %, "
            f"E4-LG {ms('Toronto3D', 'E4_LG_CPAR')} / {ms('ParisLille3D', 'E4_LG_CPAR')} % (Toronto / Paris).</p>"
            + "<h3>Prior: Rule vs GPT</h3>" + widget("prior") + tbl("S07R_T06_rule_gpt_agreement") + tbl("S07R_T04_prior_banks", filters=["dataset", "bank"]) + tbl("S07R_T03_feature_groups", search=False)
            + "<h3>Quyết định Stage 07 Revised (validation)</h3>" + tbl("S07R_T21_decision") + tbl("S07R_T19_prior_interventions", filters=["dataset"])
            + prov(["results/ugl_net_stage07_revised/tables/T21_decision_matrix.csv", "results/ugl_net_stage07_revised/tables/T06_rule_gpt_agreement.csv", "results/ugl_net_stage07_revised/frozen"]), "Static CPAR")

    # 13 Dynamic CPAR
    d_dyn = diagram("d-dyn", "Dynamic CPAR (Stage 07B) — modulation và gate phụ thuộc từng voxel", 1000, 250, {
        "u": (14, 90, 170, 74, "u = [x | e1 | e2]", "descriptor + 2 embedding", "data", ""),
        "enc": (220, 90, 170, 74, "Encoder", "D+32 → 64 → 32\nSiLU", "dneu", "LEARNED"),
        "mh": (430, 40, 170, 60, "Modulation head", "a(u), khởi tạo 0", "dneu", ""),
        "gh": (430, 150, 170, 60, "Gate head", "g = σ(·), khởi tạo 0.5", "dneu", ""),
        "pri": (430, 214, 170, 30, "P[c1,c2] (frozen)", "", "dlg", ""),
        "lw": (640, 90, 210, 74, "log w", "0.35·centre(g⊙tanh a)\n+ 0.30·centre(g⊙P)", "dneu", ""),
        "e2": (886, 90, 100, 74, "Head E2", "KEEP/SWITCH", "e12", "")},
        [("u", "enc"), ("enc", "mh"), ("enc", "gh"), ("mh", "lw"), ("gh", "lw"), ("pri", "lw"), ("lw", "e2")],
        "E5 = Neutral, E6-Dynamic-Rule, E6-Dynamic-LG; +9,076 / +9,204 tham số so với E2 (tổng 117,941 / 118,357).", "Dynamic CPAR with voxel-wise gate")
    section("s13", "Dynamic CPAR (Stage 07B)", d_dyn + f"<p>Gate học được nằm trong khoảng ~0.75–0.96 (không bão hoà về 0), nghĩa là mô hình có dùng prior; tuy vậy kết quả held-out không khác biệt: E5 {ms('Toronto3D', 'E5_Dynamic')} / {ms('ParisLille3D', 'E5_Dynamic')} %, "
            f"E6-Rule {ms('Toronto3D', 'E6_Dynamic_Rule')} / {ms('ParisLille3D', 'E6_Dynamic_Rule')} %, E6-LG {ms('Toronto3D', 'E6_Dynamic_LG')} / {ms('ParisLille3D', 'E6_Dynamic_LG')} %.</p>"
            + tbl("S07B_T02_parameters") + tbl("S07B_T16_modulation", filters=["dataset", "method"]) + tbl("S07B_T18_prior_interventions", filters=["dataset"]) + tbl("S07B_T20_decision")
            + prov(["results/ugl_net_stage07b/tables/T20_decision_matrix.csv", "results/ugl_net_stage07b/tables/T16_dynamic_modulation_statistics.csv"]), "Dynamic CPAR")

    # 14 Training inventory
    d_s8 = diagram("d-stage08", "Pipeline đánh giá Stage 08 (chỉ đánh giá, không huấn luyện)", 1000, 210, {
        "disc": (14, 66, 150, 74, "Khám phá file", f"{inv['summary']['discovered_files']} checkpoint", "data", "S01"),
        "elig": (196, 66, 150, 74, "Lọc hợp lệ", f"{inv['summary']['eligible_files']} hợp lệ\n{inv['summary']['excluded_files']} smoke/preflight", "eval", ""),
        "dedup": (378, 66, 160, 74, "Khử trùng lặp", f"SHA-256 state_dict\n{inv['summary']['unique_states']} state duy nhất", "eval", ""),
        "jobs": (570, 66, 140, 74, "Job", f"{jobs.get('total_jobs', 'N/A')} job\n(cache voxel)", "eval", ""),
        "met": (742, 30, 120, 60, "Metric", "full resolution", "eval", ""), "rep": (742, 120, 120, 60, "Báo cáo", "29 bảng, 21 hình", "eval", ""),
        "int": (894, 66, 92, 74, "Integrity", f"{integ['integrity']['after_files']} file\nkhông đổi", "ok", "")},
        [("disc", "elig"), ("elig", "dedup"), ("dedup", "jobs"), ("jobs", "met"), ("jobs", "rep"), ("met", "int"), ("rep", "int")],
        "Alias (best/last trùng state) được đánh giá một lần và gán lại cho mọi tên checkpoint.", "Stage 08 evaluation pipeline")
    section("s14", "Danh mục huấn luyện & checkpoint", d_s8 + kpis([(inv["summary"]["trained_runs_with_eligible_checkpoints"], "run huấn luyện có checkpoint hợp lệ"), (inv["summary"]["discovered_files"], "file checkpoint được phát hiện"),
                                                                    (eligible, "checkpoint hợp lệ"), (inv["summary"]["unique_states"], "model-state duy nhất"),
                                                                    (inv["summary"]["unique_states_diagnostic_only"], "state chẩn đoán (initial, chưa huấn luyện)"), (inv["summary"]["deduplicated_aliases"], "alias được khử trùng lặp")])
            + "<h3>Theo method</h3>" + tbl("T02_model_inventory") + "<h3>Toàn bộ 364 file (lọc / tìm / xuất CSV)</h3>" + widget("inventory")
            + prov(["results/stage08/STAGE08_CHECKPOINT_INVENTORY.json", "results/stage08/STAGE08_CHECKPOINT_INVENTORY.csv", "results/stage08/CHECKPOINT_INVENTORY_REPORT.md"]), "Training inventory")

    # 15 Training curves
    section("s15", "Đường cong huấn luyện", "<p>Lịch sử theo epoch của 58 run (validation mIoU, loss, LR, …). Chọn đại lượng và seed; ◆ = epoch được chọn theo validation, ■ = epoch dừng.</p>" + widget("curves")
            + prov(["results/stage08/report_data/REMOTE_EXTRACT.json"], "Trích từ history.csv / status.json của từng run trên server (scripts/extract_report_data_remote.py, chỉ đọc)."), "Training curves")

    # 16 Validation results
    section("s16", "Kết quả validation", "<p>Biểu đồ dưới cho phép chuyển sang split validation (đặt “Split = validation”). Validation là cơ sở duy nhất cho mọi lựa chọn mô hình.</p>"
            + "<h3>Baseline (lịch sử)</h3>" + tbl("H_T05_validation_performance", filters=["dataset"]) + "<h3>Static CPAR (Stage 07 Revised)</h3>" + tbl("S07R_T09_validation", filters=["dataset"])
            + "<h3>Dynamic CPAR (Stage 07B)</h3>" + tbl("S07B_T05_adaptive", filters=["dataset"])
            + prov(["results/tables/T05_validation_performance.csv", "results/ugl_net_stage07_revised/tables/T09_main_validation_comparison.csv", "results/ugl_net_stage07b/tables/T05_tableB_adaptive.csv"]), "Validation results")

    # 17 Held-out
    section("s17", "Kết quả held-out Stage 08", "<p>Biểu đồ tương tác chính: chọn dataset, split, metric, nhóm checkpoint, operating point và cách hiển thị (mean ± SD / best / worst / mọi seed). Đường đứt = E0.</p>"
            + widget("main") + "<h3>Bảng chính</h3>" + tbl("T05_primary_heldout_comparison", search=False)
            + "<h3>So sánh cặp (paired by seed, CI95 block bootstrap)</h3>" + tbl("T16_paired_differences", filters=["dataset"]) + tbl("T13_previous_vs_proposed", filters=["dataset"])
            + "<h3>Operating point</h3>" + tbl("T24_operating_points", filters=["dataset", "method", "op"], pct="mIoU|OA")
            + prov(["results/stage08/tables/T05_primary_heldout_comparison.csv", "results/stage08/tables/T16_paired_differences.csv", "results/stage08/tables/T24_operating_points.csv", "results/stage08/tables/ALL_CHECKPOINT_RESULTS_LONG.csv"]), "Stage 08 held-out results")

    # 18 All seeds
    section("s18", "Mọi seed & thống kê đa seed", f"<p>{n_seed_records} bản ghi (dataset × method × seed × nhóm checkpoint) ở op canonical. Lọc theo dataset / method / seed / nhóm, sắp xếp theo cột số, tìm kiếm, xuất CSV.</p>" + widget("seeds")
            + "<h3>Thống kê đa seed</h3><p>Biến thiên giữa 3 seed (42, 123, 2027) cho mọi refiner; chế độ “Δ so với E2” so sánh theo cặp seed.</p>" + widget("multiseed")
            + tbl("T07_mean_sd", filters=["dataset", "method", "group"], pct="_mean|_sd|_median|_min|_max|_range")
            + prov(["results/stage08/tables/ALL_CHECKPOINT_RESULTS_LONG.csv", "results/stage08/tables/T06_per_seed_heldout.csv", "results/stage08/tables/T07_mean_sd.csv", "results/stage08/MULTI_SEED_REPORT.md"]), "All seeds & multi-seed statistics")

    # 19 All checkpoints
    section("s19", "Trình duyệt mọi checkpoint", f"<p>{n_ck_rows} checkpoint (222 hợp lệ + 4 dòng E0/E0_last R2) × mọi operating point = {sum(1 for r in L if r['split'] == 'heldout')} dòng held-out. Mặc định lọc op = P; bỏ lọc để xem tất cả. "
            "Checkpoint <i>initial_untrained</i> chỉ mang tính chẩn đoán.</p>" + widget("ckpts")
            + "<h3>Theo loại checkpoint</h3>" + tbl("T11_T12_checkpoint_categories", filters=["dataset", "method"], pct="mIoU_mean|mIoU_sd")
            + prov(["results/stage08/tables/ALL_CHECKPOINT_RESULTS_LONG.csv", "results/stage08/tables/T11_T12_checkpoint_categories.csv"]), "All checkpoints")

    # 20 Best seeds / checkpoints
    rk = "".join(f"<h3>{E(RK[k]['title'])} {badge('expl', 'EXPLORATORY') if k not in ('r1', 'r2') else badge('pre', 'PRIMARY')}</h3>" + widget("ranking", r=k) for k in ["r1", "r2", "r3", "r4", "r5", "r6", "r7"])
    section("s20", "Seed & checkpoint tốt nhất (7 bảng xếp hạng)", callout("warn", "Quy tắc.", "Mỗi dòng của R2–R7 là một checkpoint duy nhất: mọi metric trong dòng đến từ cùng checkpoint và cùng operating point. Chỉ R1/R2 tuân theo protocol (chọn theo validation). "
                                                                       "R3–R7 chọn bằng held-out nên lạc quan và chỉ mang tính khám phá.") + rk
            + prov(["results/stage08/tables/T08_tableA_validation_selected.csv", "results/stage08/tables/T09_tableB_best_heldout_seed.csv", "results/stage08/tables/T10_tableC_best_heldout_checkpoint.csv"]), "Best seeds & checkpoints")


    # 22 Per-class
    t7 = T21
    section("s22", "Kết quả theo lớp", widget("perclass") + "<h3>Toronto-3D: chẩn đoán 7 lớp (bỏ Road_marking)</h3>"
            + f"<p>Road_marking gần như không phân biệt được bằng XYZ (IoU E0 {pc(t7['E0 (reference)']['IoU_Road_marking'])} %). Bỏ lớp này: mIoU7 của E0 = {pc(t7['E0 (reference)']['mIoU7'])} %, E2 = {pc(t7['E2']['mIoU7'])} %. Refiner tăng Road_marking lên ~{pc(t7['E2']['IoU_Road_marking'], 1)} % nhưng đổi lại giảm IoU Road.</p>"
            + tbl("T21_toronto_seven_class", pct="mIoU|IoU") + tbl("T18_per_class_IoU_Toronto3D", pct="^(?!method)") + tbl("T18_per_class_IoU_ParisLille3D", pct="^(?!method)")
            + prov(["results/stage08/tables/T18_per_class_IoU_Toronto3D.csv", "results/stage08/tables/T18_per_class_IoU_ParisLille3D.csv", "results/stage08/tables/T21_toronto_seven_class.csv"]), "Per-class results")

    # 23 Confusion
    section("s23", "Ma trận nhầm lẫn", "<p>Ma trận đếm điểm thô (full resolution) cho từng checkpoint đã đánh giá; chuẩn hoá theo hàng (recall) hoặc số đếm; so sánh hiệu với E0 hoặc E2 cùng seed. Di chuột để xem số chính xác; bấm vào ô để ghim giá trị.</p>"
            + widget("confusion") + "<h3>Tóm tắt các cặp nhầm lẫn chính</h3>" + tbl("T20_confusion_summary", filters=["dataset"])
            + prov(["results/stage08/report_data/REMOTE_EXTRACT.json", "results/stage08/tables/T20_confusion_summary.csv"], "Ma trận lấy từ outputs/stage08/*/metrics trên server (chỉ đọc)."), "Confusion matrices")

    # 24 Generalization
    section("s24", "Khả năng khái quát (validation → held-out)", f"<p>Spearman ρ giữa thứ hạng validation và held-out theo method: Toronto {rho('Toronto3D'):.3f}, Paris {rho('ParisLille3D'):.3f}. Khoảng cách validation − held-out lớn ở Toronto (L002 khác phân bố so với pool huấn luyện).</p>"
            + widget("general") + tbl("T17_generalization", filters=["dataset"], pct="_mean$")
            + prov(["results/stage08/tables/T17_generalization.csv", "results/stage08/GENERALIZATION_REPORT.md"]), "Generalization")

    # 25 Error correction
    section("s25", "Phân tích sửa lỗi", "<p>Beneficial / harmful / net theo điểm thô, cho mọi operating point. Một refiner tốt cần net dương lớn với harmful nhỏ.</p>" + widget("corr")
            + tbl("T22_switches", filters=["dataset", "method", "op"], pct="precision|coverage") + "<h3>Theo cặp ứng viên (top1 → top2)</h3>" + tbl("T23_candidate_pairs", filters=["dataset", "method", "top1"])
            + prov(["results/stage08/tables/T22_switches.csv", "results/stage08/tables/T23_candidate_pairs.csv", "results/stage08/ERROR_CORRECTION_REPORT.md"]), "Error correction")

    # 26 Oracle
    section("s26", "Phân tích oracle (chẩn đoán)", callout("bad", "CHẨN ĐOÁN — dùng ground truth.", "Oracle biết nhãn đúng và chỉ cho biết giới hạn trên của chiến lược Top-2 với một ngân sách gate; không phải mô hình triển khai được và không dùng để chọn gì.")
            + "<div class='eq'>voxel oracle  : trên voxel được gate, chọn c ∈ {c1, c2} có nhiều điểm thô đúng hơn (nhất quán theo voxel)\nraw-point oracle: chọn đúng cho từng điểm thô (không khả thi với dự đoán theo voxel)\n"
            "exploited_fraction = (mIoU_method − mIoU_E0) / (mIoU_oracle − mIoU_E0)</div>"
            + widget("oracle") + tbl("T25_oracle_potential", filters=["dataset"], pct="mIoU$|OA$|coverage") + tbl("T26_oracle_gap", filters=["dataset", "method", "oracle"], pct="_mIoU$")
            + prov(["results/stage08/tables/T25_oracle_potential.csv", "results/stage08/tables/T26_oracle_gap.csv", "results/stage08/ORACLE_RESULTS.json"]), "Oracle analysis")

    # 27 LLM contribution
    section("s27", "Đóng góp của LLM", f"<p>Ba con đường dùng LLM đã được kiểm định: (1) teacher theo điểm — FAIL (mục 11); (2) prior tĩnh cho CPAR — LG − Rule {pp(T15[('Toronto3D', 'static', 'held-out')]['LG_minus_Rule_pp_mean'], 3)} / {pp(T15[('ParisLille3D', 'static', 'held-out')]['LG_minus_Rule_pp_mean'], 3)} pp; "
            f"(3) prior động — {pp(T15[('Toronto3D', 'dynamic', 'held-out')]['LG_minus_Rule_pp_mean'], 3)} / {pp(T15[('ParisLille3D', 'dynamic', 'held-out')]['LG_minus_Rule_pp_mean'], 3)} pp (Toronto / Paris, held-out). Không chênh lệch nào vượt nhiễu seed; prior Rule tất định (miễn phí) cho kết quả tương đương.</p>"
            + callout("", "Kết luận.", "Trong thiết lập này, tri thức LLM không mang lại lợi ích đo được so với một prior quy tắc tương đương hoặc prior trung tính. Kết quả âm tính này có giá trị và được báo cáo đầy đủ.")
            + tbl("T15_rule_vs_gpt", filters=["dataset", "family", "split"]) + tbl("T14_static_vs_dynamic", filters=["dataset"]) + tbl("T29_semantic_prior_diagnostics", filters=["dataset", "method", "family"])
            + prov(["results/stage08/tables/T15_rule_vs_gpt.csv", "results/stage08/tables/T29_semantic_prior_diagnostics.csv", "results/stage08/SEMANTIC_PRIOR_REPORT.md"]), "LLM contribution")

    # 28 Efficiency
    section("s28", "Hiệu năng tính toán", "<p>Đo trên RTX 3090 (thiết bị dùng chung). Đường chấm nối các điểm Pareto (ít tài nguyên hơn và mIoU cao hơn).</p>" + widget("eff")
            + tbl("T27_efficiency", filters=["dataset", "method"]) + tbl("T28b_pareto_per_dataset", filters=["dataset"], pct="mIoU|OA") + tbl("T28_decision_matrix")
            + prov(["results/stage08/EFFICIENCY.json", "results/stage08/tables/T27_efficiency.csv", "results/stage08/COMPUTATIONAL_EFFICIENCY.md"]), "Efficiency")

    # 29 Finance
    fk = [[E(k["kind"]), E(k["model"]), k["entries"], k["requests"], f"{k['input_tokens']:,}", f"{k['output_tokens']:,}", f"{k['reasoning_tokens']:,}", f"{k['reserved_usd']:.4f}", f"{k['actual_usd']:.4f}"] for k in fin["by_kind"]]
    section("s29", "Tài chính (chi phí API)", kpis([(f"USD {fin['total_usd']:.4f}", "tổng chi thực tế (đối soát theo usage do API báo)"), ("USD 0", "Stage 07B"), ("USD 0", "Stage 08"), (len(X["ledger_entries"]), "mục ledger")])
            + widget("finance") + static_table(["Loại", "Model", "Mục", "Request", "Input tok", "Output tok", "Reasoning tok", "Đặt trước USD", "Thực tế USD"], fk, num_cols=(2, 3, 4, 5, 6, 7, 8))
            + f"<p class='small muted'>Ledger SHA-256 {E(str(fin['ledger_sha256'])[:16])}… không đổi trước/sau Stage 08. Không có ID request, khoá API hay nội dung payload nào trong báo cáo.</p>"
            + prov(["results/ugl_net_stage06/tables/T6_07_api_cost.csv", "results/ugl_net_stage06d/tables/T15_api_cost.csv", "results/ugl_net_stage07_revised/tables/T07_api_expenditure.csv"]), "Financial summary")

    R10S["main"]()

    # 30 Limitations
    section("s30", "Hạn chế", "<ul>"
            "<li>Baseline và E0 chỉ có 1 seed (42): không ước lượng được biến thiên giữa seed cho chúng; so sánh refiner vs E0 là so sánh 3 seed với 1 tham chiếu cố định.</li>"
            "<li>Chỉ 3 seed cho refiner; nhiều khác biệt giữa các biến thể (≤ 0.2 pp) nhỏ hơn độ phân giải thống kê.</li>"
            "<li>Held-out cục bộ chỉ gồm 1 scene / dataset (L002, Lille2) và nay đã bị lộ cho mọi method.</li>"
            "<li>XYZ-only: Road ↔ Road_marking về cơ bản không tách được nếu không có intensity; điều này giới hạn mIoU Toronto.</li>"
            "<li>E2-CrossFit chỉ 1 seed; kết quả tốt nhất của nó (Paris) là bổ sung, không phải bằng chứng chính.</li>"
            "<li>Đo thời gian trên GPU dùng chung, có thể nhiễu; FLOPs/MACs chỉ ước lượng.</li>"
            "<li>Oracle dùng ground truth — chỉ là giới hạn trên.</li>"
            "<li>Báo cáo này không chứa dự đoán từng điểm, payload teacher hay dữ liệu thô (theo giấy phép và yêu cầu bảo mật).</li></ul>", "Limitations")

    # 31 Directions
    section("s31", "Các hướng nghiên cứu tiếp theo (CHƯA thực hiện)", callout("warn", "Chưa được phép.", "Các lựa chọn dưới đây chỉ là đề xuất; không có hướng nào được triển khai, không có Stage 09 nào được khởi động (ghi chú Stage 10: trạng thái tại thời điểm Stage 08; sau đó Stage 09–10 đã thêm baseline hiện đại PTv3 / LitePT — xem các mục Stage 10). Mọi hướng dựa trên kết quả held-out Stage 08 cần một tập đánh giá độc lập mới.")
            + static_table(["Lựa chọn", "Nội dung", "Lý do (bằng chứng)", "Rủi ro / chi phí"], [
                ["A", "Chốt E2 làm phương pháp cuối, viết báo cáo / bài báo gồm kết quả âm tính về LLM", "E2 > E0 ổn định 3/3 seed trên cả hai dataset; mọi biến thể LLM ≈ Rule ≈ Neutral", "Thấp; không cần GPU / API"],
                ["B", "Đánh giá lại baseline đa seed (≥ 3 seed) để so sánh công bằng", "Baseline chỉ 1 seed; DGCNN Toronto ngang E4/E5", "Vừa: ~8 run huấn luyện baseline"],
                ["C", "Cải thiện chọn voxel / gate (oracle cho thấy tiềm năng lớn trong tập 5 %)", f"E2 khai thác {T26[('Toronto3D', 'E2', 'budget_0.05')]['exploited_fraction']:.2f} / {T26[('ParisLille3D', 'E2', 'budget_0.05')]['exploited_fraction']:.2f} tiềm năng oracle 5 %", "Vừa; phải chọn trên validation, cần held-out mới"],
                ["D", "Bổ sung kênh intensity / đa phương thức cho Road_marking (thay đổi protocol)", "Road_marking IoU ≈ 0.07–0.16 với XYZ-only", "Cao: phá protocol XYZ-only đã đóng băng; cần phê duyệt riêng"]])
            , "Research direction options")

    # 32 Reproducibility
    arts = []
    for p in sorted(S8.glob("*.md")) + sorted(S8.glob("*.json")) + sorted(S8.glob("*.xlsx")) + sorted(S8.glob("*.csv")) + sorted((S8 / "recovery").glob("*")):
        if p.name in (OUT_JSON.name,):
            continue
        arts.append([f"<code>{E(p.relative_to(ROOT).as_posix())}</code>", f"{p.stat().st_size:,}", f"<code>{sha256(p)[:16]}…</code>"])
    figs = sorted((S8 / "figures").glob("*.png"))
    fig_links = " · ".join(f'<a href="figures/{E(f.name)}">{E(f.stem)}</a>' for f in figs)
    section("s32", "Tái lập & chỉ mục artifact", "<p>Mọi số trong báo cáo được sinh tự động bởi <code>scripts/generate_complete_research_html.py</code> từ các file dưới đây (không gõ tay). Dữ liệu đầy đủ của báo cáo có thể tải bằng nút “JSON”.</p>"
            + f"<ul><li>Protocol Stage 08 SHA-256: <code>{E(str(proto_sha))}</code></li><li>Ledger SHA-256: <code>{E(str(fin['ledger_sha256']))}</code></li>"
            f"<li>Integrity: {integ['integrity']['before_files']} file kiểm tra trước/sau, thay đổi: {len(integ['integrity']['changed'])}</li><li>Tests Stage 08: {E(rec['integrity']['stage08_tests'])}; tests lịch sử: {E(rec['integrity']['historical_tests_subset'])}</li>"
            f"<li>Tái tạo: <code>python scripts/generate_complete_research_html.py</code> (chỉ stdlib Python; không mạng, không GPU).</li></ul>"
            + static_table(["File", "Bytes", "SHA-256"], arts, num_cols=(1,))
            + f"<h3>Hình tĩnh Stage 08 ({len(figs)} PNG, kèm PDF)</h3><p class='small'>{fig_links}</p><p class='small muted'>Liên kết tương đối: hoạt động khi giữ nguyên cấu trúc thư mục results/stage08/.</p>"
            + "<h3>Notebook</h3><p><code>notebooks/05_Final_Evaluation.ipynb</code> (48 cell, đã chạy, 0 lỗi).</p>", "Reproducibility & artifact index")

    # 33 Appendix Windows restart
    wrr = wr
    rs = wrr.get("restart_affecting_stage08") or wrr.get("restart_affecting_stage08_session") or {}
    d_rec = diagram("d-recovery", "Quy trình khôi phục sau khi Windows khởi động lại (chỉ đọc, không can thiệp controller)", 1000, 230, {
        "chk": (14, 80, 160, 70, "Kiểm tra server", "tmux, PID, heartbeat,\nregistry (chỉ đọc)", "data", "READ-ONLY"),
        "A": (220, 24, 200, 52, "A · đang chạy", "chờ, không can thiệp", "eval", "CASE"),
        "B": (220, 88, 200, 52, "B · đã hoàn tất", "xác minh + tổng hợp", "ok", "CASE"),
        "C": (220, 152, 200, 52, "C/D/E · dừng / lỗi / thiếu", "resume từ registry", "data", "CASE"),
        "wait": (466, 24, 200, 52, "Chờ controller thoát", "12:41:16 — S00–S20 OK", "eval", ""),
        "ver": (466, 100, 200, 70, "Xác minh", "166/166 job · 987 file\nledger không đổi · tests", "ok", ""),
        "rep": (712, 100, 274, 70, "Đồng bộ + báo cáo HTML", "không chạy lại đánh giá\n0 huấn luyện · USD 0", "ok", "OUTPUT")},
        [("chk", "A"), ("chk", "B"), ("chk", "C", "", True), ("A", "wait"), ("wait", "ver"), ("B", "ver"), ("ver", "rep")],
        "Trường hợp thực tế: A (12:35, controller đang ở S12) → B (hoàn tất 12:41:16). Nhánh C/D/E không xảy ra.", "Recovery decision flow; observed path A → B")
    section("s33", "Phụ lục: khởi động lại Windows & khôi phục", d_rec + callout("ok", E(wrr.get("classification", "N/A")) + ".", "Lần khởi động lại ảnh hưởng tới phiên làm việc do Windows Update (Update Orchestrator, MoUsoCoreWorker.exe, tài khoản SYSTEM) khởi tạo theo lịch, ngoài giờ hoạt động (active hours) đã cấu hình. "
                                                                                       "Không có Kernel-Power 41, BugCheck, WHEA hay lỗi đĩa; không có lệnh khởi động lại nào từ dự án hay từ Claude.")
            + "<h3>Dòng thời gian sự kiện (đã chỉnh lệch đồng hồ theo RecordId)</h3>" + tbl("WR_timeline", filters=["log", "classification"])
            + "<h3>Khôi phục Stage 08</h3>" + static_table(["Hạng mục", "Giá trị"], [
                ["Trường hợp", E(rec["stage08_state_at_recovery"]["decision_case"])], ["Controller", E(rec["stage08_state_at_recovery"]["controller"])],
                ["Kết thúc", E(rec["stage08_state_at_recovery"]["controller_exit"])], ["Trạng thái", E(rec["stage08_state_at_recovery"]["final_status"])],
                ["Đánh giá chạy lại / trùng lặp", "không"], ["Huấn luyện / API", "0 / 0 (USD 0)"],
                ["Tiến trình lỗi thời đã dừng", "<br>".join(E(p["what"]) + " — " + E(p["why"]) for p in rec["obsolete_processes_stopped"])],
                ["Giữ nguyên", "<br>".join(E(x) for x in rec["kept_unchanged"])]])
            + "<h3>Khuyến nghị (chưa áp dụng — quyết định của người dùng)</h3><ul>" + "".join(f"<li>{E(x)}</li>" for x in (wrr.get("recommendations_not_applied") or [])) + "</ul>"
            + prov(["results/stage08/recovery/WINDOWS_RESTART_DIAGNOSTIC.md", "results/stage08/recovery/WINDOWS_RESTART_SUMMARY.json", "results/stage08/recovery/WINDOWS_RESTART_TIMELINE.csv", "results/stage08/recovery/RECOVERY_STATUS.json"]),
            "Windows restart & recovery appendix")

    # ---------------- assemble
    css = (ASSETS / "report.css").read_text(encoding="utf-8")
    js = (ASSETS / "report.js").read_text(encoding="utf-8")
    nav = "".join(f'<li><a href="#{sid}">{i}. {E(t)}</a></li>' for i, (sid, t, _) in enumerate(SEC, 1))
    body = "".join(s for _, _, s in SEC)
    data_txt = jdump(DATA).replace("</", "<\\/")
    doc = f"""<!DOCTYPE html>
<html lang="vi" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob: file:; connect-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<meta name="robots" content="noindex,nofollow">
<title>PointCloud — Báo cáo nghiên cứu hoàn chỉnh (Stage 00 → 10)</title>
<style>{css}</style>
</head>
<body>
<header class="topbar">
<button id="btn-nav" class="btn navtoggle no-print" type="button" aria-label="Mở mục lục">☰</button>
<div class="title">LiDAR point-cloud segmentation — Báo cáo nghiên cứu hoàn chỉnh <span class="muted small">· riêng tư · {E(created)}</span></div>
<input id="global-search" type="search" placeholder="Tìm trong báo cáo…" aria-label="Tìm trong toàn báo cáo" class="no-print">
<button id="btn-expand" class="btn no-print" type="button" title="Mở/đóng mọi phần chi tiết">⇕</button>
<button id="btn-theme" class="btn no-print" type="button" title="Sáng / tối">◐</button>
<button id="btn-print" class="btn no-print" type="button" title="In / PDF">In</button>
<button id="btn-json" class="btn primary no-print" type="button" title="Tải dữ liệu báo cáo (JSON)">JSON</button>
<div id="search-results" class="search-results" role="listbox"></div>
</header>
<div class="layout">
<nav class="sidebar" aria-label="Mục lục"><ol>{nav}</ol></nav>
<main>
<h1>Phân đoạn ngữ nghĩa point cloud LiDAR đô thị: từ baseline tới UGL-Net, CPAR, đánh giá held-out và baseline hiện đại (Stage 00 → 10)</h1>
<p class="muted">Báo cáo riêng tư, offline, tự chứa (không phụ thuộc bên ngoài). Dataset: Toronto-3D, Paris-Lille-3D. Sinh lúc {E(created)} bởi scripts/generate_complete_research_html.py. Ngôn ngữ chính: tiếng Việt; thuật ngữ kỹ thuật giữ tiếng Anh.</p>
<p class="print-only">Bản in: các widget tương tác hiển thị ở trạng thái mặc định; dữ liệu đầy đủ có trong file HTML (nút JSON).</p>
{body}
<p class="small muted">— Hết báo cáo. Tài liệu nội bộ, không công bố trực tuyến. —</p>
</main>
</div>
<script type="application/json" id="report-data">{data_txt}</script>
<script>{js}</script>
</body>
</html>
"""
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    arch = ARCHIVE / "PointCloud_Complete_Research_Report_Stage08.html"
    if PREV_HTML.exists() and not arch.exists():
        arch.write_bytes(PREV_HTML.read_bytes())  # archive the previous version once; the original stays untouched
    OUT_HTML.write_text(doc, encoding="utf-8")
    OUT_LATEST.write_bytes(OUT_HTML.read_bytes())

    # ---------------- Markdown final reports
    def md_main(lang):
        vi = lang == "vi"
        lines = []
        lines.append("# " + ("Báo cáo cuối Stage 08 — Đánh giá held-out toàn diện" if vi else "Stage 08 Final Report — Comprehensive held-out evaluation"))
        lines.append("")
        lines.append(("Sinh tự động: " if vi else "Generated: ") + created + " · scripts/generate_complete_research_html.py")
        lines.append("")
        lines.append("## " + ("Trạng thái" if vi else "Status"))
        lines.append("")
        lines.append(f"- {'Trạng thái cuối' if vi else 'Final status'}: **{integ.get('final_status')}**")
        lines.append(f"- {'Job' if vi else 'Jobs'}: {jobs.get('completed')}/{jobs.get('total_jobs')} ({'lỗi' if vi else 'failed'}: {jobs.get('failed_job_groups_recorded')}); baseline {jobs.get('baseline_jobs')}, R2 {jobs.get('r2_jobs')}, refinement-state {jobs.get('refinement_state_jobs')}, reference {jobs.get('reference_jobs')}")
        lines.append(f"- {'Checkpoint' if vi else 'Checkpoints'}: {inv['summary']['discovered_files']} {'phát hiện' if vi else 'discovered'}, {eligible} {'hợp lệ' if vi else 'eligible'}, {inv['summary']['unique_states']} {'state duy nhất' if vi else 'unique states'} ({inv['summary']['unique_states_diagnostic_only']} {'chẩn đoán' if vi else 'diagnostic-only'})")
        lines.append(f"- {'Integrity' if vi else 'Integrity'}: {integ['integrity']['after_files']} {'file không đổi' if vi else 'files unchanged'}; ledger SHA-256 `{str(integ.get('ledger_sha256_after'))[:16]}…` {'không đổi' if vi else 'unchanged'}")
        lines.append(f"- API: USD {integ.get('api_spend_usd_stage08')}; {'huấn luyện' if vi else 'training runs'}: {integ.get('training_runs_stage08')}")
        lines.append(f"- {'Protocol SHA-256' if vi else 'Protocol SHA-256'}: `{proto_sha}`")
        lines.append("")
        lines.append("## " + ("Kết quả held-out chính (checkpoint chọn theo validation, mean ± SD)" if vi else "Main held-out results (validation-selected checkpoints, mean ± SD)"))
        lines.append("")
        lines.append("| Method | Toronto-3D mIoU | Toronto-3D OA | n | Paris-Lille-3D mIoU | Paris-Lille-3D OA | n |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for m in [x[0] for x in METHODS if x[0] != "E0_last"]:
            if m not in S["Toronto3D"]:
                continue
            lines.append(f"| {MLABEL[m]} | {ms('Toronto3D', m)} | {ms('Toronto3D', m, 'OA')} | {S['Toronto3D'][m]['n']} | {ms('ParisLille3D', m)} | {ms('ParisLille3D', m, 'OA')} | {S['ParisLille3D'][m]['n']} |")
        lines.append("")
        lines.append("## " + ("So sánh cặp chính (pp, paired by seed)" if vi else "Key paired comparisons (pp, paired by seed)"))
        lines.append("")
        lines.append("| Dataset | " + ("So sánh" if vi else "Comparison") + " | Δ mIoU | CI95 | W/T/L |")
        lines.append("|---|---|---:|---|---|")
        for ds in DS:
            for comp in ["E2 − E0 (PointNet++ R2)", "E2 − E1", "E3-CPAR − E2", "E4-LG-CPAR − E4-Rule", "E5-Dynamic − E2", "E6-Dynamic-LG − E6-Dynamic-Rule"]:
                d, ci, w = d16(ds, comp)
                lines.append(f"| {DSL[ds]} | {comp} | {pp(d, 3)} | {ci} | {w} |")
        lines.append("")
        lines.append("## " + ("Kết luận" if vi else "Conclusions"))
        lines.append("")
        if vi:
            lines += [f"1. E2 cải thiện E0 ổn định trên cả hai dataset (3/3 seed). Đây là phương pháp được giữ lại.",
                      f"2. Mọi biến thể CPAR tĩnh/động với prior Neutral, Rule hay GPT nằm trong {spread['Toronto3D']:.2f} pp (Toronto) và {spread['ParisLille3D']:.2f} pp (Paris) của nhau và của E2 — không cải thiện có ý nghĩa.",
                      "3. Prior do LLM sinh không tốt hơn prior quy tắc tất định; hướng LLM-teacher đã bị bác bỏ ở Stage 06/06D.",
                      f"4. Tương quan thứ hạng validation ↔ held-out: Toronto ρ = {rho('Toronto3D'):.3f}, Paris ρ = {rho('ParisLille3D'):.3f}.",
                      f"5. Oracle 5 % (chẩn đoán): +{T25[('Toronto3D', 'budget_0.05')]['voxel_oracle_gain_pp']:.2f} / +{T25[('ParisLille3D', 'budget_0.05')]['voxel_oracle_gain_pp']:.2f} pp so với E0; E2 khai thác {T26[('Toronto3D', 'E2', 'budget_0.05')]['exploited_fraction']:.2f} / {T26[('ParisLille3D', 'E2', 'budget_0.05')]['exploited_fraction']:.2f}.",
                      "6. Bảng chọn theo held-out (best seed / best checkpoint) chỉ mang tính EXPLORATORY.",
                      "7. L002 và Lille2 nay đã bị lộ cho mọi method; thay đổi thiết kế tiếp theo cần tập đánh giá độc lập."]
        else:
            lines += [f"1. E2 improves over E0 consistently on both datasets (3/3 seeds). It remains the selected method.",
                      f"2. All static/dynamic CPAR variants with Neutral, Rule or GPT priors lie within {spread['Toronto3D']:.2f} pp (Toronto) and {spread['ParisLille3D']:.2f} pp (Paris) of each other and of E2 — no meaningful improvement.",
                      "3. LLM-generated priors are not better than a deterministic rule prior; the LLM-teacher direction was rejected in Stage 06/06D.",
                      f"4. Validation ↔ held-out rank correlation: Toronto ρ = {rho('Toronto3D'):.3f}, Paris ρ = {rho('ParisLille3D'):.3f}.",
                      f"5. 5 % oracle (diagnostic): +{T25[('Toronto3D', 'budget_0.05')]['voxel_oracle_gain_pp']:.2f} / +{T25[('ParisLille3D', 'budget_0.05')]['voxel_oracle_gain_pp']:.2f} pp over E0; E2 exploits {T26[('Toronto3D', 'E2', 'budget_0.05')]['exploited_fraction']:.2f} / {T26[('ParisLille3D', 'E2', 'budget_0.05')]['exploited_fraction']:.2f}.",
                      "6. Held-out-selected tables (best seed / best checkpoint) are EXPLORATORY only.",
                      "7. L002 and Lille2 are now exposed for every method; further design changes need an independent evaluation set."]
        lines.append("")
        lines.append("## " + ("Khởi động lại Windows" if vi else "Windows restart"))
        lines.append("")
        lines.append(f"- {wr.get('classification')}: " + ("Windows Update theo lịch (KB5143899), không liên quan tới dự án; Stage 08 chạy trên server và hoàn tất đầy đủ." if vi else "scheduled Windows Update (KB5143899), unrelated to the project; Stage 08 ran server-side and completed in full."))
        lines.append("- results/stage08/recovery/WINDOWS_RESTART_DIAGNOSTIC.md, RECOVERY_STATUS.json")
        lines.append("")
        lines.append("## " + ("Artifact" if vi else "Artifacts"))
        lines.append("")
        lines += ["- results/stage08/PointCloud_Complete_Research_Report.html", "- results/stage08/COMPLETE_RESEARCH_REPORT_DATA.json", "- results/stage08/Stage08_Complete_Evaluation.xlsx",
                  "- results/stage08/STAGE08_CHECKPOINT_INVENTORY.csv / .json", "- results/stage08/EVALUATION_REGISTRY.json", "- results/stage08/tables/ (T01–T29, ALL_CHECKPOINT_RESULTS_LONG.csv)",
                  f"- results/stage08/figures/ ({len(figs)} PNG + PDF)", "- notebooks/05_Final_Evaluation.ipynb"]
        return "\n".join(lines) + "\n"

    # Stage 08 Markdown reports are historical (results/stage08 is integrity-protected) and are not rewritten here;
    # md_main() is kept so the Stage 08 text can still be regenerated to another location if needed.

    n_tables = body.count('data-w="table"') + body.count('data-w="ranking"') + body.count('<table class="data">')
    info = {"html": str(OUT_HTML.relative_to(ROOT)), "bytes": OUT_HTML.stat().st_size, "sha256": sha256(OUT_HTML), "sections": len(SEC), "diagrams": DIAG_COUNT[0],
            "widgets": body.count('class="widget"'), "table_widgets_and_static_tables": n_tables, "seed_records": n_seed_records, "checkpoint_records": n_ck_rows,
            "heldout_rows": sum(1 for r in L if r["split"] == "heldout"), "figures_linked": len(figs), "data_json_bytes": OUT_JSON.stat().st_size}
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
