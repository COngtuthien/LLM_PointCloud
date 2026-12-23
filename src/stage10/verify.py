"""Final Stage 10 verification (read-only except results/stage10/report_data/VERIFICATION.json).

   python -m src.stage10.verify            (server: full; checks needing openpyxl / nbformat / the integrity snapshot are
                                            reported as SKIPPED where those are unavailable)

Cross-checks CSV ↔ XLSX ↔ extract JSON ↔ HTML ↔ notebook, metric identities (mIoU = mean class IoU, OA and mIoU from the
confusion matrices), absence of NaN in presented results, Stage 08 consistency of historical values, the class-wise
delta identity, the protocol hash, and a fresh integrity snapshot of every protected historical file.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R10 = ROOT / "results" / "stage10"
R8 = ROOT / "results" / "stage08"
DS = ("Toronto3D", "ParisLille3D")
CHECKS = []


def rd(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def js(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def check(name, ok, detail=""):
    CHECKS.append({"check": name, "ok": bool(ok), "detail": str(detail)[:400]})
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""))


def skip(name, why):
    CHECKS.append({"check": name, "ok": True, "detail": "SKIPPED: " + why, "skipped": True})
    print("SKIP " + name + " — " + why)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    X = js(R10 / "report_data" / "STAGE10_EXTRACT.json")
    S = X["summary"]["S"]
    long10 = rd(R10 / "ALL_CHECKPOINT_RESULTS_LONG.csv")
    can = rd(R10 / "CANONICAL_BASELINE_RESULTS.csv")
    t1 = rd(R10 / "paper_ready" / "Table_I_Comparison_with_Previous_Work_with_best_flags.csv")

    # 1 job completeness
    st = js(R10 / "EVALUATION_STATUS.json")
    check("all evaluation jobs completed", st["jobs_completed"] == st["jobs_total"] == 12 and not st["jobs_failed"], f"{st['jobs_completed']}/{st['jobs_total']}")
    ev = rd(R10 / "EVALUATION_SUMMARY.csv")
    check("every job REPRODUCED or not applicable, cross-check equal", all(r["status"] == "COMPLETED" and r["crosscheck_cm_equal"] == "True" for r in ev)
          and all(r["reproduction"] == "REPRODUCED" for r in ev if r["track"] == "A"), f"{len(ev)} jobs")

    # 2 metric identities on every Stage 10 row
    bad = []
    for r in long10:
        ious = [num(v) for k, v in r.items() if k.startswith("IoU__") and num(v) is not None]
        if abs(sum(ious) / len(ious) - float(r["mIoU"])) > 1e-9:
            bad.append(r["job_id"] + "/" + r["split"])
    check("mIoU = mean of per-class IoU (all Stage 10 rows)", not bad, f"{len(long10)} rows; bad {bad[:3]}")
    bad = []
    for f in sorted((R10 / "tables").glob("confusion_heldout__*.csv")):
        rows = list(csv.reader(open(f, encoding="utf-8")))
        M = [[float(x) for x in r[1:]] for r in rows[1:]]
        n = len(M)
        tot = sum(map(sum, M))
        oa = sum(M[i][i] for i in range(n)) / tot
        iou = [M[i][i] / (sum(M[i]) + sum(M[j][i] for j in range(n)) - M[i][i]) for i in range(n)]
        run, ck = f.stem.split("__")[1:]
        lr = [r for r in long10 if r["split"] == "heldout" and r["run_name"] == run and r["job_id"].endswith("|" + ck)]
        if len(lr) != 1 or abs(oa - float(lr[0]["OA"])) > 1e-9 or abs(sum(iou) / n - float(lr[0]["mIoU"])) > 1e-9:
            bad.append(f.name)
    check("OA and mIoU recomputed from held-out confusion matrices", not bad, f"{len(list((R10 / 'tables').glob('confusion_heldout__*.csv')))} matrices; bad {bad}")

    # 3 canonical CSV vs long CSV vs extract summary vs Table I
    bad = []
    for c in can:
        if c["split"] != "heldout":
            continue
        lr = [r for r in long10 if r["job_id"] == c["job_id"] and r["split"] == "heldout"][0]
        sm = S[c["dataset"]][c["model"]]
        if abs(float(c["mIoU"]) - float(lr["mIoU"])) > 1e-12 or abs(float(c["mIoU"]) - sm["mIoU"]) > 1e-12 or abs(float(c["OA"]) - sm["OA"]) > 1e-12:
            bad.append(c["job_id"])
    check("canonical CSV = long CSV = extract summary", not bad, bad)
    name = {"PointNet++ MSG": "PointNet2_MSG", "DGCNN": "DGCNN", "RandLA-Net": "RandLANet", "KPConv": "KPConv", "Point Transformer V3": "PTv3", "LitePT": "LitePT", "LG-CPAR (Proposed)": "E4_LG_CPAR"}
    cols = {("Toronto3D", "mIoU"): "Toronto-3D mIoU (%)", ("Toronto3D", "OA"): "Toronto-3D OA (%)", ("ParisLille3D", "mIoU"): "Paris-Lille-3D mIoU (%)", ("ParisLille3D", "OA"): "Paris-Lille-3D OA (%)"}
    bad = []
    for r in t1:
        m = name[r["Method"]]
        for (ds, k), c in cols.items():
            v = float(r[c].split("±")[0])
            if abs(v - round(100 * S[ds][m][k], 2)) > 0.0051:
                bad.append(f"{m}/{c}")
    check("Table I = extract summary (rounded 2 dp)", not bad and len(t1) == 7, bad)
    bad = []
    for (ds, k), c in cols.items():
        vals = {r["Method"]: float(r[c].split("±")[0]) for r in t1}
        top = max(vals.values())
        flagged = {r["Method"] for r in t1 if r[c.replace(" (%)", "") + " best"] == "True"}
        if flagged != {m for m, v in vals.items() if v == top}:
            bad.append(c)
    check("Table I best-value flags correct (not forced to LG-CPAR)", not bad, bad)

    # 4 historical values vs Stage 08 long CSV
    L8 = rd(R8 / "tables" / "ALL_CHECKPOINT_RESULTS_LONG.csv")
    canon_op = {"E1": "all", "E2": "P", "E4_LG_CPAR": "P"}
    bad = []
    for ds in DS:
        for m in ("PointNet2_MSG", "DGCNN", "RandLANet", "KPConv", "E0", "E1", "E2", "E4_LG_CPAR"):
            rs = [float(r["mIoU"]) for r in L8 if r["dataset"] == ds and r["split"] == "heldout" and r["method"] == m and r["grp_validation_best"] == "True"
                  and r["op"] == canon_op.get(m, "none") and r.get("diagnostic_only") != "True"]
            if not rs or abs(sum(rs) / len(rs) - S[ds][m]["mIoU"]) > 1e-12 or len(rs) != S[ds][m]["n"]:
                bad.append(f"{ds}/{m}")
    check("historical values re-read from Stage 08 long CSV (8 methods x 2 datasets)", not bad, bad)

    # 5 class-wise delta identity and ablation
    cd = rd(R10 / "paper_ready" / "Table_Classwise_Delta_LG-CPAR_minus_E0.csv")
    ab = {(r["dataset"], r["stage"]): r for r in rd(R10 / "paper_ready" / "Table_Ablation_E0_E1_E2_LG-CPAR.csv")}
    bad = []
    for ds in DS:
        d = [float(r["delta_IoU_pp"]) for r in cd if r["dataset"] == ds]
        if abs(sum(d) / len(d) - float(ab[(ds, "LG-CPAR")]["delta_vs_E0_pp"])) > 1e-9 or len(d) != (8 if ds == "Toronto3D" else 9):
            bad.append(ds)
    check("mean class-wise ΔIoU = Δ mIoU (8 / 9 classes)", not bad, bad)

    # 6 no NaN presented
    bad = []
    for p in [R10 / "CANONICAL_BASELINE_RESULTS.csv", R10 / "paper_ready" / "Table_I_Comparison_with_Previous_Work.csv"] + sorted((R10 / "tables").glob("T10_0[1-9]*.csv")) + [R10 / "tables" / "T10_10_paired_tile_bootstrap.csv"]:
        txt = p.read_text(encoding="utf-8").lower()
        if re.search(r"(^|,)(nan|inf|-inf)(,|$)", txt, re.M):
            bad.append(p.name)
    check("no NaN / inf presented in result tables", not bad, bad)

    # 7 protocol hash
    pj = R10 / "FROZEN_STAGE10_PROTOCOL.json"
    psha = js(R10 / "FROZEN_STAGE10_PROTOCOL.sha256.json")["sha256"]
    check("frozen protocol sha256 matches file", sha(pj) == psha, psha[:16])
    jr = [js(p) for p in sorted((ROOT / "outputs" / "stage10").glob("*/metrics/*.json"))] if (ROOT / "outputs" / "stage10").exists() else []
    if jr:
        check("every job JSON carries the frozen protocol sha", all(j.get("protocol_sha256") == psha for j in jr), f"{len(jr)} job files")
    else:
        skip("every job JSON carries the frozen protocol sha", "outputs/stage10 not present (local checkout)")

    # 8 HTML
    html_p = ROOT / "results" / "PointCloud_Complete_Research_Report.html"
    if html_p.exists():
        h = html_p.read_text(encoding="utf-8")
        same = (R10 / "PointCloud_Complete_Research_Report_Stage10.html").exists() and sha(html_p) == sha(R10 / "PointCloud_Complete_Research_Report_Stage10.html")
        m = re.search(r'<script type="application/json" id="report-data">(.*?)</script>', h, re.S)
        D = json.loads(m.group(1).replace("<\\/", "</"))
        lr = [dict(zip(D["L"]["cols"], r)) for r in D["L"]["rows"]]
        s10rows = [r for r in lr if str(r.get("job_id", "")).startswith("S10|")]
        okv = all(any(r["job_id"] == c["job_id"] and r["split"] == "heldout" and abs(r["mIoU"] - float(c["mIoU"])) < 1e-9 for r in s10rows) for c in can if c["split"] == "heldout")
        ext = ("http://", "https://", "src=\"//", "@import")
        offline = not any(e in h for e in ext[2:]) and "<link " not in h and not re.search(r'src="https?://', h)
        bolds = all(f"<b>{r[c]}</b>" in h for r in t1 for c in cols.values() if r[c.replace(" (%)", "") + " best"] == "True")
        arch = ROOT / "results" / "report_archive" / "PointCloud_Complete_Research_Report_Stage08.html"
        check("HTML: versioned = consolidated copy, Stage 10 rows match canonical CSV, best cells bold, offline",
              same and okv and bolds and offline and len(s10rows) == 24, f"S10 rows {len(s10rows)}, same {same}, values {okv}, bold {bolds}, offline {offline}")
        check("HTML: previous version archived and Stage 08 original kept", arch.exists() and (R8 / "PointCloud_Complete_Research_Report.html").exists()
              and sha(arch) == sha(R8 / "PointCloud_Complete_Research_Report.html"))
        hist_ids = re.findall(r'<section class="report-section" id="([^"]+)"', h)
        check("HTML: all 33 historical sections kept + Stage 10 sections", all(f"s{i:02d}" in hist_ids for i in range(1, 34) if i != 21) and sum(i.startswith("s10") and len(i) == 4 for i in hist_ids) >= 18,
              f"{len(hist_ids)} sections")
    else:
        skip("HTML checks", "consolidated HTML not present")

    # 9 XLSX
    try:
        import openpyxl
        wb = openpyxl.load_workbook(R10 / "Stage10_Complete_Evaluation.xlsx", read_only=True, data_only=True)
        w8 = openpyxl.load_workbook(R8 / "Stage08_Complete_Evaluation.xlsx", read_only=True, data_only=True)
        kept = all(n in wb.sheetnames for n in w8.sheetnames)
        s10 = [n for n in wb.sheetnames if n.startswith("S10_")]
        ws = wb["S10_Table_I"]
        vals = [list(r) for r in ws.iter_rows(values_only=True)]
        hi = next(i for i, v in enumerate(vals) if v and v[0] == "Method")  # sheets carry a title row above the header
        hdr = [str(x) for x in vals[hi]]
        vals = vals[hi:]
        miss = []
        for r in t1:
            row = next((v for v in vals[1:] if v and str(v[0]) == r["Method"]), None)
            for c in cols.values():
                if row is None or str(row[hdr.index(c)]).strip() != r[c].strip():
                    miss.append(f"{r['Method']}/{c}")
        check("XLSX: Stage 08 sheets kept, S10 sheets present, Table I sheet = CSV", kept and len(s10) >= 20 and not miss, f"{len(wb.sheetnames)} sheets ({len(s10)} S10); mismatches {miss[:3]}")
    except ImportError:
        skip("XLSX checks", "openpyxl not available")

    # 10 notebook
    nbp = ROOT / "notebooks" / "06_Stage10_Modern_Baselines.ipynb"
    if nbp.exists():
        nb = js(nbp)
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        errs = sum(1 for c in code for o in c.get("outputs", []) if o.get("output_type") == "error")
        executed = all(c.get("execution_count") for c in code)
        txt = json.dumps(nb)
        has = all(r["Toronto-3D mIoU (%)"].split("±")[0].strip() in txt for r in t1)
        check("notebook 06 executed, 0 errors, Table I values in outputs", errs == 0 and executed and has, f"{len(code)} code cells; errors {errs}")
        check("notebook 06 contains no absolute server path", "<STORAGE_MOUNT>" not in txt)
    else:
        skip("notebook checks", "notebook not present")

    # 11 integrity (fresh snapshot vs the pre-evaluation snapshot)
    before = ROOT / "outputs" / "stage10" / "integrity_before.json"
    if before.exists():
        from src.stage10.controller import compare, integrity_snapshot
        cmp_ = compare(js(before)["files"], integrity_snapshot(ckpt_full_hash=True))
        check("integrity: protected historical files unchanged after reporting", cmp_["unchanged"], f"{cmp_['n_before']} files; changed {cmp_['changed'][:3]}; missing {cmp_['missing'][:3]}")
    else:
        skip("integrity re-snapshot", "integrity_before.json only on the server")

    fails = [c for c in CHECKS if not c["ok"]]
    skipped = [c for c in CHECKS if c.get("skipped")]
    final = "STAGE10_COMPLETED" if not fails and not skipped else ("STAGE10_PARTIAL_COMPLETE" if not fails else "STAGE10_VERIFICATION_FAILED")
    out = {"final_status": final, "n_checks": len(CHECKS), "failed": len(fails), "skipped": len(skipped), "checks": CHECKS}
    if "--dry" not in sys.argv:
        (R10 / "report_data" / "VERIFICATION.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{final}: {len(CHECKS)} checks, {len(fails)} failed, {len(skipped)} skipped")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
