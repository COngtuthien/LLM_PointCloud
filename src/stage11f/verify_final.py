"""Independent final verification of Stage 11F (standard library only; does not import the report code).

Recomputes the job, timing-validity, prediction, equivalence and table checks from the raw job outputs and writes
results/stage11f/audits/FINAL_VERIFICATION.{json,md}. Read-only for every measurement. Exit code 1 if any check fails.
Usage (project root): python -m src.stage11f.verify_final
"""
import csv
import glob
import json
import statistics as st
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES, OUT = ROOT / "results/stage11f", ROOT / "outputs/stage11f"
EXPECT = {"HEAD": 16, "FWD": 3, "FIX": 3, "WARM": 5, "COLD": 3}
UNITS = {"HEAD": 2, "FWD": 12, "FIX": 34, "WARM": 34, "COLD": 34}
DS = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
checks = []


def check(name, ok, detail):
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})


def rows(name):
    return list(csv.DictReader(open(RES / "tables" / f"{name}.csv", encoding="utf-8")))


def main():
    state = json.load(open(ROOT / "research_logs/stage11f/STATE.json"))
    c = Counter(j["status"] for j in state["jobs"].values())
    check("152 jobs completed", len(state["jobs"]) == 152 and c["COMPLETED"] == 152, dict(c))
    U = {}
    for f in glob.glob(str(OUT / "timing/*/*/*.json")):
        d = json.load(open(f))
        U[(d["part"], d["dataset"], d["method"])] = d
    n = Counter(k[0] for k in U)
    check("116 timing units present", len(U) == 116 and dict(n) == UNITS, dict(n))
    short = [k for k, d in U.items() if len(d["subs"]) != EXPECT[k[0]]]
    check("every unit has all sub-measurements", not short, short or sum(len(d["subs"]) for d in U.values()))
    bad = [(k, s) for k, d in U.items() for s, x in d["subs"].items()
           if not (x["valid"] and x["pmon_samples"] > 0 and x["foreign_max_sm_percent"] == 0 and not x["foreign_active_pids"])]
    check("no foreign GPU activity in any accepted measurement", not bad, bad or "0 contended")
    err = sum(x.get("pmon_errors", 0) for d in U.values() for x in d["subs"].values())
    check("no contention-monitor errors", err == 0, err)
    hist = [(k, h) for k, d in U.items() for h in d.get("history", [])]
    left = [(k, h["key"]) for k, h in hist if not U[k]["subs"].get(h["key"], {}).get("valid")]
    check("every invalid measurement was repeated validly", not left, f"{len(hist)} discarded, {len(left)} not repeated")
    # the timed runs produce the same predictions / accuracy as the accuracy jobs
    f1 = [r for r in rows("F05a_detailed_accuracy_all_seeds")]
    pred, mism = {}, []
    for (p, ds, m), d in U.items():
        if p in ("WARM", "COLD"):
            for x in d["subs"].values():
                pred.setdefault((ds, m), set()).add((x["metrics"]["voxel_pred_sha256"], x["metrics"]["mIoU"]))
    det = [(k, sorted({a for _, a in v})) for k, v in pred.items() if len(v) > 1]
    spread = max([a[-1] - a[0] for _, a in det], default=0.0)
    check("repeated timed runs agree in mIoU (<= 0.01 pp)", spread <= 1e-4,
          {"methods with identical predictions in all 8 runs": len(pred) - len(det), "methods": len(pred),
           "max mIoU spread (pp)": 100 * spread, "not bit-identical": [f"{k[0]} {k[1]}" for k, _ in det]})
    for ds in DS:
        for p in ("SP", "MP"):
            a, b = pred[(ds, f"{p}:LG_FULL")], pred[(ds, f"{p}:LG_SEL")]
            if a != b or len(a) != 1:
                mism.append((ds, p))
    check("Full and Selective timed runs give identical voxel predictions", not mism, mism or "4/4 dataset x protocol")
    acc = {}
    for ds in DS:
        for p in ("SP", "MP"):
            acc[(ds, p)] = open(OUT / f"acc/{ds}/ACC__{p}__seed42.json").read()
    off = []
    for (ds, m), v in pred.items():
        if ":" in m:
            vals = [json.dumps(a) for _, a in v]
            if not all(x in acc[(ds, m[:2])] for x in vals):
                off.append((ds, m))
    check("timed-run mIoU equals an accuracy-job mIoU exactly (PointNet++ family)", not off, off or f"{sum(':' in k[1] for k in pred)} methods")
    # equivalence
    lg = [r for r in rows("F13b_equivalence_head_levels") if r["head"] == "LG"]
    z = lambda r: all(float(r[k]) == 0 for k in r if r[k] != "" and k != "full(candidate path) vs ACC voxel mismatches"
                      and ("mismatch" in k or "diff" in k)) and float(r["voxel agreement"]) == 1
    check("40/40 LG-CPAR equivalence checks exact", len(lg) == 40 and all(map(z, lg)), f"{sum(map(z, lg))}/{len(lg)}")
    allh = rows("F13b_equivalence_head_levels")
    check("all gated-head equivalence checks exact", all(map(z, allh)), f"{sum(map(z, allh))}/{len(allh)}")
    d13 = rows("F13a_equivalence_descriptor_levels")
    ok = all(r["neighbour lists equal"] == "True" and float(r["context fp16 exact fraction"]) == 1
             and float(r["geometry max |diff|"]) == 0 and float(r["semantic max |diff|"]) == 0 for r in d13)
    check("descriptors and neighbours bit-identical", ok, f"{len(d13)} scene x seed x protocol cases")
    r12 = rows("F12_multipass_reproduction_check")
    check("multipass mIoU reproduces the historical values exactly", all(r["exact (<1e-9)"] == "True" for r in r12), f"{len(r12)} rows")
    mis = sum(int(r["mismatches vs BASE"]) for r in rows("F11_single_pass_cache_checks"))
    check("single-pass caches vs stored BASE top-1 (<= 5 voxels)", mis <= 5, f"{mis} mismatching voxels in total over 12 caches")
    # reported numbers vs raw
    wrong = 0
    inv = {}
    for r in rows("F05b_detailed_timing_repetitions"):
        inv[(r["part"], r["dataset"], r["method"], r["key"])] = r
    for (p, ds, m), d in U.items():
        for k, x in d["subs"].items():
            key = "total_s" if p in ("WARM", "COLD") else "mean_ms"
            if key in x and abs(float(inv[(p, ds, m, k)][key]) - x[key]) > 1e-9:
                wrong += 1
    check("F05b equals the raw measurements", wrong == 0 and len(inv) == sum(len(d["subs"]) for d in U.values()), f"{len(inv)} rows")
    miss = 0
    f16 = rows("F16_final_comparison")
    names = ["SP:E0", "DGCNN", "RandLANet", "KPConv", "PTv3", "LitePT"] + \
            [f"{p}:{x}" for p in ("SP", "MP") for x in ("E0", "E1", "E2", "E3_CPAR", "LG_FULL", "LG_SEL") if f"{p}{x}" != "SPE0"]
    for m, r in zip(names, f16):
        for ds, s in (("Toronto3D", "Toronto"), ("ParisLille3D", "Paris")):
            w = [x["total_s"] for x in U[("WARM", ds, m)]["subs"].values()]
            f = U[("FIX", ds, m)]["subs"]["16384"]
            miss += r[f"{s} runtime (s)"] != f"{st.mean(w):.2f} ± {100 * st.stdev(w) / 100:.2f}"
            miss += r[f"{s} latency (ms)"] != f"{f['mean_ms']:.1f} ± {f['std_ms']:.1f}"
    check("F16 runtime/latency recomputed from raw", miss == 0 and len(f16) == 17, f"{4 * len(f16)} cells, {miss} different")
    ok = all(x["status"] == "PASS" for x in checks)
    out = RES / "audits"
    out.mkdir(exist_ok=True)
    rep = {"generated": datetime.now().astimezone().isoformat(timespec="seconds"), "all_pass": ok, "checks": checks,
           "discarded_measurements": [{"part": k[0], "dataset": k[1], "method": k[2], "key": h["key"],
                                       "foreign_max_sm_percent": h["foreign_max_sm_percent"],
                                       "repeated_at": U[k]["subs"][h["key"]].get("measured")} for k, h in hist]}
    (out / "FINAL_VERIFICATION.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    L = ["# Stage 11F final verification", "", f"Generated {rep['generated']}. Result: **{'ALL PASS' if ok else 'FAILURES'}** "
         f"({sum(x['status'] == 'PASS' for x in checks)}/{len(checks)}).", "", "| Check | Status | Detail |", "|---|---|---|"]
    L += [f"| {x['check']} | {x['status']} | {str(x['detail']).replace('|', '/')} |" for x in checks]
    L += ["", "## Discarded measurements (another process used the GPU) and their repetition", "",
          "| Part | Dataset | Method | Key | Foreign SM (%) | Valid repetition measured at |", "|---|---|---|---|---|---|"]
    L += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in rep["discarded_measurements"]]
    L += ["", "## Notes", "",
          "- The code comment in `src/stage11f/bench.py` that calls Stage 11A \"shared-GPU\" is inaccurate: Stage 11A recorded "
          "zero foreign compute processes. The measurement code is left unchanged after the run. Stage 11A numbers are not mixed in.",
          "- `src/stage11f/final.py`, `verify_final.py` and the report changes were added after the measurements; they only "
          "read them.", ""]
    (out / "FINAL_VERIFICATION.md").write_text("\n".join(L), encoding="utf-8")
    for x in checks:
        print(x["status"], x["check"], "|", x["detail"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
