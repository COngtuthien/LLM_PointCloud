"""VERIFY - independent checks of Stage 12 (metrics are recomputed from the saved voxel predictions with separate code)."""
from __future__ import annotations

import csv
import hashlib
import math
import re

import numpy as np

from src.stage12.common import (CONFIGS, DATASETS_, DS_LABEL, LOG, OUT, PROJECT_ROOT, RES, SEEDS, SPLITS, class_names, head_path,
                                load_json, needs_training, now, save_json, sha256_file)
from src.stage12.evaluate import base_json12, eval_dir, eval_json, group_heads

MANDATORY = ["EXPERIMENT_PLAN.md", "EXECUTION_STATUS.json", "HISTORICAL_ARTIFACT_AUDIT.md", "ABLATION_RESULTS.csv", "ABLATION_PER_SEED.csv",
             "SENSITIVITY_ALPHA.csv", "SENSITIVITY_GAMMA.csv", "SENSITIVITY_BETA.csv", "TOP2_REFINEMENT_METRICS.csv", "TOP2_ORACLE_ANALYSIS.csv",
             "PREDICTION_TRANSITIONS.csv", "CLASSWISE_ANALYSIS.csv", "TRAINING_CONFIGURATION.md", "DATASET_SPLITS.md", "LLM_PROMPT.md",
             "LLM_PRIOR_BANK.json", "LLM_CONTRIBUTION_ANALYSIS.md", "LIMITATIONS_AND_FAILURE_CASES.md", "PAPER_READY_TABLES.tex", "SUPERVISOR_FEEDBACK_RESPONSE.md", "PAPER_REVISION_RECOMMENDATIONS.md",
             "STAGE12_FINAL_REPORT.md", "STAGE12_FINAL_REPORT_EN.md", "STAGE12_FINAL_REPORT.html", "Stage12_Complete_Evaluation.xlsx"]


def rows(n):
    return list(csv.DictReader(open(RES / n, encoding="utf-8")))


def recompute(W, pred):
    C = W.shape[1]
    cm = np.stack([W[pred == p].sum(0) for p in range(C)], 1).astype(np.int64)      # rows = truth, columns = prediction
    iou = [cm[c, c] / u if (u := cm[c].sum() + cm[:, c].sum() - cm[c, c]) else math.nan for c in range(C)]
    return cm, float(np.nanmean(iou)), float(np.trace(cm) / cm.sum())


def run_verify(log=print):
    R = []
    try:
        _checks(R, log)
    except Exception as ex:                       # a crash of a check is a failed verification, never a silent pass
        R.append({"check": "verification finished", "result": "FAIL", "detail": f"{type(ex).__name__}: {ex}"})
        log(f"FAIL verification crashed: {type(ex).__name__}: {ex}")
    return _finish(R, log)


def _checks(R, log):

    def check(name, ok, detail=""):
        R.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": str(detail)[:600]})
        log(f"{'PASS' if ok else 'FAIL'} {name} {str(detail)[:300]}")

    st = load_json(LOG / "STATE.json")["jobs"]
    bad = [k for k, v in st.items() if v["status"] != "COMPLETED" and k not in ("VERIFY",)]
    check("all manifest jobs completed", not bad, bad)
    P = load_json(OUT / "PROTOCOL.json")
    check("frozen protocol unchanged", hashlib.sha256((OUT / "PROTOCOL.json").read_bytes()).hexdigest() == (OUT / "PROTOCOL.sha256").read_text().strip())
    ch = [f for f, h in P["code_sha256"].items() if sha256_file(PROJECT_ROOT / f) != h]
    check("training / evaluation code equals the frozen code", not ch, ch)
    B = load_json(RES / "audits/INTEGRITY_BEFORE.json")["files"]
    ch = [f for f, h in B.items() if not (PROJECT_ROOT / f).exists() or sha256_file(PROJECT_ROOT / f) != h]
    check(f"{len(B)} historical input files unchanged", not ch, ch)
    # ---- heads
    miss, rule, sha, ckn, bb = [], [], [], 0, []
    J = {}
    for ds in DATASETS_:
        for s in SEEDS:
            b = load_json(base_json12(ds, s))
            hs = sorted({h for g in ("REUSED", "CORE", "SENS") for h in group_heads(g, ds, s)})
            for c in hs:
                j = load_json(eval_json(c, ds, s))
                if not j or j.get("status") != "COMPLETED":
                    miss.append(f"{ds}/{s}/{c}")
                    continue
                J[(ds, s, c)] = j
                ckn += 1
                if sha256_file(head_path(c, ds, s)[0] / "checkpoints/best.pth") != j["head"]["checkpoint_sha256"]:
                    sha.append(f"{ds}/{s}/{c}")
            if len({J[(ds, s, c)]["head"]["backbone_sha256"] for c in hs if (ds, s, c) in J}) != 1:
                bb.append(f"{ds}/{s}")
            for c in CONFIGS:
                if needs_training(c, ds, s):
                    x = load_json(head_path(c, ds, s)[0] / "status.json", {})
                    if x.get("status") != "COMPLETED" or x.get("stop_reason") not in ("EARLY_STOPPED", "COMPLETED_AT_100", "COMPLETED_AT_200") or \
                            x.get("epoch", 0) < 50 or (x["stop_reason"] == "EARLY_STOPPED" and x["early_stopping_counter"] < 20):
                        rule.append(f"{ds}/{s}/{c}: {x.get('status')} {x.get('stop_reason')} {x.get('epoch')}")
            if b is None:
                miss.append(f"{ds}/{s}/E0")
    check("every configuration evaluated on both splits", not miss, miss)
    check(f"checkpoint hashes of {ckn} evaluated heads", not sha, sha)
    check("one backbone checkpoint per comparison group", not bb, bb)
    check("stopping rule satisfied by all new heads", not rule, rule)
    # ---- metrics from predictions, transitions, reproduction
    from src.analysis.common import voxel_counts
    from src.datasets.dataset_info import DATASETS
    dm, dt, n, nan = 0.0, 0.0, 0, []
    for ds in DATASETS_:
        for sp in SPLITS:
            sc = DATASETS[ds]["heldout"] if sp == "heldout" else DATASETS[ds]["train_pool"]
            W = np.concatenate([voxel_counts(ds, sp, x)["W"] for x in sc])
            for s in SEEDS:
                t1 = np.load(eval_dir(ds, s) / f"predictions/E0_{sp}.npz")["top3"][:, 0]
                e0 = recompute(W, t1)
                for (d2, s2, c), j in J.items():
                    if (d2, s2) != (ds, s):
                        continue
                    for op in ("P", "all") if c in ("A0", "A1") or c.startswith("E1") else ("P",):
                        o = j["splits"][sp][op]
                        cm, mi, oa = recompute(W, np.load(eval_dir(ds, s) / f"predictions/{c}_{op}_{sp}.npz")["final"])
                        dm = max(dm, abs(mi - o["metrics"]["mIoU"]), abs(oa - o["metrics"]["OA"]), float(np.abs(cm - np.array(o["confusion_matrix"])).max()))
                        dt = max(dt, abs((oa - e0[2]) - o["raw"]["net"] / o["raw"]["points"]))
                        r = o["raw"]
                        if r["net"] != r["corrected"] - r["introduced"] or r["C_to_C"] + r["C_to_I"] + r["I_to_C"] + r["I_to_I"] != r["points"]:
                            nan.append(f"{ds}/{s}/{c}/{op}: transition sum")
                        if not all(math.isfinite(o["metrics"][k]) for k in ("mIoU", "OA", "mAcc", "macro_F1")):
                            nan.append(f"{ds}/{s}/{c}/{op}: non-finite")
                        n += 1
    check(f"metrics recomputed from predictions ({n} operating points)", dm < 1e-12, f"max difference {dm:.1e}")
    check("ΔOA equals net / total", dt < 1e-12, f"max difference {dt:.1e}")
    check("transitions add up and metrics are finite", not nan, nan)
    rep = 0.0
    for ds in DATASETS_:
        for s in SEEDS:
            h = load_json(PROJECT_ROOT / f"outputs/stage11/eval/heads/{ds}/HEVAL__PointNet2_MSG__seed{s}.json")["splits"]
            for c, v in (("A0", "LG"), ("A1hist", "NEUTRAL")):
                if (ds, s, c) not in J:                # already reported as a missing evaluation
                    continue
                for sp in SPLITS:
                    rep = max([rep] + [abs(J[(ds, s, c)]["splits"][sp]["P"]["metrics"][k] - h[sp]["heads"][v]["ops"]["P"]["metrics"][k] if "metrics" in h[sp]["heads"][v]["ops"]["P"]
                                           else J[(ds, s, c)]["splits"][sp]["P"]["metrics"][k] - h[sp]["heads"][v]["ops"]["P"][k]) for k in ("mIoU", "OA")])
    check("reused heads reproduce the Stage 11 numbers", rep < 1e-9, f"max difference {rep:.1e}")
    # ---- tables
    per, abl = rows("ABLATION_PER_SEED.csv"), rows("ABLATION_RESULTS.csv")
    keys = [(r["dataset"], r["split"], r["config"], r["seed"]) for r in per]
    check("per-seed table complete without duplicates", len(keys) == len(set(keys)) == 2 * 2 * 10 * 3, len(keys))
    e = 0.0
    for r in abl:
        for m in ("mIoU", "OA", "mAcc", "Macro-F1", "Correction Rate", "Regression Rate"):
            v = [float(x[m]) for x in per if (x["dataset"], x["split"], x["config"]) == (r["dataset"], r["split"], r["config"])]
            mu = sum(v) / 3
            e = max(e, abs(mu - float(r[m + " mean"])), abs(math.sqrt(sum((x - mu) ** 2 for x in v) / 2) - float(r[m + " SD"])))
    check("mean and sample SD recomputed from the per-seed table", e < 1e-9, f"max difference {e:.1e}")
    e = 0.0
    fd = list(csv.DictReader(open(RES / "figures/data/Fig12_01_ablation_heldout.csv", encoding="utf-8")))
    for r in fd:
        q = next(x for x in per if (x["dataset"], x["split"], x["config"], x["seed"]) == (r["dataset"], "held-out", r["config"], r["seed"]))
        e = max(e, abs(float(r["delta_pp"]) - float(q[f"Δ{r['metric']} vs Full"])))
    for w in ("alpha", "gamma", "beta"):
        T = rows(f"SENSITIVITY_{w.upper()}.csv")
        for r in csv.DictReader(open(RES / f"figures/data/Fig12_02_sensitivity_{w}_validation.csv", encoding="utf-8")):
            q = next(x for x in T if x["dataset"] == r["dataset"] and x["split"] == "validation" and x["seed"] == "mean" and x[w] == r[w])
            e = max(e, abs(float(r["mean"]) - float(q[r["metric"]])))
    check("figure data equals the tables", e < 1e-9 and len(fd) == 96, f"max difference {e:.1e}, {len(fd)} points")
    nn = []
    for f in ("ABLATION_RESULTS.csv", "SENSITIVITY_ALPHA.csv", "SENSITIVITY_GAMMA.csv", "SENSITIVITY_BETA.csv"):
        nn += [f for r in rows(f) if any(str(v).lower() == "nan" for v in r.values())]
    cnt = {w: len([r for r in rows(f"SENSITIVITY_{w.upper()}.csv") if r["seed"] not in ("mean", "SD")]) for w in ("alpha", "gamma", "beta")}
    check("sensitivity grids complete, no NaN", not nn and cnt == {"alpha": 60, "gamma": 60, "beta": 84}, cnt)
    cls = [r["class"] for r in rows("CLASSWISE_ANALYSIS.csv") if r["dataset"] == DS_LABEL["Toronto3D"]][:8]
    check("class order follows the dataset definition", cls == class_names("Toronto3D"), cls)
    # ---- documents
    mis = [f for f in MANDATORY if not (RES / f).exists() or not (RES / f).stat().st_size]
    check("mandatory output files present", not mis, mis)
    h = (RES / "PointCloud_Complete_Research_Report_Stage00_12.html").read_text(encoding="utf-8")
    ids = set(re.findall(r'id=["\']([^"\']+)["\']', h))
    br = [a for a in set(re.findall(r'href=["\']#([^"\']+)["\']', h)) if a not in ids]
    old = (PROJECT_ROOT / "results/stage11f/PointCloud_Complete_Research_Report_Stage00_11F.html").read_text(encoding="utf-8")
    lost = [i for i in set(re.findall(r'id=["\']([^"\']+)["\']', old)) if i not in ids]
    idl = lambda t: re.findall(r'\sid=["\']([^"\']+)["\']', t)
    dup = [i for i in set(idl(h)) if idl(h).count(i) > max(1, idl(old).count(i))]
    check("combined HTML: anchors resolve, ids unique, all earlier sections kept", not br and not lost and not dup, (br[:5], lost[:5], dup[:5]))


def _finish(R, log):
    f = [r for r in R if r["result"] == "FAIL"]
    save_json(RES / "audits/VERIFICATION.json", {"created": now(), "passed": not f, "n_pass": len(R) - len(f), "n_fail": len(f), "failed": [r["check"] for r in f], "checks": R})
    from src.stage12.tables import md_table
    (RES / "audits/VERIFICATION.md").write_text("# Stage 12 verification\n\n" + md_table(R) + "\n", encoding="utf-8")
    from src.stage12.report import build_all
    build_all(final=True, log=log)
    return 0 if not f else 1
