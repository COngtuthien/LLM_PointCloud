"""Stage 11 independent verification audit (re-derives facts from the saved artifacts; never edits a result).

Checks: historical integrity (hash snapshot before vs now), split integrity, seed assignment, configuration
consistency (new seeds vs seed 42), backbone freezing, feature alignment, reconstruction, ground-truth isolation
(label-shuffle invariance of the full inference pipeline), metric recomputation from confusion matrices and from saved
predictions, mean / sample-SD recomputation, matched pairing, timing boundaries, canonical LG-CPAR settings and the
absence of online LLM calls. Output: results/stage11/audits/VERIFICATION.json + .md
"""
from __future__ import annotations

import csv
import glob
import math
import re
import statistics

import numpy as np
import yaml

from src.stage11.common import (ARCHS, CANONICAL, DATASETS_, NEW_SEEDS, OUT11, OUT_UGL, PROJECT_ROOT, R11, SEEDS,
                                VARIANTS, baseline_ckpt, baseline_dir, class_names, head_dir, load_json, now, rel,
                                save_json, sha256_file)

ALLOWED_CFG_DIFF = re.compile(r"^(seed|run_name|output_dir|exp_dir|experiment_dir|run_dir|paths?\..*|created|"
                              r"timestamp|git.*|hostname|output\..*)$")


class V:
    def __init__(self):
        self.checks = []

    def add(self, group, name, ok, detail="", applicable=True):
        self.checks.append({"group": group, "check": name, "status": ("PASS" if ok else "FAIL") if applicable else "PENDING",
                            "detail": detail})
        return ok


def flat(d, p=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{p}{k}."))
    else:
        out[p[:-1]] = d
    return out


def miou_from_cm(cm):
    cm = np.asarray(cm, np.float64)
    tp = np.diag(cm)
    sup = cm.sum(1)
    den = sup + cm.sum(0) - tp
    present = sup > 0
    iou = np.where(den > 0, tp / np.maximum(den, 1e-12), np.nan)
    return float(np.nanmean(iou[present])), float(tp.sum() / cm.sum())


def check_integrity(v):
    before = load_json(R11 / "audits/INTEGRITY_BEFORE.json", {})
    files = before.get("files", {})
    changed, missing = [], []
    for f, meta in files.items():
        p = PROJECT_ROOT / f
        if not p.exists():
            missing.append(f)
        elif p.stat().st_size != meta["bytes"] or sha256_file(p) != meta["sha256"]:
            changed.append(f)
    v.add("integrity", "historical artifacts unchanged (sha256 of %d protected files)" % len(files),
          bool(files) and not changed and not missing, f"changed {changed[:5]} missing {missing[:5]}")
    sp = [f for f in files if f.endswith("split.npy")]
    v.add("integrity", "dataset split files unchanged", bool(sp) and not any(f in changed + missing for f in sp),
          f"{len(sp)} split files")
    return {"changed": changed, "missing": missing, "n": len(files)}


def check_runs(v):
    for arch in ARCHS:
        for ds in DATASETS_:
            ref_cfg = yaml.safe_load(open(baseline_dir(arch, ds, 42) / "config.yaml"))
            for s in NEW_SEEDS:
                d = baseline_dir(arch, ds, s)
                st = load_json(d / "status.json", {})
                tag = f"{arch}/{ds}/seed{s}"
                if st.get("status") != "COMPLETED":
                    v.add("seeds", f"{tag} trained", False, f"status {st.get('status')}", applicable=False)
                    continue
                cfg = yaml.safe_load(open(d / "config.yaml"))
                v.add("seeds", f"{tag} seed assignment", cfg.get("seed") == s and st.get("seed") == s,
                      f"config {cfg.get('seed')} status {st.get('seed')}")
                a, b = flat(ref_cfg), flat(cfg)
                diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
                att = load_json(OUT11 / "baselines/_attempts" / f"{arch}__{ds}__seed{s}.json", {})
                documented = {o.split("=")[0] for o in att.get("overrides", [])}
                bad = [k for k in diff if not ALLOWED_CFG_DIFF.match(k) and k not in documented]
                v.add("config", f"{tag} config equals seed-42 config except seed/paths",
                      not bad, f"differences: {diff}; documented overrides: {sorted(documented)}")


def check_base(v):
    from src.stage11.evaluate import base_json
    for arch in ARCHS:
        for ds in DATASETS_:
            for s in SEEDS:
                b = load_json(base_json(arch, ds, s), {})
                tag = f"{arch}/{ds}/seed{s}"
                if b.get("status") not in ("COMPLETED", "SKIPPED_VALID_EXISTING"):
                    v.add("metrics", f"{tag} BASE evaluated", False, "missing", applicable=False)
                    continue
                for sp in ("validation", "heldout"):
                    m = b["splits"][sp]["metrics"]
                    cm = m.get("confusion_matrix")
                    if cm is None:
                        v.add("metrics", f"{tag} {sp} mIoU from CM", False, "no confusion matrix stored")
                        continue
                    mi, oa = miou_from_cm(cm)
                    v.add("metrics", f"{tag} {sp} mIoU/OA recomputed from CM", abs(mi - m["mIoU"]) < 1e-9 and
                          abs(oa - m["OA"]) < 1e-9, f"{mi:.6f} vs {m['mIoU']:.6f}")
                if s != 42:
                    v.add("freezing", f"{tag} backbone parameters unchanged by evaluation",
                          bool(b.get("parameters_unchanged")))
                    v.add("reconstruction", f"{tag} held-out CM == historical full_resolution_eval",
                          bool(b["splits"]["heldout"]["metrics"].get("crosscheck_historical_full_resolution_cm_equal")))


def check_predictions(v):
    """Recompute BASE metrics of the new seeds from the saved prediction files (independent of the stored metrics)."""
    from src.stage08.evaluate import Truth, evaluate_prediction
    from src.stage11.evaluate import base_json
    from src.datasets.dataset_info import DATASETS
    for ds in DATASETS_:
        names = class_names(ds)
        for sp, scenes in (("heldout", DATASETS[ds]["heldout"]),):
            tr = None
            for arch in ARCHS:
                for s in NEW_SEEDS:
                    p = OUT11 / "eval/base" / ds / "predictions" / f"BASE__{arch}__seed{s}_{sp}.npz"
                    b = load_json(base_json(arch, ds, s), {})
                    if not p.exists() or b.get("status") != "COMPLETED":
                        continue
                    tr = tr or Truth(ds, sp, scenes)
                    top1 = np.load(p)["top3"][:, 0].astype(np.int64)
                    met, _ = evaluate_prediction(tr, top1, names)
                    v.add("metrics", f"{arch}/{ds}/seed{s} {sp} mIoU recomputed from saved predictions",
                          abs(met["mIoU"] - b["splits"][sp]["metrics"]["mIoU"]) < 1e-9,
                          f"{met['mIoU']:.6f} vs {b['splits'][sp]['metrics']['mIoU']:.6f}")


def check_heads(v):
    from src.stage11.evaluate import heval_json, base_json
    for arch in ARCHS:
        for ds in DATASETS_:
            bank = {"LG": sha256_file(OUT_UGL / "cpar_knowledge/llm" / f"{ds}_bank.json"),
                    "NEUTRAL": sha256_file(OUT_UGL / "cpar_knowledge/neutral" / f"{ds}_bank.json")}
            for s in SEEDS:
                tag = f"{arch}/{ds}/seed{s}"
                h = load_json(heval_json(arch, ds, s), {})
                if h.get("status") != "COMPLETED":
                    v.add("pairing", f"{tag} HEVAL", False, "missing", applicable=False)
                    continue
                for sp in ("validation", "heldout"):
                    for var, hv in h["splits"][sp]["heads"].items():
                        cm = hv["ops"]["P"]["confusion_matrix"]
                        mi, _ = miou_from_cm(cm)
                        v.add("metrics", f"{tag} {var} {sp} mIoU recomputed from CM",
                              abs(mi - hv["ops"]["P"]["mIoU"]) < 1e-9)
                    mi, _ = miou_from_cm(h["splits"][sp]["reference"]["confusion_matrix"])
                    v.add("metrics", f"{tag} reference {sp} mIoU recomputed from CM",
                          abs(mi - h["splits"][sp]["reference"]["mIoU"]) < 1e-9)
                for var, hh in h["heads"].items():
                    if hh.get("status") != "OK":
                        v.add("pairing", f"{tag} {var} head present", False, "missing", applicable=False)
                        continue
                    v.add("pairing", f"{tag} {var} head seed == backbone seed", hh["head_seed"] == s,
                          f"head seed {hh['head_seed']}")
                    if arch == "PointNet2_MSG" and s == 42:
                        continue
                    man = load_json(head_dir(arch, ds, s, var) / "stage11_manifest.json", {})
                    bsha = sha256_file(baseline_ckpt(arch, ds, s))
                    v.add("freezing", f"{tag} {var} trained on the evaluated frozen backbone",
                          man.get("backbone_checkpoint_sha256") == bsha)
                    v.add("config", f"{tag} {var} prior bank = frozen historical bank (no new LLM prior)",
                          man.get("bank_content_sha256") is not None and _bank_ok(man, ds, var))
                    cfg = yaml.safe_load(open(head_dir(arch, ds, s, var) / "config.yaml"))
                    found = {"train_budget": cfg.get("train_pool"), "eval_budget": cfg.get("primary_eval"),
                             "learned_coef": cfg.get("cpar", {}).get("learned_coef"),
                             "prior_coef": cfg.get("cpar", {}).get("prior_coef"),
                             "threshold": cfg.get("decision_threshold")}
                    bad = {k: x for k, x in found.items() if x is None or abs(float(x) - CANONICAL[k]) > 1e-12}
                    v.add("config", f"{tag} {var} canonical LG-CPAR settings", not bad, f"mismatch {bad}")
                rep = load_json(OUT11 / "caches" / arch / ds / f"seed{s}" / "EXTRACTION_REPORT.json", {})
                if rep:
                    for sp, chk in rep["splits"].items():
                        if "base_top1_agreement" in chk and chk["base_top1_agreement"] is not None:
                            ok = chk["base_top1_agreement"] == 1.0
                            v.add("alignment", f"{tag} {sp} cached features/logits top-1 == BASE prediction", ok,
                                  f"agreement {chk['base_top1_agreement']}")
                        elif "scenes" in chk:
                            ok = all(x["top3_mismatch_voxels"] == 0 and x["features_max_abs_diff"] == 0 and
                                     x["context_max_abs_diff"] == 0 for x in chk["scenes"].values())
                            v.add("alignment", f"{tag} {sp} Stage 11 cache bit-identical to historical cache", ok)
                        else:
                            v.add("alignment", f"{tag} {sp} alignment reference", False, str(chk), applicable=False)


def _bank_ok(man, ds, var):
    hist = load_json(OUT_UGL / VARIANTS[var] / ds / "seed42" / "cpar_manifest.json", {})
    return hist.get("bank_content_sha256") == man.get("bank_content_sha256")


def check_reconstruction_11D(v):
    from src.stage11.evaluate import heval_json
    for ds in DATASETS_:
        c = load_json(OUT11 / "robustness" / ds / "CLEAN.json", {})
        h = load_json(heval_json("PointNet2_MSG", ds, 42), {})
        if not c or not h:
            v.add("reconstruction", f"{ds} 11D clean pipeline == Stage 08/11C held-out", False, "pending", applicable=False)
            continue
        e0 = h["splits"]["heldout"]["reference"]["mIoU"]
        lg = h["splits"]["heldout"]["heads"]["LG"]["ops"]["P"]["mIoU"]
        e3 = h["splits"]["heldout"]["heads"]["NEUTRAL"]["ops"]["P"]["mIoU"]
        ok = all(abs(a - b) < 1e-9 for a, b in ((c["methods"]["E0"]["mIoU"], e0), (c["methods"]["LG_CPAR"]["mIoU"], lg),
                                                (c["methods"]["E3_CPAR"]["mIoU"], e3)))
        v.add("reconstruction", f"{ds} 11D in-memory pipeline (clean) reproduces cached-path held-out mIoU (E0, E3, LG)",
              ok, f"E0 {c['methods']['E0']['mIoU']:.6f}/{e0:.6f} LG {c['methods']['LG_CPAR']['mIoU']:.6f}/{lg:.6f}")
        s8 = {}
        for f in glob.glob(str(PROJECT_ROOT / "outputs/stage08" / ds / "metrics" / f"REF__{ds}__*.json")):
            d = load_json(f, {})
            if f"E4_LG_CPAR|{ds}|s42|best" in d.get("aliases", []):
                s8 = d
        v.add("reconstruction", f"{ds} Stage 08 LG-CPAR seed-42 record found", bool(s8))
        if s8:
            v.add("reconstruction", f"{ds} LG-CPAR seed-42 held-out == Stage 08 record",
                  abs(s8["splits"]["heldout"]["settings"]["P"]["mIoU"] - lg) < 1e-9)


def check_gt_isolation(v):
    """Full inference pipeline with true vs randomly permuted labels on a held-out block: predictions must be equal."""
    import torch
    from src.stage11.latency import block_support
    from src.stage11.pipeline import Family, MemCloud, clean_heldout_cloud
    if not torch.cuda.is_available():
        v.add("ground_truth", "label-shuffle invariance", False, "no GPU", applicable=False)
        return
    dev = torch.device("cuda")
    for ds in DATASETS_:
        cloud = clean_heldout_cloud(ds)
        blk, sup = block_support(cloud, 16384)
        pts, lab = cloud.points[0][sup], cloud.labels[0][sup]
        fam = Family(ds, dev)
        rng = np.random.default_rng(7)
        a, _, _ = fam.run(MemCloud(ds, "heldout", ["blk"], [pts], [lab]))
        b, _, _ = fam.run(MemCloud(ds, "heldout", ["blk"], [pts], [rng.permutation(lab)]))
        c, _, _ = fam.run(MemCloud(ds, "heldout", ["blk"], [pts], [np.full_like(lab, 255)]))
        ok = all(np.array_equal(a[m], b[m]) and np.array_equal(a[m], c[m]) for m in a)
        v.add("ground_truth", f"{ds} predictions invariant to label permutation / removal (all 5 methods)", ok,
              f"{len(sup)} voxels")
        del fam
        torch.cuda.empty_cache()


def check_stats(v):
    p = R11 / "tables/T11B_04_multiseed_heldout.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    n_ok = n = 0
    for r in rows:
        vals = [float(r[k]) for k in r if k.startswith("mIoU_seed") and r[k] != ""]
        if len(vals) < 2:
            continue
        n += 1
        n_ok += (abs(statistics.mean(vals) - float(r["mIoU_mean"])) < 1e-5 and
                 abs(statistics.stdev(vals) - float(r["mIoU_sd"])) < 1e-5)
    v.add("statistics", "mean / sample SD (ddof=1) recomputed with the statistics module", n_ok == n,
          f"{n_ok}/{n} rows")
    p = R11 / "tables/T11C_05_paired_improvements.csv"
    if p.exists():
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        n_ok = n = 0
        for r in rows:
            vals = [float(r[k]) for k in r if k.startswith("delta_seed") and r[k] != ""]
            if len(vals) < 2:
                continue
            n += 1
            n_ok += abs(statistics.mean(vals) - float(r["delta_mIoU_mean"])) < 1e-5 and \
                abs(statistics.stdev(vals) - float(r["delta_mIoU_sd"])) < 1e-5
        v.add("statistics", "paired deltas formed per seed, then averaged (recomputed)", n_ok == n, f"{n_ok}/{n} rows")


def check_latency(v, A):
    if A["head"]:
        v.add("timing", "instrumented head breakdown reproduces the timed output", all(r.get("instrumented_output_matches", True)
                                                                                       for r in load_json(OUT11 / "latency/head.json", {}).get("rows", [])))
        v.add("timing", ">= 10 warm-up and >= 30 timed head runs", all(r["warmup"] >= 10 and r["timed"] >= 30 for r in A["head"]))
    else:
        v.add("timing", "11A head latency", False, "pending", applicable=False)
    if A["fixed"]:
        v.add("timing", ">= 10 warm-up and >= 30 timed fixed-input runs", all(r["warmup"] >= 10 and r["timed"] >= 30
                                                                               for r in A["fixed"]))
    else:
        v.add("timing", "11A fixed-input latency", False, "pending", applicable=False)
    w = load_json(OUT11 / "latency/e2e_warm.json", {}).get("rows", [])
    if w:
        worst = max(abs(r["unaccounted_s"]) / r["total_direct_s"] for r in w)
        v.add("timing", "end-to-end components sum to the measured total (unaccounted < 5 %)", worst < 0.05,
              f"worst unaccounted fraction {worst:.3f}")
        n = {}
        for r in w:
            n[(r["dataset"], r["method"], r["context_scope"])] = n.get((r["dataset"], r["method"], r["context_scope"]), 0) + 1
        v.add("timing", ">= 5 timed warm full-scene runs per variant", min(n.values()) >= 5, str(min(n.values())))
    else:
        v.add("timing", "11A end-to-end warm", False, "pending", applicable=False)
    for part in ("head", "fixed", "e2e_warm", "e2e_cold"):
        d = load_json(OUT11 / f"latency/{part}.json", {})
        if d:
            mods = (d.get("llm", {}) or {}).get("llm_client_modules_loaded", []) + \
                (d.get("llm_after", {}) or {}).get("llm_client_modules_loaded", [])
            v.add("llm", f"11A {part}: 0 online LLM calls, no LLM client module loaded", not mods, str(mods))


def check_code_llm(v):
    hits = []
    for f in glob.glob(str(PROJECT_ROOT / "src/stage11/*.py")):
        for i, line in enumerate(open(f, encoding="utf-8")):
            if re.match(r"\s*(import|from)\s+(openai|anthropic|httpx|requests)\b", line):
                hits.append(f"{rel(f)}:{i + 1}")
    v.add("llm", "Stage 11 code imports no LLM / HTTP client", not hits, str(hits))


def run(agg):
    v = V()
    integ = check_integrity(v)
    check_runs(v)
    check_base(v)
    check_predictions(v)
    check_heads(v)
    check_reconstruction_11D(v)
    try:
        check_gt_isolation(v)
    except Exception as e:
        v.add("ground_truth", "label-shuffle invariance", False, f"error {e}")
    check_stats(v)
    check_latency(v, agg["A"])
    check_code_llm(v)
    unit = {p.name: load_json(p) for p in (R11 / "audits").glob("UNIT_TESTS_*.json")}
    for k, u in unit.items():
        v.add("unit_tests", k, u["failed"] == 0, f"{u['passed']} passed / {u['failed']} failed")
    c = {s: sum(1 for x in v.checks if x["status"] == s) for s in ("PASS", "FAIL", "PENDING")}
    res = {"created": now(), "counts": c, "passed": c["FAIL"] == 0, "integrity": {k: integ[k] for k in ("changed", "missing", "n")},
           "checks": v.checks}
    save_json(R11 / "audits/VERIFICATION.json", res)
    lines = ["# Stage 11 verification audit", "", f"Created {res['created']}. PASS {c['PASS']}, FAIL {c['FAIL']}, "
             f"PENDING (not yet run) {c['PENDING']}.", "", "| Group | Check | Status | Detail |", "|---|---|---|---|"]
    for x in v.checks:
        if x["status"] != "PASS" or x["group"] in ("integrity", "ground_truth", "reconstruction", "llm", "timing", "statistics"):
            lines.append(f"| {x['group']} | {x['check']} | {x['status']} | {str(x['detail'])[:160].replace('|', '/')} |")
    lines.append("")
    lines.append(f"Rows with PASS in the groups metrics / alignment / pairing / freezing / config / seeds are counted "
                 f"above and listed in VERIFICATION.json.")
    (R11 / "audits/VERIFICATION.md").write_text("\n".join(lines), encoding="utf-8")
    return res
