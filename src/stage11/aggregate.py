"""Stage 11 aggregation: every T11*_ table from the saved JSON results (no metric is typed by hand).

Statistics over seeds: sample mean, sample SD (ddof = 1), min, max, range and a two-sided 95 % t-interval
(t_{0.975, n-1}); with n = 3 the interval is wide and only descriptive. Paired deltas are formed per seed
(head seed = backbone seed) BEFORE averaging. Missing / failed runs are listed, never imputed.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from src.stage11.common import (ARCH_LABEL, ARCHS, CORRUPTIONS, DATASETS_, DS_LABEL, FEATURE_TAP, OUT11, R11, SEEDS,
                                STRUCT_DIM, baseline_ckpt, baseline_dir, class_names, load_json, rel)

TAB = R11 / "tables"
SPLITS = ("validation", "heldout")
METRICS = ("mIoU", "OA", "mAcc", "macro_F1")
HEAD_METHODS_11D = ["E0", "E1", "E2", "E3_CPAR", "LG_CPAR"]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def msd(vals):
    v = np.asarray([x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))], np.float64)
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None, "range": None, "ci95_lo": None,
                "ci95_hi": None}
    sd = float(v.std(ddof=1)) if n > 1 else None
    h = T975.get(n - 1, 1.96) * sd / math.sqrt(n) if sd is not None else None
    m = float(v.mean())
    return {"n": n, "mean": m, "sd": sd, "min": float(v.min()), "max": float(v.max()), "range": float(v.max() - v.min()),
            "ci95_lo": m - h if h is not None else None, "ci95_hi": m + h if h is not None else None}


def pct(x, d=2):
    return "" if x is None else f"{100 * x:.{d}f}"


def pm(s, d=2, scale=100.0):
    if not s or s["mean"] is None:
        return "n/a"
    if s["sd"] is None:
        return f"{scale * s['mean']:.{d}f} (n=1)"
    return f"{scale * s['mean']:.{d}f} ± {scale * s['sd']:.{d}f}" + ("" if s["n"] == 3 else f" (n={s['n']})")


def write_csv(name, rows, cols=None):
    TAB.mkdir(parents=True, exist_ok=True)
    p = TAB / name
    if not rows:
        rows = [{"note": "no data available yet"}]
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else (f"{r[k]:.6g}" if isinstance(r.get(k), float) else r.get(k)))
                        for k in cols})
    return p


# ------------------------------------------------------------------ loaders
def base(arch, ds, seed):
    from src.stage11.evaluate import base_json
    b = load_json(base_json(arch, ds, seed), {})
    return b if b.get("status") in ("COMPLETED", "SKIPPED_VALID_EXISTING") else None


def heval(arch, ds, seed):
    from src.stage11.evaluate import heval_json
    h = load_json(heval_json(arch, ds, seed), {})
    return h if h.get("status") == "COMPLETED" else None


def training_info(arch, ds, seed):
    d = baseline_dir(arch, ds, seed)
    st = load_json(d / "status.json", {})
    hist = []
    hp = d / "training_history.csv"
    if hp.exists():
        with open(hp) as f:
            hist = list(csv.DictReader(f))
    secs = sum(float(r["epoch_seconds"]) for r in hist) if hist else None
    peak = max(float(r["gpu_peak_mem_gb"]) for r in hist) if hist else st.get("peak_gpu_mem_gb")
    ck = baseline_ckpt(arch, ds, seed)
    return {"status": st.get("status"), "best_epoch": st.get("best_epoch"), "total_epochs": st.get("epoch"),
            "max_epochs": st.get("max_epochs"), "best_val_mIoU_training": st.get("best_val_mIoU"),
            "training_hours": secs / 3600 if secs else None, "peak_train_gpu_GB": peak, "dir": rel(d),
            "checkpoint_exists": ck.exists(), "history": hist, "seed_in_status": st.get("seed")}


# ------------------------------------------------------------------ 11B
def build_11B():
    runs, man = [], []
    for arch in ARCHS:
        for ds in DATASETS_:
            for seed in SEEDS:
                tr = training_info(arch, ds, seed)
                b = base(arch, ds, seed)
                man.append({"architecture": ARCH_LABEL[arch], "arch_id": arch, "dataset": DS_LABEL[ds], "seed": seed,
                            "origin": "historical (Stage 01-03 / 09)" if seed == 42 else "Stage 11B (new)",
                            "training_status": tr["status"] or "MISSING", "evaluation_status": b["status"] if b else "MISSING",
                            "run_dir": tr["dir"], "checkpoint": rel(baseline_ckpt(arch, ds, seed)),
                            "checkpoint_sha256": (b or {}).get("checkpoint_sha256") or (b or {}).get("backbone", {}).get("checkpoint_sha256"),
                            "valid": bool(b) and tr["status"] == "COMPLETED"})
                r = {"arch": arch, "architecture": ARCH_LABEL[arch], "dataset": ds, "seed": seed, "valid": man[-1]["valid"],
                     **{k: tr[k] for k in ("best_epoch", "total_epochs", "max_epochs", "training_hours",
                                           "peak_train_gpu_GB", "best_val_mIoU_training")}, "_hist": tr["history"]}
                if b:
                    for sp in SPLITS:
                        m = b["splits"][sp]["metrics"]
                        for k in METRICS:
                            r[f"{sp}_{k}"] = m[k]
                        r[f"{sp}_per_class"] = m.get("per_class", {})
                        r[f"{sp}_inference_s"] = b["splits"][sp].get("inference_seconds")
                runs.append(r)
    write_csv("T11B_01_experiment_manifest.csv", man)
    cols = ["architecture", "dataset", "seed", "valid", "best_epoch", "total_epochs", "max_epochs"] + \
           [f"{sp}_{k}" for sp in SPLITS for k in METRICS]
    write_csv("T11B_02_individual_seed_results.csv", runs, cols)
    agg = {}
    for sp, name in (("validation", "T11B_03_multiseed_validation.csv"), ("heldout", "T11B_04_multiseed_heldout.csv")):
        rows = []
        for arch in ARCHS:
            for ds in DATASETS_:
                rr = [r for r in runs if r["arch"] == arch and r["dataset"] == ds and r["valid"]]
                row = {"architecture": ARCH_LABEL[arch], "dataset": DS_LABEL[ds], "n_seeds": len(rr),
                       "seeds": " ".join(str(r["seed"]) for r in rr)}
                for k in METRICS:
                    s = msd([r.get(f"{sp}_{k}") for r in rr])
                    agg[(arch, ds, sp, k)] = s
                    row.update({f"{k}_mean": s["mean"], f"{k}_sd": s["sd"], f"{k}_min": s["min"], f"{k}_max": s["max"],
                                f"{k}_range": s["range"], f"{k}_ci95_lo": s["ci95_lo"], f"{k}_ci95_hi": s["ci95_hi"]})
                    for r in rr:
                        row[f"{k}_seed{r['seed']}"] = r.get(f"{sp}_{k}")
                rows.append(row)
        write_csv(name, rows)
    pc = []
    for arch in ARCHS:
        for ds in DATASETS_:
            rr = [r for r in runs if r["arch"] == arch and r["dataset"] == ds and r["valid"]]
            for c in class_names(ds):
                row = {"architecture": ARCH_LABEL[arch], "dataset": DS_LABEL[ds], "class": c}
                for sp in SPLITS:
                    for key, out in (("IoU", "IoU"), ("recall", "accuracy")):
                        vals = [r[f"{sp}_per_class"].get(c, {}).get(key) for r in rr]
                        vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
                        s = msd(vals)
                        row.update({f"{sp}_{out}_mean": s["mean"], f"{sp}_{out}_sd": s["sd"], f"{sp}_{out}_range": s["range"],
                                    f"{sp}_{out}_n": s["n"]})
                pc.append(row)
    write_csv("T11B_05_per_class_stability.csv", pc)
    eff = []
    for arch in ARCHS:
        for ds in DATASETS_:
            rr = [r for r in runs if r["arch"] == arch and r["dataset"] == ds and r["valid"]]
            row = {"architecture": ARCH_LABEL[arch], "dataset": DS_LABEL[ds], "n_seeds": len(rr)}
            for k in ("training_hours", "best_epoch", "total_epochs", "peak_train_gpu_GB", "heldout_inference_s"):
                s = msd([r.get(k) for r in rr])
                row.update({f"{k}_mean": s["mean"], f"{k}_sd": s["sd"]})
                for r in rr:
                    row[f"{k}_seed{r['seed']}"] = r.get(k)
            eff.append(row)
    write_csv("T11B_06_training_efficiency.csv", eff)
    main = []
    for arch in ARCHS:
        row = {"Method": ARCH_LABEL[arch]}
        for ds, lab in (("Toronto3D", "Toronto"), ("ParisLille3D", "Paris")):
            row[f"{lab} mIoU"] = pm(agg.get((arch, ds, "heldout", "mIoU")))
            row[f"{lab} OA"] = pm(agg.get((arch, ds, "heldout", "OA")))
        main.append(row)
    write_csv("T11B_00_main_table_heldout.csv", main)
    main_v = []
    for arch in ARCHS:
        row = {"Method": ARCH_LABEL[arch]}
        for ds, lab in (("Toronto3D", "Toronto"), ("ParisLille3D", "Paris")):
            row[f"{lab} mIoU"] = pm(agg.get((arch, ds, "validation", "mIoU")))
            row[f"{lab} OA"] = pm(agg.get((arch, ds, "validation", "OA")))
        main_v.append(row)
    write_csv("T11B_00_main_table_validation.csv", main_v)
    return {"runs": runs, "manifest": man, "agg": agg, "main": main, "main_validation": main_v}


# ------------------------------------------------------------------ 11C
def build_11C():
    from src.stage11.common import head_dir, VARIANTS
    iface, man, per, ctrl, sw, ovh, cls = [], [], [], [], [], [], []
    for arch in ARCHS:
        D = FEATURE_TAP[arch]["dim"]
        iface.append({"backbone": ARCH_LABEL[arch], "feature_layer": FEATURE_TAP[arch]["layer"], "native_dim": D,
                      "adapter": "identity" if D == STRUCT_DIM else f"Linear({D}->{STRUCT_DIM}) after training-split z-score",
                      "adapter_parameters": 0 if D == STRUCT_DIM else D * STRUCT_DIM + STRUCT_DIM,
                      "alignment": "per-voxel; same coverage/R2 protocol and accumulation as the logits; features and "
                                   "logits from one pass (classifier-on-tap unit test). Top-1 agreement with BASE: see "
                                   "audits/VERIFICATION.json (PointNet++ seeds 123/2027: multipass_r2 cache vs "
                                   "single-pass BASE differ by design; KPConv/RandLA-Net <= 0.006 % numerical)",
                      "inference_protocol": "multipass_r2 (Stage 03)" if arch == "PointNet2_MSG" else "native coverage "
                      "inference (Stage 08/10 BASE)", "feature_storage": "float16 cache (as Stage 05)"})
    pairs = {}
    for arch in ARCHS:
        for ds in DATASETS_:
            names = class_names(ds)
            for seed in SEEDS:
                h = heval(arch, ds, seed)
                for v in VARIANTS:
                    hm = load_json(head_dir(arch, ds, seed, v) / "stage11_manifest.json", {})
                    reused = load_json(head_dir(arch, ds, seed, v) / "REUSED_HISTORICAL.json", {})
                    st = load_json(head_dir(arch, ds, seed, v) / "status.json", {})
                    man.append({"backbone": ARCH_LABEL[arch], "dataset": DS_LABEL[ds], "seed": seed, "variant": v,
                                "experiment_config": VARIANTS[v], "origin": "reused Stage 07 Revised" if reused else "Stage 11C",
                                "training_status": "COMPLETED (historical)" if reused else (st.get("status") or "MISSING"),
                                "evaluated": bool(h and h["heads"].get(v, {}).get("status") == "OK"),
                                "best_epoch": st.get("best_epoch"), "adapter_parameters": hm.get("adapter_parameters", 0),
                                "trainable_parameters": hm.get("trainable_parameters"),
                                "bank_kind": hm.get("bank_kind", "llm" if v == "LG" else "neutral")})
                if not h:
                    continue
                for sp in SPLITS:
                    e = h["splits"][sp]
                    ref = e["reference"]
                    row = {"backbone": ARCH_LABEL[arch], "arch": arch, "dataset": ds, "seed": seed, "split": sp,
                           "ref_mIoU": ref["mIoU"], "ref_OA": ref["OA"],
                           "oracle_top2_budget05_mIoU": e["oracle_top2_budget05"]["voxel_oracle"]["mIoU"],
                           "oracle_top2_unrestricted_mIoU": e["oracle_top2_unrestricted"]["voxel_oracle"]["mIoU"],
                           "top2_coverage": ref.get("top2_coverage"), "top3_coverage": ref.get("top3_coverage")}
                    for v in VARIANTS:
                        hv = e["heads"].get(v)
                        if not hv:
                            continue
                        P = hv["ops"]["P"]
                        row[f"{v}_mIoU"] = P["mIoU"]
                        row[f"{v}_OA"] = P["OA"]
                        row[f"{v}_delta_mIoU"] = P["mIoU"] - ref["mIoU"]
                        row[f"{v}_delta_OA"] = P["OA"] - ref["OA"]
                        for op in ("b02", "b10", "all"):
                            row[f"{v}_{op}_delta_mIoU"] = hv["ops"][op]["mIoU"] - ref["mIoU"]
                        rs = P["refinement"]
                        sw.append({"backbone": ARCH_LABEL[arch], "dataset": DS_LABEL[ds], "seed": seed, "split": sp,
                                   "variant": v, "changed_voxels": rs["switched_voxels"],
                                   "changed_raw_points": rs["beneficial_raw"] + rs["harmful_raw"] + rs["wrong_to_wrong_raw"],
                                   "beneficial_raw": rs["beneficial_raw"], "harmful_raw": rs["harmful_raw"],
                                   "wrong_to_wrong_raw": rs["wrong_to_wrong_raw"], "net_corrected_raw": rs["net_corrected_raw"],
                                   "switch_precision": rs["switch_precision"], "switch_coverage": rs["switch_coverage"],
                                   "E0_errors_raw": rs["E0_errors_raw"], "errors_outside_top2_raw": rs["errors_outside_top2_raw"],
                                   "delta_mIoU": P["mIoU"] - ref["mIoU"]})
                        if sp == "heldout":
                            pr = P.get("per_class", {})
                            rpc = ref.get("per_class", {})
                            for c in names:
                                a, b = pr.get(c, {}).get("IoU"), rpc.get(c, {}).get("IoU")
                                if a is None or b is None or (isinstance(a, float) and math.isnan(a)):
                                    continue
                                cls.append({"backbone": ARCH_LABEL[arch], "dataset": DS_LABEL[ds], "seed": seed,
                                            "variant": v, "class": c, "ref_IoU": b, "IoU": a, "delta_IoU": a - b})
                    per.append(row)
                for v in VARIANTS:
                    hh = h["heads"].get(v, {})
                    if hh.get("status") != "OK":
                        continue
                    cc = h["splits"]["heldout"]["cache_costs"]
                    ovh.append({"backbone": ARCH_LABEL[arch], "dataset": DS_LABEL[ds], "seed": seed, "variant": v,
                                "head_parameters_total": hh["parameters_total"], "adapter_parameters": hh["adapter_parameters"],
                                "modulator_parameters": hh["modulator_parameters"],
                                "head_seconds_heldout_warm": h["splits"]["heldout"]["heads"][v]["head_seconds_warm"],
                                "feature_extraction_seconds_heldout": cc.get("feature_extraction_seconds"),
                                "semantic_context_seconds_heldout": cc.get("semantic_context_seconds"),
                                "feature_cache_GB_heldout": (cc.get("feature_cache_bytes") or 0) / 2 ** 30,
                                "backbone_inference_seconds_heldout": ((base(arch, ds, seed) or {}).get("splits", {})
                                                                       .get("heldout", {}).get("inference_seconds"))})
    write_csv("T11C_01_backbone_feature_interfaces.csv", iface)
    write_csv("T11C_02_experiment_manifest.csv", man)
    cols = ["backbone", "dataset", "seed", "ref_mIoU", "LG_mIoU", "LG_delta_mIoU", "ref_OA", "LG_OA", "LG_delta_OA",
            "NEUTRAL_mIoU", "NEUTRAL_delta_mIoU", "oracle_top2_budget05_mIoU", "oracle_top2_unrestricted_mIoU",
            "top2_coverage", "LG_b02_delta_mIoU", "LG_b10_delta_mIoU", "LG_all_delta_mIoU"]
    write_csv("T11C_03_cross_backbone_validation.csv", [r for r in per if r["split"] == "validation"], cols)
    write_csv("T11C_04_cross_backbone_heldout.csv", [r for r in per if r["split"] == "heldout"], cols)
    paired, agg = [], {}
    for arch in ARCHS:
        for ds in DATASETS_:
            for sp in SPLITS:
                rr = [r for r in per if r["arch"] == arch and r["dataset"] == ds and r["split"] == sp and "LG_mIoU" in r]
                s_ref, s_lg = msd([r["ref_mIoU"] for r in rr]), msd([r["LG_mIoU"] for r in rr])
                s_d = msd([r["LG_delta_mIoU"] for r in rr])
                s_doa = msd([r["LG_delta_OA"] for r in rr])
                rn = [r for r in rr if "NEUTRAL_mIoU" in r]
                s_dn = msd([r["NEUTRAL_delta_mIoU"] for r in rn])
                s_lmn = msd([r["LG_mIoU"] - r["NEUTRAL_mIoU"] for r in rn])
                s_orc = msd([r["oracle_top2_budget05_mIoU"] - r["ref_mIoU"] for r in rr])
                agg[(arch, ds, sp)] = {"ref": s_ref, "lg": s_lg, "delta": s_d, "delta_neutral": s_dn, "lg_minus_neutral": s_lmn,
                                       "oracle_gain": s_orc, "deltas": [r["LG_delta_mIoU"] for r in rr],
                                       "seeds": [r["seed"] for r in rr]}
                paired.append({"backbone": ARCH_LABEL[arch], "dataset": DS_LABEL[ds], "split": sp, "n_pairs": s_d["n"],
                               "ref_mIoU_mean": s_ref["mean"], "ref_mIoU_sd": s_ref["sd"],
                               "LG_mIoU_mean": s_lg["mean"], "LG_mIoU_sd": s_lg["sd"],
                               "delta_mIoU_mean": s_d["mean"], "delta_mIoU_sd": s_d["sd"],
                               "delta_mIoU_ci95_lo": s_d["ci95_lo"], "delta_mIoU_ci95_hi": s_d["ci95_hi"],
                               "delta_mIoU_min": s_d["min"], "delta_mIoU_max": s_d["max"],
                               "n_positive": sum(1 for r in rr if r["LG_delta_mIoU"] > 0),
                               "delta_OA_mean": s_doa["mean"], "delta_OA_sd": s_doa["sd"],
                               "oracle_top2_budget05_gain_mean": s_orc["mean"],
                               "fraction_of_oracle_gain": (s_d["mean"] / s_orc["mean"]) if s_orc["mean"] else None,
                               **{f"delta_seed{r['seed']}": r["LG_delta_mIoU"] for r in rr}})
                ctrl.append({"backbone": ARCH_LABEL[arch], "dataset": DS_LABEL[ds], "split": sp, "n_pairs": s_lmn["n"],
                             "LG_delta_mean": s_d["mean"], "NEUTRAL_delta_mean": s_dn["mean"], "NEUTRAL_delta_sd": s_dn["sd"],
                             "LG_minus_NEUTRAL_mean": s_lmn["mean"], "LG_minus_NEUTRAL_sd": s_lmn["sd"],
                             "LG_minus_NEUTRAL_ci95_lo": s_lmn["ci95_lo"], "LG_minus_NEUTRAL_ci95_hi": s_lmn["ci95_hi"],
                             **{f"LG_minus_NEUTRAL_seed{r['seed']}": r["LG_mIoU"] - r["NEUTRAL_mIoU"] for r in rn}})
    write_csv("T11C_05_paired_improvements.csv", paired)
    cls_agg = []
    for arch in ARCHS:
        for ds in DATASETS_:
            for c in class_names(ds):
                for v in VARIANTS:
                    rr = [r for r in cls if r["backbone"] == ARCH_LABEL[arch] and r["dataset"] == DS_LABEL[ds]
                          and r["class"] == c and r["variant"] == v]
                    if not rr:
                        continue
                    s = msd([r["delta_IoU"] for r in rr])
                    cls_agg.append({"backbone": ARCH_LABEL[arch], "dataset": DS_LABEL[ds], "split": "heldout",
                                    "variant": v, "class": c, "n_pairs": s["n"], "ref_IoU_mean": msd([r["ref_IoU"] for r in rr])["mean"],
                                    "delta_IoU_mean": s["mean"], "delta_IoU_sd": s["sd"],
                                    **{f"delta_seed{r['seed']}": r["delta_IoU"] for r in rr}})
    write_csv("T11C_06_classwise_improvements.csv", cls_agg)
    write_csv("T11C_07_switch_analysis.csv", sw)
    write_csv("T11C_08_computational_overhead.csv", ovh)
    write_csv("T11C_09_neutral_prior_controls.csv", ctrl)
    main = []
    for arch in ARCHS:
        row = {"Backbone": ARCH_LABEL[arch]}
        for ds, lab in (("Toronto3D", "Toronto"), ("ParisLille3D", "Paris")):
            a = agg.get((arch, ds, "heldout"))
            row[f"{lab} Original"] = pm(a["ref"]) if a else "n/a"
            row[f"{lab} +LG-CPAR"] = pm(a["lg"]) if a else "n/a"
            row[f"{lab} Delta"] = (pm(a["delta"]) if a and a["delta"]["n"] else "n/a")
        main.append(row)
    write_csv("T11C_00_main_table_heldout.csv", main)
    main_v = []
    for arch in ARCHS:
        row = {"Backbone": ARCH_LABEL[arch]}
        for ds, lab in (("Toronto3D", "Toronto"), ("ParisLille3D", "Paris")):
            a = agg.get((arch, ds, "validation"))
            row[f"{lab} Original"] = pm(a["ref"]) if a else "n/a"
            row[f"{lab} +LG-CPAR"] = pm(a["lg"]) if a else "n/a"
            row[f"{lab} Delta"] = (pm(a["delta"]) if a and a["delta"]["n"] else "n/a")
        main_v.append(row)
    write_csv("T11C_00_main_table_validation.csv", main_v)
    return {"per": per, "agg": agg, "paired": paired, "ctrl": ctrl, "sw": sw, "ovh": ovh, "manifest": man,
            "iface": iface, "main": main, "main_validation": main_v, "cls": cls_agg}


# ------------------------------------------------------------------ 11D
def build_11D():
    ROB = OUT11 / "robustness"
    manifest, res, summ, pcd = [], [], [], []
    clean = {ds: load_json(ROB / ds / "CLEAN.json", {}) for ds in DATASETS_}
    data = {}
    for ds in DATASETS_:
        names = class_names(ds)
        for kind, spec in CORRUPTIONS.items():
            for lv in spec["levels"]:
                for cs in (42, 123, 2027):
                    p = ROB / ds / kind / f"{kind}_{lv:g}_cs{cs}.json"
                    r = load_json(p, {})
                    ok = r.get("status") == "COMPLETED"
                    ci = r.get("corruption", {})
                    manifest.append({"dataset": DS_LABEL[ds], "kind": kind, "parameter": spec["param"], "level": lv,
                                     "corruption_seed": cs, "status": "COMPLETED" if ok else "MISSING",
                                     "realised_removed_fraction": ci.get("realised_removed_fraction"),
                                     "realised_sigma_m": ci.get("realised_sigma_m"),
                                     "n_raw_retained": r.get("n_raw_retained"), "n_voxels_corrupted": r.get("n_voxels_corrupted"),
                                     "n_voxels_clean": r.get("n_voxels_clean"),
                                     "classes_absent_retained": " ".join(r.get("classes_absent_retained", [])),
                                     "file": rel(p)})
                    if not ok:
                        continue
                    for m in HEAD_METHODS_11D:
                        c, k = r["methods"][m]["corrupted"], r["methods"][m]["clean_same_support"]
                        row = {"dataset": DS_LABEL[ds], "ds": ds, "kind": kind, "level": lv, "corruption_seed": cs,
                               "method": m, "clean_mIoU": k["mIoU"], "corrupted_mIoU": c["mIoU"], "clean_OA": k["OA"],
                               "corrupted_OA": c["OA"], "abs_degradation_pp": 100 * (k["mIoU"] - c["mIoU"]),
                               "relative_retention_pct": 100 * c["mIoU"] / k["mIoU"]}
                        res.append(row)
                        data.setdefault((ds, kind, lv, m), []).append(row)
                        for n in names:
                            a, b = c.get("per_class", {}).get(n, {}).get("IoU"), k.get("per_class", {}).get(n, {}).get("IoU")
                            if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or \
                                    (isinstance(b, float) and math.isnan(b)):
                                continue
                            pcd.append({"ds": ds, "kind": kind, "level": lv, "cs": cs, "method": m, "class": n,
                                        "clean": b, "corrupted": a})
    # paired LG - E0 / LG - E3 per condition and seed
    for (ds, kind, lv, m), rows in data.items():
        s_c = msd([r["corrupted_mIoU"] for r in rows])
        s_deg = msd([r["abs_degradation_pp"] / 100 for r in rows])
        s_ret = msd([r["relative_retention_pct"] / 100 for r in rows])
        e0 = {r["corruption_seed"]: r for r in data.get((ds, kind, lv, "E0"), [])}
        e3 = {r["corruption_seed"]: r for r in data.get((ds, kind, lv, "E3_CPAR"), [])}
        d_e0 = msd([r["corrupted_mIoU"] - e0[r["corruption_seed"]]["corrupted_mIoU"] for r in rows if r["corruption_seed"] in e0])
        d_e3 = msd([r["corrupted_mIoU"] - e3[r["corruption_seed"]]["corrupted_mIoU"] for r in rows if r["corruption_seed"] in e3])
        summ.append({"dataset": DS_LABEL[ds], "ds": ds, "kind": kind, "level": lv, "method": m, "n_corruption_seeds": s_c["n"],
                     "clean_mIoU_same_support_mean": msd([r["clean_mIoU"] for r in rows])["mean"],
                     "corrupted_mIoU_mean": s_c["mean"], "corrupted_mIoU_sd": s_c["sd"],
                     "abs_degradation_pp_mean": 100 * s_deg["mean"], "abs_degradation_pp_sd": 100 * s_deg["sd"] if s_deg["sd"] is not None else None,
                     "relative_retention_pct_mean": 100 * s_ret["mean"],
                     "relative_retention_pct_sd": 100 * s_ret["sd"] if s_ret["sd"] is not None else None,
                     "corrupted_OA_mean": msd([r["corrupted_OA"] for r in rows])["mean"],
                     "delta_vs_E0_mIoU_mean": d_e0["mean"], "delta_vs_E0_mIoU_sd": d_e0["sd"],
                     "delta_vs_E3_CPAR_mIoU_mean": d_e3["mean"], "delta_vs_E3_CPAR_mIoU_sd": d_e3["sd"]})
    # across-severity summary per kind
    for ds in DATASETS_:
        for kind, spec in CORRUPTIONS.items():
            for m in HEAD_METHODS_11D:
                rr = [s for s in summ if s["ds"] == ds and s["kind"] == kind and s["method"] == m and s["level"] != "ALL"]
                if not rr:
                    continue
                worst = max(spec["levels"])
                w = [s for s in rr if s["level"] == worst]
                summ.append({"dataset": DS_LABEL[ds], "ds": ds, "kind": kind, "level": "ALL", "method": m,
                             "n_corruption_seeds": sum(s["n_corruption_seeds"] for s in rr),
                             "corrupted_mIoU_mean": float(np.mean([s["corrupted_mIoU_mean"] for s in rr])),
                             "abs_degradation_pp_mean": float(np.mean([s["abs_degradation_pp_mean"] for s in rr])),
                             "relative_retention_pct_mean": float(np.mean([s["relative_retention_pct_mean"] for s in rr])),
                             "worst_severity_corrupted_mIoU": w[0]["corrupted_mIoU_mean"] if w else None,
                             "delta_vs_E0_mIoU_mean": float(np.mean([s["delta_vs_E0_mIoU_mean"] for s in rr if s["delta_vs_E0_mIoU_mean"] is not None]))
                             if any(s["delta_vs_E0_mIoU_mean"] is not None for s in rr) else None})
    write_csv("T11D_01_corruption_manifest.csv", manifest)
    write_csv("T11D_02_corruption_results.csv", res)
    write_csv("T11D_03_robustness_summary.csv", summ)
    pc = []
    keys = sorted({(r["ds"], r["kind"], r["level"], r["method"], r["class"]) for r in pcd}, key=str)
    for k in keys:
        rr = [r for r in pcd if (r["ds"], r["kind"], r["level"], r["method"], r["class"]) == k]
        s = msd([r["clean"] - r["corrupted"] for r in rr])
        pc.append({"dataset": DS_LABEL[k[0]], "kind": k[1], "level": k[2], "method": k[3], "class": k[4],
                   "clean_IoU_mean": float(np.mean([r["clean"] for r in rr])),
                   "corrupted_IoU_mean": float(np.mean([r["corrupted"] for r in rr])),
                   "IoU_degradation_pp_mean": 100 * s["mean"], "IoU_degradation_pp_sd": 100 * s["sd"] if s["sd"] is not None else None,
                   "n_corruption_seeds": s["n"]})
    write_csv("T11D_04_per_class_degradation.csv", pc)
    return {"manifest": manifest, "res": res, "summ": summ, "clean": clean}


# ------------------------------------------------------------------ 11A
def build_11A():
    L = OUT11 / "latency"
    head = load_json(L / "head.json", {})
    fixed = load_json(L / "fixed.json", {})
    warm = load_json(L / "e2e_warm.json", {})
    cold = load_json(L / "e2e_cold.json", {})
    contention = {}
    for part, d in (("head", head), ("fixed", fixed), ("e2e_warm", warm), ("e2e_cold", cold)):
        if d:
            snaps = [d.get("gpu_before", {}), d.get("gpu_after", {})] + \
                    [m.get(x, {}) for m in d.get("meta", {}).values() if isinstance(m, dict) for x in ("before", "after")]
            contention[part] = max(int(s.get("foreign_compute_apps") or 0) for s in snaps if isinstance(s, dict)) if snaps else None
    hr = [dict(r, contention_foreign_apps=contention.get("head")) for r in head.get("rows", [])]
    write_csv("T11A_01_refinement_head_latency.csv", hr,
              ["dataset", "method", "candidates", "n", "mean_ms", "std_ms", "p50_ms", "p95_ms", "min_ms", "max_ms",
               "throughput_points_per_s", "parameters", "modulator_parameters", "precision", "batch", "warmup", "timed",
               "contention_foreign_apps"])
    fr = [dict(r, contention_foreign_apps=contention.get("fixed")) for r in fixed.get("rows", [])]
    write_csv("T11A_02_fixed_input_latency.csv", fr,
              ["dataset", "method", "target_block_voxels", "evaluated_voxels", "input_voxels_with_support", "support_margin_m",
               "n", "mean_ms", "std_ms", "p50_ms", "p95_ms", "throughput_points_per_s", "candidates", "warmup", "timed",
               "dataloader_workers", "contention_foreign_apps"])
    e2e = []
    for d, mode in ((warm, "warm"), (cold, "cold")):
        rows = d.get("rows", [])
        for ds in DATASETS_:
            for m, scope in {(r["method"], r["context_scope"]) for r in rows if r["dataset"] == ds}:
                rr = [r for r in rows if r["dataset"] == ds and r["method"] == m and r["context_scope"] == scope]
                key = "process_wall_s" if mode == "cold" else "total_direct_s"
                s = msd([r[key] for r in rr])
                pipe = msd([r["total_direct_s"] for r in rr])
                e2e.append({"dataset": DS_LABEL[ds], "method": m, "context_scope": scope, "mode": mode, "n_runs": s["n"],
                            "total_s_mean": s["mean"], "total_s_sd": s["sd"], "total_s_min": s["min"], "total_s_max": s["max"],
                            "p50_s": float(np.percentile([r[key] for r in rr], 50)),
                            "p95_s": float(np.percentile([r[key] for r in rr], 95)),
                            "pipeline_s_mean": pipe["mean"], "raw_points": rr[0]["raw_points"], "voxels": rr[0]["voxels"],
                            "raw_points_per_s": rr[0]["raw_points"] / s["mean"], "peak_gpu_GB_max": max(r["peak_gpu_GB"] or 0 for r in rr),
                            "candidates": rr[0]["candidates"], "context_rows": rr[0]["context_rows"],
                            "cuda_init_s_mean": msd([r.get("cuda_init_s") for r in rr])["mean"],
                            "model_load_s_mean": msd([r.get("model_load_s") for r in rr])["mean"],
                            "contention_foreign_apps_max": max(int(r.get("foreign_gpu_apps") or 0) for r in rr),
                            "online_llm_calls": 0})
    write_csv("T11A_03_end_to_end_runtime.csv", e2e)
    br = []
    for d, mode in ((warm, "warm"), (cold, "cold")):
        rows = d.get("rows", [])
        for ds in DATASETS_:
            for m, scope in sorted({(r["method"], r["context_scope"]) for r in rows if r["dataset"] == ds}):
                rr = [r for r in rows if r["dataset"] == ds and r["method"] == m and r["context_scope"] == scope]
                row = {"dataset": DS_LABEL[ds], "method": m, "context_scope": scope, "mode": mode, "n_runs": len(rr)}
                for k in ("cuda_init_s", "model_load_s", "load_voxels_kdtree_s", "backbone_s", "gate_s", "context_s",
                          "head_s", "reconstruct_s", "unaccounted_s", "total_direct_s"):
                    v = [r.get(k) for r in rr if r.get(k) is not None]
                    row[f"{k}_mean"] = float(np.mean(v)) if v else None
                if mode == "cold":
                    row["process_wall_s_mean"] = float(np.mean([r["process_wall_s"] for r in rr]))
                br.append(row)
    for r in hr:
        if r.get("candidates") == 65536:
            br.append({"dataset": DS_LABEL.get(r["dataset"], r["dataset"]), "method": r["method"], "mode": "head-only 65,536 candidates",
                       "normalize_ms": r.get("part_normalize_ms"), "modulation_ms": r.get("part_modulation_ms"),
                       "context_branch_ms": r.get("part_context_branch_ms"), "head_ms": r.get("part_head_ms")})
    write_csv("T11A_04_runtime_breakdown.csv", br)
    mem = []
    for r in hr:
        mem.append({"part": "A head", "dataset": r["dataset"], "method": r["method"], "size": r["candidates"],
                    "throughput_points_per_s": r.get("throughput_points_per_s"),
                    "peak_alloc_above_resident_MB": r.get("peak_alloc_above_resident_MB"), "reserved_MB": r.get("reserved_MB")})
    for r in fr:
        mem.append({"part": "B fixed input", "dataset": r["dataset"], "method": r["method"], "size": r["target_block_voxels"],
                    "throughput_points_per_s": r.get("throughput_points_per_s")})
    for r in e2e:
        mem.append({"part": f"C full scene ({r['mode']})", "dataset": r["dataset"], "method": f"{r['method']}/{r['context_scope']}",
                    "size": r["raw_points"], "throughput_points_per_s": r["raw_points_per_s"], "peak_GB": r["peak_gpu_GB_max"]})
    write_csv("T11A_05_memory_throughput.csv", mem)
    llm = {p: (d.get("llm"), d.get("llm_after")) for p, d in (("head", head), ("fixed", fixed), ("e2e_warm", warm),
                                                              ("e2e_cold", cold)) if d}
    return {"head": hr, "fixed": fr, "e2e": e2e, "breakdown": br, "contention": contention, "llm": llm,
            "status": {p: bool(d) for p, d in (("head", head), ("fixed", fixed), ("e2e_warm", warm), ("e2e_cold", cold))},
            "device": head.get("device") or fixed.get("device")}


def build_all():
    return {"A": build_11A(), "B": build_11B(), "C": build_11C(), "D": build_11D()}
