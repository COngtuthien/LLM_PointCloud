"""S01/S02 — complete checkpoint discovery, validation, categorisation and state-level de-duplication.

Every *.pth / *.pt / *.ckpt under outputs/ is registered. Categories:
  baseline      best.pth -> validation_best ; last.pth -> final ; preflight/* -> EXCLUDED (preflight smoke run)
  refinement    best.pth -> validation_best ; last.pth -> final ; epoch050.pth -> epoch_050 ;
                best_upto_e050.pth -> best_within_50 ; best_upto_e100.pth -> best_within_100 ;
                final_budget.pth -> final_budget ; initial.pth -> initial_untrained (diagnostic only: 0 updates)
  smoke/test    outputs/ugl_net/{smoke,_smoke*,_precheck,tests}/... -> EXCLUDED (smoke / unit test)
De-duplication key: (dataset, architecture family, sha256 of every parameter AND buffer). Aliases with identical
inference state are evaluated once and the metrics are mapped back to every alias. Different buffers (normalisation,
prior) give different hashes, so they are never merged.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

from src.stage08.common import (BASELINES, DATASETS_, DYNAMIC, OUT_PW, OUT_UGL, PROJECT_ROOT, REFINERS, STATIC,
                                SUPPLEMENTARY, load_json, rel, sha256_file, state_hash)
from src.stage08.models import arch_family, knowledge_bank_check, torch_load

EXTS = (".pth", ".pt", ".ckpt")
REF_CAT = {"best.pth": "validation_best", "last.pth": "final", "epoch050.pth": "epoch_050",
           "epoch100.pth": "epoch_100", "epoch200.pth": "epoch_200", "best_upto_e050.pth": "best_within_50",
           "best_upto_e100.pth": "best_within_100", "final_budget.pth": "final_budget",
           "initial.pth": "initial_untrained"}
BASE_CAT = {"best.pth": "validation_best", "last.pth": "final"}


def _hist_rows(p: Path):
    if not p.exists():
        return {}
    return {int(r["epoch"]): r for r in csv.DictReader(open(p))}


def _f(x):
    try:
        return None if x in (None, "") else float(x)
    except (TypeError, ValueError):
        return None


def classify(p: Path):
    """-> (kind, dataset, method, seed, category, exclusion_reason)"""
    r = p.relative_to(PROJECT_ROOT).as_posix()
    m = re.match(r"outputs/previous_work/(\w+)/(\w+)/(preflight/)?checkpoints/(.+)$", r)
    if m:
        ds, model, pre, name = m.groups()
        if pre:
            return "baseline", ds, model, 42, "preflight", "preflight smoke run before the official training (~20 s)"
        cat = BASE_CAT.get(name)
        return "baseline", ds, model, 42, cat or "unknown", None if cat else "unrecognised baseline checkpoint name"
    m = re.match(r"outputs/ugl_net/([^/]+)/(.+)$", r)
    if m:
        top, rest = m.groups()
        m2 = re.match(r"(\w+)/seed(\d+)/checkpoints/(.+)$", rest)
        if top in REFINERS + SUPPLEMENTARY and m2:
            ds, seed, name = m2.groups()
            cat = REF_CAT.get(name)
            return "refinement", ds, top, int(seed), cat or "unknown", None if cat else "unrecognised checkpoint name"
        return "other", None, top, None, "smoke_or_test", f"smoke / unit-test artifact ({top}/)"
    return "other", None, None, None, "unknown", "outside the registered training-output layouts"


def discover():
    files = sorted(f for f in (PROJECT_ROOT / "outputs").rglob("*") if f.suffix in EXTS and f.is_file()
                   and "/stage08/" not in f.as_posix())
    return files


def record(p: Path, backbone_sha):
    kind, ds, method, seed, cat, excl = classify(p)
    st = p.stat()
    row = {"checkpoint_id": None, "kind": kind, "dataset": ds, "method": method, "seed": seed, "file_name": p.name,
           "path": rel(p), "category": cat, "file_size_bytes": st.st_size, "file_mtime": st.st_mtime,
           "file_sha256": sha256_file(p), "eligible": excl is None, "exclusion_reason": excl}
    row["checkpoint_id"] = (f"{method}|{ds}|s{seed}|{p.stem}" if kind != "other" else rel(p))
    if kind == "other":
        return row
    try:
        ck = torch_load(p)
    except Exception as e:  # noqa: BLE001
        row.update(eligible=False, exclusion_reason=f"corrupted / unreadable: {e!r}"[:300])
        return row
    sd = ck["model"]
    row["model_state_sha256"] = state_hash(sd)
    row["n_tensors"] = len(sd)
    if kind == "baseline":
        s = ck.get("state", {})
        row.update(saved_epoch=s.get("epoch"), optimizer_updates=s.get("optimizer_updates"),
                   config_hash=ck.get("config_hash"), architecture=method, backbone_dependency=None,
                   knowledge_bank=None, best_epoch_at_save=s.get("best_epoch"))
        if cat == "preflight":
            row["selected_by_validation"] = False
            return row
        rd = OUT_PW / ds / method
        hist = _hist_rows(rd / "training_history.csv")
        h = hist.get(int(s.get("epoch") or -1), {})
        row.update(hist_val_mIoU_voxel_subsampled=_f(h.get("val_mIoU")), hist_val_OA_voxel_subsampled=_f(h.get("val_OA")))
        vm = load_json(rd / "metrics/validation_metrics.json", {})
        hm = load_json(rd / "metrics/heldout_metrics.json", {})
        if cat == "validation_best" and vm:
            f = vm["validation_full_resolution"]
            row.update(hist_val_mIoU=f["mIoU"], hist_val_OA=f["OA"], hist_val_mAcc=f["mAcc"], hist_val_macro_F1=f["macro_F1"],
                       hist_heldout_mIoU=hm.get("heldout_full_resolution", {}).get("mIoU"),
                       hist_heldout_OA=hm.get("heldout_full_resolution", {}).get("OA"))
        row["selected_by_validation"] = cat == "validation_best"
        row["epochs_trained_total"] = len(hist)
        row["history_epochs"] = sorted(hist)
        row["architecture_compatible"] = None   # verified in S02 (strict load)
    else:
        exp = ck.get("experiment")
        rd = OUT_UGL / method / ds / f"seed{seed}"
        hist = _hist_rows(rd / "training_history.csv")
        ep = int(ck.get("epoch", -1))
        h = hist.get(ep, {})
        upd = ck.get("updates")
        if upd is None:
            upd = int(_f(h.get("optimizer_updates")) or 0) if ep > 0 else 0
        mt = load_json(rd / "metrics.json", {})
        row.update(experiment_in_checkpoint=exp, saved_epoch=ep, optimizer_updates=upd,
                   config_hash=ck.get("config_hash"), architecture=arch_family(method),
                   backbone_dependency=ck.get("backbone", {}).get("sha256"),
                   backbone_ok=ck.get("backbone", {}).get("sha256") == backbone_sha.get(ds),
                   normalization_sha256=ck.get("normalization_sha256"),
                   hist_val_mIoU=_f(h.get("val_mIoU")), hist_val_OA=_f(h.get("val_OA")),
                   hist_val_mIoU_all=_f(h.get("val_mIoU_all")), hist_val_mIoU_b05=_f(h.get("val_mIoU_b05")),
                   hist_best_epoch=mt.get("best_epoch"), epochs_trained_total=mt.get("epochs_trained", len(hist)),
                   hist_stop_reason=mt.get("stop_reason"),
                   selected_by_validation=cat == "validation_best")
        if exp != method:
            row.update(eligible=False, exclusion_reason=f"experiment field {exp!r} != directory {method!r}")
        if method in STATIC + DYNAMIC:
            kb = knowledge_bank_check(ck)
            row.update(knowledge_bank=kb["expected_bank"], knowledge_bank_ok=kb["bank_identity_ok"] and kb["column_group_ok"],
                       knowledge_bank_sha256=kb["bank_content_sha256"],
                       feature_group_schema_sha256=kb["feature_group_schema_sha256"])
            if not row["knowledge_bank_ok"]:
                row.update(eligible=False, exclusion_reason=f"knowledge bank mismatch {kb['matching_banks']}")
        else:
            row.update(knowledge_bank=None)
        if not row["backbone_ok"]:
            row.update(eligible=False, exclusion_reason="backbone checkpoint hash differs from the frozen backbone")
        if cat == "initial_untrained":
            row["diagnostic_only"] = True
    return row


def verify_architecture(rows):
    """Strict-load every eligible checkpoint into its architecture (CPU)."""
    from src.stage08.models import build_baseline_from_ckpt, build_refiner_from_ckpt
    for r in rows:
        if r["kind"] == "other" or "model_state_sha256" not in r or r["category"] == "preflight":
            continue
        try:
            ck = torch_load(PROJECT_ROOT / r["path"])
            if r["kind"] == "baseline":
                m, _ = build_baseline_from_ckpt(r["dataset"], r["method"], ck)
            else:
                m = build_refiner_from_ckpt(ck)
            r["architecture_compatible"] = True
            r["n_parameters"] = int(sum(p.numel() for p in m.parameters()))
            del m
        except Exception as e:  # noqa: BLE001
            r["architecture_compatible"] = False
            r.update(eligible=False, exclusion_reason=f"incompatible architecture: {e!r}"[:300])
    return rows


def deduplicate(rows):
    """Assign state_id; returns {state_id: {...}}."""
    states = {}
    for r in rows:
        if not r["eligible"] or r["kind"] == "other":
            r["state_id"] = None
            continue
        key = f"{r['dataset']}|{r['architecture']}|{r['model_state_sha256'][:20]}"
        r["state_id"] = key
        s = states.setdefault(key, {"state_id": key, "dataset": r["dataset"], "architecture": r["architecture"],
                                    "kind": r["kind"], "model_state_sha256": r["model_state_sha256"],
                                    "representative": r["checkpoint_id"], "representative_path": r["path"],
                                    "aliases": [], "methods": [], "backbone_dependency": r.get("backbone_dependency"),
                                    "knowledge_bank": r.get("knowledge_bank")})
        s["aliases"].append(r["checkpoint_id"])
        if r["method"] not in s["methods"]:
            s["methods"].append(r["method"])
    # deterministic representative: prefer the non-diagnostic, then validation_best/final names
    pri = {"validation_best": 0, "final": 1, "epoch_050": 2, "best_within_50": 3, "best_within_100": 4,
           "final_budget": 5, "initial_untrained": 9}
    byid = {r["checkpoint_id"]: r for r in rows}
    for s in states.values():
        s["aliases"].sort(key=lambda a: (pri.get(byid[a]["category"], 8), a))
        s["representative"] = s["aliases"][0]
        s["representative_path"] = byid[s["aliases"][0]]["path"]
        s["n_aliases"] = len(s["aliases"])
        s["diagnostic_only"] = all(byid[a]["category"] == "initial_untrained" for a in s["aliases"])
    return states


def build(backbone_sha):
    rows = [record(p, backbone_sha) for p in discover()]
    rows = verify_architecture(rows)
    states = deduplicate(rows)
    return rows, states


CSV_COLS = ["checkpoint_id", "kind", "dataset", "method", "seed", "category", "file_name", "path", "saved_epoch",
            "optimizer_updates", "file_size_bytes", "file_sha256", "model_state_sha256", "state_id", "config_hash",
            "hist_val_mIoU", "hist_val_OA", "hist_val_mIoU_voxel_subsampled", "selected_by_validation",
            "backbone_dependency", "backbone_ok", "knowledge_bank", "knowledge_bank_sha256", "knowledge_bank_ok",
            "architecture", "architecture_compatible", "n_parameters", "eligible", "diagnostic_only",
            "exclusion_reason"]


def write_csv(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def summary(rows, states):
    elig = [r for r in rows if r["eligible"]]
    runs = sorted({(r["method"], r["dataset"], r["seed"]) for r in elig if r["kind"] != "other"})
    return {"discovered_files": len(rows), "eligible_files": len(elig),
            "excluded_files": len(rows) - len(elig),
            "excluded_by_reason": _count(r["exclusion_reason"].split(" (")[0].split(":")[0] for r in rows
                                         if not r["eligible"]),
            "trained_runs_with_eligible_checkpoints": len(runs),
            "runs_by_method": _count(m for m, _, _ in runs),
            "unique_states": len(states), "unique_states_diagnostic_only": sum(s["diagnostic_only"] for s in states.values()),
            "deduplicated_aliases": len(elig) - len(states),
            "states_with_aliases": sum(s["n_aliases"] > 1 for s in states.values()),
            "cross_method_states": [s["state_id"] for s in states.values() if len(s["methods"]) > 1]}


def _count(it):
    d = {}
    for x in it:
        d[x] = d.get(x, 0) + 1
    return d
