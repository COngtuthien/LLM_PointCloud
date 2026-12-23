"""Stage 08 controller — comprehensive held-out evaluation (EVALUATION ONLY: 0 training runs, USD 0.00 API).

python -m src.stage08.controller [--until S05]      (detached: scripts/run_stage08.sh start)
Restart-safe: completed steps are skipped; completed inference jobs (result JSON with the frozen protocol hash) are
never repeated; a failed job is recorded and the controller continues with the next one. A file lock prevents
duplicate controllers. The GPU is shared: the controller waits (never interrupts) while foreign processes use it.
Logs: research_logs/stage08/; private arrays: outputs/stage08/; lightweight results: results/stage08/.
"""
from __future__ import annotations

import argparse
import fcntl
import glob
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from src.stage08.common import (DATASETS_, DYNAMIC, LOG8, OUT8, OUT_PW, OUT_UGL, PROJECT_ROOT, R8, REFINERS,
                                STATIC, block_network, load_json, now, rel, save_json, sha256_file)

STEPS = [f"S{i:02d}" for i in range(21)]
NAMES = {"S00": "inspect historical research artifacts", "S01": "discover and validate checkpoint inventory",
         "S02": "verify historical hashes and dataset splits", "S03": "implement evaluation pipeline",
         "S04": "tests and compatibility checks", "S05": "freeze Stage 08 protocol",
         "S06": "prepare held-out caches and references", "S07": "evaluate Previous Work checkpoints",
         "S08": "evaluate PointNet++ R2 checkpoints", "S09": "evaluate E1/E2 checkpoints",
         "S10": "evaluate static CPAR checkpoints", "S11": "evaluate dynamic CPAR checkpoints",
         "S12": "evaluate E2-CrossFit and remaining states", "S13": "multi-seed and checkpoint aggregation",
         "S14": "validation-to-held-out generalization", "S15": "class-pair, error and semantic-prior analysis",
         "S16": "held-out Oracle analysis", "S17": "computational efficiency", "S18": "tables, figures, workbook, reports",
         "S19": "final evaluation notebook", "S20": "verify integrity and finalize"}
PROTO = R8 / "FROZEN_STAGE08_PROTOCOL.json"
ST = {"step": None, "detail": "", "dataset": None, "method": None, "seed": None, "checkpoint": None, "epoch": None,
      "config": None}


# ============================================================================ logging / state
def log(msg):
    LOG8.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(LOG8 / "MASTER_EXECUTION.log", "a") as f:
        f.write(line + "\n")


def status():
    return load_json(LOG8 / "EXECUTION_STATUS.json", {"stage": "stage08", "steps": {}})


def update(**kw):
    s = status()
    s.update(kw)
    s["updated"] = now()
    save_json(LOG8 / "EXECUTION_STATUS.json", s)


def step_set(step, st, detail):
    s = status()
    s["steps"][step] = {"name": NAMES[step], "status": st, "detail": detail, "time": now()}
    s["current_step"] = step
    s["updated"] = now()
    save_json(LOG8 / "EXECUTION_STATUS.json", s)


def heartbeat(detail=None):
    if detail is not None:
        ST["detail"] = detail
    save_json(LOG8 / "HEARTBEAT.json", {"time": now(), "epoch_s": time.time(), "pid": os.getpid(), **ST})


def _hb_loop(stop):
    while not stop.wait(60):
        heartbeat()


def diary(text):
    p = LOG8 / "RESEARCH_DIARY.md"
    if not p.exists():
        p.write_text("# Stage 08 — research diary (comprehensive held-out evaluation)\n\n")
    with open(p, "a") as f:
        f.write(f"- **{now()}** {text}\n")


def progress(msg, row=None):
    if row is not None:
        ST.update(dataset=row.get("dataset"), method=row.get("method"), seed=row.get("seed"),
                  checkpoint=row.get("checkpoint_id"), epoch=row.get("saved_epoch"))
    log(msg)
    heartbeat(msg[:200])


def proto_hash():
    h = load_json(R8 / "FROZEN_STAGE08_PROTOCOL.sha256.json", {}).get("sha256")
    if not h:
        raise RuntimeError("protocol not frozen")
    if sha256_file(PROTO) != h:
        raise RuntimeError("FROZEN_STAGE08_PROTOCOL.json changed after freezing")
    return h


def foreign_gpu():
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip()
    me = str(os.getpid())
    return [l for l in q.splitlines() if l.strip() and l.split(",")[0].strip() != me]


def wait_gpu(max_hours=24):
    t0 = time.time()
    while True:
        apps = foreign_gpu()
        if not apps:
            return
        update(gpu_wait=f"foreign GPU processes {apps}; waiting since {t0}")
        heartbeat(f"waiting for the shared GPU (never interrupting other users): {apps}")
        if time.time() - t0 > max_hours * 3600:
            raise RuntimeError("GPU busy for too long")
        time.sleep(120)


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def git_commit(files, msg):
    g = OUT8 / "protocol_git"
    g.mkdir(parents=True, exist_ok=True)
    run = lambda *a: subprocess.run(["git", "-c", "user.name=Stage08 controller", "-c",  # noqa: E731
                                     "user.email=stage08@localhost", *a], cwd=g, capture_output=True, text=True)
    if not (g / ".git").exists():
        run("init", "-q")
    for f in files:
        shutil.copy2(f, g / Path(f).name)
        run("add", Path(f).name)
    run("commit", "-q", "-m", msg)
    return run("rev-parse", "HEAD").stdout.strip()


# ============================================================================ integrity
def integrity_snapshot(full_ckpt_hash=True):
    snap = {"time": now(), "files": {}}

    def add(pattern, how="sha256"):
        for f in sorted(glob.glob(str(PROJECT_ROOT / pattern), recursive=True)):
            p = Path(f)
            if not p.is_file() or "/stage08/" in p.as_posix():
                continue
            st = p.stat()
            snap["files"][rel(p)] = sha256_file(p) if how == "sha256" else f"size={st.st_size};mtime={st.st_mtime_ns}"
    if full_ckpt_hash:
        add("outputs/**/*.pth")
    add("outputs/ugl_net/cpar_knowledge/**/*")
    add("outputs/ugl_net/llm_teacher_openai/**/*")
    add("results/**/FROZEN*.json")
    add("results/inference_refinement/frozen_protocol.json")
    add("outputs/inference_refinement/PointNet2_MSG/frozen_protocol.json")
    add("outputs/previous_work/*/*/metrics/*.json")
    add("outputs/ugl_net/*/*/seed*/metrics.json")
    add("outputs/inference_refinement/PointNet2_MSG/*/*/*/metrics.json")
    add("outputs/analysis_cache/*/*/*_counts.npz")
    add("outputs/ugl_net/normalization/*")
    add("outputs/ugl_net/feature_cache/*/*/manifest.json")
    add("outputs/ugl_net/context_cache/*/*/manifest.json")
    add("datasets/processed/*/split_manifest.json")
    add("datasets/processed/*/*/split.npy")
    add("datasets/processed/*/*/sub_labels.npy")
    add("datasets/processed/*/*/raw_to_sub.npy", "stat")
    add("datasets/processed/*/*/raw_labels.npy", "stat")
    add("datasets/raw/**/*", "stat")
    add("datasets/archives/**/*", "stat")
    add("src/datasets/dataset_info.py")
    add("configs/default.yaml")
    add("configs/ugl_net/*.yaml")
    add("results/ugl_net_stage0*/**/*.json")
    add("results/ugl_net_stage0*/**/*.csv")
    add("results/ugl_net_stage0*/**/*.md")
    snap["n_files"] = len(snap["files"])
    return snap


def compare_snapshots(a, b):
    ka, kb = set(a["files"]), set(b["files"])
    changed = sorted(k for k in ka & kb if a["files"][k] != b["files"][k])
    return {"before_files": len(ka), "after_files": len(kb), "missing_after": sorted(ka - kb),
            "new_after": sorted(kb - ka)[:50], "n_new_after": len(kb - ka), "changed": changed,
            "unchanged": not changed and not (ka - kb)}


# ============================================================================ steps
def s00():
    reports = sorted(rel(p) for pat in ("results/*.md", "results/ugl_net_stage0*/*FINAL_REPORT*.md",
                                        "results/ugl_net_stage0*/*REPORT*.md", "results/inference_refinement/*.md",
                                        "research_logs/*/RESEARCH_DIARY.md", "notebooks/0[1-4]_*.ipynb",
                                        "results/ugl_net_stage0*/FROZEN*.json")
                     for p in PROJECT_ROOT.glob(pat))
    exposure = {"baselines_best_pth": {"heldout_evaluated_before_stage08": True,
                                       "when": "original training final_evaluation (2026-12-11/12)",
                                       "reported_in": "results/PREVIOUS_WORK_FINAL_REPORT*.md, heldout_metrics.json"},
                "E0_pointnet2_R2_best": {"heldout_evaluated_before_stage08": True, "when": "Stage 03 (2026-12-12), "
                                         "single_pass + multipass_r2, reporting only"},
                "baselines_last_pth": {"heldout_evaluated_before_stage08": False},
                "refinement_E1_to_E6_and_CrossFit": {"heldout_evaluated_before_stage08": False,
                                                     "note": "Stage 05-07B protocols never processed held-out scenes"},
                "decisions_informed_by_heldout_before_stage08": "none recorded (all selection on validation)",
                "after_stage08": "L002 and Lille2 are EXPOSED for every method; any later design or threshold change "
                                 "informed by Stage 08 needs an independent untouched evaluation set"}
    found = [rel(p) for p in OUT_UGL.glob("*/*/seed*/predictions/heldout")]
    exposure["refinement_heldout_prediction_dirs_found"] = found
    led = OUT_UGL / "llm_teacher_openai/budget/ledger.jsonl"
    save_json(R8 / "HISTORICAL_EXPOSURE.json", exposure)
    save_json(LOG8 / "S00_historical_artifacts.json", {"reports_and_protocols": reports, "n": len(reports),
                                                        "ledger_sha256": sha256_file(led), "exposure": exposure})
    update(ledger_sha256_before=sha256_file(led), api_spend_usd=0.0, training_runs=0)
    diary(f"S00: {len(reports)} historical reports/protocols/notebooks registered; held-out exposure recorded "
          f"(refinement held-out prediction dirs found: {len(found)}).")
    return "OK", f"{len(reports)} artifacts; exposure recorded"


def backbone_sha():
    return {ds: sha256_file(OUT_PW / ds / "PointNet2_MSG/checkpoints/best.pth") for ds in DATASETS_}


def s01():
    from src.stage08 import inventory as inv
    rows, states = inv.build(backbone_sha())
    summ = inv.summary(rows, states)
    obj = {"created": now(), "summary": summ, "checkpoints": rows, "states": states}
    save_json(R8 / "STAGE08_CHECKPOINT_INVENTORY.json", obj)
    save_json(LOG8 / "CHECKPOINT_INVENTORY.json", obj)
    inv.write_csv(rows, R8 / "STAGE08_CHECKPOINT_INVENTORY.csv")
    update(inventory=summ)
    diary(f"S01 inventory: {summ['discovered_files']} files, {summ['eligible_files']} eligible, "
          f"{summ['unique_states']} unique states, {summ['deduplicated_aliases']} deduplicated aliases.")
    return "OK", str({k: summ[k] for k in ("discovered_files", "eligible_files", "unique_states", "deduplicated_aliases")})


def s02():
    from src.datasets.dataset_info import DATASETS, PREPROCESS
    from src.stage08.common import class_names
    rep = {"splits": {}, "frozen_protocol_checkpoint_checks": {}}
    for ds in DATASETS_:
        sm = load_json(PROJECT_ROOT / f"datasets/processed/{ds}/split_manifest.json", {})
        rep["splits"][ds] = {"train_pool": DATASETS[ds]["train_pool"], "heldout": DATASETS[ds]["heldout"],
                             "class_names": class_names(ds), "raw_to_train": DATASETS[ds]["raw_to_train"],
                             "grid_size_m": PREPROCESS["grid_size"], "split_manifest_keys": list(sm)[:20]}
        assert DATASETS[ds]["heldout"] == {"Toronto3D": ["L002"], "ParisLille3D": ["Lille2"]}[ds]
        assert DATASETS[ds]["train_pool"] == {"Toronto3D": ["L001", "L003", "L004"],
                                              "ParisLille3D": ["Lille1_1", "Lille1_2", "Paris"]}[ds]
    assert PREPROCESS["grid_size"] == 0.06
    inv = load_json(R8 / "STAGE08_CHECKPOINT_INVENTORY.json")
    hist = {}
    for f in ("results/ugl_net_stage07b/FROZEN_STAGE07B_PROTOCOL.json",
              "results/ugl_net_stage07_revised/FROZEN_STAGE07_REVISED_PROTOCOL.json",
              "results/ugl_net_stage06d/FROZEN_STAGE06D_PROTOCOL.json"):
        txt = (PROJECT_ROOT / f).read_text() if (PROJECT_ROOT / f).exists() else ""
        hist[f] = txt
    by_sha = {r["file_sha256"]: r["checkpoint_id"] for r in inv["checkpoints"]}
    import re
    for f, txt in hist.items():
        shas = set(re.findall(r"[0-9a-f]{64}", txt))
        hit = sorted(by_sha[s] for s in shas if s in by_sha)
        rep["frozen_protocol_checkpoint_checks"][f] = {"sha256_strings": len(shas), "matching_current_checkpoints": len(hit),
                                                       "examples": hit[:8]}
    bsha = backbone_sha()
    rep["backbone_sha256"] = bsha
    rep["refiners_with_matching_backbone"] = sum(1 for r in inv["checkpoints"] if r.get("backbone_ok"))
    snap = integrity_snapshot()
    save_json(OUT8 / "integrity_before.json", snap)
    save_json(LOG8 / "S02_verification.json", rep)
    update(integrity_before_files=snap["n_files"])
    return "OK", f"splits verified (L002 / Lille2 held-out, grid 0.06 m); integrity snapshot {snap['n_files']} files"


def code_hash():
    import hashlib
    h = hashlib.sha256()
    files = sorted(glob.glob(str(PROJECT_ROOT / "src/stage08/*.py"))) + sorted(glob.glob(str(PROJECT_ROOT / "tests/stage08/*.py")))
    for f in files:
        h.update(Path(f).name.encode())
        h.update(Path(f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest(), [rel(f) for f in files]


def s03():
    h, files = code_hash()
    save_json(LOG8 / "S03_pipeline.json", {"code_sha256": h, "files": files})
    return "OK", f"pipeline code sha256 {h[:16]} ({len(files)} files)"


def s04():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    env.pop("OPENAI_API_KEY", None)
    r1 = subprocess.run([sys.executable, "-W", "ignore", "-m", "tests.stage08.run_tests", "--report",
                         str(LOG8 / "tests_stage08.json")], capture_output=True, text=True, env=env, cwd=PROJECT_ROOT)
    r2 = subprocess.run([sys.executable, "-W", "ignore", "-m", "tests.ugl_net.run_tests", "--only", "test_evaluation",
                         "test_gate", "test_cpar_model", "test_dynamic_model", "test_refinement", "--report",
                         str(LOG8 / "tests_historical_subset.json")], capture_output=True, text=True, env=env, cwd=PROJECT_ROOT)
    (LOG8 / "tests_stdout.log").write_text(r1.stdout + r1.stderr + "\n----\n" + r2.stdout + r2.stderr)
    ok = r1.returncode == 0 and r2.returncode == 0
    last = lambda r: (r.stdout.strip().splitlines() or ["?"])[-1]  # noqa: E731
    return ("OK" if ok else "FAILED"), f"stage08 tests: {last(r1)}; historical subset: {last(r2)}"


def s05():
    import hashlib
    import json
    from src.stage08.common import OPS
    if PROTO.exists() and (R8 / "FROZEN_STAGE08_PROTOCOL.sha256.json").exists():
        return "OK", "already frozen"
    inv = load_json(R8 / "STAGE08_CHECKPOINT_INVENTORY.json")
    ch, files = code_hash()
    p = {"stage": "stage08", "frozen_at": now(), "status": "frozen BEFORE any new held-out metric was computed",
         "scope": {"training_runs": 0, "api_calls": 0, "model_modification": "none (eval mode, no_grad/inference_mode, "
                   "requires_grad False, state hash before/after every job)", "publication": "none"},
         "dataset_splits": {"Toronto3D": {"train_pool": ["L001", "L003", "L004"], "heldout": ["L002"]},
                            "ParisLille3D": {"train_pool": ["Lille1_1", "Lille1_2", "Paris"], "heldout": ["Lille2"]},
                            "voxel_m": 0.06, "ignore_label": 255, "class_mapping": "src/datasets/dataset_info.py (frozen)",
                            "official_PL3D_test": "never evaluated (unlabelled)"},
         "inventory": {"sha256_of_inventory_json": sha256_file(R8 / "STAGE08_CHECKPOINT_INVENTORY.json"),
                       "summary": inv["summary"],
                       "states": {k: {"aliases": v["aliases"], "model_state_sha256": v["model_state_sha256"]}
                                  for k, v in inv["states"].items()}},
         "inference": {"baselines": "original Experiment.infer coverage inference (coverage_seed from each run config), "
                                    "raw_to_sub reprojection; checkpoints best.pth and last.pth",
                       "E0": "PointNet++ MSG best.pth, frozen Stage 03 multipass_r2 (R=2 x 4 subsets per block)",
                       "E0_last": "PointNet++ MSG last.pth with the same multipass_r2 protocol (supplementary)",
                       "refinement": "frozen R2 feature cache (best.pth backbone) + split-restricted context cache built "
                                     "from the unchanged historical extractors; training-split normalisation and prior "
                                     "buffers restored from each checkpoint; bf16 autocast head, P(SWITCH) = sigmoid",
                       "backbone_binding": "every refinement checkpoint is evaluated ONLY with the backbone hash recorded "
                                           "in it (best.pth); no other backbone is attached"},
         "operating_points": OPS, "canonical_operating_point": {"E1": "all (unrestricted, threshold 0.5)",
                                                                "other refinement heads": "P (5 % gate, > 0.5)",
                                                                "E1 gated diagnostic": "P"},
         "metrics": "src/stage08/metrics.py docstring (raw-point primary; voxel-level secondary; historical NaN "
                    "convention; Toronto 7-class excl. Road_marking supplementary only)",
         "checkpoint_categories": "src/stage08/aggregate.py docstring (validation_best primary; first50_best, final, "
                                  "epoch50; initial snapshots diagnostic only)",
         "tracks": {"A_preselected": "E2 validation_best checkpoints at P (5 %, 0.5) — historical pre-held-out selection",
                    "B_exploratory": "every method/seed/checkpoint; best-seed / best-checkpoint tables are post-hoc"},
         "statistics": {"seeds": "mean, sample SD (ddof=1), median, min, max per predefined category; 3 refinement seeds "
                                 "= refinement-training variability only (one frozen backbone per dataset)",
                        "paired": "matched seeds; single-model references compared per seed",
                        "bootstrap": "25 m xy tiles of the held-out scene, paired tile resampling, B=2000, seed 20261213, "
                                     "95 % percentile CI of the seed-mean difference (spatial uncertainty within one scene)",
                        "rank_correlation": "Spearman/Kendall over method means (checkpoint-level descriptive only)"},
         "oracle": "Top-2 voxel-consistent Oracle (switch iff W[t2] > W[t1]) within 5 % / 2 % / 10 % gates and "
                   "unrestricted; raw-point Oracle diagnostic; ground-truth informed, never fed to any model",
         "ranking_rules": "Table A = best validation seed; Tables B/C and metric-specific maxima = EXPLORATORY; OA/F1 "
                          "always from the same checkpoint as the ranked mIoU",
         "prior_diagnostics": "5 % gate population; effective group weights, gate saturation, within-pair variation; ONE "
                              "intervention: pair_prior zeroed for Rule/LG variants (diagnostic, never canonical)",
         "visualisation": "qualitative tiles chosen by a fixed rule (2 tiles with the largest E2-seed42 net benefit and 2 "
                          "with the largest net harm, 25 m tiles, P operating point); restricted geometry kept private",
         "code": {"sha256": ch, "files": files}}
    save_json(PROTO, p)
    h = sha256_file(PROTO)
    rev = git_commit([PROTO], f"Stage 08 frozen protocol sha256 {h}")
    save_json(R8 / "FROZEN_STAGE08_PROTOCOL.sha256.json", {"sha256": h, "remote_private_git_commit": rev, "time": now()})
    update(protocol_sha256=h, protocol_git_commit=rev)
    diary(f"S05: protocol frozen sha256 {h} (private server git {rev[:12]}) before any new held-out metric.")
    _ = json, hashlib
    return "OK", f"sha256 {h}; private git {rev[:12]}"


def s06():
    from src.stage08 import caches, evaluate
    ph = proto_hash()
    dev = device()
    rep = {}
    for ds in DATASETS_:
        ST.update(dataset=ds, method="E0 backbone (R2 cache)", checkpoint="PointNet2_MSG best.pth", config="multipass_r2")
        wait_gpu()
        t = time.time()
        man, info = caches.build_heldout_feature_cache(ds, dev, log=lambda m: progress(m))
        tf = time.time() - t
        t = time.time()
        cman, cinfo = caches.build_heldout_context_cache(ds, log=lambda m: progress(m))
        tc = time.time() - t
        ver = caches.verify_against_stage03(ds)
        rep[ds] = {"feature_cache": {k: man.get(k) for k in ("schema", "scenes", "sizes", "source_checkpoint_sha256",
                                                             "backbone_state_sha256", "inference_config_hash",
                                                             "extraction_seconds_total", "disk_bytes", "peak_gpu_memory_GB")},
                   "context_cache": {k: cman.get(k) for k in ("schema", "sizes", "uses_ground_truth", "split_restricted",
                                                              "construction_seconds", "disk_bytes", "nonfinite_replaced")},
                   "unlocked_extractors": [info, cinfo], "wall_seconds": {"feature": tf, "context": tc},
                   "stage03_reproduction": ver}
        if ver["pred_mismatch"] > 0.0005 * ver["n_voxels"]:
            raise RuntimeError(f"{ds}: held-out cache does not reproduce Stage 03 ({ver['pred_mismatch']} mismatches)")
        progress(f"{ds}: held-out caches ready; Stage 03 top-1 mismatches {ver['pred_mismatch']} / {ver['n_voxels']}")
        evaluate.run_references(ds, ph, dev, progress)
    save_json(LOG8 / "S06_caches.json", rep)
    save_json(R8 / "CACHE_REPORT.json", rep)
    return "OK", "; ".join(f"{ds}: mismatches {rep[ds]['stage03_reproduction']['pred_mismatch']}" for ds in DATASETS_)


def _jobs_step(fn_list):
    fails = []
    for label_, fn in fn_list:
        try:
            wait_gpu()
            fn()
        except Exception:  # noqa: BLE001
            tb = traceback.format_exc()
            log(f"JOB FAILED {label_}: {tb[-1500:]}")
            fails.append({"job": label_, "error": tb[-3000:]})
            reg_fail(label_, tb)
    refresh_registry()
    return fails


def reg_fail(label_, tb):
    p = LOG8 / "FAILED_JOBS.json"
    d = load_json(p, {})
    d[label_] = {"time": now(), "error": tb[-3000:]}
    save_json(p, d)


def s07():
    from src.stage08 import evaluate
    from src.stage08.common import BASELINES
    ph, dev = proto_hash(), device()
    fl = []
    for ds in DATASETS_:
        for m in BASELINES:
            def f(ds=ds, m=m):
                ST.update(dataset=ds, method=m, seed=42, checkpoint="best.pth / last.pth", config="original coverage")
                evaluate.run_baseline(ds, m, ph, dev, progress)
            fl.append((f"BASE {ds} {m}", f))
    fails = _jobs_step(fl)
    return ("OK" if not fails else "PARTIAL"), f"{len(fl) - len(fails)}/{len(fl)} model groups ok"


def s08():
    from src.stage08 import evaluate
    ph, dev = proto_hash(), device()
    fl = []
    for ds in DATASETS_:
        def f(ds=ds):
            ST.update(dataset=ds, method="PointNet2_MSG R2", seed=42, config="multipass_r2")
            evaluate.run_r2(ds, ph, dev, progress)
        fl.append((f"R2 {ds}", f))
    fails = _jobs_step(fl)
    return ("OK" if not fails else "PARTIAL"), f"{len(fl) - len(fails)}/{len(fl)} ok"


def _ref_step(pred):
    from src.stage08 import evaluate
    ph, dev = proto_hash(), device()
    inv = load_json(R8 / "STAGE08_CHECKPOINT_INVENTORY.json")
    rows = {r["checkpoint_id"]: r for r in inv["checkpoints"]}
    fails, n = [], 0
    for ds in DATASETS_:
        sts = [s for s in inv["states"].values() if s["dataset"] == ds and s["kind"] == "refinement" and pred(s)]
        sts.sort(key=lambda s: s["state_id"])
        if not sts:
            continue

        def f(ds=ds, sts=sts):
            ST.update(config="operating points P, S, b02, b10, all")
            return evaluate.run_refinement_states(ds, sts, rows, ph, dev, progress, hist_metrics=reproduction_check)
        fails += _jobs_step([(f"REF {ds} {len(sts)} states", f)])
        n += len(sts)
    return ("OK" if not fails else "PARTIAL"), f"{n} states processed; failures {len(fails)}"


def reproduction_check(state, res):
    """Validation mIoU of validation_best aliases vs the historical run metrics (same operating point)."""
    from src.stage08.common import canonical_op
    inv = load_json(R8 / "STAGE08_CHECKPOINT_INVENTORY.json")
    rows = {r["checkpoint_id"]: r for r in inv["checkpoints"]}
    out = []
    for a in state["aliases"]:
        r = rows[a]
        if r["category"] != "validation_best":
            continue
        op = canonical_op(r["method"])
        v = res["splits"]["validation"]["settings"][op]["mIoU"]
        out.append({"alias": a, "op": op, "historical_val_mIoU": r.get("hist_val_mIoU"), "stage08_val_mIoU": v,
                    "abs_diff": None if r.get("hist_val_mIoU") is None else abs(v - r["hist_val_mIoU"])})
    return out


def s09():
    return _ref_step(lambda s: set(s["methods"]) <= {"E1", "E2"})


def s10():
    return _ref_step(lambda s: set(s["methods"]) <= set(STATIC))


def s11():
    return _ref_step(lambda s: set(s["methods"]) <= set(DYNAMIC))


def s12():
    return _ref_step(lambda s: True)   # E2-CrossFit + anything not covered above (already-done jobs are skipped)


def refresh_registry():
    inv = load_json(R8 / "STAGE08_CHECKPOINT_INVENTORY.json")
    if not inv:
        return {}
    from src.stage08.evaluate import job_path
    reg = {"updated": now(), "jobs": {}}
    jobs = []
    for ds in DATASETS_:
        for m in ("PointNet2_MSG", "DGCNN", "RandLANet", "KPConv"):
            for n in ("best", "last"):
                jobs.append((ds, f"BASE|{ds}|{m}|{n}"))
        for n in ("best", "last"):
            jobs.append((ds, f"R2|{ds}|PointNet2_MSG|{n}"))
        jobs.append((ds, f"REFS|{ds}"))
    for s in inv["states"].values():
        if s["kind"] == "refinement":
            jobs.append((s["dataset"], f"REF|{s['state_id']}"))
    failed = load_json(LOG8 / "FAILED_JOBS.json", {})
    for ds, j in jobs:
        d = load_json(job_path(ds, j))
        st = "COMPLETED" if d and d.get("status") == "COMPLETED" else "PENDING"
        reg["jobs"][j] = {"dataset": ds, "status": st, "finished": d.get("finished") if d else None,
                          "aliases": d.get("aliases") if d else None}
    c = sum(v["status"] == "COMPLETED" for v in reg["jobs"].values())
    reg["summary"] = {"total_jobs": len(jobs), "completed": c, "pending": len(jobs) - c,
                      "failed_job_groups_recorded": len(failed),
                      "baseline_jobs": sum(j.startswith("BASE") for _, j in jobs),
                      "r2_jobs": sum(j.startswith("R2") for _, j in jobs),
                      "refinement_state_jobs": sum(j.startswith("REF|") for _, j in jobs),
                      "reference_jobs": sum(j.startswith("REFS") for _, j in jobs)}
    save_json(LOG8 / "EVALUATION_REGISTRY.json", reg)
    save_json(R8 / "EVALUATION_REGISTRY.json", reg)
    update(jobs=reg["summary"])
    return reg


def s13():
    from src.stage08 import analysis
    out = analysis.build_all()
    analysis.finish_summary(out, {})
    return "OK", f"{len(out['T'])} tables; missing results {len(out['missing'])}"


def s14():
    s = load_json(R8 / "STAGE08_SUMMARY.json", {})
    rc = s.get("rank_correlation", {})
    return "OK", "rank correlation (methods): " + "; ".join(
        f"{ds} rho={v.get('methods_spearman'):.3f}" for ds, v in rc.items() if v.get("methods_spearman") is not None)


def s15():
    import torch
    from src.stage08 import evaluate, priors
    from src.stage08.models import schema
    inv = load_json(R8 / "STAGE08_CHECKPOINT_INVENTORY.json")
    dev = device()
    for ds in DATASETS_:
        outp = OUT8 / ds / "diagnostics" / "semantic_prior_diagnostics.json"
        if outp.exists():
            continue
        wait_gpu()
        ctxs = {sp: evaluate.SplitCtx(ds, sp, dev) for sp in ("heldout", "validation")}
        gid = schema(ds)["group_ids"]
        res = []
        for r in inv["checkpoints"]:
            if r["dataset"] == ds and r["eligible"] and r["method"] in STATIC + DYNAMIC and r["category"] == "validation_best":
                ST.update(dataset=ds, method=r["method"], seed=r["seed"], checkpoint=r["checkpoint_id"],
                          epoch=r.get("saved_epoch"), config="prior diagnostics (5 % gate)")
                heartbeat(f"prior diagnostics {r['checkpoint_id']}")
                from src.stage08.models import frozen_hash, torch_load
                res.append({"checkpoint_id": r["checkpoint_id"], **priors.run_state(ctxs, PROJECT_ROOT / r["path"], ds, dev, gid)})
                _ = frozen_hash, torch_load
        save_json(outp, {"dataset": ds, "group_ids": gid, "results": res, "created": now()})
        del ctxs
        torch.cuda.empty_cache()
    return "OK", "semantic prior diagnostics written"


def s16():
    s = {}
    for ds in DATASETS_:
        j = load_json(OUT8 / ds / "metrics" / f"REFS__{ds}.json")
        s[ds] = {"heldout": j["splits"]["heldout"]["oracle"], "validation": j["splits"]["validation"]["oracle"],
                 "E0_heldout_mIoU": j["splits"]["heldout"]["E0"]["mIoU"], "note": j["oracle_note"]}
    save_json(R8 / "ORACLE_RESULTS.json", s)
    return "OK", "; ".join(f"{ds} voxel oracle 5% {v['heldout']['budget_0.05']['voxel_oracle']['mIoU']:.4f}" for ds, v in s.items())


def s17():
    import torch
    from src.stage08 import efficiency, evaluate
    outp = R8 / "EFFICIENCY.json"
    if outp.exists():
        return "OK", "already measured"
    inv = load_json(R8 / "STAGE08_CHECKPOINT_INVENTORY.json")
    dev = device()
    res = {"hardware": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "torch": torch.__version__,
           "datasets": {}}
    for ds in DATASETS_:
        wait_gpu()
        ctx = evaluate.SplitCtx(ds, "heldout", dev)
        heads = []
        for m in REFINERS + ["E2_CrossFit"]:
            r = [x for x in inv["checkpoints"] if x["dataset"] == ds and x["method"] == m and x["seed"] == 42
                 and x["category"] == "validation_best" and x["eligible"]]
            if r:
                ST.update(dataset=ds, method=m, seed=42, checkpoint=r[0]["checkpoint_id"], config="timing")
                heartbeat(f"timing {m}")
                heads.append({"method": m, **efficiency.head_timing(ctx, PROJECT_ROOT / r[0]["path"], dev)})
        pred = ctx.top1
        recon = efficiency.reconstruction_timing(ds, pred)
        res["datasets"][ds] = {"heads": heads, "one_time": efficiency.one_time_costs(ds), "reconstruction": recon,
                               "heldout_voxels": int(ctx.data.n), "heldout_raw_points": float(ctx.truth.W.sum())}
        del ctx
        torch.cuda.empty_cache()
    res["controller_peak_rss_GB"] = efficiency.process_peak_rss_GB()
    res["offline"] = "socket guard active for the whole controller process (non-local connections raise)"
    save_json(outp, res)
    return "OK", "timings written"


def s18():
    from src.stage08 import analysis, figures, report, workbook
    out = analysis.build_all()
    extra = report.extra_tables(out)
    s = analysis.finish_summary(out, extra.get("summary_extra", {}))
    nf = figures.make_all(out)
    workbook.write(out, extra)
    report.write_data_reports(out, extra, s)
    return "OK", f"tables {len(out['T']) + len(extra.get('T', {}))}; figures {nf}; workbook written"


def s19():
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "src.stage08.notebook"], capture_output=True, text=True,
                       cwd=PROJECT_ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    (LOG8 / "notebook_build.log").write_text(r.stdout + r.stderr)
    return ("OK" if r.returncode == 0 else "FAILED"), (r.stdout.strip().splitlines() or ["?"])[-1][:200]


def s20():
    before = load_json(OUT8 / "integrity_before.json")
    after = integrity_snapshot()
    save_json(OUT8 / "integrity_after.json", after)
    cmp = compare_snapshots(before, after)
    led = OUT_UGL / "llm_teacher_openai/budget/ledger.jsonl"
    s = status()
    reg = refresh_registry()
    summ = reg.get("summary", {})
    ok_int = cmp["unchanged"] and s.get("ledger_sha256_before") == sha256_file(led)
    final = ("STAGE08_COMPLETED_ALL_EVALUATIONS" if summ.get("pending") == 0 and ok_int and not load_json(LOG8 / "FAILED_JOBS.json")
             else "STAGE08_COMPLETED_WITH_LIMITATIONS" if summ.get("completed") else "STAGE08_PARTIAL_COMPLETE")
    rep = {"integrity": cmp, "ledger_sha256_before": s.get("ledger_sha256_before"),
           "ledger_sha256_after": sha256_file(led), "ledger_unchanged": s.get("ledger_sha256_before") == sha256_file(led),
           "api_spend_usd_stage08": 0.0, "training_runs_stage08": 0, "jobs": summ, "final_status": final,
           "protocol_sha256": s.get("protocol_sha256"), "time": now()}
    save_json(R8 / "INTEGRITY_VERIFICATION.json", rep)
    update(final_status=final, integrity_unchanged=cmp["unchanged"], finished=now())
    diary(f"S20: integrity unchanged={cmp['unchanged']} ledger unchanged={rep['ledger_unchanged']}; final status {final}.")
    return "OK", final


FUNCS = {f"S{i:02d}": globals()[f"s{i:02d}"] for i in range(21)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default="S20")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--redo", nargs="*", default=[])
    a = ap.parse_args()
    LOG8.mkdir(parents=True, exist_ok=True)
    R8.mkdir(parents=True, exist_ok=True)
    lock = open(LOG8 / ".controller.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another Stage 08 controller is running", flush=True)
        sys.exit(6)
    block_network()
    from src.utils.common import hdd_ok
    ok, msg = hdd_ok()
    if not ok:
        raise SystemExit(f"storage check failed: {msg}")
    update(controller_pid=os.getpid(), controller_started=now(), tmux=os.environ.get("TMUX_SESSION_NAME"))
    stop = threading.Event()
    threading.Thread(target=_hb_loop, args=(stop,), daemon=True).start()
    log(f"Stage 08 controller start (pid {os.getpid()}, until {a.until})")
    try:
        for step in STEPS:
            if step > a.until:
                break
            if a.only and step not in a.only:
                continue
            prev = status()["steps"].get(step, {})
            if prev.get("status") == "OK" and step not in a.redo:
                continue
            ST["step"] = step
            step_set(step, "RUNNING", "")
            heartbeat(f"{step} {NAMES[step]}")
            log(f"--- {step} {NAMES[step]}")
            t = time.time()
            try:
                st, detail = FUNCS[step]()
            except Exception:  # noqa: BLE001
                tb = traceback.format_exc()
                log(tb)
                step_set(step, "FAILED", tb[-1500:])
                update(final_status="STAGE08_BLOCKED" if step <= "S06" else "STAGE08_PARTIAL_COMPLETE")
                raise SystemExit(1)
            step_set(step, st, f"{detail} ({time.time() - t:.0f}s)")
            log(f"{step} {st}: {detail} ({time.time() - t:.0f}s)")
            if st == "FAILED" and step <= "S05":
                update(final_status="STAGE08_BLOCKED")
                raise SystemExit(1)
    finally:
        stop.set()
        heartbeat("controller exit")
        log("controller exit")


if __name__ == "__main__":
    main()
