"""Stage 07B controller — Dynamic LG-CPAR (sample-adaptive class-pair-aware refinement). No API, no held-out data.

python -m src.ugl_net.stage07b [--until S05]        (detached: scripts/run_ugl_net_stage07b.sh start)
S00-S14 (NAMES). Restart-safe: completed steps are skipped; training resumes from last.pth; completed runs are never
repeated; frozen artifacts are verified, never rewritten. The OpenAI key is removed from every child environment.
Logs: research_logs/ugl_net_stage07b/; private: outputs/ugl_net/{E5_Dynamic,E6_Dynamic_Rule,E6_Dynamic_LG,stage07b};
aggregates: results/ugl_net_stage07b/.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback

import yaml

from src.ugl_net.common import (BACKBONE_CKPT, CFG_DIR, DATASETS_, NORM_DIR, OUT, PROJECT_ROOT, SEEDS, load_json,
                                run_dir, save_json, sha256_file)
from src.utils.common import now

R = PROJECT_ROOT / "results/ugl_net_stage07b"
LOGS = PROJECT_ROOT / "research_logs/ugl_net_stage07b"
S7B = OUT / "stage07b"
KNOW = OUT / "cpar_knowledge"
PROTO = R / "FROZEN_STAGE07B_PROTOCOL.json"
STEPS = [f"S{i:02d}" for i in range(15)]
NAMES = {"S00": "inspect historical artifacts", "S01": "verify checkpoint and Knowledge Bank integrity",
         "S02": "verify Dynamic architecture", "S03": "verify adaptive training", "S04": "tests and GPU smoke tests",
         "S05": "freeze experimental protocol", "S06": "execute 18 primary training runs",
         "S07": "evaluate matched 50-epoch and adaptive results", "S08": "matched scientific comparisons",
         "S09": "dynamic modulation and class-pair analysis", "S10": "prior intervention diagnostics",
         "S11": "computational efficiency and offline inference", "S12": "reports, tables and figures",
         "S13": "notebooks and research diary", "S14": "verify integrity and finalize"}
EXPS = ["E5_Dynamic", "E6_Dynamic_Rule", "E6_Dynamic_LG"]
RUNS = [(e, ds, s) for ds in DATASETS_ for s in SEEDS for e in EXPS]
ST = {"step": None, "detail": "", "dataset": None, "run": None}
REFERENCE = {  # rounded historical reference values quoted by the Stage 07B authorisation (percent)
    "Toronto3D": {"E0": (76.66, 93.77), "E1": (77.28, 90.47), "E2": (77.88, 93.31), "E3_CPAR": (77.85, 93.24),
                  "E4_Rule": (77.85, 93.15), "E4_LG_CPAR": (77.88, 93.26)},
    "ParisLille3D": {"E0": (90.54, 98.83), "E1": (91.33, 98.86), "E2": (91.29, 98.86), "E3_CPAR": (91.34, 98.87),
                     "E4_Rule": (91.32, 98.86), "E4_LG_CPAR": (91.37, 98.86)}}


# ============================================================================ logging / state
def log(msg):
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(LOGS / "MASTER_EXECUTION.log", "a") as f:
        f.write(line + "\n")


def status():
    return load_json(LOGS / "EXECUTION_STATUS.json", {"stage": "stage07b", "steps": {}})


def update(**kw):
    s = status()
    s.update(kw)
    s["updated"] = now()
    save_json(LOGS / "EXECUTION_STATUS.json", s)


def step_set(step, st, detail):
    s = status()
    s["steps"][step] = {"name": NAMES[step], "status": st, "detail": detail, "time": now()}
    s["current_step"] = step
    s["updated"] = now()
    save_json(LOGS / "EXECUTION_STATUS.json", s)


def heartbeat(detail=None):
    if detail is not None:
        ST["detail"] = detail
    save_json(LOGS / "HEARTBEAT.json", {"time": now(), "epoch_s": time.time(), "pid": os.getpid(), "step": ST["step"],
                                        "dataset": ST["dataset"], "run": ST["run"], "detail": ST["detail"]})


def _hb_loop(stop):
    while not stop.wait(60):
        heartbeat()


def registry(key, **kw):
    p = LOGS / "EXPERIMENT_REGISTRY.json"
    r = load_json(p, {})
    r[key] = {**r.get(key, {}), **kw, "updated": now()}
    save_json(p, r)


def registry_get(key):
    return load_json(LOGS / "EXPERIMENT_REGISTRY.json", {}).get(key, {})


def cfg():
    return yaml.safe_load(open(CFG_DIR / "stage07b.yaml"))


def clean_env(gpu=True):
    e = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "UGL_ALLOW_PAID_API")}
    e["UGL_OPENAI_KEY_FILE"] = "/nonexistent"
    if not gpu:
        e["CUDA_VISIBLE_DEVICES"] = ""
    return e


def diary(text):
    p = LOGS / "RESEARCH_DIARY.md"
    if not p.exists():
        p.write_text("# Stage 07B — research diary (Dynamic LG-CPAR)\n\n")
    with open(p, "a") as f:
        f.write(f"- **{now()}** {text}\n")


def git_commit(files, msg):
    g = S7B / "protocol_git"
    g.mkdir(parents=True, exist_ok=True)
    run = lambda *a: subprocess.run(["git", "-c", "user.name=UGL-Net Stage07B controller", "-c",  # noqa: E731
                                     "user.email=stage07b@localhost", *a], cwd=g, capture_output=True, text=True)
    if not (g / ".git").exists():
        run("init", "-q")
    for f in files:
        shutil.copy2(f, g / f.name)
        run("add", f.name)
    run("commit", "-q", "-m", msg)
    return run("rev-parse", "HEAD").stdout.strip()


def ledger_summary():
    """Read-only view of the historical application-side API ledger (no provider access, no key)."""
    from src.ugl_net.llm_teacher.budget import BudgetLedger
    t = yaml.safe_load(open(CFG_DIR / "teacher_openai.yaml"))
    p = OUT / "llm_teacher_openai/budget/ledger.jsonl"
    L = BudgetLedger(p, t["budget"]["authorized_application_budget_usd"], t["budget"]["safety_reserve_usd"],
                     t["pricing"])
    s = L.summary()
    ent = L.entries()
    return {"ledger_file_sha256": sha256_file(p), "n_entries": len(ent),
            "entries": {k: [e["status"], round(e["actual_usd"], 9)] for k, e in ent.items()},
            "cumulative_spend_usd": s["reconciled_cost_usd"], "outstanding_reservations_usd": s["unresolved_reservations_usd"],
            "remaining_safe_application_budget_usd": s["remaining_safe_budget_usd"],
            "stage07b_entries": [k for k in ent if k.startswith("s07b")], "stage07b_spend_usd": 0.0}


# ============================================================================ integrity
def integrity():
    from src.ugl_net.cpar.prior_bank import load_bank
    from src.ugl_net.cpar.trainer import bank_path, group_schema_path
    h = {"checkpoints": {f"backbone_{ds}": sha256_file(BACKBONE_CKPT[ds]) for ds in DATASETS_}, "files": {}}
    for exp in ("E1", "E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR"):
        for ds in DATASETS_:
            for s in SEEDS:
                for ck in ("best.pth", "last.pth", "initial.pth"):
                    p = run_dir(exp, ds, s) / "checkpoints" / ck
                    if p.exists():
                        h["checkpoints"][f"{exp}_{ds}_seed{s}_{ck}"] = sha256_file(p)
    for ds in DATASETS_:
        h["checkpoints"][f"E2_CrossFit_{ds}_seed42_best.pth"] = sha256_file(run_dir("E2_CrossFit", ds, 42) / "checkpoints/best.pth")
    fb = load_json(KNOW / "manifests/FROZEN_BANKS.json")
    banks = {}
    for kind in ("neutral", "rule", "llm"):
        for ds in DATASETS_:
            b = load_bank(bank_path(kind, ds))      # raises if the content hash does not verify
            k = f"{kind}|{ds}"
            fsha = sha256_file(bank_path(kind, ds))
            banks[k] = {"file_sha256": fsha, "content_sha256": b["content_sha256"], "pairs": len(b["entries"]),
                        "matches_frozen_file": fsha == fb["bank_file_sha256"][k],
                        "matches_frozen_content": b["content_sha256"] == fb["bank_content_sha256"][k]}
    h["knowledge_banks"] = banks
    files = {"frozen_banks_manifest": KNOW / "manifests/FROZEN_BANKS.json",
             "frozen_pregeneration": KNOW / "manifests/FROZEN_PREGENERATION.json",
             "stage07r_protocol": PROJECT_ROOT / "results/ugl_net_stage07_revised/FROZEN_STAGE07_REVISED_PROTOCOL.json",
             "stage07r_extension_amendment": PROJECT_ROOT / "results/ugl_net_stage07_revised/extension/PROTOCOL_AMENDMENT_ADAPTIVE_EXTENSION.json",
             "stage06d_protocol": PROJECT_ROOT / "results/ugl_net_stage06d/FROZEN_STAGE06D_PROTOCOL.json",
             "stage05b_selected_protocol": PROJECT_ROOT / "results/ugl_net_stage05b/SELECTED_E2_PROTOCOL.json",
             "stage07r_analysis": OUT / "stage07_revised/analysis/ANALYSIS.json",
             "s07r_gen_records": KNOW / "generation/s07r_gen_records_PRIVATE.jsonl",
             "s07r_regen_records": KNOW / "generation/s07r_regen_records_PRIVATE.jsonl",
             "s07r_rev_records": KNOW / "review/s07r_rev_records_PRIVATE.jsonl",
             "api_ledger": OUT / "llm_teacher_openai/budget/ledger.jsonl"}
    tout = OUT / "llm_teacher_openai"
    for ds in DATASETS_:
        files[f"feature_group_schema_{ds}"] = group_schema_path(ds)
        files[f"normalization_{ds}"] = NORM_DIR / f"{ds}.npz"
        files[f"pilot_records_{ds}"] = tout / "pilot" / ds / "pilot_records_PRIVATE.jsonl"
        files[f"s06d_records_{ds}"] = OUT / "stage06d/responses" / ds / "primary_records_PRIVATE.jsonl"
    for d in ("ugl_net_stage05", "ugl_net_stage05b", "ugl_net_stage06", "ugl_net_stage06c", "ugl_net_stage06d",
              "ugl_net_stage07", "ugl_net_stage07_revised"):
        for p in sorted((PROJECT_ROOT / "results" / d).glob("*.md")) + sorted((PROJECT_ROOT / "results" / d).glob("*.json")):
            files[f"report_{d}/{p.name}"] = p
    h["files"] = {k: sha256_file(v) for k, v in files.items() if v.exists()}
    h["missing_files"] = [k for k, v in files.items() if not v.exists()]
    led = ledger_summary()
    h["ledger"] = {"file_sha256": led["ledger_file_sha256"], "entries": led["entries"]}
    return h


# ============================================================================ steps
def s00(ctx):
    an = load_json(OUT / "stage07_revised/analysis/ANALYSIS.json")
    s5 = load_json(PROJECT_ROOT / "results/ugl_net_stage05/EXPERIMENT_SUMMARY.json")
    amend = load_json(PROJECT_ROOT / "results/ugl_net_stage07_revised/extension/PROTOCOL_AMENDMENT_ADAPTIVE_EXTENSION.json")
    out = {"exact": {}, "reference_check": {}, "stage07r_summary": load_json(
        PROJECT_ROOT / "results/ugl_net_stage07_revised/STAGE07_REVISED_SUMMARY.json", {}).get("final_status"),
        "extension_amendment": {"runs_to_extend": amend["runs_to_extend"], "decision_counts": amend["decision_counts"]}}
    bad = []
    for ds in DATASETS_:
        D = an["datasets"][ds]
        ex = {"E0": (D["E0"]["mIoU"], D["E0"]["OA"]),
              "E1": (s5["datasets"][ds]["E1"]["mIoU"]["mean"], s5["datasets"][ds]["E1"]["OA"]["mean"])}
        for m in ("E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR"):
            rr = [D["runs"][f"{m}_seed{s}"]["primary"] for s in SEEDS]
            ex[m] = (sum(r["mIoU"] for r in rr) / 3, sum(r["OA"] for r in rr) / 3)
        out["exact"][ds] = {m: {"mIoU": v[0], "OA": v[1]} for m, v in ex.items()}
        for m, (rm, ro) in REFERENCE[ds].items():
            ok = abs(round(100 * ex[m][0], 2) - rm) <= 0.011 and abs(round(100 * ex[m][1], 2) - ro) <= 0.011
            out["reference_check"][f"{ds}/{m}"] = {"exact_pct": [100 * ex[m][0], 100 * ex[m][1]], "reference": [rm, ro],
                                                   "ok": ok}
            if not ok:
                bad.append(f"{ds}/{m}")
    out["validation_predictions_present"] = {f"E2_{ds}_seed{s}": (run_dir("E2", ds, s) / "predictions/validation/manifest.json").exists()
                                             for ds in DATASETS_ for s in SEEDS}
    out["static_cpar_epochs"] = {f"{e}_{ds}_seed{s}": (load_json(run_dir(e, ds, s) / "metrics.json") or {}).get("epochs_trained")
                                 for e in ("E3_CPAR", "E4_Rule", "E4_LG_CPAR") for ds in DATASETS_ for s in SEEDS}
    save_json(LOGS / "S00_inspection.json", out)
    if bad:
        return "FAILED", f"historical reference values not reproduced: {bad}"
    return "OK", (f"reproduced {len(out['reference_check'])} reference values from exact metrics; Stage 07R status "
                  f"{out['stage07r_summary']}; extension amendment: {len(amend['runs_to_extend'])} runs extended")


def s01(ctx):
    p = LOGS / "S01_integrity_before.json"
    if not p.exists():
        save_json(p, integrity())
    h = load_json(p)
    bad = [k for k, v in h["knowledge_banks"].items() if not (v["matches_frozen_file"] and v["matches_frozen_content"])]
    pairs = {k: v["pairs"] for k, v in h["knowledge_banks"].items()}
    if bad:
        return "FAILED", f"Knowledge Bank hash mismatch: {bad}"
    exp_pairs = {"Toronto3D": 28, "ParisLille3D": 36}
    if any(pairs[f"{k}|{ds}"] != exp_pairs[ds] for k in ("neutral", "rule", "llm") for ds in DATASETS_):
        return "FAILED", f"unexpected bank coverage {pairs}"
    return "OK", (f"{len(h['checkpoints'])} checkpoints, {len(h['files'])} files, 6 banks (full SHA-256 == frozen), "
                  f"{len(h['ledger']['entries'])} ledger entries hashed; missing {h['missing_files'] or 'none'}")


def s02(ctx):
    out = LOGS / "S02_architecture.json"
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "src.ugl_net.cpar.dynamic_verify", "--out", str(out)],
                       cwd=PROJECT_ROOT, capture_output=True, text=True, env=clean_env(gpu=False), timeout=3 * 3600)
    log((r.stdout + r.stderr)[-1500:])
    a = load_json(out)
    if r.returncode or not a or not a["passed"]:
        return "FAILED", f"architecture verification failed: {(a or {}).get('failed')}"
    pd_ = a["per_dataset"]
    return "OK", ("; ".join(f"{ds}: {v['dynamic_trainable_parameters']} trainable (E2 {v['e2_trainable_parameters']}, "
                            f"+{v['overhead_vs_E2']} = {v['overhead_pct_vs_E2']:.1f} %)" for ds, v in pd_.items())
                  + f"; identity max |dz| {a['identity_max_abs_diff']:.2e}; common init == E2 for 18 models; "
                  f"{len(a['checks'])} checks passed")


def run_tests(mods=None, report=None):
    cmd = [sys.executable, "-W", "ignore", "-m", "tests.ugl_net.run_tests"]
    if mods:
        cmd += ["--only", *mods]
    cmd += ["--report", str(report)]
    r = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, env=clean_env(gpu=False), timeout=3 * 3600)
    return r, load_json(report, {})


def s03(ctx):
    r, rep = run_tests(["test_dynamic_adaptive_training"], LOGS / "S03_adaptive_tests.json")
    if r.returncode:
        return "FAILED", f"adaptive-training tests failed: {r.stdout[-800:]}"
    t = yaml.safe_load(open(CFG_DIR / "common.yaml"))["training"]
    return "OK", (f"adaptive protocol (historical E2): min {t['min_epochs']}, max {t['initial_max_epochs']} -> "
                  f"{t['absolute_max_epochs']}, patience {t['early_stopping']['patience']}, min_delta "
                  f"{t['early_stopping']['min_delta']}, cosine horizon {t['scheduler']['horizon_epochs']}; "
                  f"milestones best_upto_e050/e100 + epoch050/100/200; tests {rep.get('summary')}")


def wait_gpu(max_wait_s=48 * 3600, other_mem_mb=1024):
    t0 = time.time()
    me = os.getpid()
    while time.time() - t0 < max_wait_s:
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.strip().splitlines()
        busy = [x for x in q if x.strip() and float(x.split(",")[1]) > other_mem_mb and int(x.split(",")[0]) != me]
        if not busy:
            return
        heartbeat(f"waiting for shared GPU ({len(busy)} other process(es)); not killing anything")
        time.sleep(120)
    raise TimeoutError("GPU busy for too long")


def s04(ctx):
    r, full = run_tests(None, LOGS / "FULL_TEST_SUITE.json")
    log(r.stdout[-2500:])
    fails = [f"{x['module']}::{x['test']}" for x in full.get("results", []) if x["status"] == "FAILED"]
    if fails:
        return "FAILED", f"tests failed: {fails}"
    from src.ugl_net.cpar.dynamic_trainer import smoke_dir
    smoke = {}
    for ds in DATASETS_:
        for e in EXPS:
            wait_gpu()
            heartbeat(f"smoke {e} {ds}")
            rr = subprocess.run([sys.executable, "-W", "ignore", "-m", "src.ugl_net.cpar.dynamic_trainer", "--exp", e,
                                 "--dataset", ds, "--seed", "42", "--smoke"], cwd=PROJECT_ROOT, capture_output=True,
                                text=True, env=clean_env(), timeout=3600)
            st = load_json(smoke_dir(e, ds, 42) / "status.json", {})
            ck = smoke_dir(e, ds, 42) / "checkpoints"
            smoke[f"{e}_{ds}"] = {"exit": rr.returncode, "status": st.get("status"), "epoch": st.get("epoch"),
                                  "peak_GB": st.get("gpu_peak_mem_GB"),
                                  "milestones": sorted(p.name for p in ck.glob("*.pth")) if ck.exists() else []}
            if rr.returncode:
                save_json(LOGS / "S04_smoke.json", smoke)
                return "FAILED", f"smoke {e} {ds} failed: {(rr.stdout + rr.stderr)[-400:]}"
    rd = OUT / "_smoke_resume_stage07b" / "E6_Dynamic_LG" / "Toronto3D" / "seed42"
    if rd.exists():
        shutil.rmtree(rd)
    code = ("import sys; from src.ugl_net.cpar.dynamic_trainer import DynamicRun; from pathlib import Path; "
            f"r = DynamicRun('E6_Dynamic_LG', 'Toronto3D', 42, 'cuda', smoke=True, rd=Path('{rd}'), console=False, "
            "stop_after_epoch=int(sys.argv[1])); print('RES', r.execute())")
    a = subprocess.run([sys.executable, "-W", "ignore", "-c", code, "1"], cwd=PROJECT_ROOT, capture_output=True,
                       text=True, env=clean_env())
    b = subprocess.run([sys.executable, "-W", "ignore", "-c", code, "99"], cwd=PROJECT_ROOT, capture_output=True,
                       text=True, env=clean_env())
    st = load_json(rd / "status.json", {})
    ok = ("RES INTERRUPTED_RESUMABLE" in a.stdout and "RES COMPLETED" in b.stdout and st.get("status") == "COMPLETED"
          and "resumed from last.pth" in (rd / "training.log").read_text())
    smoke["resume_test"] = {"first": a.stdout.strip()[-80:], "second": b.stdout.strip()[-80:], "ok": ok}
    save_json(LOGS / "S04_smoke.json", smoke)
    if not ok:
        return "FAILED", f"resume test failed: {smoke['resume_test']} {a.stderr[-300:]} {b.stderr[-300:]}"
    return "OK", f"full suite {full.get('summary')}; GPU smoke OK for 6 variant/dataset pairs; checkpoint resume OK"


def s05(ctx):
    from src.ugl_net.cpar.dynamic_decision import RULES
    from src.ugl_net.cpar.dynamic_trainer import dynamic_code_hash
    if PROTO.exists():
        h = sha256_file(PROTO)
        if h != status().get("protocol_sha256"):
            raise RuntimeError("frozen protocol changed on disk")
        return "OK", f"already frozen sha256 {h}"
    dry = load_json(LOGS / "S04_analysis_dryrun.json", {})
    if not dry.get("passed"):
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "src.ugl_net.cpar.dynamic_dryrun"], cwd=PROJECT_ROOT,
                           capture_output=True, text=True, env=clean_env(), timeout=6 * 3600)
        log((r.stdout + r.stderr)[-1500:])
        dry = load_json(LOGS / "S04_analysis_dryrun.json", {})
        if not dry.get("passed"):
            return "FAILED", f"analysis code-path dry run failed: {dry.get('error')}"
    c = cfg()
    names = ["common", "E2"] + EXPS + ["stage07b", "E3_CPAR", "E4_Rule", "E4_LG_CPAR"]
    code = ["src/ugl_net/cpar/" + x for x in ("feature_groups.py", "prior_bank.py", "modulation.py",
                                              "dynamic_modulation.py", "dynamic_model.py", "dynamic_trainer.py",
                                              "dynamic_verify.py", "dynamic_analysis.py", "dynamic_decision.py", "dynamic_dryrun.py",
                                              "analysis.py")]
    code += ["src/ugl_net/trainer.py", "src/ugl_net/early_stopping.py", "src/ugl_net/losses.py",
             "src/ugl_net/dataset.py", "src/ugl_net/evaluation.py", "src/models/ugl_net.py", "src/ugl_net/stage07b.py"]
    proto = {"stage": "stage07b", "method": "Dynamic LG-CPAR", "frozen_at": now(),
             "frozen_before": "the first main (non-smoke) training run; no main outcome existed",
             "experiments": EXPS, "datasets": DATASETS_, "seeds": SEEDS, "run_order": [list(r) for r in RUNS],
             "configs": {n: yaml.safe_load(open(CFG_DIR / f"{n}.yaml")) for n in names},
             "config_sha256": {n: sha256_file(CFG_DIR / f"{n}.yaml") for n in names},
             "architecture": {"conditioning": "u = [normalised context x (all D columns) | e1(top1) | e2(top2)]",
                              "encoder": "Linear(D+32, 64) - SiLU - Linear(64, 32) - SiLU",
                              "heads": "mod_head Linear(32, G) zero-init; gate_head Linear(32, G) weight 0, bias logit(0.5)",
                              "modulation": "learned = g*tanh(a), semantic = g*P[c1,c2], both centred over groups; "
                                            "log_w = 0.35*learned + 0.30*semantic; w = exp(log_w); protected columns 1",
                              "identity": "a == 0 and P == 0 -> w == 1 -> E2 computation exactly",
                              "initial_prior_strength": "gate 0.5 halves the initial semantic contribution relative to "
                                                        "static CPAR (intentional difference)"},
             "architecture_verification": load_json(LOGS / "S02_architecture.json"),
             "knowledge_banks": load_json(LOGS / "S01_integrity_before.json")["knowledge_banks"],
             "loss": "historical E2 masked weighted BCE over KEEP/SWITCH (unchanged; no auxiliary or prior losses)",
             "training": "historical E2 adaptive protocol (common.yaml): min 50, max 100, extension 100 -> 200 if the "
                         "best epoch is within 91-100 with >= 0.001 gain, no early stop, finite training and no "
                         "sustained deterioration (historical criterion d); patience 20, min_delta 0.001; resume from "
                         "last.pth; cosine horizon 200, no restart",
             "checkpoints": "best.pth (overall), best_upto_e050.pth, best_upto_e100.pth, epoch050/100/200.pth, last.pth",
             "evaluation": c["evaluation"], "statistics": c["comparison"], "decision_thresholds": c["decision"],
             "decision_rules": RULES, "interventions": c["interventions"], "dynamic_analysis": c["dynamic_analysis"],
             "dynamic_code_hash": dynamic_code_hash(),
             "code_sha256": {f: sha256_file(PROJECT_ROOT / f) for f in code},
             "api": "USD 0.00 authorised; no OpenAI call, no key access, no new semantic knowledge",
             "heldout": "never evaluated in Stage 07B"}
    save_json(PROTO, proto)
    h = sha256_file(PROTO)
    rev = git_commit([PROTO], f"Stage 07B frozen protocol sha256 {h}")
    save_json(R / "FROZEN_STAGE07B_PROTOCOL.sha256.json", {"sha256": h, "remote_private_git_commit": rev, "time": now()})
    update(protocol_sha256=h, protocol_git_commit=rev)
    diary(f"Main protocol frozen sha256 {h} (private commit {rev[:12]}) before the first main training run.")
    return "OK", f"FROZEN_STAGE07B_PROTOCOL.json sha256 {h}; private git commit {rev[:12]}"


def train_one(e, ds, s):
    key = f"{e}_{ds}_seed{s}"
    ST["dataset"], ST["run"] = ds, key
    rd = run_dir(e, ds, s)
    st = load_json(rd / "status.json", {})
    if st.get("status") == "COMPLETED" and (rd / "metrics.json").exists() and (rd / "checkpoints/best.pth").exists():
        return "COMPLETED", load_json(rd / "metrics.json")
    r = None
    for attempt in range(3):
        wait_gpu()
        heartbeat(f"training {key} (attempt {attempt + 1})")
        registry(key, status="RUNNING", started=registry_get(key).get("started") or now(), dataset=ds, method=e, seed=s)
        with open(LOGS / f"train_{key}.log", "a") as f:
            r = subprocess.run([sys.executable, "-W", "ignore", "-m", "src.ugl_net.cpar.dynamic_trainer", "--exp", e,
                                "--dataset", ds, "--seed", str(s)], cwd=PROJECT_ROOT, stdout=f, stderr=subprocess.STDOUT,
                               env=clean_env(), timeout=24 * 3600)
        if r.returncode == 0:
            break
        log(f"{key}: trainer exit {r.returncode} (attempt {attempt + 1})")
        if r.returncode not in (3, 6):      # only interrupted / locked runs are retried (resume from last.pth)
            break
        time.sleep(60)
    m = load_json(rd / "metrics.json")
    st = load_json(rd / "status.json", {})
    if r.returncode or m is None or st.get("status") != "COMPLETED":
        registry(key, status="FAILED", exit_code=r.returncode)
        return "FAILED", None
    man = load_json(rd / "dynamic_manifest.json", {})
    lst = rd / "checkpoints/last.pth"
    registry(key, status="COMPLETED", epochs=m["epochs_trained"], updates=m["optimizer_updates"],
             best_epoch=m["best_epoch"], val_mIoU=m["primary"]["mIoU"], val_OA=m["primary"]["OA"],
             stop_reason=m["stop_reason"], train_seconds=st.get("train_seconds"), peak_vram_GB=st.get("gpu_peak_mem_GB"),
             init_common_sha256=man.get("initial_common_state_sha256"),
             init_modulator_sha256=man.get("initial_modulator_state_sha256"),
             prior_bank_sha256=man.get("bank_content_sha256"),
             common_init_equals_E2=man.get("common_init_equals_historical_E2_initial"),
             best_checkpoint=str(rd / "checkpoints/best.pth"), best_ckpt_sha256=sha256_file(rd / "checkpoints/best.pth"),
             best_upto_e050_sha256=sha256_file(rd / "checkpoints/best_upto_e050.pth"),
             final_checkpoint=str(lst), milestones=man.get("milestone_checkpoints"), finished=now())
    return "COMPLETED", m


def s06(ctx):
    if not PROTO.exists():
        raise RuntimeError("protocol not frozen")
    done, failed = 0, []
    for e, ds, s in RUNS:
        key = f"{e}_{ds}_seed{s}"
        res, m = train_one(e, ds, s)
        if res == "COMPLETED":
            done += 1
            log(f"{key}: COMPLETED {m['epochs_trained']} epochs / {m['optimizer_updates']} updates, best epoch "
                f"{m['best_epoch']}, val mIoU {m['primary']['mIoU']:.4f} OA {m['primary']['OA']:.4f}, stop "
                f"{m['stop_reason']}")
        else:
            failed.append(key)
        update(completed_runs=done)
    if failed:
        return "FAILED", f"{done} completed, failed {failed}"
    return "OK", f"{done}/18 primary runs completed"


def s07(ctx):
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "src.ugl_net.cpar.dynamic_analysis"], cwd=PROJECT_ROOT,
                       capture_output=True, text=True, env=clean_env(), timeout=24 * 3600)
    log((r.stdout + r.stderr)[-3000:])
    a = load_json(S7B / "analysis/ANALYSIS.json")
    if r.returncode or not a:
        return "FAILED", "analysis failed"
    worst = max(v["recompute_abs_diff_mIoU"] for d in a["datasets"].values() for v in d["runs"].values())
    nB = sum(1 for d in a["datasets"].values() for v in d["runs"].values() if "primary" in v["B"])
    return "OK", (f"{sum(len(d['runs']) for d in a['datasets'].values())} Dynamic runs evaluated (Table A best<=50; "
                  f"{nB} runs with a different Table B checkpoint); max |recomputed - metrics.json| mIoU {worst:.2e}")


def s08(ctx):
    from src.ugl_net.cpar.dynamic_decision import compute
    a = load_json(S7B / "analysis/ANALYSIS.json")
    d = compute(a, cfg())
    save_json(R / "COMPARISONS.json", d)
    update(outcome=d["outcome"], selected_method=d["selected_method"], decision_status=d["status"])
    return "OK", f"outcome {d['outcome']} ({d['outcome_label']}); selected {d['selected_method']}; {d['status']}"


def s09(ctx):
    a = load_json(S7B / "analysis/ANALYSIS.json")
    out = {}
    for ds, D in a["datasets"].items():
        for k, v in D["runs"].items():
            b = v.get("dynamic_behaviour") or {}
            out[f"{ds}/{k}"] = {x: b.get(x) for x in ("gate_mean", "gate_sd", "gate_saturation_fraction",
                                                      "within_pair_variance_fraction", "within_pair_sd_mean",
                                                      "learned_mean_abs", "effective_prior_mean_abs", "n_pairs_analysed")}
    save_json(LOGS / "S09_dynamic_summary.json", out)
    if not out:
        return "FAILED", "no dynamic-behaviour records"
    wf = [v["within_pair_variance_fraction"] for v in out.values() if v["within_pair_variance_fraction"] is not None]
    gs = [v["gate_sd"] for v in out.values() if v["gate_sd"] is not None]
    return "OK", (f"{len(out)} runs: within-pair share of log-weight variance {min(wf):.2f}-{max(wf):.2f}; gate SD "
                  f"{min(gs):.3f}-{max(gs):.3f}")


def s10(ctx):
    a = load_json(S7B / "analysis/ANALYSIS.json")
    out = {}
    for ds, D in a["datasets"].items():
        base = [v for k, v in D["runs"].items() if k.startswith("E6_Dynamic_LG") and "interventions" in v]
        if not base:
            continue
        names = list(base[0]["interventions"])
        out[ds] = {n: sum(100 * (v["interventions"][n]["mIoU"] - v["interventions"]["llm"]["mIoU"]) for v in base) / len(base)
                   for n in names}
    save_json(LOGS / "S10_interventions_summary.json", out)
    if not out:
        return "FAILED", "no intervention records"
    return "OK", "; ".join(f"{ds}: " + ", ".join(f"{k} {v:+.3f}" for k, v in d.items() if k != "llm") + " pp"
                           for ds, d in out.items())


def s11(ctx):
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "src.ugl_net.cpar.dynamic_offline_check"],
                       cwd=PROJECT_ROOT, capture_output=True, text=True,
                       env={**clean_env(), "HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9",
                            "NO_PROXY": ""}, timeout=3600)
    log((r.stdout + r.stderr)[-1500:])
    o = load_json(LOGS / "OFFLINE_INFERENCE_CHECK.json")
    if r.returncode or not o or not o["passed"]:
        return "FAILED", f"offline inference check failed: {o}"
    e = subprocess.run([sys.executable, "-W", "ignore", "-c", "from src.ugl_net.cpar.dynamic_analysis import efficiency;"
                        " efficiency('cuda')"], cwd=PROJECT_ROOT, capture_output=True, text=True, env=clean_env(),
                       timeout=7200)
    log((e.stdout + e.stderr)[-1500:])
    if e.returncode:
        return "FAILED", "efficiency measurement failed"
    return "OK", "offline inference OK (no openai import, no key, network blocked); efficiency measured"


def s12(ctx):
    from src.ugl_net.cpar import dynamic_report
    dynamic_report.main()
    return "OK", "reports, tables and figures written"


def s13(ctx):
    arch = PROJECT_ROOT / "notebooks/archive"
    arch.mkdir(parents=True, exist_ok=True)
    for n in ("03_UGLNet_Training.ipynb", "04_UGLNet_Results.ipynb"):
        dst = arch / n.replace(".ipynb", "_pre_stage07b.ipynb")
        if not dst.exists() and (PROJECT_ROOT / "notebooks" / n).exists():
            shutil.copy2(PROJECT_ROOT / "notebooks" / n, dst)
    r = subprocess.run([sys.executable, "scripts/build_ugl_net_notebooks.py", "--only", "03_UGLNet_Training.ipynb",
                        "04_UGLNet_Results.ipynb", "--execute"], cwd=PROJECT_ROOT, capture_output=True, text=True,
                       env=clean_env(gpu=False), timeout=3600)
    if r.returncode:
        return "FAILED", "notebooks: " + (r.stdout + r.stderr)[-500:]
    d = load_json(R / "COMPARISONS.json", {})
    diary(f"Stage 07B finished analysis: outcome {d.get('outcome')} ({d.get('outcome_label')}), selected "
          f"{d.get('selected_method')}. Notebooks 03/04 rebuilt (sections 'Dynamic LG-CPAR' / 'Supplementary S6').")
    return "OK", "notebooks 03/04 rebuilt and executed (no API, no training); research diary updated"


def final_status():
    s = status()["steps"]
    if any(s.get(k, {}).get("status") != "OK" for k in STEPS if k not in ("S12", "S13", "S14")):
        return "STAGE07B_PARTIAL_COMPLETE"
    d = load_json(R / "COMPARISONS.json", {})
    return d.get("status", "STAGE07B_COMPLETED_WITH_LIMITATIONS")


def s14(ctx):
    before = load_json(LOGS / "S01_integrity_before.json")
    after = integrity()
    save_json(LOGS / "S14_integrity_after.json", after)
    ck = {k: before["checkpoints"][k] == after["checkpoints"].get(k) for k in before["checkpoints"]}
    fl = {k: before["files"][k] == after["files"].get(k) for k in before["files"]}
    kb = before["knowledge_banks"] == after["knowledge_banks"]
    lg = before["ledger"] == after["ledger"]
    reg = load_json(LOGS / "EXPERIMENT_REGISTRY.json", {})
    new_ok = all(sha256_file(v["best_checkpoint"]) == v["best_ckpt_sha256"] for v in reg.values()
                 if v.get("status") == "COMPLETED")
    ok = all(ck.values()) and all(fl.values()) and kb and lg and new_ok
    fs = final_status() if ok else "STAGE07B_PARTIAL_COMPLETE"
    update(final_status=fs, integrity_ok=ok)
    save_json(LOGS / "S14_integrity_comparison.json", {
        "historical_checkpoints_unchanged": all(ck.values()), "historical_files_unchanged": all(fl.values()),
        "knowledge_banks_unchanged": kb, "api_ledger_unchanged": lg,
        "changed": [k for k, v in {**ck, **fl}.items() if not v], "new_checkpoints_match_registry": new_ok,
        "final_status": fs})
    res = ("OK" if ok else "FAILED"), f"integrity {'OK' if ok else 'CHANGED'}; final status {fs}"
    pre_shutdown(fs, ok, res)
    return res


def pre_shutdown(fs, ok, s14_row):
    s = status()
    led = ledger_summary()
    lines = ["# Stage 07B — pre-shutdown report", "", f"Generated {now()}. Final status: **{fs}**. Integrity: "
             f"{'unchanged' if ok else 'CHANGED (see S14_integrity_comparison.json)'}.", "",
             "| Step | Status | Detail |", "|---|---|---|"]
    for k in STEPS:
        v = s["steps"].get(k, {})
        if k == "S14":
            v = {"status": s14_row[0], "detail": s14_row[1]}
        lines.append(f"| {k} {NAMES[k]} | {v.get('status', 'NOT RUN')} | {str(v.get('detail', ''))[:300].replace('|', '/')} |")
    lines += ["", f"Stage 07B API spend USD 0.00 (no request made); ledger cumulative "
              f"{led['cumulative_spend_usd']:.4f} USD; outstanding reservations {led['outstanding_reservations_usd']:.4f} "
              f"USD; remaining safe application budget {led['remaining_safe_application_budget_usd']:.4f} USD "
              "(application-side ledger, not a provider-verified balance).", "",
              "No process is left running by the controller. Checkpoints and sample-level arrays stay private on the "
              "remote HDD."]
    (LOGS / "PRE_SHUTDOWN_REPORT.md").write_text("\n".join(lines) + "\n")


FUNCS = {f"S{i:02d}": f for i, f in enumerate([s00, s01, s02, s03, s04, s05, s06, s07, s08, s09, s10, s11, s12, s13,
                                               s14])}
OPTIONAL = ("S09", "S10", "S11", "S12", "S13")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default=None, help="stop after this step (e.g. S05)")
    a = ap.parse_args()
    for d in (LOGS, R, S7B / "analysis"):
        d.mkdir(parents=True, exist_ok=True)
    lf = open(LOGS / ".controller.lock", "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another Stage 07B controller is running", flush=True)
        return 6
    stop = threading.Event()
    threading.Thread(target=_hb_loop, args=(stop,), daemon=True).start()
    log(f"=== Stage 07B controller start (pid {os.getpid()}, until {a.until}) ===")
    update(controller_pid=os.getpid(), started=status().get("started") or now(),
           tmux_session=os.environ.get("TMUX_SESSION_NAME"), api_spend_usd=0.0)
    ctx = {}
    try:
        for k in STEPS:
            prev = status()["steps"].get(k, {}).get("status")
            if prev == "OK" and k != "S14":
                if a.until and k == a.until:
                    break
                continue
            ST["step"] = k
            heartbeat(NAMES[k])
            step_set(k, "RUNNING", NAMES[k])
            log(f"--- {k} {NAMES[k]}")
            try:
                res, det = FUNCS[k](ctx)
            except Exception as e:  # noqa: BLE001
                res, det = "FAILED", f"{type(e).__name__}: {e}"
                log(traceback.format_exc())
            step_set(k, res, det)
            log(f"{k} {res}: {det}")
            if res == "FAILED" and k not in OPTIONAL:
                log("stopping: a required step failed (restart the controller after fixing)")
                update(final_status="STAGE07B_PARTIAL_COMPLETE")
                return 1
            if a.until and k == a.until:
                log(f"stopping after {k} as requested (--until)")
                break
        else:
            log(f"=== Stage 07B controller finished: {status().get('final_status')} ===")
        return 0
    finally:
        stop.set()
        heartbeat("controller exited")


if __name__ == "__main__":
    sys.exit(main())
