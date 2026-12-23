"""Stage 06/07 sequential remote controller (tmux <TMUX_SESSION>).

S00 inspect  S01 integrity  S02 authorization + API readiness  S03/S04 teacher-client + budget tests
S05 manifests + payload allowlist (+ local generation payloads, E2 anchor scores)  S06 prompt development
S07 freeze  S08 pilot  S09 acceptance  S10 generation  S11 cache validation  S12 E3/E2-Smooth config check
S13 GPU smoke  S14 matched training  S15 validation evaluation  S16 analysis  S17 reports/notebooks  S18 finalize.

S06-S11 run only for datasets whose paid execution is allowed (openai_client.paid_execution_allowed); S12-S16 only
for datasets with a validated teacher cache. Blocked branches are recorded, never skipped silently.
--mock-dry-run executes S06-S11 end to end with the SYNTHETIC mock client into outputs/ugl_net/smoke/stage06_mock
(no network, no key, no cost) and smoke-trains E3 on the resulting synthetic-flagged cache.
State: research_logs/ugl_net_stage06_07/ (EXECUTION_STATUS.json, HEARTBEAT.json, MASTER_EXECUTION.log,
BUDGET_LEDGER.json, EXPERIMENT_REGISTRY.json, PRE_SHUTDOWN_REPORT.md).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import yaml

from src.ugl_net.common import (BACKBONE_CKPT, DATASETS_, OUT, PROJECT_ROOT, SEEDS, SMOKE_DIR, load_json, run_dir,
                                save_json, sha256_file)
from src.utils.common import hdd_ok, now

LOGS = PROJECT_ROOT / "research_logs/ugl_net_stage06_07"
R6, R7 = PROJECT_ROOT / "results/ugl_net_stage06", PROJECT_ROOT / "results/ugl_net_stage07"
CFG_T = PROJECT_ROOT / "configs/ugl_net/teacher_openai.yaml"
STEPS = [f"S{i:02d}" for i in range(19)]
NAMES = {"S00": "inspect previous artifacts", "S01": "storage, environment, checkpoint integrity",
         "S02": "authorization and API readiness", "S03": "teacher client tests", "S04": "budget controller tests",
         "S05": "sample manifests and payload allowlist", "S06": "prompt development", "S07": "freeze teacher",
         "S08": "frozen pilot assessment", "S09": "teacher acceptance", "S10": "teacher generation",
         "S11": "teacher cache validation", "S12": "E3 / E2-Smooth configurations", "S13": "GPU smoke tests",
         "S14": "matched training", "S15": "validation evaluation", "S16": "analyses", "S17": "reports and notebooks",
         "S18": "integrity and finalize"}
ST = {"current": None, "detail": ""}


def log(msg):
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(LOGS / "MASTER_EXECUTION.log", "a") as f:
        f.write(line + "\n")


def status():
    return load_json(LOGS / "EXECUTION_STATUS.json", {"steps": {}, "datasets": {}, "runs": {}})


def update(**kw):
    s = status()
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(s.get(k), dict):
            s[k].update(v)
        else:
            s[k] = v
    s["updated"] = now()
    save_json(LOGS / "EXECUTION_STATUS.json", s)
    return s


def heartbeat(stop):
    while not stop.is_set():
        try:
            g = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20).stdout.strip().split(",")
        except Exception:  # noqa: BLE001
            g = [None, None]
        save_json(LOGS / "HEARTBEAT.json", {"time": now(), "epoch_s": time.time(), "pid": os.getpid(),
                                            "step": ST["current"], "detail": ST["detail"],
                                            "gpu_used_MiB": g[0], "gpu_util": g[-1]})
        stop.wait(30)


def tcfg():
    return yaml.safe_load(open(CFG_T))


def ledger(cfg, path=None):
    from src.ugl_net.llm_teacher.budget import BudgetLedger
    b = cfg["budget"]
    return BudgetLedger(path or OUT / "llm_teacher_openai/budget/ledger.jsonl", b["authorized_application_budget_usd"],
                        b["safety_reserve_usd"], cfg["pricing"])


def checkpoint_hashes():
    h = {f"backbone_{ds}": sha256_file(BACKBONE_CKPT[ds]) for ds in DATASETS_}
    for exp in ("E1", "E2"):
        for ds in DATASETS_:
            for s in SEEDS:
                h[f"{exp}_{ds}_seed{s}"] = sha256_file(run_dir(exp, ds, s) / "checkpoints/best.pth")
    return h


def run_tests(mods):
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "tests.ugl_net.run_tests", "--only", *mods,
                        "--report", str(LOGS / f"tests_{'_'.join(m.replace('test_', '') for m in mods)}.json")],
                       cwd=PROJECT_ROOT, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    return json.loads(r.stdout.strip().splitlines()[-1]), r.returncode


# ============================================================================ steps
def s00(ctx):
    inv = {"stage05_results": (PROJECT_ROOT / "results/ugl_net_stage05").exists(),
           "stage05b_results": (PROJECT_ROOT / "results/ugl_net_stage05b/SELECTED_E2_PROTOCOL.json").exists(),
           "stage05b_teacher_candidates": {ds: (OUT / f"stage05b/teacher_candidates/{ds}/payload_candidates.jsonl").exists()
                                           for ds in DATASETS_}}
    e2 = {}
    for ds in DATASETS_:
        for s in SEEDS:
            m = load_json(run_dir("E2", ds, s) / "metrics.json", {})
            im = load_json(run_dir("E2", ds, s) / "initialization_manifest.json", {})
            e2[f"{ds}_seed{s}"] = {"epochs": m.get("epochs_trained"), "updates": m.get("optimizer_updates"),
                                   "best_epoch": m.get("best_epoch"), "mIoU": m.get("primary", {}).get("mIoU"),
                                   "OA": m.get("primary", {}).get("OA"), "params": im.get("trainable_parameters"),
                                   "init_sha": im.get("initial_state_sha256")}
    inv["E2_runs"] = e2
    inv["matched_budget"] = {"epochs": sorted({v["epochs"] for v in e2.values()}),
                             "updates": sorted({v["updates"] for v in e2.values()})}
    sel = load_json(PROJECT_ROOT / "results/ugl_net_stage05b/SELECTED_E2_PROTOCOL.json", {})
    inv["stage05b_calibrated"] = {ds: v.get("calibrated") for ds, v in sel.get("datasets", {}).items()}
    save_json(LOGS / "S00_inventory.json", inv)
    if inv["matched_budget"]["updates"] != [25000]:
        raise RuntimeError(f"unexpected E2 budgets {inv['matched_budget']}")
    return "OK", f"E2 budget {inv['matched_budget']}"


def s01(ctx):
    ok, msg = hdd_ok()
    if not ok:
        raise RuntimeError(f"storage: {msg}")
    h = checkpoint_hashes()
    ref = load_json(OUT / "stage05b/checkpoint_hashes_after.json", {})
    ref = {k: v["sha256"] for k, v in ref.get("hashes", {}).items()}
    diff = [k for k in h if ref.get(k) != h[k]]
    if len(ref) != len(h):
        raise RuntimeError(f"Stage 05B reference hashes incomplete ({len(ref)} vs {len(h)})")
    save_json(LOGS / "checkpoint_hashes_before.json", h)
    if diff:
        raise RuntimeError(f"historical checkpoints changed since Stage 05B: {diff}")
    import torch
    return "OK", f"storage {msg}; {len(h)} checkpoint hashes match Stage 05B; torch {torch.__version__}"


def shared_account_facts():
    me = os.environ.get("USER") or ""
    facts = {"account": me}
    try:
        facts["login_sessions_this_account"] = sum(1 for ln in subprocess.run(["who"], capture_output=True, text=True)
                                                   .stdout.splitlines() if ln.split()[:1] == [me])
        ses = subprocess.run(["tmux", "ls"], capture_output=True, text=True).stdout.splitlines()
        facts["tmux_sessions_total"] = len(ses)
        facts["tmux_sessions_not_this_project"] = sum(not ln.startswith("<OWNER_DIR>") for ln in ses)
        root = Path("<STORAGE_MOUNT>") / me
        own = {"<OWNER_DIR>", "envs", "hf_cache", "pip_cache", "tmp"}
        facts["other_project_directories_in_account_data_root"] = sum(
            1 for p in root.iterdir() if p.is_dir() and p.name not in own) if root.exists() else None
    except Exception as e:  # noqa: BLE001
        facts["error"] = str(e)[:200]
    facts["shared_account"] = bool((facts.get("tmux_sessions_not_this_project") or 0) > 0 or
                                   (facts.get("other_project_directories_in_account_data_root") or 0) > 0)
    return facts


def s02(ctx):
    from src.ugl_net.llm_teacher import openai_client as oc
    cfg = tcfg()
    auth = oc.load_authorization()
    acc = shared_account_facts()
    kc = oc.check_key_file(oc.key_path(cfg))
    ds_status = {}
    cred = oc.credential_context(auth)
    for ds in DATASETS_:
        allowed, why = oc.paid_execution_allowed(cfg, auth, ds)
        if acc["shared_account"] and cred["status"] == "NOT_ACCEPTED":
            why = sorted(set(why) | {"SECURITY: key file in a Linux account shared with other projects/people"})
            allowed = False
        ds_status[ds] = {"paid_execution_allowed": allowed, "reasons": why,
                         "status": ("AUTHORIZED_BY_RESEARCH_OWNER" if allowed else
                                    ("BLOCKED_PERMISSION_AND_SECURITY" if any("SECURITY" in w or "private" in w
                                                                              for w in why) else "BLOCKED_PERMISSION")),
                         "licence": ((auth.get("datasets") or {}).get(ds) or {}).get("licence")}
    rd = {"model": cfg["model"], "model_allowlist": cfg["model_allowlist"], "model_verification": cfg["model_verification"],
          "pricing": cfg["pricing"], "sdk_version": oc.sdk_version(), "key_file_metadata": kc,
          "key_read": False, "shared_account_facts": acc, "authorization_record": auth,
          "credential_context": cred,
          "datasets": ds_status, "checked": now(),
          "data_handling_verified": {"training_on_api_data": "not used by default (docs, your-data guide)",
                                     "abuse_monitoring_logs": "up to 30 days",
                                     "responses_store_false": "no application-state retention beyond temporary period",
                                     "batch_and_files": "retained until deleted (output/error files: expires_after)",
                                     "zdr": "requires prior OpenAI approval; Batch/Files not ZDR-eligible"}}
    save_json(LOGS / "S02_authorization_and_api_readiness.json", rd)
    update(datasets={ds: {"authorization": v["status"], "reasons": v["reasons"]} for ds, v in ds_status.items()},
           teacher_model=cfg["model"])
    ctx["allowed"] = [ds for ds, v in ds_status.items() if v["paid_execution_allowed"]]
    if not ctx["allowed"]:
        return "BLOCKED", "paid execution allowed for: none"
    # API preflight (model access, auth, Structured Outputs, Batch) with SYNTHETIC payloads only
    from src.ugl_net.llm_teacher import pipeline as pl
    from src.ugl_net.llm_teacher.openai_client import make_client
    L = ledger(cfg)
    pf = pl.preflight(pl.Ctx(cfg, L, OUT / "llm_teacher_openai", log=log), make_client(cfg))
    rd["preflight"] = pf
    rd["sdk_version"] = oc.sdk_version()
    save_json(LOGS / "S02_authorization_and_api_readiness.json", rd)
    L.export_json(LOGS / "BUDGET_LEDGER.json")
    if not pf.get("ok"):
        ctx["allowed"] = []
        raise RuntimeError(f"API preflight failed: standard={pf.get('standard', {}).get('status')} "
                           f"{pf.get('standard', {}).get('reason')} {pf.get('standard', {}).get('error')}; "
                           f"batch={pf.get('batch', {}).get('status')} {pf.get('batch', {}).get('reason')}")
    u = pf["standard"].get("usage") or {}
    return "OK", (f"credential context {cred['status']}; paid execution allowed for {ctx['allowed']}; preflight OK "
                  f"(model {pf['model']['id']}, structured output {pf['standard']['status']}, batch "
                  f"{pf['batch']['status']} in {pf['batch'].get('seconds')} s; synthetic request usage {u}); "
                  f"spent {L.summary()['reconciled_cost_usd']:.4f} USD")


def s03(ctx):
    summ, rc = run_tests(["test_teacher_payload", "test_teacher_cache"])
    if rc:
        raise RuntimeError(f"teacher tests failed: {summ}")
    return "OK", json.dumps(summ)


def s04(ctx):
    summ, rc = run_tests(["test_teacher_budget", "test_distillation"])
    if rc:
        raise RuntimeError(f"budget/distillation tests failed: {summ}")
    L = ledger(tcfg())
    L.export_json(LOGS / "BUDGET_LEDGER.json")
    return "OK", json.dumps(summ)


def s05(ctx):
    from src.ugl_net.common import class_names
    from src.ugl_net.llm_teacher.budget import estimate_tokens, worst_case_cost
    from src.ugl_net.llm_teacher.manifests import TEACHER_OUT, build_generation, load_stage05b, verify_training_split
    from src.ugl_net.llm_teacher.openai_client import body_text_for_estimate, request_body
    from src.ugl_net.llm_teacher.payload import TAXONOMY, validate
    cfg = tcfg()
    te = cfg["budget"]["token_estimate"]
    rep = {}
    for ds in DATASETS_:
        pays, man = load_stage05b(ds)
        bad = sum(bool(validate(p, class_names(ds))) for p in pays)
        vr = verify_training_split(ds, man)
        mp = TEACHER_OUT / "manifests" / ds / "generation_payloads.jsonl"
        if mp.exists():
            gi = {"generation_anchors": sum(1 for _ in open(mp)), "reused": True}
            gman = [json.loads(x) for x in open(mp.with_name("generation_manifest_PRIVATE.jsonl"))]
        else:
            gi, gman = build_generation(ds, cfg, log=log)
        gvr = verify_training_split(ds, gman)
        ests = [estimate_tokens(body_text_for_estimate(request_body(cfg, TAXONOMY[ds], p)), te["bytes_per_token"],
                                te["margin"], te["overhead_tokens"]) for p in pays]
        roles = {}
        for m in man:
            roles[m["subset_type"]] = roles.get(m["subset_type"], 0) + 1
        rep[ds] = {"pilot_payloads": len(pays), "allowlist_violations": bad, "training_split_check": vr,
                   "generation": gi, "generation_training_split_check": gvr, "roles": roles,
                   "input_tokens_est_per_request": {"mean": sum(ests) / len(ests), "max": max(ests)},
                   "worst_case_usd_per_request": {
                       "standard": worst_case_cost(cfg["pricing"], "standard", max(ests), cfg["max_output_tokens"]),
                       "batch": worst_case_cost(cfg["pricing"], "batch", max(ests), cfg["max_output_tokens"])}}
        if bad or not vr["ok"] or not gvr["ok"]:
            raise RuntimeError(f"{ds}: manifest / payload check failed {rep[ds]}")
    # E2 anchor scores for the pilot (local; needed for S09)
    from src.ugl_net.llm_teacher.manifests import e2_anchor_scores
    import numpy as np
    for ds in DATASETS_:
        _, man = load_stage05b(ds)
        sc = e2_anchor_scores(ds, man)
        np.savez(TEACHER_OUT / "manifests" / ds / "pilot_E2_anchor_scores_PRIVATE.npz", **{k: v for k, v in sc.items()
                                                                                         if k != "top1_ok"})
        rep[ds]["E2_anchor_scores_top1_consistent"] = bool(sc["top1_ok"])
    # projected cost (planning only; no request made)
    per_b = max(rep[ds]["worst_case_usd_per_request"]["batch"] for ds in DATASETS_)
    rep["projection"] = {"pilot_requests": sum(rep[ds]["pilot_payloads"] for ds in DATASETS_) - 60,
                         "prompt_dev_requests": 60, "worst_case_batch_usd_per_request": per_b,
                         "note": "worst case = estimated input + max_output_tokens at Batch price; actual usage lower"}
    save_json(LOGS / "S05_manifests.json", rep)
    return "OK", "; ".join(f"{ds}: {rep[ds]['pilot_payloads']} pilot / {rep[ds]['generation']['generation_anchors']} "
                           "generation payloads, training split verified" for ds in DATASETS_)


def _hb(detail):
    ST["detail"] = detail[:400]


def step_status(st, res, det):
    update(steps={st: {"status": res, "detail": det, "time": now()}})
    log(f"{st} {res}: {det}")


def paid_steps(ctx, client_factory, mock=False):
    """S06-S11 for allowed datasets (or all datasets in the mock dry run). Each step is restart-safe: persisted
    states are re-read, paid requests are never repeated."""
    from src.ugl_net.llm_teacher import pipeline as pl
    from src.ugl_net.llm_teacher.manifests import TEACHER_OUT
    cfg = tcfg()
    root = SMOKE_DIR / "stage06_mock" / "llm_teacher_openai" if mock else TEACHER_OUT
    L = ledger(cfg, root / "budget/ledger.jsonl")
    c = pl.Ctx(cfg, L, root, synthetic=mock, log=log)
    dss = DATASETS_ if mock else ctx["allowed"]
    client = client_factory()
    exp_ledger = (lambda: L.export_json(LOGS / "BUDGET_LEDGER.json")) if not mock else (lambda: None)
    dev = {}
    for ds in dss:
        ST["current"], ST["detail"] = "S06", ds
        dev[ds] = pl.prompt_development(c, ds, client)
        log(f"S06 {ds}: {dev[ds]}")
    exp_ledger()
    if not mock:
        step_status("S06", "OK", json.dumps({ds: {k: dev[ds][k] for k in ("requests", "status_counts",
                                                                           "max_output_tokens_final")} for ds in dss}))
    ST["current"] = "S07"
    fr = pl.freeze(c, dev)
    log(f"S07 frozen teacher config sha {fr['sha256'][:12]}")
    if not mock:
        step_status("S07", "OK", f"frozen sha {fr['sha256'][:12]} (prompt {fr['prompt_version']}, schema "
                                 f"{fr['schema_version']}, effort {fr['reasoning_effort']}, max_output_tokens "
                                 f"{fr['max_output_tokens']}, acceptance rule frozen)")
    ST["current"] = "S08"
    pil = pl.pilot_all(c, dss, client, heartbeat=_hb)
    exp_ledger()
    if not mock:
        step_status("S08", "OK", "; ".join(f"{ds}: {len(pil[ds][1])} pilot responses" for ds in dss))
    out = {}
    ST["current"] = "S09"
    for ds in dss:
        recs, man = pil[ds]
        excl = pl.pair_exclusions(c, recs, man)
        gm = [json.loads(x) for x in open(TEACHER_OUT / "manifests" / ds / "generation_manifest_PRIVATE.jsonl")]
        n_after = sum(m["pair"] not in set(excl) for m in gm)
        ev = pl.evaluate_pilot(c, ds, recs, man, n_after)
        dec = ev["acceptance"]["decision"]
        log(f"S09 {ds}: acceptance {dec} {ev['acceptance']['criteria']}")
        out[ds] = {"acceptance": dec, "excluded_pairs": excl}
        if not mock:
            update(datasets={ds: {"pilot": dec, "excluded_pairs": excl}})
    if not mock:
        step_status("S09", "OK", json.dumps({ds: out[ds]["acceptance"] for ds in dss}))
    passing = [ds for ds in dss if out[ds]["acceptance"] == "PASS"] if not mock else dss
    if not passing:
        for st in ("S10", "S11"):
            step_status(st, "NOT_RUN_PILOT_FAILED", "no dataset passed the frozen acceptance rule; no generation spend")
        return out
    total = cfg["generation"]["target_total_requests"] if not mock else 2 * cfg["generation"]["batch_size"]
    ST["current"] = "S10"
    gen, stopped = pl.generation(c, passing, client, {ds: total // len(passing) for ds in passing},
                                 {ds: out[ds]["excluded_pairs"] for ds in passing}, heartbeat=_hb)
    exp_ledger()
    if not mock:
        step_status("S10", "OK", "; ".join(f"{ds}: {len(gen[ds][0])} responses" for ds in passing) +
                    f"; ended: {stopped}; reconciled {L.summary()['reconciled_cost_usd']:.4f} USD")
    ST["current"] = "S11"
    for ds in passing:
        recs, man = gen[ds]
        summ = pl.build_cache_files(c, ds, recs, man)
        out[ds].update(generated=len(recs), stopped=stopped, cache=summ)
        log(f"S11 {ds}: {summ['generated']} generated, {summ['accepted']} accepted")
    if not mock:
        step_status("S11", "OK", "; ".join(f"{ds}: {out[ds]['cache']['accepted']} accepted targets of "
                                           f"{out[ds]['generated']}" for ds in passing))
    L.export_json((root / "budget/BUDGET_LEDGER.json") if mock else LOGS / "BUDGET_LEDGER.json")
    return out


def mock_dry_run(ctx):
    import hashlib

    sys.path.insert(0, str(PROJECT_ROOT))
    from tests.ugl_net import _mock_openai as mo

    def decide(x):
        h = int(hashlib.sha256(str(x).encode()).hexdigest()[:4], 16) % 10
        return mo.SWITCH if h < 3 else (mo.ABSTAIN if h < 5 else mo.KEEP)
    import shutil
    from src.ugl_net.llm_teacher.manifests import TEACHER_OUT
    if not all((TEACHER_OUT / "manifests" / ds / "pilot_E2_anchor_scores_PRIVATE.npz").exists() for ds in DATASETS_):
        s05(ctx)
    root = SMOKE_DIR / "stage06_mock"
    if root.exists():
        shutil.rmtree(root)
    out = paid_steps(ctx, lambda: mo.MockClient(decide=decide), mock=True)
    # synthetic cache -> E3 smoke training (proves the cache -> trainer join on teacher-shaped data)
    from src.ugl_net.distillation_trainer import DistillationRun
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for ds in DATASETS_:
        cp = root / "llm_teacher_openai" / "cache" / ds / "training_targets.npz"
        r = DistillationRun("E3", ds, 42, dev, smoke=True, rd=root / "E3_smoke" / ds, console=False, teacher_cache=cp)
        out[ds]["E3_smoke"] = r.execute()
        out[ds]["join"] = load_json(root / "E3_smoke" / ds / "distillation_manifest.json", {}).get("join_report")
    save_json(root / "MOCK_DRY_RUN_REPORT.json", {"note": "SYNTHETIC mock responses — not research data", **out})
    save_json(LOGS / "S06_S11_MOCK_DRY_RUN.json", {"note": "SYNTHETIC mock responses — not research data", **out})
    return "OK", "; ".join(f"{ds}: generated {out[ds]['generated']}, accepted {out[ds]['cache']['accepted']}, "
                           f"joined {out[ds]['join']['joined'] if out[ds]['join'] else None}, smoke {out[ds]['E3_smoke']}"
                           for ds in DATASETS_)


def s06_s11(ctx):
    if not ctx.get("allowed"):
        for st in ("S06", "S07", "S08", "S09", "S10", "S11"):
            update(steps={st: {"status": "BLOCKED", "detail": "no dataset authorised for paid execution (see S02)",
                               "time": now()}})
        return "BLOCKED", "no dataset authorised"
    from src.ugl_net.llm_teacher.openai_client import make_client
    out = paid_steps(ctx, lambda: make_client(tcfg()))
    ctx["cache_ready"] = [ds for ds, v in out.items() if v.get("cache", {}).get("accepted", 0) > 0]
    return "OK", "S06-S11 " + json.dumps({ds: v.get("acceptance") for ds, v in out.items()})


def cache_ready():
    from src.ugl_net.distillation_trainer import default_cache
    import numpy as np
    out = []
    for ds in DATASETS_:
        p = default_cache(ds)
        if p.exists():
            z = np.load(p)
            if not ("synthetic" in z.files and bool(z["synthetic"])):
                out.append(ds)
    return out


def s12_s16(ctx):
    ready = cache_ready()
    if not ready:
        for st in ("S12", "S14", "S15", "S16"):
            update(steps={st: {"status": "BLOCKED", "detail": "no validated teacher cache", "time": now()}})
        sm = {ds: bool(load_json(OUT / "smoke/stage07" / ds / "smoke_report.json", {}).get("SMOKE_OK")) for ds in DATASETS_}
        update(steps={"S13": {"status": "OK" if all(sm.values()) else "NOT_RUN",
                               "detail": f"GPU smoke with SYNTHETIC cache: {sm} (independent of the teacher cache)",
                               "time": now()}})
        return "BLOCKED", "no teacher cache"
    from src.ugl_net.common import load_cfg
    # S12 configuration check (matched protocol)
    ST["current"] = "S12"
    chk = {}
    for ds in ready:
        e2 = load_cfg("E2", ds, 42)
        for exp in ("E3", "E2_Smooth"):
            c = load_cfg(exp, ds, 42)
            chk[f"{exp}_{ds}"] = {"model_equal": c["model"] == e2["model"],
                                  "optimizer_equal": c["training"].get("optimizer") == e2["training"].get("optimizer"),
                                  "kd_weight": c["distillation"]["weight"],
                                  "epochs": [c["training"]["min_epochs"], c["training"]["absolute_max_epochs"]]}
    bad = [k for k, v in chk.items() if not (v["model_equal"] and v["optimizer_equal"] and v["kd_weight"] == 0.30
                                             and v["epochs"] == [50, 50])]
    if bad:
        raise RuntimeError(f"S12 configuration mismatch: {bad} {chk}")
    step_status("S12", "OK", f"E3 / E2-Smooth configs match E2 (model, optimizer), KD weight 0.30, 50 epochs: {ready}")
    # S13 GPU smoke (re-run per dataset if no SMOKE_OK report exists)
    ST["current"] = "S13"
    sm = {}
    for ds in ready:
        r = load_json(OUT / "smoke/stage07" / ds / "smoke_report.json", {})
        if not r.get("SMOKE_OK"):
            wait_gpu()
            subprocess.run([sys.executable, "-W", "ignore", "-m", "src.ugl_net.distillation_smoke", "--dataset", ds],
                           cwd=PROJECT_ROOT)
            r = load_json(OUT / "smoke/stage07" / ds / "smoke_report.json", {})
        sm[ds] = bool(r.get("SMOKE_OK"))
    if not all(sm.values()):
        raise RuntimeError(f"S13 smoke failed {sm}")
    step_status("S13", "OK", f"GPU smoke SMOKE_OK {sm}")
    # S14 matched training (seed-major so that partial results are paired)
    ST["current"] = "S14"
    for s_ in SEEDS:
        for ds in ready:
            for exp in ("E3", "E2_Smooth"):
                ST["detail"] = f"{exp} {ds} seed{s_}"
                if load_json(run_dir(exp, ds, s_) / "status.json", {}).get("status") == "COMPLETED":
                    continue
                wait_gpu()
                ST["detail"] = f"training {exp} {ds} seed{s_}"
                t0 = time.time()
                for attempt in range(3):
                    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "src.ugl_net.distillation_trainer",
                                        "--exp", exp, "--dataset", ds, "--seed", str(s_)], cwd=PROJECT_ROOT)
                    if r.returncode != 3:
                        break
                st = load_json(run_dir(exp, ds, s_) / "status.json", {})
                update(runs={f"{exp}_{ds}_seed{s_}": {**{k: st.get(k) for k in ("status", "epoch", "optimizer_updates",
                                                                              "best_val_mIoU", "best_epoch")},
                                                       "wall_s": round(time.time() - t0, 1), "returncode": r.returncode}})
                log(f"S14 {exp} {ds} seed{s_}: {st.get('status')} rc {r.returncode}")
    runs = status().get("runs", {})
    ok = sum(v.get("status") == "COMPLETED" for v in runs.values())
    step_status("S14", "OK" if ok == 6 * len(ready) else "PARTIAL", f"{ok}/{6 * len(ready)} runs COMPLETED")
    ST["current"] = "S15"
    from src.ugl_net import distillation_analysis as da
    da.main()
    step_status("S15", "OK", "validation evaluation (primary + calibrated points, E2 reproduction self-check)")
    ST["current"] = "S16"
    if hasattr(da, "analyses"):
        da.analyses()
    step_status("S16", "OK", "paired-seed, coverage and efficiency analyses")
    return "OK", f"trained / evaluated for {ready}"


def wait_gpu(max_wait_s=12 * 3600):
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                           text=True).stdout.split()
        if not q:
            return
        ST["detail"] = f"waiting for shared GPU ({len(q)} process(es))"
        time.sleep(120)
    raise TimeoutError("GPU busy for too long")


def s17(ctx):
    from src.ugl_net import stage06_07_report as rep
    L = ledger(tcfg())
    L.export_json(LOGS / "BUDGET_LEDGER.json")
    update(status=final_status(status()), budget=L.summary())   # provisional final status for the reports
    rep.main()
    r = subprocess.run([sys.executable, "scripts/build_ugl_net_notebooks.py", "--execute"], cwd=PROJECT_ROOT,
                       capture_output=True, text=True, timeout=3600)
    if r.returncode:
        raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
    return "OK", "reports + notebooks rc 0"


def s18(ctx):
    h = checkpoint_hashes()
    b = load_json(LOGS / "checkpoint_hashes_before.json", {})
    same = all(b.get(k) == v for k, v in h.items())
    save_json(LOGS / "checkpoint_hashes_after.json", h)
    if not same:
        raise RuntimeError("historical checkpoint hashes changed")
    return "OK", f"{len(h)}/{len(h)} historical checkpoint hashes unchanged"


FUNCS = {"S00": s00, "S01": s01, "S02": s02, "S03": s03, "S04": s04, "S05": s05}


def final_status(s):
    ds = s.get("datasets", {})
    if all(v.get("authorization", "").startswith("BLOCKED") for v in ds.values()):
        return "STAGE06_07_IMPLEMENTATION_COMPLETE_PERMISSION_BLOCKED"
    if all(v.get("pilot") in ("FAIL", "INCONCLUSIVE") for v in ds.values() if v.get("pilot")) and \
            any(v.get("pilot") for v in ds.values()):
        return "STAGE06_07_COMPLETED_TEACHER_REJECTED"
    if s.get("runs") and all(v.get("status") == "COMPLETED" for v in s["runs"].values()):
        return "STAGE06_07_COMPLETED_WITH_LIMITATIONS" if any(v.get("authorization", "").startswith("BLOCKED")
                                                              for v in ds.values()) else "STAGE06_07_COMPLETED"
    return "STAGE06_07_PARTIAL_COMPLETE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="*", default=None)
    ap.add_argument("--mock-dry-run", action="store_true")
    a = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    lockf = open(LOGS / ".controller.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another Stage 06/07 controller is running", flush=True)
        sys.exit(6)
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    ctx = {}
    update(status="STAGE06_07_IMPLEMENTATION_RUNNING", pid=os.getpid(), started=now())
    log(f"=== Stage 06/07 controller start (mock_dry_run={a.mock_dry_run}) ===")
    try:
        if a.mock_dry_run:
            for st in ("S02",):
                s02(ctx)
            ST["current"] = "MOCK"
            res, det = mock_dry_run(ctx)
            log(f"MOCK DRY RUN {res}: {det}")
            update(mock_dry_run={"status": res, "detail": det, "time": now()})
            return
        steps = a.steps or STEPS
        for st in steps:
            if st in ("S07", "S08", "S09", "S10", "S11", "S13", "S14", "S15", "S16"):
                continue  # executed inside the grouped steps below
            ST["current"], ST["detail"] = st, NAMES[st]
            log(f"{st} {NAMES[st]} ...")
            t0 = time.time()
            if st in FUNCS:
                res, det = FUNCS[st](ctx)
            elif st == "S06":
                if "allowed" not in ctx:
                    s02(ctx)
                res, det = s06_s11(ctx)
            elif st == "S12":
                res, det = s12_s16(ctx)
            elif st == "S17":
                res, det = s17(ctx)
            elif st == "S18":
                res, det = s18(ctx)
            if not (st in ("S06", "S12") and res == "OK"):    # grouped steps record their own statuses
                update(steps={st: {"status": res, "detail": det, "seconds": round(time.time() - t0, 1), "time": now()}})
            log(f"{st} {res}: {det}")
        s = status()
        fs = final_status(s)
        L = ledger(tcfg())
        update(status=fs, budget=L.summary(), finished=now())
        L.export_json(LOGS / "BUDGET_LEDGER.json")
        log(f"=== Stage 06/07 controller finished: {fs} ===")
    except Exception:
        tb = traceback.format_exc()
        log(f"FAILED in {ST['current']}: {tb[-3000:]}")
        update(status="STAGE06_07_PARTIAL_COMPLETE", error=tb[-3000:], failed_step=ST["current"])
        sys.exit(1)
    finally:
        stop.set()


if __name__ == "__main__":
    main()
