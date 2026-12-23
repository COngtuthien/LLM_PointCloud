"""Stage 07 Revised controller — LG-CPAR (Language-Guided Class-Pair-Aware Refinement).

python -m src.ugl_net.stage07_revised [--until S04]      (detached: scripts/run_ugl_net_stage07_revised.sh start)
S00-S20 (NAMES). Restart-safe: completed steps are skipped; paid batches resume from their persisted state (never
resubmitted); training resumes from last.pth; frozen artifacts are verified, never rewritten. If the Knowledge Bank
cannot be generated (blocked / budget), E3-CPAR and E4-Rule still run and E4-LG-CPAR is reported as blocked.
Logs: research_logs/ugl_net_stage07_revised/; private: outputs/ugl_net/{cpar_knowledge,stage07_revised,E3_CPAR,...};
aggregates: results/ugl_net_stage07_revised/.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback

import yaml

from src.ugl_net.common import (CFG_DIR, DATASETS_, NORM_DIR, OUT, PROJECT_ROOT, SEEDS, class_names, load_json,
                                run_dir, save_json, sha256_file)
from src.utils.common import now

R = PROJECT_ROOT / "results/ugl_net_stage07_revised"
LOGS = PROJECT_ROOT / "research_logs/ugl_net_stage07_revised"
KNOW = OUT / "cpar_knowledge"
S7 = OUT / "stage07_revised"
PROTO = R / "FROZEN_STAGE07_REVISED_PROTOCOL.json"
PREGEN = KNOW / "manifests" / "FROZEN_PREGENERATION.json"
BANKS_FROZEN = KNOW / "manifests" / "FROZEN_BANKS.json"
STEPS = [f"S{i:02d}" for i in range(21)]
NAMES = {"S00": "inspect previous research artifacts", "S01": "verify historical checkpoint and ledger integrity",
         "S02": "define interpretable feature groups", "S03": "implement deterministic rule prior",
         "S04": "freeze rule and neutral banks", "S05": "implement and test semantic generation",
         "S06": "verify API, terms and budget readiness", "S07": "generate GPT Knowledge Bank",
         "S08": "validate and review GPT Knowledge Bank", "S09": "freeze all prior banks",
         "S10": "verify matched CPAR architecture", "S11": "unit tests and GPU smoke tests",
         "S12": "freeze main experimental protocol", "S13": "train 18 primary experiments",
         "S14": "evaluate full-resolution validation", "S15": "matched scientific comparisons",
         "S16": "effective modulation and prior sensitivity", "S17": "computational efficiency",
         "S18": "reports, tables and figures", "S19": "update notebooks", "S20": "verify integrity and finalize"}
EXPS = ["E3_CPAR", "E4_Rule", "E4_LG_CPAR"]
RUNS = [(e, ds, s) for ds in DATASETS_ for s in SEEDS for e in EXPS]
LG_STEPS = ("S05", "S06", "S07", "S08", "S09")
ST = {"step": None, "detail": "", "dataset": None, "run": None}


# ============================================================================ logging / state
def log(msg):
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(LOGS / "MASTER_EXECUTION.log", "a") as f:
        f.write(line + "\n")


def status():
    return load_json(LOGS / "EXECUTION_STATUS.json", {"stage": "stage07_revised", "steps": {}})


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


def cfg():
    return yaml.safe_load(open(CFG_DIR / "stage07_revised.yaml"))


def cap():
    return float(cfg()["budget"]["stage_cap_usd"])


def clean_env(gpu=True):
    e = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "UGL_ALLOW_PAID_API")}
    e["UGL_OPENAI_KEY_FILE"] = "/nonexistent"
    if not gpu:
        e["CUDA_VISIBLE_DEVICES"] = ""
    return e


def diary(text):
    p = LOGS / "RESEARCH_DIARY.md"
    if not p.exists():
        p.write_text("# Stage 07 Revised — research diary (LG-CPAR)\n\n")
    with open(p, "a") as f:
        f.write(f"- **{now()}** {text}\n")


def git_commit(files, msg):
    g = S7 / "protocol_git"
    g.mkdir(parents=True, exist_ok=True)
    run = lambda *a: subprocess.run(["git", "-c", "user.name=UGL-Net Stage07R controller", "-c",  # noqa: E731
                                     "user.email=stage07r@localhost", *a], cwd=g, capture_output=True, text=True)
    if not (g / ".git").exists():
        run("init", "-q")
    for f in files:
        shutil.copy2(f, g / f.name)
        run("add", f.name)
    run("commit", "-q", "-m", msg)
    return run("rev-parse", "HEAD").stdout.strip()


def lg_available():
    st = status()["steps"]
    return all(st.get(k, {}).get("status") == "OK" for k in LG_STEPS)


def budget_summary():
    from src.ugl_net.cpar import semantic_generation as sg
    L = sg.ledger()
    s = L.summary()
    ent = {k: {x: e[x] for x in ("status", "kind", "mode", "n_requests", "reserved_usd", "actual_usd", "input_tokens",
                                 "output_tokens", "reasoning_tokens", "provider_ids")}
           for k, e in L.entries().items() if k.startswith(sg.PREFIX)}
    hist = sum(e["actual_usd"] for k, e in L.entries().items() if not k.startswith(sg.PREFIX) and e["status"] == "RECONCILED")
    out = {"historical_spend_usd": hist, "stage07r_spent_usd": sg.stage_spent(L),
           "stage07r_committed_usd": sg.stage_committed(L), "cumulative_spend_usd": s["reconciled_cost_usd"],
           "outstanding_reservations_usd": s["unresolved_reservations_usd"],
           "remaining_safe_application_budget_usd": s["remaining_safe_budget_usd"], "stage_cap_usd": cap(),
           "stage07r_entries": ent, "ledger": s, "time": now()}
    save_json(LOGS / "BUDGET_SUMMARY.json", out)
    return out


# ============================================================================ integrity
def integrity():
    from src.ugl_net.llm_teacher.manifests import TEACHER_OUT
    from src.ugl_net.cpar import semantic_generation as sg
    from src.ugl_net.stage06_07 import checkpoint_hashes
    h = {"checkpoints": checkpoint_hashes()}
    for ds in DATASETS_:
        h["checkpoints"][f"E2_CrossFit_{ds}_seed42"] = sha256_file(run_dir("E2_CrossFit", ds, 42) / "checkpoints/best.pth")
    files = {"frozen_teacher_config": TEACHER_OUT / "manifests/FROZEN_TEACHER_CONFIG.json",
             "stage06d_protocol": PROJECT_ROOT / "results/ugl_net_stage06d/FROZEN_STAGE06D_PROTOCOL.json",
             "stage05b_selected_protocol": PROJECT_ROOT / "results/ugl_net_stage05b/SELECTED_E2_PROTOCOL.json"}
    for ds in DATASETS_:
        files[f"pilot_records_{ds}"] = TEACHER_OUT / "pilot" / ds / "pilot_records_PRIVATE.jsonl"
        files[f"pilot_batch_output_{ds}"] = TEACHER_OUT / "pilot" / ds / "batches" / f"pilot_{ds}_output.jsonl"
        files[f"s06d_records_{ds}"] = OUT / "stage06d/responses" / ds / "primary_records_PRIVATE.jsonl"
        files[f"normalization_{ds}"] = NORM_DIR / f"{ds}.npz"
    for d in ("ugl_net_stage05", "ugl_net_stage05b", "ugl_net_stage06", "ugl_net_stage07", "ugl_net_stage06c",
              "ugl_net_stage06d"):
        for p in sorted((PROJECT_ROOT / "results" / d).glob("*.md")) + sorted((PROJECT_ROOT / "results" / d).glob("*.json")):
            files[f"report_{d}/{p.name}"] = p
    h["files"] = {k: sha256_file(v) for k, v in files.items() if v.exists()}
    h["missing_files"] = [k for k, v in files.items() if not v.exists()]
    L = sg.ledger()
    h["historical_ledger_entries"] = {k: [e["status"], round(e["actual_usd"], 9)] for k, e in L.entries().items()
                                      if not k.startswith(sg.PREFIX)}
    return h


# ============================================================================ steps
def s00(ctx):
    from src.ugl_net import context_features as cfm
    from src.ugl_net import feature_cache as fc
    need = {"ledger": OUT / "llm_teacher_openai/budget/ledger.jsonl",
            "stage06d_summary": PROJECT_ROOT / "results/ugl_net_stage06d/STAGE06D_SUMMARY.json",
            "stage05b_protocol": PROJECT_ROOT / "results/ugl_net_stage05b/SELECTED_E2_PROTOCOL.json"}
    hist = {}
    for ds in DATASETS_:
        for sp in ("train", "validation"):
            need[f"feature_cache_{ds}_{sp}"] = fc.cache_dir(ds, sp) / "manifest.json"
            need[f"context_cache_{ds}_{sp}"] = cfm.cache_dir(ds, sp) / "manifest.json"
        need[f"normalization_{ds}"] = NORM_DIR / f"{ds}.npz"
        for e in ("E1", "E2"):
            for s in SEEDS:
                need[f"{e}_{ds}_{s}"] = run_dir(e, ds, s) / "metrics.json"
                m = load_json(need[f"{e}_{ds}_{s}"])
                if m:
                    hist[f"{e}_{ds}_seed{s}"] = {"mIoU": m["primary"]["mIoU"], "OA": m["primary"]["OA"],
                                                 "epochs": m["epochs_trained"], "updates": m["optimizer_updates"],
                                                 "best_epoch": m["best_epoch"], "E0_mIoU": m["E0"]["mIoU"],
                                                 "E0_OA": m["E0"]["OA"]}
    miss = [k for k, p in need.items() if not p.exists()]
    info = {"missing": miss, "historical": hist, "stage06d_final_status": (load_json(need["stage06d_summary"]) or {}).get("final_status")}
    save_json(LOGS / "S00_inspection.json", info)
    if miss:
        return "FAILED", f"missing {miss}"
    e2 = {ds: [hist[f"E2_{ds}_seed{s}"] for s in SEEDS] for ds in DATASETS_}
    return "OK", "; ".join(f"{ds}: E2 mIoU mean {sum(r['mIoU'] for r in v) / 3:.4f}, epochs {[r['epochs'] for r in v]}"
                           for ds, v in e2.items())


def s01(ctx):
    p = LOGS / "S01_integrity_before.json"
    if not p.exists():
        save_json(p, integrity())
    h = load_json(p)
    if h["missing_files"]:
        log(f"integrity: files not present (recorded): {h['missing_files']}")
    return "OK", f"{len(h['checkpoints'])} checkpoints, {len(h['files'])} files, {len(h['historical_ledger_entries'])} historical ledger entries hashed"


def s02(ctx):
    from src.ugl_net import context_features as cfm
    from src.ugl_net.cpar import feature_groups as fgm
    from src.ugl_net.cpar.trainer import group_schema_path
    out = []
    for ds in DATASETS_:
        names = None
        for sp in ("train", "validation"):
            n = load_json(cfm.cache_dir(ds, sp) / "manifest.json")["feature_names"]
            if names is not None and n != names:
                raise RuntimeError(f"{ds}: train/validation context schemas differ")
            names = n
        sch = fgm.schema(ds, class_names(ds), names)
        cols = sorted(c for g in sch["groups"] for c in g["columns"]) + sch["unmodulated"]["columns"]
        if sorted(cols) != list(range(sch["n_columns"])) or len(cols) != len(set(cols)):
            raise RuntimeError(f"{ds}: feature groups do not partition the columns")
        p = group_schema_path(ds)
        old = load_json(p)
        if old and old["schema_sha256"] != sch["schema_sha256"]:
            raise RuntimeError(f"{ds}: frozen feature-group schema differs from the code")
        if not old:
            save_json(p, sch)
        out.append(f"{ds}: {sch['n_columns']} columns -> {sch['n_groups']} groups "
                   "(" + ", ".join(f"{g['id']}:{len(g['columns'])}" for g in sch["groups"]) + ") + "
                   f"{len(sch['unmodulated']['columns'])} unmodulated")
    return "OK", "; ".join(out)


def s03(ctx):
    from src.ugl_net.cpar import rule_bank
    from src.ugl_net.cpar.prior_bank import load_bank, save_bank
    from src.ugl_net.cpar.trainer import bank_path
    out = []
    for ds in DATASETS_:
        b = rule_bank.build(ds)
        p = bank_path("rule", ds)
        if p.exists():
            if load_bank(p)["content_sha256"] != b["content_sha256"]:
                raise RuntimeError(f"{ds}: frozen rule bank differs from the rule table")
        else:
            save_bank(b, p)
        nz = sum(any(abs(x) > 0 for x in e["prior"]) for e in b["entries"].values())
        out.append(f"{ds}: {b['n_pairs']} pairs, {nz} non-zero prior vectors, sha {b['content_sha256'][:12]}")
    return "OK", "; ".join(out)


def s04(ctx):
    from src.ugl_net.cpar.prior_bank import load_bank, neutral_bank, save_bank
    from src.ugl_net.cpar.trainer import bank_path, group_schema_path
    for ds in DATASETS_:
        p = bank_path("neutral", ds)
        if not p.exists():
            save_bank(neutral_bank(ds, class_names(ds)), p)
    comp = {f"feature_groups_{ds}": group_schema_path(ds) for ds in DATASETS_}
    comp.update({f"{k}_bank_{ds}": bank_path(k, ds) for k in ("neutral", "rule") for ds in DATASETS_})
    comp.update({"rule_prior_yaml": CFG_DIR / "rule_prior.yaml", "semantic_config": CFG_DIR / "semantic_knowledge_openai.yaml",
                 "semantic_prompts_py": PROJECT_ROOT / "src/ugl_net/cpar/semantic_prompts.py",
                 "semantic_schema_py": PROJECT_ROOT / "src/ugl_net/cpar/semantic_schema.py",
                 "semantic_generation_py": PROJECT_ROOT / "src/ugl_net/cpar/semantic_generation.py",
                 "prior_bank_py": PROJECT_ROOT / "src/ugl_net/cpar/prior_bank.py",
                 "rule_bank_py": PROJECT_ROOT / "src/ugl_net/cpar/rule_bank.py"})
    hashes = {k: sha256_file(v) for k, v in comp.items()}
    if PREGEN.exists():
        old = load_json(PREGEN)
        changed = [k for k in ("feature_groups_Toronto3D", "feature_groups_ParisLille3D", "rule_bank_Toronto3D",
                               "rule_bank_ParisLille3D", "neutral_bank_Toronto3D", "neutral_bank_ParisLille3D")
                   if old["sha256"].get(k) != hashes[k]]
        if changed:
            raise RuntimeError(f"frozen pre-generation artifacts changed: {changed}")
        return "OK", f"already frozen at {old['time']} (private commit {old.get('git_commit', '')[:12]})"
    rec = {"stage": "stage07_revised", "frozen_before": "any Stage 07 Revised API request", "time": now(),
           "sha256": hashes, "bank_content_sha256": {f"{k}_{ds}": load_bank(bank_path(k, ds))["content_sha256"]
                                                     for k in ("neutral", "rule") for ds in DATASETS_}}
    save_json(PREGEN, rec)
    rec["git_commit"] = git_commit([PREGEN] + [comp[k] for k in comp if k.startswith(("rule_bank", "neutral_bank",
                                                                                      "feature_groups"))],
                                   "Stage 07 Revised: feature groups, neutral and rule banks frozen before GPT generation")
    save_json(PREGEN, rec)
    (R / "frozen").mkdir(parents=True, exist_ok=True)
    for f in [PREGEN] + [comp[k] for k in comp if k.startswith(("rule_bank", "feature_groups"))]:
        shutil.copy2(f, R / "frozen" / f.name)
    diary("Feature-group schema, neutral and rule banks frozen (hashes in FROZEN_PREGENERATION.json) before any API request.")
    return "OK", f"pre-generation freeze written; private commit {rec['git_commit'][:12]}"


def s05(ctx):
    from src.ugl_net.cpar import semantic_generation as sg
    from src.ugl_net.cpar import semantic_prompts as sp
    from src.ugl_net.cpar.semantic_schema import parse_record
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "tests.ugl_net.run_tests", "--only",
                        "test_cpar_semantic_generation", "test_cpar_prior_bank", "test_teacher_budget",
                        "--report", str(LOGS / "S05_tests.json")], cwd=PROJECT_ROOT, capture_output=True, text=True,
                       env=clean_env(gpu=False), timeout=3600)
    log(r.stdout[-1200:])
    if r.returncode:
        return "FAILED", "semantic-generation tests failed: " + r.stdout[-400:]
    ok, why = sg.paid_gate(cap())
    if not ok:
        return "BLOCKED", f"paid execution not allowed: {why}"
    s = sg.scfg()
    client = sg.make_client()
    res = {}
    for spec in s["connectivity_test"]["pairs"]:
        ds, pair = spec.split(":")
        body = sg.request_body("gen", sp.gen_payload(ds, pair), s)
        out = sg.standard_request("s07r_conn_gen", body, sg.cid("conn_gen", ds, pair), client, cap())
        rec = parse_record((out.get("response") or None), out.get("error"), pair, "gen")
        res["generation"] = {k: rec.get(k) for k in ("status", "reason", "usage", "model", "qc")}
        if rec["status"] == "VALID" and s["connectivity_test"].get("also_review"):
            rb = sg.request_body("rev", sp.review_payload(ds, pair, rec["entry"]), s)
            o2 = sg.standard_request("s07r_conn_rev", rb, sg.cid("conn_rev", ds, pair), client, cap())
            rr = parse_record((o2.get("response") or None), o2.get("error"), pair, "rev")
            res["review"] = {k: rr.get(k) for k in ("status", "reason", "usage", "model")}
            res["review_verdict"] = (rr.get("entry") or {}).get("verdict")
    save_json(LOGS / "S05_connectivity.json", res)
    budget_summary()
    g = res.get("generation", {})
    if g.get("status") != "VALID":
        if g.get("status") == "INCOMPLETE":
            return "FAILED", f"connectivity generation incomplete at max_output_tokens: {g}"
        return "FAILED", f"connectivity generation not valid: {g.get('status')} {g.get('reason')}"
    u = g["usage"]
    diary(f"Connectivity test valid: generation {u['output_tokens']} output tokens ({u['reasoning_tokens']} reasoning); "
          f"review {res.get('review', {}).get('status')} verdict {res.get('review_verdict')}.")
    return "OK", (f"tests passed; connectivity gen VALID ({u['input_tokens']} in / {u['output_tokens']} out, "
                  f"{u['reasoning_tokens']} reasoning), review {res.get('review', {}).get('status')} "
                  f"({res.get('review_verdict')})")


def planned_worst_case():
    from src.ugl_net.cpar import semantic_generation as sg
    from src.ugl_net.cpar.prior_bank import all_pairs
    from src.ugl_net.llm_teacher.budget import worst_case_cost
    s, pr = sg.scfg(), sg.tcfg()["pricing"]
    pairs = {ds: all_pairs(class_names(ds)) for ds in DATASETS_}
    gen = sg.gen_rows(pairs)
    n = len(gen)
    egen = max(sg.est_tokens(b) for _, b in gen)
    w_gen = n * worst_case_cost(pr, "batch", egen, s["generation"]["max_output_tokens"])
    w_retry = n * worst_case_cost(pr, "batch", egen, s["retry"]["max_output_tokens"])
    erev = int(egen * 1.8)
    w_rev = n * worst_case_cost(pr, "batch", erev, s["review"]["max_output_tokens"])
    w_regen = n * worst_case_cost(pr, "batch", erev, s["retry"]["max_output_tokens"])
    return {"n_pairs": n, "input_tokens_est_gen": egen, "generation": w_gen, "retry_all_pairs": w_retry,
            "review": w_rev, "regeneration_all_pairs": w_regen, "total_worst_case": w_gen + w_retry + w_rev + w_regen}


def s06(ctx):
    from src.ugl_net.cpar import semantic_generation as sg
    from src.ugl_net.llm_teacher import openai_client as oc
    ok, why = sg.paid_gate(cap())
    b = budget_summary()
    wc = planned_worst_case()
    info = {"gate_ok": ok, "gate_reasons": why, "pricing_check": load_json(CFG_DIR / "stage07_revised_pricing_check.json"),
            "authorization": yaml.safe_load(open(CFG_DIR / "stage07_revised_authorization.yaml")),
            "credential_context": oc.credential_context(oc.load_authorization()), "budget": b, "planned_worst_case": wc,
            "stage_cap_usd": cap()}
    if ok:
        m = sg.make_client().models.retrieve(sg.scfg()["model"])        # free model-access check
        info["model_access"] = {"id": m.id}
    save_json(LOGS / "S06_readiness.json", info)
    if not ok:
        return "BLOCKED", f"paid execution not allowed: {why}"
    room = cap() - b["stage07r_committed_usd"]
    if wc["generation"] + wc["review"] > room:
        return "BLOCKED", f"generation + review worst case {wc['generation'] + wc['review']:.3f} > remaining stage cap {room:.3f}"
    return "OK", (f"gate OK; stage committed {b['stage07r_committed_usd']:.4f} USD; worst case gen {wc['generation']:.3f} + "
                  f"review {wc['review']:.3f} (+ retry/regen bounded per round by the cap) <= cap {cap():.2f}; "
                  f"ledger remaining safe {b['remaining_safe_application_budget_usd']:.4f} USD")


def s07(ctx):
    from src.ugl_net.cpar import semantic_generation as sg
    from src.ugl_net.cpar.prior_bank import all_pairs
    pairs = {ds: all_pairs(class_names(ds)) for ds in DATASETS_}
    client = sg.make_client()
    recs = sg.load_round("s07r_gen", "s07r_generation") or sg.run_round(
        "s07r_gen", "s07r_generation", sg.gen_rows(pairs), client, cap(), log=log, heartbeat_fn=heartbeat)
    budget_summary()
    cnt = {}
    for r in recs.values():
        cnt[r["status"]] = cnt.get(r["status"], 0) + 1
    save_json(LOGS / "KNOWLEDGE_BANK_STATUS.json", {"generation": {"requests": len(recs), "status_counts": cnt},
                                                     "time": now()})
    diary(f"Generation batch reconciled: {cnt}.")
    return "OK", f"generation batch: {len(recs)} records {cnt}"


def s08(ctx):
    from src.ugl_net.cpar import semantic_generation as sg
    s = sg.scfg()
    client = None
    gen = sg.load_round("s07r_gen", "s07r_generation")
    bad = {}
    for c, r in gen.items():
        if r["status"] != "VALID":
            _, ds, p = sg.parse_cid(c)
            bad.setdefault(ds, []).append(p)
    retry = {}
    if bad:
        retry = sg.load_round("s07r_retry", "s07r_retry")
        if retry is None:
            client = client or sg.make_client()
            retry = sg.run_round("s07r_retry", "s07r_retry", sg.gen_rows(bad, "retry", s["retry"]["max_output_tokens"]),
                                 client, cap(), log=log, heartbeat_fn=heartbeat)
    valid = {}
    for c, r in list(gen.items()) + list(retry.items()):
        if r["status"] == "VALID":
            _, ds, p = sg.parse_cid(c)
            valid[(ds, p)] = r["entry"]
    rev = sg.load_round("s07r_rev", "s07r_review")
    if rev is None and valid:
        client = client or sg.make_client()
        rev = sg.run_round("s07r_rev", "s07r_review", sg.rev_rows(valid), client, cap(), log=log, heartbeat_fn=heartbeat)
    rev = rev or {}
    major = {}
    for c, r in rev.items():
        _, ds, p = sg.parse_cid(c)
        if r["status"] == "VALID" and r["entry"]["verdict"] == "MAJOR_CONTRADICTION" and (ds, p) in valid:
            major[(ds, p)] = (valid[(ds, p)], r["entry"])
    regen = {}
    if major:
        regen = sg.load_round("s07r_regen", "s07r_regen")
        if regen is None:
            client = client or sg.make_client()
            try:
                regen = sg.run_round("s07r_regen", "s07r_regen", sg.regen_rows(major), client, cap(), log=log,
                                     heartbeat_fn=heartbeat)
            except sg.StageCapExceeded as e:
                log(f"regeneration not affordable within the stage cap: {e}; affected pairs fall back to neutral")
                regen = {}
    ratings, prov, stats = sg.resolve(gen, retry, rev, regen, s["resolution"]["incomplete_bank_threshold_fraction"])
    banks = sg.build_llm_banks(ratings, prov, stats)
    ctx["llm_banks"] = banks
    for ds, b in banks.items():
        from src.ugl_net.cpar.prior_bank import save_bank
        save_bank(b, KNOW / "llm" / f"{ds}_bank.candidate.json")
    qc = {"strong_modality_mentions": sum(bool(r.get("qc", {}).get("strong_rating_reason_mentions_unobservable_modality"))
                                          for r in list(gen.values()) + list(retry.values()) + list(regen.values())
                                          if r["status"] == "VALID"),
          "dataset_specific_wording": sum(bool(r.get("qc", {}).get("dataset_specific_wording"))
                                          for r in list(gen.values()) + list(retry.values()) + list(regen.values())
                                          if r["status"] == "VALID")}
    ks = load_json(LOGS / "KNOWLEDGE_BANK_STATUS.json", {})
    ks.update(retry={"requests": len(retry), "valid": sum(r["status"] == "VALID" for r in retry.values())},
              review={"requests": len(rev), "valid": sum(r["status"] == "VALID" for r in rev.values()),
                      "verdicts": {v: sum(r["status"] == "VALID" and r["entry"]["verdict"] == v for r in rev.values())
                                   for v in ("CONSISTENT", "MINOR_ISSUES", "MAJOR_CONTRADICTION")}},
              regeneration={"requests": len(regen), "valid": sum(r["status"] == "VALID" for r in regen.values())},
              resolution=stats, qc_flags=qc, time=now())
    save_json(LOGS / "KNOWLEDGE_BANK_STATUS.json", ks)
    budget_summary()
    diary(f"Knowledge Bank resolved: coverage {stats['total']['pairs'] - stats['total']['fallback']}/{stats['total']['pairs']} "
          f"non-fallback; incomplete={stats['total']['incomplete_bank']}.")
    return "OK", (f"retry {len(retry)}, review {len(rev)} ({ks['review']['verdicts']}), regen {len(regen)}; fallback "
                  f"{stats['total']['fallback']}/{stats['total']['pairs']} (incomplete bank: {stats['total']['incomplete_bank']})")


def s09(ctx):
    from src.ugl_net.cpar.prior_bank import load_bank, save_bank
    from src.ugl_net.cpar.trainer import bank_path
    if BANKS_FROZEN.exists():
        fr = load_json(BANKS_FROZEN)
        for k, h in fr["bank_file_sha256"].items():
            kind, ds = k.split("|")
            if sha256_file(bank_path(kind, ds)) != h:
                raise RuntimeError(f"frozen bank {k} changed on disk")
        return "OK", f"already frozen at {fr['time']}"
    for ds in DATASETS_:
        cand = KNOW / "llm" / f"{ds}_bank.candidate.json"
        b = load_bank(cand)
        save_bank(b, bank_path("llm", ds))
    rec = {"time": now(), "frozen_before": "any E4-LG-CPAR training and any Stage 07 Revised main training",
           "bank_file_sha256": {f"{k}|{ds}": sha256_file(bank_path(k, ds)) for k in ("neutral", "rule", "llm")
                                for ds in DATASETS_},
           "bank_content_sha256": {f"{k}|{ds}": load_bank(bank_path(k, ds))["content_sha256"]
                                   for k in ("neutral", "rule", "llm") for ds in DATASETS_},
           "pregeneration_record_sha256": sha256_file(PREGEN)}
    save_json(BANKS_FROZEN, rec)
    rec["git_commit"] = git_commit([BANKS_FROZEN] + [bank_path("llm", ds) for ds in DATASETS_],
                                   "Stage 07 Revised: GPT Knowledge Bank frozen")
    save_json(BANKS_FROZEN, rec)
    diary("All prior banks frozen (FROZEN_BANKS.json) before main training.")
    return "OK", "banks frozen: " + ", ".join(f"{k} {v[:10]}" for k, v in rec["bank_content_sha256"].items())


def s10(ctx):
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "src.ugl_net.cpar.verify", "--out",
                        str(LOGS / "S10_architecture.json")] + ([] if lg_available() else ["--no-llm"]),
                       cwd=PROJECT_ROOT, capture_output=True, text=True, env=clean_env(gpu=False), timeout=7200)
    log((r.stdout + r.stderr)[-1500:])
    v = load_json(LOGS / "S10_architecture.json")
    if r.returncode or not v or not v.get("passed"):
        return "FAILED", f"architecture verification failed: {(v or {}).get('failed')}"
    return "OK", (f"trainable params {v['trainable_parameters']} (E2 {v['e2_trainable_parameters']}, +{v['overhead']}); "
                  f"common init == historical E2 initial for all {v['n_checked']} variant/seed models; identity max |dz| "
                  f"{v['identity_max_abs_diff']:.2e} (tol {v['identity_tolerance']})")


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


def s11(ctx):
    mods = ["test_cpar_feature_groups", "test_cpar_prior_bank", "test_cpar_modulation", "test_cpar_model",
            "test_cpar_training", "test_cpar_semantic_generation"]
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "tests.ugl_net.run_tests", "--report",
                        str(LOGS / "FULL_TEST_SUITE.json")], cwd=PROJECT_ROOT, capture_output=True, text=True,
                       env=clean_env(gpu=False), timeout=3 * 3600)
    log(r.stdout[-2500:])
    full = load_json(LOGS / "FULL_TEST_SUITE.json", {})
    fails = [f"{x['module']}::{x['test']}" for x in full.get("results", []) if x["status"] == "FAILED"]
    new_fail = [f for f in fails if f.split("::")[0] in mods]
    if new_fail:
        return "FAILED", f"CPAR tests failed: {new_fail}"
    exps = EXPS if lg_available() else EXPS[:2]
    smoke = {}
    for ds in DATASETS_:
        for e in exps:
            wait_gpu()
            heartbeat(f"smoke {e} {ds}")
            rr = subprocess.run([sys.executable, "-W", "ignore", "-m", "src.ugl_net.cpar.trainer", "--exp", e,
                                 "--dataset", ds, "--seed", "42", "--smoke"], cwd=PROJECT_ROOT, capture_output=True,
                                text=True, env=clean_env(), timeout=3600)
            st = load_json(OUT / "_smoke" / e / ds / "seed42/status.json", {})
            smoke[f"{e}_{ds}"] = {"exit": rr.returncode, "status": st.get("status"), "epoch": st.get("epoch"),
                                  "peak_GB": st.get("gpu_peak_mem_GB")}
            if rr.returncode:
                save_json(LOGS / "S11_smoke.json", smoke)
                return "FAILED", f"smoke {e} {ds} failed: {(rr.stdout + rr.stderr)[-400:]}"
    # checkpoint save / resume test (smoke): stop after epoch 1, then resume to completion
    rd = OUT / "_smoke_resume" / "E3_CPAR" / "Toronto3D" / "seed42"
    if rd.exists():
        shutil.rmtree(rd)
    code = ("import sys; from src.ugl_net.cpar.trainer import CPARRun; from pathlib import Path; "
            f"r = CPARRun('E3_CPAR', 'Toronto3D', 42, 'cuda', smoke=True, rd=Path('{rd}'), console=False, "
            "stop_after_epoch=int(sys.argv[1])); print('RES', r.execute())")
    a = subprocess.run([sys.executable, "-W", "ignore", "-c", code, "1"], cwd=PROJECT_ROOT, capture_output=True,
                       text=True, env=clean_env())
    b = subprocess.run([sys.executable, "-W", "ignore", "-c", code, "99"], cwd=PROJECT_ROOT, capture_output=True,
                       text=True, env=clean_env())
    st = load_json(rd / "status.json", {})
    resume_ok = "RES INTERRUPTED_RESUMABLE" in a.stdout and "RES COMPLETED" in b.stdout and st.get("status") == "COMPLETED" \
        and "resumed from last.pth" in (rd / "training.log").read_text()
    smoke["resume_test"] = {"first": a.stdout.strip()[-80:], "second": b.stdout.strip()[-80:], "ok": resume_ok}
    save_json(LOGS / "S11_smoke.json", smoke)
    if not resume_ok:
        return "FAILED", f"resume test failed: {smoke['resume_test']} {a.stderr[-300:]} {b.stderr[-300:]}"
    pre = [f for f in fails if f.split("::")[0] not in mods]
    return "OK", (f"full suite {full.get('summary')} (pre-existing non-CPAR failures: {pre or 'none'}); smoke OK for "
                  f"{len(smoke) - 1} variant/dataset pairs; checkpoint resume OK")


def s12(ctx):
    from src.ugl_net.cpar.trainer import cpar_code_hash
    if PROTO.exists():
        h = sha256_file(PROTO)
        if h != status().get("protocol_sha256"):
            raise RuntimeError("frozen protocol changed on disk")
        return "OK", f"already frozen sha256 {h}"
    arch = load_json(LOGS / "S10_architecture.json")
    c = cfg()
    proto = {"stage": "stage07_revised", "method": "LG-CPAR", "frozen_at": now(),
             "frozen_before": "the first main (non-smoke) training run; no main outcome existed",
             "experiments": EXPS if lg_available() else EXPS[:2],
             "lg_status": "AVAILABLE" if lg_available() else "BLOCKED",
             "configs": {n: yaml.safe_load(open(CFG_DIR / f"{n}.yaml")) for n in
                         ["common", "E2"] + EXPS + ["stage07_revised", "semantic_knowledge_openai", "rule_prior"]},
             "config_sha256": {n: sha256_file(CFG_DIR / f"{n}.yaml") for n in
                               ["common", "E2"] + EXPS + ["stage07_revised", "semantic_knowledge_openai", "rule_prior"]},
             "pregeneration_record": load_json(PREGEN), "frozen_banks": load_json(BANKS_FROZEN),
             "knowledge_bank_status": load_json(LOGS / "KNOWLEDGE_BANK_STATUS.json"),
             "architecture_verification": arch, "cpar_code_hash": cpar_code_hash(),
             "code_sha256": {f: sha256_file(PROJECT_ROOT / f) for f in
                             ["src/ugl_net/cpar/" + x for x in ("feature_groups.py", "prior_bank.py", "rule_bank.py",
                                                                 "modulation.py", "model.py", "trainer.py", "analysis.py",
                                                                 "decision.py", "semantic_prompts.py", "semantic_schema.py",
                                                                 "semantic_generation.py")]
                             + ["src/ugl_net/trainer.py", "src/ugl_net/losses.py", "src/ugl_net/dataset.py",
                                "src/ugl_net/evaluation.py", "src/models/ugl_net.py", "src/ugl_net/stage07_revised.py"]},
             "seeds": SEEDS, "datasets": DATASETS_, "run_order": [list(r) for r in RUNS],
             "primary_metric": "full-resolution validation mIoU (raw-point weighted), gate 5 %, threshold 0.5",
             "checkpoint_selection": "best validation mIoU at the primary setting (historical E2 rule)",
             "secondary_operating_points": "Stage 05B calibrated points, identical for every method",
             "statistics": c["comparison"], "comparisons": {"A": "E3_CPAR - E2", "B": "E4_Rule - E3_CPAR",
                                                             "C": "E4_LG_CPAR - E3_CPAR", "D": "E4_LG_CPAR - E4_Rule"},
             "decision_rules": __import__("src.ugl_net.cpar.decision", fromlist=["RULES"]).RULES,
             "budget": c["budget"], "heldout": "never evaluated in Stage 07 Revised"}
    save_json(PROTO, proto)
    h = sha256_file(PROTO)
    rev = git_commit([PROTO], f"Stage 07 Revised frozen protocol sha256 {h}")
    save_json(R / "FROZEN_STAGE07_REVISED_PROTOCOL.sha256.json", {"sha256": h, "remote_private_git_commit": rev,
                                                                   "time": now()})
    update(protocol_sha256=h, protocol_git_commit=rev)
    diary(f"Main protocol frozen sha256 {h} (private commit {rev[:12]}) before the first main training run.")
    return "OK", f"FROZEN_STAGE07_REVISED_PROTOCOL.json sha256 {h}; private git commit {rev[:12]}"


def train_one(e, ds, s):
    key = f"{e}_{ds}_seed{s}"
    ST["dataset"], ST["run"] = ds, key
    rd = run_dir(e, ds, s)
    st = load_json(rd / "status.json", {})
    if st.get("status") == "COMPLETED" and (rd / "metrics.json").exists() and (rd / "checkpoints/best.pth").exists():
        return "COMPLETED", load_json(rd / "metrics.json")
    for attempt in range(3):
        wait_gpu()
        heartbeat(f"training {key} (attempt {attempt + 1})")
        registry(key, status="RUNNING", started=registry_get(key).get("started") or now(), dataset=ds, method=e, seed=s)
        with open(LOGS / f"train_{key}.log", "a") as f:
            r = subprocess.run([sys.executable, "-W", "ignore", "-m", "src.ugl_net.cpar.trainer", "--exp", e,
                                "--dataset", ds, "--seed", str(s)], cwd=PROJECT_ROOT, stdout=f, stderr=subprocess.STDOUT,
                               env=clean_env(), timeout=12 * 3600)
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
    cm = load_json(rd / "cpar_manifest.json", {})
    registry(key, status="COMPLETED", epochs=m["epochs_trained"], updates=m["optimizer_updates"], best_epoch=m["best_epoch"],
             val_mIoU=m["primary"]["mIoU"], val_OA=m["primary"]["OA"], stop_reason=m["stop_reason"],
             train_seconds=st.get("train_seconds"), peak_vram_GB=st.get("gpu_peak_mem_GB"),
             init_common_sha256=cm.get("initial_common_state_sha256"), init_modulator_sha256=cm.get("initial_modulator_state_sha256"),
             prior_bank_sha256=cm.get("bank_content_sha256"), best_checkpoint=str(rd / "checkpoints/best.pth"),
             final_checkpoint=str(rd / "checkpoints/last.pth"), best_ckpt_sha256=sha256_file(rd / "checkpoints/best.pth"),
             finished=now())
    return "COMPLETED", m


def registry_get(key):
    return load_json(LOGS / "EXPERIMENT_REGISTRY.json", {}).get(key, {})


def s13(ctx):
    if not PROTO.exists():
        raise RuntimeError("protocol not frozen")
    exps = load_json(PROTO)["experiments"]
    done, failed = 0, []
    for e, ds, s in RUNS:
        key = f"{e}_{ds}_seed{s}"
        if e not in exps:
            registry(key, status="BLOCKED", reason="GPT Knowledge Bank not available")
            continue
        res, m = train_one(e, ds, s)
        if res == "COMPLETED":
            done += 1
            log(f"{key}: COMPLETED {m['epochs_trained']} epochs / {m['optimizer_updates']} updates, best epoch "
                f"{m['best_epoch']}, val mIoU {m['primary']['mIoU']:.4f} OA {m['primary']['OA']:.4f}")
        else:
            failed.append(key)
        update(completed_runs=done)
    if failed:
        return "FAILED", f"{done} completed, failed {failed}"
    return "OK", f"{done}/{len(exps) * 6} primary runs completed"


def s14(ctx):
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "src.ugl_net.cpar.analysis"], cwd=PROJECT_ROOT,
                       capture_output=True, text=True, env=clean_env(), timeout=12 * 3600)
    log((r.stdout + r.stderr)[-3000:])
    a = load_json(S7 / "analysis/ANALYSIS.json")
    if r.returncode or not a:
        return "FAILED", "analysis failed"
    worst = max(v["recompute_abs_diff_mIoU"] for d in a["datasets"].values() for v in d["runs"].values())
    return "OK", f"validation evaluation of {sum(len(d['runs']) for d in a['datasets'].values())} models; max |recomputed - metrics.json| mIoU {worst:.2e}"


def s15(ctx):
    from src.ugl_net.cpar import decision
    d = decision.compute(load_json(S7 / "analysis/ANALYSIS.json"), cfg())
    save_json(R / "COMPARISONS.json", d)
    update(outcome=d["outcome"], selected_method=d["selected_method"])
    diary(f"Matched comparisons computed: outcome {d['outcome']} ({d['outcome_label']}); selected {d['selected_method']}.")
    return "OK", f"outcome {d['outcome']} ({d['outcome_label']}); selected {d['selected_method']}"


def s16(ctx):
    from src.ugl_net.cpar import decision
    s = decision.prior_agreement()
    save_json(R / "PRIOR_AGREEMENT.json", s)
    return "OK", "; ".join(f"{ds}: Spearman rule/GPT mean {v['mean_spearman']}, identical vectors {v['identical']}"
                           for ds, v in s["per_dataset"].items())


def s17(ctx):
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "src.ugl_net.cpar.offline_check"], cwd=PROJECT_ROOT,
                       capture_output=True, text=True, env={**clean_env(), "HTTPS_PROXY": "http://127.0.0.1:9",
                                                             "HTTP_PROXY": "http://127.0.0.1:9", "NO_PROXY": ""},
                       timeout=3600)
    log((r.stdout + r.stderr)[-1500:])
    o = load_json(LOGS / "OFFLINE_INFERENCE_CHECK.json")
    if r.returncode or not o or not o["passed"]:
        return "FAILED", f"offline inference check failed: {o}"
    e = subprocess.run([sys.executable, "-W", "ignore", "-c", "from src.ugl_net.cpar.analysis import efficiency, cfg;"
                        "from src.ugl_net.common import save_json, OUT;"
                        "save_json(OUT / 'stage07_revised/analysis/EFFICIENCY.json', efficiency('cuda', cfg()['efficiency']))"],
                       cwd=PROJECT_ROOT, capture_output=True, text=True, env=clean_env(), timeout=7200)
    log((e.stdout + e.stderr)[-1500:])
    if e.returncode:
        return "FAILED", "efficiency measurement failed"
    return "OK", f"offline inference OK (no openai import, no key, network blocked); efficiency measured"


def s18(ctx):
    from src.ugl_net.cpar import report
    report.main()
    return "OK", "reports, tables and figures written"


def s19(ctx):
    arch = PROJECT_ROOT / "notebooks/archive"
    arch.mkdir(parents=True, exist_ok=True)
    for n in ("03_UGLNet_Training.ipynb", "04_UGLNet_Results.ipynb"):
        dst = arch / n.replace(".ipynb", "_pre_stage07_revised.ipynb")
        if not dst.exists() and (PROJECT_ROOT / "notebooks" / n).exists():
            shutil.copy2(PROJECT_ROOT / "notebooks" / n, dst)
    r = subprocess.run([sys.executable, "scripts/build_ugl_net_notebooks.py", "--only", "03_UGLNet_Training.ipynb",
                        "04_UGLNet_Results.ipynb", "--execute"], cwd=PROJECT_ROOT, capture_output=True, text=True,
                       env=clean_env(gpu=False), timeout=3600)
    if r.returncode:
        return "FAILED", "notebooks: " + (r.stdout + r.stderr)[-500:]
    return "OK", "notebooks 03/04 rebuilt and executed (no API, no training)"


def final_status():
    s = status()
    st = s.get("steps", {})
    if any(st.get(k, {}).get("status") == "FAILED" for k in ("S13", "S14", "S15")):
        return "STAGE07_REVISED_PARTIAL_COMPLETE"
    d = load_json(R / "COMPARISONS.json")
    if d is None:
        return "STAGE07_REVISED_PARTIAL_COMPLETE"
    if not lg_available():
        return "STAGE07_REVISED_COMPLETED_WITH_LIMITATIONS"
    return {"A": "STAGE07_REVISED_COMPLETED_LG_SUPPORTED", "B": "STAGE07_REVISED_COMPLETED_MIXED_RESULTS",
            "C": "STAGE07_REVISED_COMPLETED_NO_LLM_ADVANTAGE", "D": "STAGE07_REVISED_COMPLETED_NO_LLM_ADVANTAGE",
            "E": "STAGE07_REVISED_COMPLETED_NO_IMPROVEMENT"}[d["outcome"]]


def s20(ctx):
    before = load_json(LOGS / "S01_integrity_before.json")
    after = integrity()
    save_json(LOGS / "S20_integrity_after.json", after)
    ck = {k: before["checkpoints"][k] == after["checkpoints"].get(k) for k in before["checkpoints"]}
    fl = {k: before["files"][k] == after["files"].get(k) for k in before["files"]}
    hl = before["historical_ledger_entries"] == after["historical_ledger_entries"]
    reg = load_json(LOGS / "EXPERIMENT_REGISTRY.json", {})
    new_ok = all(sha256_file(v["best_checkpoint"]) == v["best_ckpt_sha256"] for v in reg.values()
                 if v.get("status") == "COMPLETED")
    ok = all(ck.values()) and all(fl.values()) and hl and new_ok
    fs = final_status()
    update(final_status=fs, integrity_ok=ok)
    save_json(LOGS / "S20_integrity_comparison.json", {"historical_checkpoints_unchanged": all(ck.values()),
                                                       "historical_files_unchanged": all(fl.values()),
                                                       "changed": [k for k, v in {**ck, **fl}.items() if not v],
                                                       "historical_ledger_preserved": hl,
                                                       "new_checkpoints_match_registry": new_ok, "final_status": fs})
    res = ("OK" if ok else "FAILED"), f"integrity {'OK' if ok else 'CHANGED'}; final status {fs}"
    pre_shutdown(fs, ok, s20_row=res)
    return res


def pre_shutdown(fs, ok, s20_row=None):
    b = budget_summary()
    s = status()
    lines = ["# Stage 07 Revised — pre-shutdown report", "", f"Generated {now()}. Final status: **{fs}**. Integrity: "
             f"{'unchanged' if ok else 'CHANGED (see S20_integrity_comparison.json)'}.", "", "| Step | Status | Detail |",
             "|---|---|---|"]
    for k in STEPS:
        v = s["steps"].get(k, {})
        if k == "S20" and s20_row:  # the step record is only written after s20() returns
            v = {"status": s20_row[0], "detail": s20_row[1]}
        lines.append(f"| {k} {NAMES[k]} | {v.get('status', 'NOT RUN')} | {str(v.get('detail', ''))[:300].replace('|', '/')} |")
    lines += ["", f"Stage 07 Revised spend {b['stage07r_spent_usd']:.4f} USD; cumulative {b['cumulative_spend_usd']:.4f} USD; "
              f"outstanding reservations {b['outstanding_reservations_usd']:.4f} USD; remaining safe application budget "
              f"{b['remaining_safe_application_budget_usd']:.4f} USD.", "",
              "No process is left running by the controller. Knowledge Bank responses, checkpoints and sample-level "
              "arrays stay private on the remote HDD."]
    (LOGS / "PRE_SHUTDOWN_REPORT.md").write_text("\n".join(lines) + "\n")


FUNCS = {f"S{i:02d}": f for i, f in enumerate([s00, s01, s02, s03, s04, s05, s06, s07, s08, s09, s10, s11, s12, s13,
                                               s14, s15, s16, s17, s18, s19, s20])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default=None, help="stop after this step (e.g. S04)")
    a = ap.parse_args()
    for d in (LOGS, R, KNOW / "manifests", S7 / "analysis"):
        d.mkdir(parents=True, exist_ok=True)
    lf = open(LOGS / ".controller.lock", "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another Stage 07 Revised controller is running", flush=True)
        return 6
    stop = threading.Event()
    threading.Thread(target=_hb_loop, args=(stop,), daemon=True).start()
    log(f"=== Stage 07 Revised controller start (pid {os.getpid()}, until {a.until}) ===")
    update(controller_pid=os.getpid(), started=status().get("started") or now(),
           tmux_session=os.environ.get("TMUX_SESSION_NAME"))
    ctx, lg_halt = {}, None
    for k in LG_STEPS:      # a BLOCKED Knowledge-Bank step stays blocked across restarts (never re-run automatically)
        v = status()["steps"].get(k, {})
        if v.get("status") == "BLOCKED":
            lg_halt = f"{k} BLOCKED: {str(v.get('detail'))[:200]}"
            break
    try:
        for k in STEPS:
            prev = status()["steps"].get(k, {}).get("status")
            if (prev in ("OK", "SKIPPED") or (prev == "SKIPPED_WITH_REASON" and lg_halt)) and k != "S20":
                if a.until and k == a.until:
                    break
                continue
            if k in LG_STEPS and prev == "BLOCKED":
                continue        # a blocked LG step is re-evaluated only by an explicit operator decision
            if lg_halt and k in LG_STEPS and prev != "SKIPPED_WITH_REASON":
                step_set(k, "SKIPPED_WITH_REASON", f"not run: {lg_halt}")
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
            if k in LG_STEPS and res in ("FAILED", "BLOCKED"):
                lg_halt = f"{k} {res}: {det[:200]}"
                diary(f"GPT Knowledge Bank path halted at {k}: {det[:300]}. E3-CPAR and E4-Rule continue.")
                continue
            if res == "FAILED" and k not in ("S16", "S17", "S18", "S19"):
                log("stopping: a required step failed (restart the controller after fixing)")
                update(final_status="STAGE07_REVISED_PARTIAL_COMPLETE")
                return 1
            if a.until and k == a.until:
                log(f"stopping after {k} as requested (--until)")
                break
        else:
            log(f"=== Stage 07 Revised controller finished: {status().get('final_status')} ===")
        return 0
    finally:
        stop.set()
        heartbeat("controller exited")


if __name__ == "__main__":
    sys.exit(main())
