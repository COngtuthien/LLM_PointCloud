"""Stage 06D controller — final spatially disjoint teacher pilot (REFINEMENT-HEAD-OUT-OF-SAMPLE evaluation).

python -m src.ugl_net.stage06d           (detached: scripts/run_ugl_net_stage06d.sh start)
S00-S18 (see NAMES). Restart-safe: completed steps are skipped, training resumes from last.pth, paid batches resume
from their persisted BatchRun state (never resubmitted), the frozen protocol is never rewritten.
The GPU is used only by the two training subprocesses (S06/S07); waiting for Batch results holds no GPU.
Logs: research_logs/ugl_net_stage06d/; private: outputs/ugl_net/stage06d/; aggregates: results/ugl_net_stage06d/.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback

import numpy as np
import yaml

from src.ugl_net.common import DATASETS_, OUT, PROJECT_ROOT, load_json, run_dir, save_json, sha256_file
from src.ugl_net.common import NORM_DIR
from src.utils.common import now

CFG = PROJECT_ROOT / "configs/ugl_net/stage06d.yaml"
AUTH06D = PROJECT_ROOT / "configs/ugl_net/stage06d_authorization.yaml"
PRICE_CHECK = PROJECT_ROOT / "configs/ugl_net/stage06d_pricing_check.json"
R = PROJECT_ROOT / "results/ugl_net_stage06d"
D06 = OUT / "stage06d"
LOGS = PROJECT_ROOT / "research_logs/ugl_net_stage06d"
PROTO = R / "FROZEN_STAGE06D_PROTOCOL.json"
STEPS = [f"S{i:02d}" for i in range(19)]
NAMES = {"S00": "inspect existing artifacts", "S01": "verify historical integrity",
         "S02": "reconcile Stage 06C metric discrepancies", "S03": "construct spatial partition",
         "S04": "construct pilot manifests", "S05": "label-isolated training tests + smoke",
         "S06": "train Toronto E2-CrossFit", "S07": "train Paris E2-CrossFit", "S08": "verify model quality",
         "S09": "audit pilot-label isolation", "S10": "freeze final pilot protocol", "S11": "API and budget readiness",
         "S12": "primary GPT pilot", "S13": "reconcile responses and costs", "S14": "frozen acceptance criteria",
         "S15": "secondary yield assessment (if justified)", "S16": "analysis and recommendation",
         "S17": "reports and notebooks", "S18": "integrity and finalize"}
PREFIX = "s06d_"
ST = {"step": None, "detail": "", "dataset": None, "run": None}
CODE_FILES = ["src/ugl_net/spatial_pilot_partition.py", "src/ugl_net/crossfit_trainer.py",
              "src/ugl_net/crossfit_pilot_evaluation.py", "src/ugl_net/stage06d_analysis.py", "src/ugl_net/stage06d.py",
              "configs/ugl_net/E2_CrossFit.yaml", "configs/ugl_net/stage06d.yaml"]


# ============================================================================ logging / state
def log(msg):
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(LOGS / "MASTER_EXECUTION.log", "a") as f:
        f.write(line + "\n")


def status():
    return load_json(LOGS / "EXECUTION_STATUS.json", {"stage": "stage06d", "steps": {}})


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
    return yaml.safe_load(open(CFG))


def tcfg():
    return yaml.safe_load(open(PROJECT_ROOT / "configs/ugl_net/teacher_openai.yaml"))


def ledger():
    from src.ugl_net.stage06_07 import ledger as l67
    return l67(tcfg())


def clean_env(gpu=True):
    e = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "UGL_ALLOW_PAID_API")}
    e["UGL_OPENAI_KEY_FILE"] = "/nonexistent"
    if not gpu:
        e["CUDA_VISIBLE_DEVICES"] = ""
    return e


# ============================================================================ budget helpers (tested)
def stage_committed(L, prefix=PREFIX):
    """Stage 06D money committed: reconciled cost + outstanding reservations of all s06d_ entries."""
    out = 0.0
    for k, e in L.entries().items():
        if k.startswith(prefix) and e["status"] != "RELEASED":
            out += e["actual_usd"] if e["status"] == "RECONCILED" else e["reserved_usd"]
    return out


def stage_spent(L, prefix=PREFIX):
    return sum(e["actual_usd"] for k, e in L.entries().items() if k.startswith(prefix) and e["status"] == "RECONCILED")


def batch_worst_case(tc, ds, pays):
    from src.ugl_net.llm_teacher.batch_controller import build_lines
    from src.ugl_net.llm_teacher.budget import worst_case_cost
    from src.ugl_net.llm_teacher.payload import TAXONOMY, payload_hash
    lines, est = build_lines(tc, [(p["sample_id"], TAXONOMY[ds], p, payload_hash(p)) for p in pays])
    return len(lines) * worst_case_cost(tc["pricing"], "batch", est, tc["max_output_tokens"])


class StageCapExceeded(RuntimeError):
    pass


def paid_batch(c, ds, key, kind, pays, client, phase_dir, cap, heartbeat_fn=None):
    """Stage-capped wrapper around the existing pipeline: refuse a NEW reservation that would push Stage 06D money
    (reconciled + outstanding) above `cap`; an entry already in the ledger is resumed, never re-reserved."""
    from src.ugl_net.llm_teacher import pipeline as pl
    if key not in c.ledger.entries():
        wc = batch_worst_case(pl.frozen_cfg(c), ds, pays)
        com = stage_committed(c.ledger)
        if com + wc > cap + 1e-12:
            raise StageCapExceeded(f"{key}: worst case {wc:.4f} + committed {com:.4f} > stage cap {cap:.2f} USD")
    br = pl.submit_batch(c, ds, key, kind, pays, client, phase_dir)
    return pl.finish_batches(c, [br], client, heartbeat_fn)[key]


# ============================================================================ integrity
def integrity():
    from src.ugl_net.llm_teacher.manifests import TEACHER_OUT
    from src.ugl_net.stage06_07 import checkpoint_hashes
    h = {"checkpoints": checkpoint_hashes()}
    files = {"frozen_teacher_config": TEACHER_OUT / "manifests/FROZEN_TEACHER_CONFIG.json",
             "stage06c_population": OUT / "stage06c/population_PRIVATE.csv"}
    for ds in DATASETS_:
        files[f"pilot_records_{ds}"] = TEACHER_OUT / "pilot" / ds / "pilot_records_PRIVATE.jsonl"
        files[f"pilot_evaluation_{ds}"] = TEACHER_OUT / "pilot" / ds / "pilot_evaluation.json"
        files[f"pilot_batch_output_{ds}"] = TEACHER_OUT / "pilot" / ds / "batches" / f"pilot_{ds}_output.jsonl"
        files[f"prompt_dev_state_{ds}"] = TEACHER_OUT / "prompt_development" / ds / "state.json"
        files[f"dataset_statistics_{ds}"] = PROJECT_ROOT / "datasets/processed" / ds / "dataset_statistics.json"
        files[f"normalization_{ds}"] = NORM_DIR / f"{ds}.npz"
    for d in ("ugl_net_stage06", "ugl_net_stage07", "ugl_net_stage06c"):
        for p in sorted((PROJECT_ROOT / "results" / d).glob("*.md")) + sorted((PROJECT_ROOT / "results" / d).glob("*.json")):
            files[f"report_{d}/{p.name}"] = p
    h["files"] = {k: sha256_file(v) for k, v in files.items() if v.exists()}
    L = ledger()
    h["historical_ledger_entries"] = {k: [e["status"], round(e["actual_usd"], 9)] for k, e in L.entries().items()
                                      if not k.startswith(PREFIX)}
    return h


# ============================================================================ steps
def s00(ctx):
    from src.ugl_net.llm_teacher.manifests import TEACHER_OUT
    need = {"stage06c_summary": PROJECT_ROOT / "results/ugl_net_stage06c/STAGE06C_SUMMARY.json",
            "stage06c_population": OUT / "stage06c/population_PRIVATE.csv",
            "frozen_teacher_config": TEACHER_OUT / "manifests/FROZEN_TEACHER_CONFIG.json",
            "ledger": TEACHER_OUT / "budget/ledger.jsonl"}
    for ds in DATASETS_:
        need[f"E2_seed42_{ds}"] = run_dir("E2", ds, 42) / "metrics.json"
        need[f"stage06_pilot_eval_{ds}"] = TEACHER_OUT / "pilot" / ds / "pilot_evaluation.json"
    miss = [k for k, p in need.items() if not p.exists()]
    fr = load_json(need["frozen_teacher_config"])
    info = {"missing": miss, "frozen_teacher": {k: fr.get(k) for k in ("model", "prompt_version", "schema_version",
                                                                         "reasoning_effort", "max_output_tokens", "sha256")},
            "historical_E2_seed42": {ds: {k: load_json(run_dir("E2", ds, 42) / "metrics.json")[k]
                                          for k in ("epochs_trained", "optimizer_updates", "best_epoch")} for ds in DATASETS_}}
    save_json(LOGS / "S00_inspection.json", info)
    return ("FAILED", f"missing {miss}") if miss else ("OK", "artifacts present; frozen teacher " + str(fr.get("model")))


def s01(ctx):
    p = LOGS / "S01_integrity_before.json"
    if not p.exists():
        save_json(p, integrity())
    h = load_json(p)
    return "OK", f"{len(h['checkpoints'])} checkpoints, {len(h['files'])} files, {len(h['historical_ledger_entries'])} ledger entries hashed"


def s02(ctx):
    from src.ugl_net.stage06d_analysis import reconcile
    r = reconcile()
    save_json(R / "reconciliation.json", r)
    o = r["per_dataset"]
    return "OK", "; ".join(f"{ds}: GPT {100 * v['gpt_acc_answered_gt_in_top2']:.1f} % (GT in Top-2, n={v['answered_gt_in_top2_n']}) vs "
                           f"{100 * v['gpt_acc_answered_all']:.1f} % (all answered, n={v['answered_n']}); raw gap "
                           f"{v['raw_gap_pp']:.1f} pp vs DiD {v['inflation_did_pp']:.1f} pp" for ds, v in o.items()) + \
        f"; errata required: {r['errata_required']}"


def s03(ctx):
    from src.ugl_net import spatial_pilot_partition as sp
    out = []
    for ds in DATASETS_:
        ps = sp.part_dir(ds) / "partition_summary.json"
        if ps.exists() and sha256_file(sp.part_dir(ds) / "partition_PRIVATE.npz") == load_json(ps)["partition_sha256"]:
            s = load_json(ps)
        else:
            if PROTO.exists():
                raise RuntimeError("partition missing/changed after the protocol was frozen")
            s = sp.build(ds, cfg(), log=log)
        out.append(f"{ds}: {s['pilot_tiles']} tiles / {s['pilot_blocks']} pilot blocks, CrossFit pool "
                   f"{s['crossfit_pool_voxels']} ({100 * s['crossfit_pool_share_of_original']:.1f} %)")
    return "OK", "; ".join(out)


def s04(ctx):
    from src.ugl_net import spatial_pilot_partition as sp
    out = []
    for ds in DATASETS_:
        ms = sp.D06 / "manifests" / ds / "manifest_summary.json"
        if not ms.exists():
            if PROTO.exists():
                raise RuntimeError("manifest missing after the protocol was frozen")
            sp.build_manifests(ds, cfg(), log=log)
        s = load_json(ms)
        if sha256_file(sp.D06 / "manifests" / ds / "manifest_PRIVATE.jsonl") != s["manifest_sha256"]:
            raise RuntimeError(f"{ds}: manifest changed on disk")
        out.append(f"{ds}: {s['primary']} primary ({s['primary_blocks']} blocks, {s['primary_pairs']} pairs) / {s['secondary']} secondary")
    return "OK", "; ".join(out)


def s05(ctx):
    r = subprocess.run([sys.executable, "-m", "tests.ugl_net.run_tests", "--only", "test_spatial_pilot_partition",
                        "test_crossfit_label_isolation", "test_stage06d_acceptance", "--report",
                        str(LOGS / "S05_tests.json")], cwd=PROJECT_ROOT, capture_output=True, text=True,
                       env=clean_env(gpu=False), timeout=3600)
    log(r.stdout[-1500:])
    if r.returncode:
        return "FAILED", "Stage 06D tests failed: " + r.stdout[-400:]
    for ds in DATASETS_:
        wait_gpu()
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "src.ugl_net.crossfit_trainer", "--dataset", ds, "--smoke"],
                           cwd=PROJECT_ROOT, capture_output=True, text=True, env=clean_env(), timeout=3600)
        if r.returncode:
            return "FAILED", f"smoke {ds} failed: {r.stdout[-300:]} {r.stderr[-300:]}"
        au = load_json(OUT / "_smoke/E2_CrossFit" / ds / "seed42/crossfit_isolation_audit.json")
        if au["pool_in_pilot"] or au["pool_in_buffer"]:
            return "FAILED", f"smoke {ds}: forbidden voxels in pool {au}"
    return "OK", "tests passed; smoke OK on both datasets (0 pilot / buffer voxels in the training pool)"


def wait_gpu(max_wait_s=24 * 3600, other_mem_mb=1024):
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.strip().splitlines()
        busy = [x for x in q if x.strip() and float(x.split(",")[1]) > other_mem_mb]
        if not busy:
            return
        heartbeat(f"waiting for shared GPU ({len(busy)} other process(es)); not killing anything")
        time.sleep(120)
    raise TimeoutError("GPU busy for too long")


def train(ds):
    ST["dataset"], ST["run"] = ds, f"E2_CrossFit_{ds}_seed42"
    rd = run_dir("E2_CrossFit", ds, 42)
    st = load_json(rd / "status.json", {})
    if st.get("status") == "COMPLETED" and (rd / "metrics.json").exists() and (rd / "checkpoints/final_budget.pth").exists():
        return "OK", f"{ds}: already complete"
    if PROTO.exists():
        raise RuntimeError("training requested after the protocol was frozen")
    wait_gpu()
    heartbeat(f"training E2-CrossFit {ds}")
    registry(f"E2_CrossFit_{ds}_seed42", status="RUNNING", started=now())
    with open(LOGS / f"train_{ds}.log", "a") as f:
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "src.ugl_net.crossfit_trainer", "--dataset", ds],
                           cwd=PROJECT_ROOT, stdout=f, stderr=subprocess.STDOUT, env=clean_env(), timeout=6 * 3600)
    m = load_json(rd / "metrics.json")
    if r.returncode or m is None:
        registry(f"E2_CrossFit_{ds}_seed42", status="FAILED", exit_code=r.returncode)
        return "FAILED", f"{ds}: trainer exit {r.returncode}"
    registry(f"E2_CrossFit_{ds}_seed42", status="COMPLETED", epochs=m["epochs_trained"], updates=m["optimizer_updates"],
             best_epoch=m["best_epoch"], val_mIoU=m["primary"]["mIoU"], finished=now())
    return "OK", f"{ds}: {m['epochs_trained']} epochs, {m['optimizer_updates']} updates, best epoch {m['best_epoch']}, " \
                 f"val mIoU {m['primary']['mIoU']:.4f}"


def s06(ctx):
    return train("Toronto3D")


def s07(ctx):
    return train("ParisLille3D")


def s08(ctx):
    from src.ugl_net.stage06d_analysis import quality
    q = {ds: quality(ds, cfg()) for ds in DATASETS_}
    save_json(LOGS / "CROSSFIT_QUALITY.json", q)
    for ds, v in q.items():
        registry(f"E2_CrossFit_{ds}_seed42", quality_passed=v["passed"], quality_checks=v["checks"])
    ctx["comparator_ok"] = {ds: v["passed"] for ds, v in q.items()}
    return "OK", "; ".join(f"{ds}: {'PASS' if v['passed'] else 'FAIL'} (CrossFit {v['crossfit_mIoU']:.4f} vs hist "
                           f"{v['historical_mIoU']:.4f}, drop {v['drop_pp']:.2f} pp; failed: "
                           f"{[k for k, x in v['checks'].items() if not x]})" for ds, v in q.items())


def s09(ctx):
    from src.ugl_net.stage06d_analysis import leakage
    a = {ds: leakage(ds, cfg()) for ds in DATASETS_}
    ok = all(v["passed"] for v in a.values())
    save_json(LOGS / "LEAKAGE_AUDIT.json", {"passed": ok, "audited": now(), "per_dataset": a})
    shutil.copy2(LOGS / "LEAKAGE_AUDIT.json", R / "LEAKAGE_AUDIT.json")
    update(leakage_audit="PASSED" if ok else "FAILED")
    if not ok:
        return "BLOCKED", "leakage audit failed: " + json.dumps({ds: v["violations"] for ds, v in a.items()})
    return "OK", "; ".join(f"{ds}: 0 violations, {v['sampler_replay']['draws']:,} sampler draws replayed, "
                           f"min distance primary->supervised {v['min_linf_distance_primary_to_supervised_m']:.2f} m"
                           for ds, v in a.items())


def _proto_components():
    from src.ugl_net import spatial_pilot_partition as sp
    from src.ugl_net.llm_teacher.manifests import TEACHER_OUT
    comp = {"config_sha256": sha256_file(CFG), "code_sha256": {f: sha256_file(PROJECT_ROOT / f) for f in CODE_FILES},
            "frozen_teacher_config_sha256": sha256_file(TEACHER_OUT / "manifests/FROZEN_TEACHER_CONFIG.json")}
    for ds in DATASETS_:
        md = sp.D06 / "manifests" / ds
        rows = [json.loads(x) for x in open(md / "manifest_PRIVATE.jsonl")]
        ck = run_dir("E2_CrossFit", ds, 42) / "checkpoints"
        comp[ds] = {"partition_sha256": sha256_file(sp.part_dir(ds) / "partition_PRIVATE.npz"),
                    "manifest_sha256": sha256_file(md / "manifest_PRIVATE.jsonl"),
                    "payloads_sha256": sha256_file(md / "payloads.jsonl"),
                    "primary_ids_sha256": hashlib.sha256("\n".join(r["sample_id"] for r in rows if r["role"] == "primary").encode()).hexdigest(),
                    "secondary_ids_sha256": hashlib.sha256("\n".join(r["sample_id"] for r in rows if r["role"] == "secondary").encode()).hexdigest(),
                    "crossfit_best_sha256": sha256_file(ck / "best.pth"),
                    "crossfit_final_budget_sha256": sha256_file(ck / "final_budget.pth"),
                    "crossfit_normalization_sha256": sha256_file(D06 / "normalization" / f"{ds}.npz"),
                    "historical_e2_seed42_best_sha256": sha256_file(run_dir("E2", ds, 42) / "checkpoints/best.pth")}
    return comp


def s10(ctx):
    comp = _proto_components()
    if PROTO.exists():
        fr = load_json(PROTO)
        bad = [k for k in ("config_sha256", "frozen_teacher_config_sha256") if fr["components"][k] != comp[k]]
        bad += [f"{ds}.{k}" for ds in DATASETS_ for k in comp[ds] if fr["components"][ds][k] != comp[ds][k]]
        bad += [f"code:{f}" for f in CODE_FILES if fr["components"]["code_sha256"].get(f) != comp["code_sha256"][f]]
        if bad:
            log(f"DEVIATION after freeze (recorded, protocol not rewritten): {bad}")
            save_json(LOGS / "PROTOCOL_DEVIATIONS.json", {"checked": now(), "changed_components": bad})
            if any(not b.startswith("code:") for b in bad):
                return "BLOCKED", f"frozen protocol components changed: {bad}"
        return "OK", f"protocol already frozen sha256 {sha256_file(PROTO)[:16]}"
    q = load_json(LOGS / "CROSSFIT_QUALITY.json")
    la = load_json(LOGS / "LEAKAGE_AUDIT.json")
    c = cfg()
    fr = load_json(OUT / "llm_teacher_openai/manifests/FROZEN_TEACHER_CONFIG.json")
    proto = {"stage": "stage06d", "frozen_at": now(), "evaluation_type": "REFINEMENT-HEAD-OUT-OF-SAMPLE EVALUATION",
             "limitation": "the frozen PointNet++ backbone was trained on the whole original training split, pilot "
                           "tiles included; this is not a fully out-of-sample evaluation of the segmentation system",
             "frozen_before_any_stage06d_teacher_response": True,
             "partition": {**c["partition"], "summary": {ds: {k: v for k, v in load_json(D06 / "partitions" / ds /
                                                                 "partition_summary.json").items()
                                                               if k not in ("class_weights_historical",)} for ds in DATASETS_}},
             "pilot_inventory": {ds: load_json(D06 / "manifests" / ds / "manifest_summary.json") for ds in DATASETS_},
             "training": c["crossfit"], "crossfit_quality": {ds: {"passed": v["passed"], "checks": v["checks"],
                                                                   "val_mIoU": v["crossfit_mIoU"]} for ds, v in q.items()},
             "leakage_audit_passed": la["passed"],
             "teacher": {k: fr.get(k) for k in ("model", "prompt_version", "prompt_sha256", "schema_version", "schema_sha256",
                                                 "payload_version", "reasoning_effort", "max_output_tokens", "store", "sha256")},
             "teacher_mode": "batch", "policies": c["evaluation"], "non_llm_control": c["evaluation"]["non_llm_control"],
             "statistics": c["evaluation"]["bootstrap"], "acceptance": c["acceptance"], "budget": c["budget"],
             "components": comp}
    R.mkdir(parents=True, exist_ok=True)
    save_json(PROTO, proto)
    h = sha256_file(PROTO)
    shutil.copy2(PROTO, D06 / "FROZEN_STAGE06D_PROTOCOL.json")
    rev = git_commit_protocol(h)
    save_json(R / "FROZEN_STAGE06D_PROTOCOL.sha256.json", {"sha256": h, "remote_private_git_commit": rev, "time": now()})
    update(protocol_sha256=h, protocol_git_commit=rev)
    return "OK", f"FROZEN_STAGE06D_PROTOCOL.json sha256 {h}; private git commit {rev[:12]}"


def git_commit_protocol(h):
    g = D06 / "protocol_git"
    g.mkdir(parents=True, exist_ok=True)
    run = lambda *a: subprocess.run(["git", "-c", "user.name=UGL-Net Stage06D controller", "-c",  # noqa: E731
                                     "user.email=stage06d@localhost", *a], cwd=g, capture_output=True, text=True)
    if not (g / ".git").exists():
        run("init", "-q")
    shutil.copy2(PROTO, g / PROTO.name)
    run("add", PROTO.name)
    run("commit", "-q", "-m", f"Stage 06D frozen protocol sha256 {h}")
    return run("rev-parse", "HEAD").stdout.strip()


def s11(ctx):
    from src.ugl_net.llm_teacher import openai_client as oc
    c, tc = cfg(), tcfg()
    auth = oc.load_authorization()
    a6 = yaml.safe_load(open(AUTH06D))
    pc = load_json(PRICE_CHECK)
    q = load_json(LOGS / "CROSSFIT_QUALITY.json")
    L = ledger()
    info = {"credential_context": oc.credential_context(auth), "stage06d_authorization": {k: a6[k] for k in
            ("authorized_by", "date", "max_additional_application_budget_usd")}, "pricing_check": pc,
            "ledger_summary": L.summary(), "stage_committed_usd": stage_committed(L), "datasets": {}}
    allowed = []
    for ds in DATASETS_:
        ok, why = oc.paid_execution_allowed(tc, auth, ds)
        if not q[ds]["passed"]:
            ok, why = False, why + ["E2-CrossFit comparator failed the frozen quality check (dataset INCONCLUSIVE)"]
        info["datasets"][ds] = {"paid_allowed": ok, "reasons": why}
        if ok:
            allowed.append(ds)
    if a6["max_additional_application_budget_usd"] < c["budget"]["stage_cap_usd"] or not pc["matches_frozen_config_pricing"]:
        allowed = []
        info["blocked"] = "authorization / pricing mismatch"
    if allowed:
        from src.ugl_net.llm_teacher.openai_client import make_client
        cl = make_client(tc)
        m = cl.models.retrieve(tc["model"])          # free model-access check
        info["model_access"] = {"id": m.id}
    save_json(LOGS / "S11_readiness.json", info)
    ctx["allowed"] = allowed
    update(paid_allowed=allowed)
    if not allowed:
        return "BLOCKED", "paid execution allowed for: none " + json.dumps(info["datasets"])
    return "OK", f"paid execution allowed for {allowed}; ledger remaining safe {info['ledger_summary']['remaining_safe_budget_usd']:.4f} USD"


def _ctx_teacher():
    from src.ugl_net.llm_teacher import pipeline as pl
    from src.ugl_net.llm_teacher.manifests import TEACHER_OUT
    return pl.Ctx(tcfg(), ledger(), TEACHER_OUT, log=log)


def _records_path(ds, role):
    return D06 / "responses" / ds / f"{role}_records_PRIVATE.jsonl"


def _load_records(ds, role):
    p = _records_path(ds, role)
    return {json.loads(x)["sample_id"]: json.loads(x) for x in open(p)} if p.exists() else None


def _run_role(ctx, ds, role):
    from src.ugl_net.llm_teacher.openai_client import make_client
    from src.ugl_net.llm_teacher.teacher_cache import write_jsonl
    from src.ugl_net.spatial_pilot_partition import load_manifest
    if _load_records(ds, role) is not None:
        return "already reconciled"
    pays, rows = load_manifest(ds, role)
    c = _ctx_teacher()
    ST["dataset"], ST["run"] = ds, f"{PREFIX}{role}_{ds}"
    recs = paid_batch(c, ds, f"{PREFIX}{role}_{ds}", f"stage06d_{role}", pays, make_client(tcfg()),
                      D06 / "responses" / ds, cfg()["budget"]["stage_cap_usd"], heartbeat_fn=heartbeat)
    write_jsonl(_records_path(ds, role), [{"sample_id": r["sample_id"], **recs[r["sample_id"]]} for r in rows])
    update(**{f"batch_{role}_{ds}": "RECONCILED"})
    return f"{len(recs)} records"


def s12(ctx):
    allowed = load_json(LOGS / "S11_readiness.json", {}).get("datasets", {})
    allowed = [ds for ds, v in allowed.items() if v["paid_allowed"]]
    if not allowed:
        return "SKIPPED", "no dataset allowed"
    out = []
    for ds in allowed:          # sequential: reserve -> wait -> reconcile, then the next dataset (stage cap)
        try:
            out.append(f"{ds}: {_run_role(ctx, ds, 'primary')}")
        except StageCapExceeded as e:
            out.append(f"{ds}: UNFUNDED ({e})")
            update(**{f"primary_unfunded_{ds}": str(e)})
    return "OK", "; ".join(out)


def s13(ctx):
    L = ledger()
    ent = {k: e for k, e in L.entries().items() if k.startswith(PREFIX)}
    unresolved = [k for k, e in ent.items() if e["status"] not in ("RECONCILED", "RELEASED")]
    joins = {}
    from src.ugl_net.spatial_pilot_partition import load_manifest
    for ds in DATASETS_:
        recs = _load_records(ds, "primary")
        if recs is None:
            continue
        _, rows = load_manifest(ds, "primary")
        st = {}
        for r in recs.values():
            st[r["status"]] = st.get(r["status"], 0) + 1
        joins[ds] = {"expected": len(rows), "records": len(recs), "joined_by_id": sum(r["sample_id"] in recs for r in rows),
                     "status_counts": st}
    b = budget_summary()
    save_json(LOGS / "S13_reconciliation.json", {"entries": ent, "joins": joins, "unresolved": unresolved, "budget": b})
    return ("OK" if not unresolved else "FAILED"), f"Stage 06D spent {b['stage06d_spent_usd']:.4f} USD, unresolved " \
                                                   f"{unresolved}, joins {json.dumps(joins)}"


def budget_summary():
    L = ledger()
    s = L.summary()
    ent = L.entries()
    hist = sum(e["actual_usd"] for k, e in ent.items() if not k.startswith(PREFIX) and e["status"] == "RECONCILED")
    b = {"historical_spend_usd": hist, "stage06d_spent_usd": stage_spent(L), "stage06d_committed_usd": stage_committed(L),
         "cumulative_spend_usd": s["reconciled_cost_usd"], "outstanding_reservations_usd": s["unresolved_reservations_usd"],
         "remaining_safe_application_budget_usd": s["remaining_safe_budget_usd"], "stage_cap_usd": cfg()["budget"]["stage_cap_usd"],
         "stage06d_entries": {k: {x: e[x] for x in ("status", "n_requests", "reserved_usd", "actual_usd", "input_tokens",
                                                    "output_tokens", "reasoning_tokens")}
                              for k, e in ent.items() if k.startswith(PREFIX)},
         "ledger": s, "time": now()}
    save_json(LOGS / "BUDGET_SUMMARY.json", b)
    return b


def _evaluate_ds(ds, role="primary"):
    from src.ugl_net import crossfit_pilot_evaluation as ev
    from src.ugl_net.spatial_pilot_partition import load_manifest
    _, rows = load_manifest(ds, role)
    sc = ev.scores_for(ds, rows, {"cf": run_dir("E2_CrossFit", ds, 42) / "checkpoints/best.pth",
                                  "hist": run_dir("E2", ds, 42) / "checkpoints/best.pth"})
    if not sc["top_ok"]:
        raise RuntimeError(f"{ds}: Top-1 mismatch between manifest and cache")
    return rows, sc


def s14(ctx):
    from src.ugl_net import crossfit_pilot_evaluation as ev
    c = cfg()
    q = load_json(LOGS / "CROSSFIT_QUALITY.json")
    b = budget_summary()
    res, out = {}, []
    for ds in DATASETS_:
        recs = _load_records(ds, "primary")
        if recs is None:
            res[ds] = {"verdict": "INCONCLUSIVE", "reason": "no primary responses (not funded / not allowed)"}
            out.append(f"{ds}: INCONCLUSIVE (no responses)")
            continue
        rows, sc = _evaluate_ds(ds)
        e = ev.evaluate(rows, recs, sc["cf"], sc["hist"], sc["gate5_train"], c["evaluation"])
        crit, verdict = ev.acceptance(e, q[ds]["passed"] and load_json(LOGS / "LEAKAGE_AUDIT.json")["passed"],
                                      b["stage06d_committed_usd"], c["acceptance"])
        res[ds] = {"evaluation": e, "criteria": crit, "verdict": verdict}
        np.savez_compressed(D06 / "analysis" / f"primary_scores_{ds}_PRIVATE.npz", cf=sc["cf"], hist=sc["hist"],
                            gate5=sc["gate5_train"])
        out.append(f"{ds}: {verdict} (B {e['complementarity']['B']}, C {e['complementarity']['C']}, Hybrid-0 "
                   f"{e['hybrid_gain_pp']:+.1f} pp)")
    save_json(R / "primary_evaluation.json", res)
    return "OK", "; ".join(out)


def s15(ctx):
    c = cfg()
    res = load_json(R / "primary_evaluation.json")
    out, sec = [], {}
    for ds in DATASETS_:
        v = res[ds]["verdict"]
        if c["budget"]["secondary_only_if_primary_pass"] and v != "PASS":
            sec[ds] = {"status": "SKIPPED", "reason": f"primary verdict {v}: secondary cache-yield requests have no "
                                                      "scientific value (pre-declared rule)"}
        elif _load_records(ds, "primary") is None:
            sec[ds] = {"status": "SKIPPED", "reason": "primary not executed"}
        else:
            try:
                sec[ds] = {"status": "DONE", "detail": _run_role(ctx, ds, "secondary")}
            except StageCapExceeded as e:
                sec[ds] = {"status": "SKIPPED", "reason": f"stage cap: {e}"}
        out.append(f"{ds}: {sec[ds]['status']}")
    save_json(LOGS / "S15_secondary.json", sec)
    return "OK", "; ".join(out)


def s16(ctx):
    from src.ugl_net import crossfit_pilot_evaluation as ev
    from src.ugl_net import stage06d_analysis as an
    from src.ugl_net.spatial_pilot_partition import load_manifest
    res = load_json(R / "primary_evaluation.json") or {ds: {"verdict": "INCONCLUSIVE", "reason": "primary pilot not run"}
                                                        for ds in DATASETS_}
    sec = load_json(LOGS / "S15_secondary.json", {})
    b = budget_summary()
    verdicts = {ds: res[ds]["verdict"] for ds in DATASETS_}
    oc, rec = ev.outcome(verdicts)
    extra = {"secondary_yield": {}, "soft_scores": {}}
    for ds in DATASETS_:
        if sec.get(ds, {}).get("status") == "DONE":
            rs = _load_records(ds, "secondary")
            rows, sc = _evaluate_ds(ds, "secondary")
            cost = b["stage06d_entries"].get(f"{PREFIX}secondary_{ds}", {}).get("actual_usd", 0.0)
            extra["secondary_yield"][ds] = an.secondary_yield(rows, rs, sc["cf"], cost)
        e = res[ds].get("evaluation")
        cb = e["complementarity"]["C_over_B"] if e else None
        if e and e["complementarity"]["B_minus_C"] >= 3 and cb is not None and cb <= 0.5:
            _, rows = load_manifest(ds, "primary")
            z = np.load(D06 / "analysis" / f"primary_scores_{ds}_PRIVATE.npz")
            extra["soft_scores"][ds] = an.soft_scores(rows, _load_records(ds, "primary"), z["cf"])
        elif e:
            extra["soft_scores"][ds] = {"skipped": "no meaningful complementary decisions (B - C < 3 or C/B > 0.5)"}
    passing = [ds for ds, v in verdicts.items() if v == "PASS"]
    nxt = {"outcome": oc, "decision": rec, "per_dataset": verdicts,
           "e3_bplus_proposal": an.e3_proposal(passing) if passing else None,
           "non_llm_alternative": an.NON_LLM_ALTERNATIVE if oc in ("C", "D") or len(passing) < 2 else None,
           "further_paid_experiments": "not recommended" if oc != "A" else "E3-B+ teacher generation requires a new explicit authorization",
           "authorized": False, "auto_launch": False}
    save_json(R / "RECOMMENDED_NEXT_EXPERIMENT.json", nxt)
    save_json(R / "stage06d_extra_analyses.json", extra)
    update(outcome=oc, verdicts=verdicts)
    return "OK", f"outcome {oc}: {rec}; verdicts {verdicts}"


def s17(ctx):
    from src.ugl_net import stage06d_report as rep
    rep.main()
    r = subprocess.run([sys.executable, "scripts/build_ugl_net_notebooks.py", "--only", "03_UGLNet_Training.ipynb",
                        "04_UGLNet_Results.ipynb", "--execute"], cwd=PROJECT_ROOT, capture_output=True, text=True,
                       env=clean_env(gpu=False), timeout=3600)
    if r.returncode:
        return "FAILED", "notebooks: " + (r.stdout + r.stderr)[-500:]
    return "OK", "reports, tables, figures and notebooks 03/04 written"


def final_status():
    s = status()
    st = s.get("steps", {})
    if any(st.get(k, {}).get("status") == "BLOCKED" for k in ("S09", "S10", "S11")):
        return "STAGE06D_BLOCKED"
    if any(st.get(k, {}).get("status") == "FAILED" for k in STEPS[:18]):
        return "STAGE06D_PARTIAL_COMPLETE"
    nx = load_json(R / "RECOMMENDED_NEXT_EXPERIMENT.json")
    if nx is None:
        return "STAGE06D_PARTIAL_COMPLETE"
    v = nx["per_dataset"]
    return {"A": "STAGE06D_COMPLETED_BOTH_DATASETS_PASS",
            "B": "STAGE06D_COMPLETED_TORONTO_ONLY_PASS" if v.get("Toronto3D") == "PASS" else "STAGE06D_COMPLETED_PARIS_ONLY_PASS",
            "C": "STAGE06D_COMPLETED_TEACHER_DIRECTION_REJECTED", "D": "STAGE06D_COMPLETED_INCONCLUSIVE"}[nx["outcome"]]


def s18(ctx):
    before = load_json(LOGS / "S01_integrity_before.json")
    after = integrity()
    save_json(LOGS / "S18_integrity_after.json", after)
    ck = {k: before["checkpoints"][k] == after["checkpoints"].get(k) for k in before["checkpoints"]}
    fl = {k: before["files"][k] == after["files"].get(k) for k in before["files"]}
    hl = before["historical_ledger_entries"] == after["historical_ledger_entries"]
    ok = all(ck.values()) and all(fl.values()) and hl
    fs = final_status()
    update(final_status=fs, integrity_ok=ok)
    save_json(LOGS / "S18_integrity_comparison.json", {"checkpoints_unchanged": all(ck.values()),
                                                       "files_unchanged": all(fl.values()),
                                                       "changed": [k for k, v in {**ck, **fl}.items() if not v],
                                                       "historical_ledger_preserved": hl, "final_status": fs})
    pre_shutdown(fs, ok)
    return ("OK" if ok else "FAILED"), f"integrity {'OK' if ok else 'CHANGED'}; final status {fs}"


def pre_shutdown(fs, ok):
    b = budget_summary()
    s = status()
    lines = ["# Stage 06D — pre-shutdown report", "", f"Generated {now()}. Final status: **{fs}**. Integrity: "
             f"{'unchanged' if ok else 'CHANGED (see S18_integrity_comparison.json)'}.", "", "| Step | Status | Detail |",
             "|---|---|---|"]
    for k in STEPS:
        v = s["steps"].get(k, {})
        lines.append(f"| {k} {NAMES[k]} | {v.get('status', 'NOT RUN')} | {str(v.get('detail', ''))[:300].replace('|', '/')} |")
    lines += ["", f"Stage 06D spend {b['stage06d_spent_usd']:.4f} USD; cumulative {b['cumulative_spend_usd']:.4f} USD; "
              f"outstanding reservations {b['outstanding_reservations_usd']:.4f} USD; remaining safe application budget "
              f"{b['remaining_safe_application_budget_usd']:.4f} USD.", "",
              "No process is left running by the controller. Raw teacher responses and sample-level manifests stay "
              "private under outputs/ugl_net/stage06d/ on the remote HDD."]
    (LOGS / "PRE_SHUTDOWN_REPORT.md").write_text("\n".join(lines) + "\n")


FUNCS = {f"S{i:02d}": f for i, f in enumerate([s00, s01, s02, s03, s04, s05, s06, s07, s08, s09, s10, s11, s12, s13,
                                               s14, s15, s16, s17, s18])}
PAID = ("S11", "S12", "S13", "S14", "S15")


def main():
    for d in (LOGS, R, D06 / "analysis", D06 / "responses"):
        d.mkdir(parents=True, exist_ok=True)
    lf = open(LOGS / ".controller.lock", "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another Stage 06D controller is running", flush=True)
        return 6
    stop = threading.Event()
    threading.Thread(target=_hb_loop, args=(stop,), daemon=True).start()
    log(f"=== Stage 06D controller start (pid {os.getpid()}) ===")
    update(controller_pid=os.getpid(), started=status().get("started") or now())
    ctx, halt = {}, None
    try:
        for k in STEPS:
            prev = status()["steps"].get(k, {}).get("status")
            if prev in ("OK", "SKIPPED") and k != "S18":
                continue
            if halt and (k in PAID or k == "S10"):
                step_set(k, "SKIPPED", f"not run: {halt}")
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
            if res == "FAILED" and k not in ("S17",):
                if k in ("S12", "S13"):
                    halt = f"{k} failed"
                elif int(k[1:]) < 11:
                    log("stopping: a pre-payment step failed (restart the controller after fixing)")
                    update(final_status="STAGE06D_PARTIAL_COMPLETE")
                    return 1
            if res == "BLOCKED":
                halt = f"{k} blocked: {det[:200]}"
        log(f"=== Stage 06D controller finished: {status().get('final_status')} ===")
        return 0
    finally:
        stop.set()
        heartbeat("controller exited")


if __name__ == "__main__":
    sys.exit(main())
