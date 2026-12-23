"""Stage 06 paid flow (S06-S11) for ONE authorised dataset. `client` is the OpenAI SDK client or, for the end-to-end
dry run, the SYNTHETIC mock (tests/ugl_net/_mock_openai.py) — in that case `root` is a separate smoke directory and
every artifact is flagged synthetic (the trainer refuses synthetic caches outside smoke mode).

Order of guarantees: every request is reserved in the ledger before the network call; prompt / schema / model /
reasoning / max_output_tokens / acceptance rule are frozen (S07) before the first pilot response is read; pilot
responses never enter the training cache; generation stops when the next batch is not affordable.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from src.ugl_net.common import class_names, load_json, save_json
from src.ugl_net.llm_teacher import prompts, schema
from src.ugl_net.llm_teacher.batch_controller import BatchRun
from src.ugl_net.llm_teacher.budget import BudgetExceeded
from src.ugl_net.llm_teacher.manifests import TEACHER_OUT, e2_anchor_scores, load_stage05b
from src.ugl_net.llm_teacher.openai_client import single_request
from src.ugl_net.llm_teacher.payload import TAXONOMY, payload_hash
from src.ugl_net.llm_teacher.pilot_evaluation import acceptance, evaluate_population
from src.ugl_net.llm_teacher.response_validation import validate_response
from src.ugl_net.llm_teacher.teacher_cache import build_cache, save_training_cache, smooth_targets, write_jsonl


class Ctx:
    def __init__(self, cfg, ledger, root: Path = TEACHER_OUT, synthetic=False, log=print):
        self.cfg, self.ledger, self.root, self.synthetic, self.log = cfg, ledger, Path(root), synthetic, log


def _rows(ds, role=None, subset=None):
    pays, man = load_stage05b(ds)
    keep = [i for i, m in enumerate(man) if (role is None or m["role"] == role) and
            (subset is None or m["subset_type"] == subset)]
    return [pays[i] for i in keep], [man[i] for i in keep]


# ------------------------------------------------------------------ S06 prompt development (Standard, synchronous)
def prompt_development(c: Ctx, ds, client):
    pays, man = _rows(ds, role="prompt_development")
    tax = TAXONOMY[ds]
    out = c.root / "prompt_development" / ds
    st = load_json(out / "state.json", {"done": {}, "iterations": []})
    cfgp = c.cfg["prompt_development"]
    eff, mot = c.cfg["reasoning_effort"], c.cfg["max_output_tokens"]

    def run(idx, tag):
        recs = {}
        for i in idx:
            sid = pays[i]["sample_id"]
            key = f"dev_{ds}_{tag}_{sid}"
            if key in st["done"]:
                recs[sid] = st["done"][key]
                continue
            if key in c.ledger.entries():   # sent (or reserved) before a crash: never re-sent, outcome unknown
                rec = {"status": "MISSING", "reason": "interrupted before the response was stored; not re-sent",
                       "usage": None, "decision": None}
                st["done"][key] = rec
                save_json(out / "state.json", st)
                recs[sid] = rec
                continue
            r = single_request(client, c.ledger, c.cfg, key, sid + f"|{tag}", tax, pays[i], payload_hash(pays[i]),
                               reasoning_effort=eff, max_output_tokens=mot)
            rec = validate_response(r.get("response"), r.get("error"))
            st["done"][key] = rec
            save_json(out / "state.json", st)
            recs[sid] = rec
        return recs

    first = run(range(min(cfgp["initial_test_requests"], len(pays))), "it1")
    inc = sum(r["status"] == "INCOMPLETE" for r in first.values())
    st["iterations"].append({"tag": "it1", "n": len(first), "incomplete": inc, "reasoning_effort": eff,
                             "max_output_tokens": mot,
                             "output_tokens": [(r.get("usage") or {}).get("output_tokens") for r in first.values()]})
    if inc and cfgp["max_paid_iterations"] >= 2:      # one conservative adjustment, then freeze
        mot = int(mot * 2)
        st["adjusted_max_output_tokens"] = mot
        first = run(range(min(cfgp["initial_test_requests"], len(pays))), "it2")
    rest = run(range(cfgp["initial_test_requests"], len(pays)), "it2" if "adjusted_max_output_tokens" in st else "it1")
    allr = {**first, **rest}
    gt = {m["sample_id"]: m for m in man}
    ok = [r for s, r in allr.items() if r["status"] == "VALID"]
    corr = sum((r["decision"] == "SWITCH") == (gt[s]["ground_truth"] == gt[s]["top2"])
               for s, r in allr.items() if r["status"] == "VALID" and gt[s]["ground_truth"] in (gt[s]["top1"], gt[s]["top2"]))
    st["summary"] = {"requests": len(allr), "status_counts": _counts(allr), "valid": len(ok),
                     "dev_candidate_accuracy_local_gt": corr / max(len(ok), 1),
                     "max_output_tokens_final": mot, "reasoning_effort_final": eff,
                     "output_tokens_max": max([(r.get("usage") or {}).get("output_tokens", 0) for r in allr.values()] or [0]),
                     "reasoning_tokens_max": max([(r.get("usage") or {}).get("reasoning_tokens", 0) for r in allr.values()] or [0])}
    save_json(out / "state.json", st)
    return st["summary"]


def _counts(recs):
    out = {}
    for r in recs.values():
        out[r["status"]] = out.get(r["status"], 0) + 1
    return out


# ------------------------------------------------------------------ S07 freeze
def freeze(c: Ctx, dev_summaries: dict):
    p = c.root / "manifests" / "FROZEN_TEACHER_CONFIG.json"
    if p.exists():
        return load_json(p)
    mot = max([s.get("max_output_tokens_final", c.cfg["max_output_tokens"]) for s in dev_summaries.values()] or
              [c.cfg["max_output_tokens"]])
    fr = {"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": c.cfg["model"],
          "prompt_version": prompts.PROMPT_VERSION,
          "prompt_sha256": {t: prompts.prompt_hash(t) for t in TAXONOMY.values()},
          "schema_version": schema.SCHEMA_VERSION,
          "schema_sha256": hashlib.sha256(json.dumps(schema.SCHEMA, sort_keys=True).encode()).hexdigest(),
          "payload_version": "teacher_payload_v1", "reasoning_effort": c.cfg["reasoning_effort"],
          "max_output_tokens": mot, "acceptance": c.cfg["acceptance"], "store": False,
          "validation_rules": "response_validation.validate_decision (VALID / ABSTAIN only)",
          "frozen_before_pilot_responses": True, "synthetic_dry_run": c.synthetic}
    fr["sha256"] = hashlib.sha256(json.dumps(fr, sort_keys=True).encode()).hexdigest()
    save_json(p, fr)
    return fr


def frozen_cfg(c: Ctx):
    fr = load_json(c.root / "manifests" / "FROZEN_TEACHER_CONFIG.json")
    if fr is None:
        raise RuntimeError("teacher configuration not frozen (S07) — pilot / generation refused")
    if fr["prompt_version"] != prompts.PROMPT_VERSION or fr["model"] != c.cfg["model"]:
        raise RuntimeError("frozen teacher configuration differs from the code / config")
    return dict(c.cfg, max_output_tokens=fr["max_output_tokens"], reasoning_effort=fr["reasoning_effort"])


# ------------------------------------------------------------------ batches
def submit_batch(c: Ctx, ds, key, kind, pays, client, phase_dir):
    """prepare -> reserve (worst case, BudgetExceeded leaves nothing reserved) -> submit. Idempotent on restart."""
    cfg = frozen_cfg(c)
    br = BatchRun(cfg, c.ledger, phase_dir, key, kind, log=c.log)
    br.prepare([(p["sample_id"], TAXONOMY[ds], p, payload_hash(p)) for p in pays])
    br.reserve()
    br.submit(client)
    return br


def finish_batches(c: Ctx, brs, client, heartbeat=None):
    """Poll several submitted batches until terminal (no GPU is held while waiting), then reconcile + clean up."""
    cfg = frozen_cfg(c)
    t0, pi = time.time(), float(cfg["batch"]["poll_interval_s"])
    while any(b.state["phase"] == "SUBMITTED" for b in brs):
        for b in brs:
            b.poll(client)
        pending = [b.key for b in brs if b.state["phase"] == "SUBMITTED"]
        if not pending:
            break
        if heartbeat:
            heartbeat(f"waiting for OpenAI batch(es): " +
                      ", ".join(f"{b.key}={b.state.get('provider_status')} {b.state.get('request_counts')}" for b in brs
                                if b.key in pending))
        if time.time() - t0 > cfg["batch"]["max_wait_s"]:
            for b in brs:
                if b.state["phase"] == "SUBMITTED":
                    c.ledger.ambiguous(b.key, "batch exceeded the maximum waiting time; reservation kept")
            raise TimeoutError(f"batches {pending} not finished after max wait")
        time.sleep(0 if c.synthetic else pi)
    out = {}
    for b in brs:
        b.reconcile()
        if not c.synthetic:
            b.cleanup_provider_files(client)
        out[b.key] = b.results()[0]
    return out


def run_batch(c: Ctx, ds, key, kind, pays, client, phase_dir):
    return finish_batches(c, [submit_batch(c, ds, key, kind, pays, client, phase_dir)], client)[key]


def pilot_all(c: Ctx, dss, client, heartbeat=None):
    """Both pilot batches are submitted before waiting (the frozen configuration already exists)."""
    rows = {ds: _rows(ds, role="pilot_assessment") for ds in dss}
    brs = [submit_batch(c, ds, f"pilot_{ds}", "pilot", rows[ds][0], client, c.root / "pilot" / ds) for ds in dss]
    res = finish_batches(c, brs, client, heartbeat)
    out = {}
    for ds in dss:
        recs, man = res[f"pilot_{ds}"], rows[ds][1]
        write_jsonl(c.root / "pilot" / ds / "pilot_records_PRIVATE.jsonl",
                    [{"sample_id": m["sample_id"], **recs[m["sample_id"]]} for m in man])
        out[ds] = (recs, man)
    return out


def evaluate_pilot(c: Ctx, ds, recs, man, n_generation_after_exclusion):
    sc = e2_anchor_scores(ds, man)
    cost = c.ledger.entries().get(f"pilot_{ds}", {}).get("actual_usd", 0.0)
    out = {"dataset": ds, "synthetic_dry_run": c.synthetic}
    for sub in ("pilot_natural", "pilot_label_balanced"):
        idx = [i for i, m in enumerate(man) if m["subset_type"] == sub]
        out[sub] = evaluate_population([recs[man[i]["sample_id"]] for i in idx], [man[i] for i in idx],
                                       sc["e2_prob"][:, idx], sc["gate5_train"][idx], sc["p_top2"][idx],
                                       cost * len(idx) / max(len(man), 1))
    out["acceptance"] = acceptance(out["pilot_natural"], n_generation_after_exclusion, c.cfg["acceptance"])
    save_json(c.root / "pilot" / ds / "pilot_evaluation.json", out)
    return out


def pair_exclusions(c: Ctx, recs, man):
    """Label-free: directed pairs whose pilot non-abstention coverage < threshold (>= min samples) are excluded."""
    g = c.cfg["generation"]
    by = {}
    for m in man:
        by.setdefault(m["pair"], []).append(recs[m["sample_id"]]["status"] == "VALID")
    return sorted(p for p, v in by.items() if len(v) >= g["min_pair_pilot_samples"]
                  and np.mean(v) < g["exclude_pairs_if_pilot_coverage_below"])


# ------------------------------------------------------------------ S10 generation
def _generation_pool(ds, excluded_pairs):
    mdir = TEACHER_OUT / "manifests" / ds   # built locally in S05 (label-free payloads + private manifest)
    pays = [json.loads(x) for x in open(mdir / "generation_payloads.jsonl")]
    man = {json.loads(x)["sample_id"]: json.loads(x) for x in open(mdir / "generation_manifest_PRIVATE.jsonl")}
    ex = set(excluded_pairs)
    return [p for p in pays if man[p["sample_id"]]["pair"] not in ex], man


def _affordable(c: Ctx, ds, chunk):
    """Largest prefix of `chunk` whose worst-case Batch reservation fits the remaining safe budget."""
    from src.ugl_net.llm_teacher.batch_controller import build_lines
    from src.ugl_net.llm_teacher.budget import worst_case_cost
    cfg = frozen_cfg(c)
    _, est = build_lines(cfg, [(p["sample_id"], TAXONOMY[ds], p, "") for p in chunk])
    per = worst_case_cost(cfg["pricing"], "batch", est, cfg["max_output_tokens"])
    rem = c.ledger.summary()["remaining_safe_budget_usd"]
    return int(min(len(chunk), max(0, (rem - 1e-6) // per)))


def generation(c: Ctx, dss, client, target_per_ds: dict, excluded: dict, heartbeat=None):
    """Rounds: one batch per passing dataset is submitted, then all are awaited together (the budget is shared
    instead of being exhausted by the first dataset). The last batches shrink to what the worst-case reservation
    still admits; generation stops below min_batch. Restart-safe: a batch whose state already exists is resumed with
    its persisted request list (never re-sent), completed batches are re-read locally."""
    B = int(c.cfg["generation"]["batch_size"])
    MINB = int(c.cfg["generation"].get("min_batch", 25))
    pools = {ds: _generation_pool(ds, excluded[ds]) for ds in dss}
    recs = {ds: {} for ds in dss}
    pos = {ds: 0 for ds in dss}
    k = {ds: 0 for ds in dss}
    stopped = None
    while stopped is None:
        brs = []
        for ds in dss:
            pays = pools[ds][0]
            need = target_per_ds[ds] - len(recs[ds])
            if need < MINB or pos[ds] >= len(pays):
                continue
            key = f"gen_{ds}_{k[ds]:03d}"
            br = BatchRun(frozen_cfg(c), c.ledger, c.root / "generation" / ds, key, "generation", log=c.log)
            if br.state is not None:                               # resume: exact persisted request list
                ids = set(br.state["custom_ids"])
                chunk = [p for p in pays if p["sample_id"] in ids]
            else:
                chunk = pays[pos[ds]: pos[ds] + min(B, need)]
                n = _affordable(c, ds, chunk)
                if n < MINB:
                    stopped = f"budget: next {ds} batch would admit only {n} requests (< {MINB})"
                    break
                chunk = chunk[:n]
            try:
                brs.append((ds, submit_batch(c, ds, key, "generation", chunk, client, c.root / "generation" / ds)))
            except BudgetExceeded as e:
                stopped = f"budget: {e}"
                break
            pos[ds] += len(chunk)
            k[ds] += 1
        if not brs:
            stopped = stopped or "targets reached or pools exhausted"
            break
        res = finish_batches(c, [b for _, b in brs], client, heartbeat)
        for ds, b in brs:
            recs[ds].update(res[b.key])
        led = c.ledger.summary()
        c.log("S10 " + ", ".join(f"{ds}: {len(recs[ds])}" for ds in dss) + f" responses; reconciled "
              f"{led['reconciled_cost_usd']:.4f} USD, remaining safe {led['remaining_safe_budget_usd']:.4f} USD")
    if stopped:
        c.log(f"S10 generation ended: {stopped}")
    for ds in dss:
        write_jsonl(c.root / "generation" / ds / "generation_records_PRIVATE.jsonl",
                    [{"sample_id": s_, **r} for s_, r in recs[ds].items()])
    return {ds: (recs[ds], pools[ds][1]) for ds in dss}, stopped


# ------------------------------------------------------------------ API preflight (synthetic, not dataset-derived)
def synthetic_payload(sample_id="s000000000000"):
    """Hand-written SYNTHETIC payload (Toronto-3D vocabulary, invented numbers): used only to verify model access,
    Structured Outputs and Batch compatibility. Contains no dataset-derived value."""
    sh = {"linearity": 0.2, "planarity": 0.6, "scattering": 0.2, "verticality": 0.9, "omnivariance": 0.3,
          "eigenentropy": 0.8, "principal_vertical": 0.1}
    return {"payload_version": "teacher_payload_v1", "sample_id": sample_id, "taxonomy": "Toronto-3D",
            "candidates": {"top1": "Natural", "top2": "Building"},
            "model_derived": {"probabilities": {"top1": 0.5, "top2": 0.4, "top3_class": "Pole", "top3": 0.05},
                              "margin_top1_minus_top2": 0.1, "normalised_entropy": 0.6,
                              "neighbour_predicted_class_distribution_k32": {"Natural": 0.5, "Building": 0.5},
                              "neighbour_candidate_support": {f"{w}_k{k}": 0.5 for k in (16, 32) for w in
                                                              ("agree_top1", "agree_top2", "support_top1",
                                                               "support_top2")},
                              "neighbour_mean_margin_k16": 0.2, "neighbour_distribution_entropy_k32": 0.7},
            "observed_geometry": {"k16": {**sh, "extent_std_m": [1.0, 0.8, 0.1], "radius_m": 2.0},
                                  "k32": {**sh, "extent_std_m": [1.5, 1.2, 0.2], "radius_m": 3.0},
                                  "relative_height_m": {"above_local_min_k32": 4.0, "below_local_max_k32": 3.0,
                                                        "above_column_min_2m": 4.0, "below_column_max_2m": 3.0,
                                                        "above_column_min_5m": 4.5},
                                  "voxels_in_2m_column": 12}}


def preflight(c: Ctx, client):
    """S02 API preflight: model access (free), one synthetic Standard request (Structured Outputs), one synthetic
    one-request Batch (Batch + /v1/responses). Persisted; never repeated after success."""
    from src.ugl_net.common import class_names
    from src.ugl_net.llm_teacher.payload import validate
    out_p = c.root / "preflight" / "preflight.json"
    st = load_json(out_p, {})
    if st.get("ok"):
        return st
    pay = synthetic_payload()
    assert not validate(pay, class_names("Toronto3D")), validate(pay, class_names("Toronto3D"))
    if "model" not in st:
        m = client.models.retrieve(c.cfg["model"])
        st["model"] = {"id": m.id, "owned_by": getattr(m, "owned_by", None)}
        save_json(out_p, st)
    if "standard" not in st:
        if "preflight_standard" in c.ledger.entries():
            st["standard"] = {"status": "MISSING", "reason": "interrupted; not re-sent"}
        else:
            r = single_request(client, c.ledger, c.cfg, "preflight_standard", "preflight_standard", "Toronto-3D", pay,
                               payload_hash(pay), kind="preflight")
            rec = validate_response(r.get("response"), r.get("error"))
            st["standard"] = {**rec, "error": r.get("error"),
                              "returned_model": (r.get("response") or {}).get("model")}
        save_json(out_p, st)
    if "batch" not in st or st["batch"].get("status") not in ("VALID", "ABSTAIN"):
        pay_b = synthetic_payload("s000000000001")
        br = BatchRun(c.cfg, c.ledger, c.root / "preflight", "preflight_batch", "preflight", log=c.log)
        br.prepare([("preflight_batch_0", "Toronto-3D", pay_b, payload_hash(pay_b))])
        br.reserve()
        br.submit(client)
        t0 = time.time()
        while br.state["phase"] == "SUBMITTED":
            br.poll(client)
            if br.state["phase"] != "SUBMITTED":
                break
            if time.time() - t0 > c.cfg["batch"]["max_wait_s"]:
                raise TimeoutError("preflight batch not finished")
            time.sleep(30)
        br.reconcile()
        rec = br.results()[0]["preflight_batch_0"]
        br.cleanup_provider_files(client)
        st["batch"] = {**rec, "provider_status": br.state.get("provider_status"),
                       "seconds": round(time.time() - t0, 1)}
        save_json(out_p, st)
    st["ok"] = st["standard"].get("status") in ("VALID", "ABSTAIN") and st["batch"].get("status") in ("VALID", "ABSTAIN")
    st["ledger"] = c.ledger.summary()
    save_json(out_p, st)
    return st


def build_cache_files(c: Ctx, ds, recs, man):
    from src.ugl_net import feature_cache as fc
    meta = {"model": c.cfg["model"], "prompt_version": prompts.PROMPT_VERSION, "synthetic_dry_run": c.synthetic}
    for m in man.values():
        m.setdefault("cell", None)
    rows, summ = build_cache({s: r for s, r in recs.items()}, {s: man[s] for s in recs}, meta)
    acc = [r for r in rows if r["accepted"]]
    q, sst = smooth_targets(acc, c.cfg["smooth_control"]["min_group"])
    scenes = load_json(fc.cache_dir(ds, "train") / "manifest.json")["scenes"]
    out = c.root / "cache" / ds
    write_jsonl(out / "teacher_cache_PRIVATE.jsonl", rows)
    n = save_training_cache(out / "training_targets.npz", rows, q, scenes)
    if c.synthetic:  # flag so that the trainer refuses it outside smoke mode
        z = dict(np.load(out / "training_targets.npz"))
        z["synthetic"] = np.array(True)
        np.savez(out / "training_targets.npz", **z)
    summ.update(smooth_control=sst, training_targets=n, class_names=class_names(ds))
    save_json(out / "cache_summary.json", summ)
    return summ
