"""Paid generation of the generic class-pair semantic Knowledge Bank (gpt-6.1-terra, Batch API, store=false).

Reuses the crash-safe ledger (src/ugl_net/llm_teacher/budget.py, same ledger file and caps as Stage 06-06D) and the
persisted Batch state machine (llm_teacher/batch_controller.BatchRun: PREPARED -> RESERVED -> SUBMITTING ->
SUBMITTED -> DOWNLOADED -> RECONCILED; never resubmitted blindly). Every entry id starts with s07r_ so that the
Stage 07 Revised cap (reconciled + outstanding s07r_ money <= 2.00 USD) is enforced before each NEW reservation.

Rounds (frozen procedure, configs/ugl_net/semantic_knowledge_openai.yaml):
  s07r_gen    all 64 unordered pairs                         (max_output_tokens = generation)
  s07r_retry  pairs whose generation failed the deterministic checks (one round, retry max_output_tokens)
  s07r_rev    structured consistency review of every valid entry (same model; a consistency check, not expert review)
  s07r_regen  one bounded regeneration for MAJOR_CONTRADICTION verdicts (reviewer's generic issues as feedback)
then resolve(): regenerated-valid > generated-valid (review consistent/minor/unavailable) > neutral fallback.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import yaml

from src.ugl_net.common import CFG_DIR, DATASETS_, OUT, class_names, load_json, save_json
from src.ugl_net.cpar import semantic_prompts as sp
from src.ugl_net.cpar.feature_groups import G, GROUP_IDS
from src.ugl_net.cpar.prior_bank import NEUTRAL_RATING, all_pairs, make_bank
from src.ugl_net.cpar.semantic_schema import parse_record, text_format
from src.ugl_net.llm_teacher.batch_controller import BatchRun, _save
from src.ugl_net.llm_teacher.budget import estimate_tokens, worst_case_cost
from src.ugl_net.llm_teacher.openai_client import redact

KNOW = OUT / "cpar_knowledge"
PREFIX = "s07r_"
DSKEY = {"Toronto3D": "T", "ParisLille3D": "P"}
KEYDS = {v: k for k, v in DSKEY.items()}


class StageCapExceeded(RuntimeError):
    pass


def scfg():
    return yaml.safe_load(open(CFG_DIR / "semantic_knowledge_openai.yaml"))


def tcfg():
    return yaml.safe_load(open(CFG_DIR / "teacher_openai.yaml"))


def ledger():
    from src.ugl_net.stage06_07 import ledger as l67
    return l67(tcfg())


def cid(rnd, ds, pair):
    return f"s07r:{rnd}:{DSKEY[ds]}:{pair}"


def parse_cid(c):
    _, rnd, k, pair = c.split(":")
    return rnd, KEYDS[k], pair


def request_body(kind, payload, s=None, max_output_tokens=None):
    s = s or scfg()
    if s["model"] not in s["model_allowlist"]:
        raise RuntimeError("model not in allowlist")
    k = "generation" if kind == "gen" else "review"
    return {"model": s["model"], "instructions": sp.GEN_INSTRUCTIONS if kind == "gen" else sp.REV_INSTRUCTIONS,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": sp.canonical(payload)}]}],
            "text": text_format(kind), "reasoning": {"effort": s[k]["reasoning_effort"]},
            "max_output_tokens": int(max_output_tokens or s[k]["max_output_tokens"]), "store": False}


def est_tokens(body):
    te = tcfg()["budget"]["token_estimate"]
    return estimate_tokens(json.dumps(body, sort_keys=True), te["bytes_per_token"], te["margin"], te["overhead_tokens"])


def stage_committed(L, prefix=PREFIX):
    out = 0.0
    for k, e in L.entries().items():
        if k.startswith(prefix) and e["status"] != "RELEASED":
            out += e["actual_usd"] if e["status"] == "RECONCILED" else e["reserved_usd"]
    return out


def stage_spent(L, prefix=PREFIX):
    return sum(e["actual_usd"] for k, e in L.entries().items() if k.startswith(prefix) and e["status"] == "RECONCILED")


def check_cap(L, key, worst, cap):
    if key in L.entries():
        return
    com = stage_committed(L)
    if com + worst > cap + 1e-12:
        raise StageCapExceeded(f"{key}: worst case {worst:.4f} + committed {com:.4f} > stage cap {cap:.2f} USD")


class CPARBatch(BatchRun):
    """BatchRun with pre-built request bodies and CPAR validators (generic ledger/submit/poll/reconcile reused)."""

    def __init__(self, ledger_, root, key, kind, log=print):
        s = scfg()
        super().__init__({"batch": s["batch"], "model": s["model"]}, ledger_, root, key, kind, log=log)

    def prepare_bodies(self, rows):
        """rows: list of (custom_id, body)."""
        if self.state is not None:
            return self.state
        if len({c for c, _ in rows}) != len(rows):
            raise ValueError("duplicate custom_id")
        lines = [json.dumps({"custom_id": c, "method": "POST", "url": "/v1/responses", "body": b}) for c, b in rows]
        inp = self.dir / f"{self.key}_input.jsonl"
        inp.parent.mkdir(parents=True, exist_ok=True)
        inp.write_text("\n".join(lines) + "\n")
        st = {"key": self.key, "kind": self.kind, "phase": "PREPARED", "n": len(rows), "input_file": inp.name,
              "custom_ids": [c for c, _ in rows], "payload_hashes": [hashlib.sha256(sp.canonical(b).encode()).hexdigest() for _, b in rows],
              "input_tokens_est_max": max(est_tokens(b) for _, b in rows),
              "max_output_tokens": max(b["max_output_tokens"] for _, b in rows), "model": rows[0][1]["model"],
              "prompt_version": sp.GEN_PROMPT_VERSION if self.kind != "s07r_review" else sp.REV_PROMPT_VERSION,
              "batch_id": None, "input_file_id": None, "created": time.time(), "history": []}
        _save(self.state_path, st)
        return st

    def worst_case(self):
        st = self.state
        return st["n"] * worst_case_cost(tcfg()["pricing"], "batch", st["input_tokens_est_max"], st["max_output_tokens"])

    def results(self):
        st = self.state
        recs, seen, dups = {}, set(), []
        for name in (f"{self.key}_output.jsonl", f"{self.key}_errors.jsonl"):
            p = self.dir / name
            if not p.exists():
                continue
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                o = json.loads(line)
                c = o.get("custom_id")
                if c in seen:
                    dups.append(c)
                    continue
                seen.add(c)
                rnd, _ds, pair = parse_cid(c)
                resp = o.get("response") or {}
                body = resp.get("body") if resp.get("status_code") == 200 else None
                err = o.get("error") or (None if body else {"code": resp.get("status_code")})
                r = parse_record(body, err, pair, "rev" if rnd == "rev" else "gen")
                r["provider_request_id"] = resp.get("request_id")
                recs[c] = r
        for c in set(st["custom_ids"]) - set(recs):
            recs[c] = {"status": "MISSING", "reason": "no output line", "usage": None, "entry": None, "qc": {}}
        return recs, {"duplicates": dups, "unknown_ids": sorted(set(recs) - set(st["custom_ids"]))}


def make_client():
    from src.ugl_net.llm_teacher.openai_client import make_client as mk
    return mk(tcfg())


def run_round(key, kind, rows, client, cap, log=print, heartbeat_fn=None, root=None):
    """Submit (or resume) one batch round and return {custom_id: record}. Never resubmits a known batch."""
    L = ledger()
    root = root or KNOW / ("review" if kind == "s07r_review" else "generation")
    br = CPARBatch(L, root, key, kind, log=log)
    if br.state is None:
        br.prepare_bodies(rows)
    check_cap(L, key, br.worst_case(), cap)
    br.reserve()
    br.submit(client)
    s = scfg()["batch"]
    t0 = time.time()
    while br.state["phase"] == "SUBMITTED":
        br.poll(client)
        st = br.state
        if heartbeat_fn:
            heartbeat_fn(f"batch {key}: {st.get('provider_status')} {st.get('request_counts')}")
        if st["phase"] != "SUBMITTED":
            break
        if time.time() - t0 > s["max_wait_s"]:
            raise TimeoutError(f"batch {key} not finished after {s['max_wait_s']} s (reservation kept)")
        time.sleep(s["poll_interval_s"])
    br.reconcile()
    recs, chk = br.results()
    try:
        br.cleanup_provider_files(client)
    except Exception as e:  # noqa: BLE001
        log(f"provider file cleanup failed: {redact(e)[:200]}")
    out = root / f"{key}_records_PRIVATE.jsonl"
    with open(out, "w") as f:
        for c in sorted(recs):
            f.write(json.dumps({"custom_id": c, **recs[c]}, sort_keys=True) + "\n")
    st = br.state
    st["duplicates_in_output"] = chk["duplicates"]
    _save(br.state_path, st)
    return recs


def load_round(key, kind):
    root = KNOW / ("review" if kind == "s07r_review" else "generation")
    p = root / f"{key}_records_PRIVATE.jsonl"
    if not p.exists():
        return None
    return {o["custom_id"]: o for o in (json.loads(x) for x in p.read_text().splitlines() if x.strip())}


def standard_request(key, body, custom_id, client, cap, kind="s07r_connectivity"):
    """One synchronous (Standard-priced) request; worst-case reservation recorded BEFORE the call."""
    L = ledger()
    p = KNOW / "generation" / "connectivity" / f"{key}.json"
    if p.exists():
        return load_json(p)
    if key in L.entries():
        raise RuntimeError(f"{key}: ledger entry exists without a saved response (manual reconciliation required)")
    est = est_tokens(body)
    check_cap(L, key, worst_case_cost(tcfg()["pricing"], "standard", est, body["max_output_tokens"]), cap)
    L.reserve(key, kind=kind, mode="standard", model=body["model"], prompt_version=sp.GEN_PROMPT_VERSION,
              input_tokens_est=est, max_output_tokens=body["max_output_tokens"], custom_ids=[custom_id])
    try:
        resp = client.responses.create(**body)
    except Exception as e:  # noqa: BLE001
        if getattr(e, "status_code", None) in (400, 401, 403, 404, 409, 422, 429):
            L.reconcile(key, mode="standard", input_tokens=0, output_tokens=0,
                        reconciliation=f"rejected by API ({e.status_code}) before generation; not billed")
        else:
            L.ambiguous(key, f"{type(e).__name__}: {redact(e)[:200]}")
        out = {"error": {"type": type(e).__name__, "message": redact(e)[:500]}}
        save_json(p, out)
        return out
    b = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
    L.submitted(key, [b.get("id")])
    u = b.get("usage") or {}
    L.reconcile(key, mode="standard", input_tokens=u.get("input_tokens", 0), output_tokens=u.get("output_tokens", 0),
                reasoning_tokens=(u.get("output_tokens_details") or {}).get("reasoning_tokens", 0))
    out = {"response": b}
    save_json(p, out)
    return out


# ============================================================================ round construction + resolution
def gen_rows(pairs_by_ds, rnd="gen", max_out=None):
    s = scfg()
    return [(cid(rnd, ds, p), request_body("gen", sp.gen_payload(ds, p), s, max_out)) for ds, ps in pairs_by_ds.items()
            for p in ps]


def rev_rows(entries):
    s = scfg()
    return [(cid("rev", ds, p), request_body("rev", sp.review_payload(ds, p, e), s)) for (ds, p), e in entries.items()]


def regen_rows(items):
    s = scfg()
    return [(cid("regen", ds, p), request_body("gen", sp.regen_payload(ds, p, e, r), s, s["retry"]["max_output_tokens"]))
            for (ds, p), (e, r) in items.items()]


def by_pair(recs):
    out = {}
    for c, r in (recs or {}).items():
        _, ds, p = parse_cid(c)
        out[(ds, p)] = r
    return out


def resolve(gen, retry, rev, regen, threshold=0.05):
    """Apply the frozen resolution procedure -> (ratings per ds, provenance, statistics)."""
    gen, retry, rev, regen = by_pair(gen), by_pair(retry), by_pair(rev), by_pair(regen)
    ratings, prov, stats = {}, {}, {}
    for ds in DATASETS_:
        ratings[ds], prov[ds] = {}, {}
        for p in all_pairs(class_names(ds)):
            k = (ds, p)
            g = gen.get(k) if gen.get(k, {}).get("status") == "VALID" else retry.get(k)
            src = "generation" if gen.get(k, {}).get("status") == "VALID" else "retry"
            rv = rev.get(k)
            verdict = rv["entry"]["verdict"] if rv and rv.get("status") == "VALID" else "REVIEW_UNAVAILABLE"
            if g is None or g.get("status") != "VALID":
                ratings[ds][p], prov[ds][p] = [NEUTRAL_RATING] * G, {"source": "neutral_fallback", "verdict": None,
                                                                     "reason": "no valid generation after retry"}
                continue
            if verdict == "MAJOR_CONTRADICTION":
                rg = regen.get(k)
                if rg and rg.get("status") == "VALID":
                    ratings[ds][p], prov[ds][p] = rg["entry"]["ratings"], {"source": "regenerated_after_review",
                                                                           "verdict": verdict}
                else:
                    ratings[ds][p], prov[ds][p] = [NEUTRAL_RATING] * G, {
                        "source": "neutral_fallback", "verdict": verdict, "reason": "major contradiction unresolved"}
                continue
            ratings[ds][p], prov[ds][p] = g["entry"]["ratings"], {"source": src, "verdict": verdict}
        n = len(prov[ds])
        fb = sum(v["source"] == "neutral_fallback" for v in prov[ds].values())
        stats[ds] = {"pairs": n, "fallback": fb, "fallback_fraction": fb / n, "incomplete_bank": fb / n > threshold,
                     "sources": {s: sum(v["source"] == s for v in prov[ds].values())
                                 for s in ("generation", "retry", "regenerated_after_review", "neutral_fallback")},
                     "verdicts": {s: sum(v["verdict"] == s for v in prov[ds].values())
                                  for s in ("CONSISTENT", "MINOR_ISSUES", "MAJOR_CONTRADICTION", "REVIEW_UNAVAILABLE")}}
    tot = sum(s["pairs"] for s in stats.values())
    tfb = sum(s["fallback"] for s in stats.values())
    stats["total"] = {"pairs": tot, "fallback": tfb, "fallback_fraction": tfb / tot,
                      "incomplete_bank": tfb / tot > threshold}
    return ratings, prov, stats


def build_llm_banks(ratings, prov, stats):
    out = {}
    for ds in DATASETS_:
        fb = [p for p, v in prov[ds].items() if v["source"] == "neutral_fallback"]
        out[ds] = make_bank("llm", ds, class_names(ds), ratings[ds], fallback_pairs=fb,
                            meta={"model": scfg()["model"], "prompt_version": sp.GEN_PROMPT_VERSION,
                                  "review_prompt_version": sp.REV_PROMPT_VERSION, "provenance": prov[ds],
                                  "statistics": stats[ds]})
    return out


def paid_gate(cap):
    """Stage 07 Revised paid-execution gate -> (ok, reasons)."""
    from src.ugl_net.llm_teacher import openai_client as oc
    why = []
    a7 = yaml.safe_load(open(CFG_DIR / "stage07_revised_authorization.yaml"))
    if float(a7.get("max_additional_application_budget_usd", 0)) < cap:
        why.append("authorization record below the stage cap")
    if oc.credential_context(oc.load_authorization())["status"] == "NOT_ACCEPTED":
        why.append("credential context not accepted")
    if os.environ.get("UGL_ALLOW_PAID_API") != "1":
        why.append("UGL_ALLOW_PAID_API=1 not set for this process")
    s = scfg()
    if s["model"] not in s["model_allowlist"]:
        why.append("model not allowlisted")
    kc = oc.check_key_file(oc.key_path(tcfg()))
    if not kc["ok"]:
        why.append(f"key file: {kc['reason']}")
    pc = load_json(CFG_DIR / "stage07_revised_pricing_check.json", {})
    if not pc.get("matches_frozen_config_pricing"):
        why.append("pricing check missing or mismatched")
    return not why, why


def group_ids():
    return list(GROUP_IDS)


def private_records_path(name) -> Path:
    return KNOW / "generation" / name
