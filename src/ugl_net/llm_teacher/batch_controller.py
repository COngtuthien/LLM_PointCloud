"""Batch API controller with persisted state (crash-safe, duplicate-safe, finite waiting).

Per batch a state file outputs/ugl_net/llm_teacher_openai/<phase>/batches/<key>.json moves through
  PREPARED -> RESERVED -> SUBMITTING -> SUBMITTED(batch_id) -> DOWNLOADED -> RECONCILED   (or FAILED / EXPIRED)
and is written BEFORE every network action. On restart a batch found in SUBMITTING without a batch id is first
looked up at the provider by its metadata tag (ugl_batch_key); it is never resubmitted blindly.
Results are joined by custom_id (the output order may differ from the input order); duplicates are flagged.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from src.ugl_net.llm_teacher import prompts
from src.ugl_net.llm_teacher.budget import estimate_tokens
from src.ugl_net.llm_teacher.openai_client import body_text_for_estimate, redact, request_body
from src.ugl_net.llm_teacher.response_validation import validate_response

TERMINAL_PROVIDER = ("completed", "failed", "expired", "cancelled")


def _save(p: Path, d: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, p)


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def build_lines(cfg, items):
    """items: list of (custom_id, taxonomy, payload, payload_hash) -> (jsonl lines, max input-token estimate)."""
    lines, est = [], 0
    te = cfg["budget"]["token_estimate"]
    for cid, tax, pay, _ in items:
        body = request_body(cfg, tax, pay)
        est = max(est, estimate_tokens(body_text_for_estimate(body), te["bytes_per_token"], te["margin"],
                                       te["overhead_tokens"]))
        lines.append(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/responses", "body": body}))
    if len({json.loads(x)["custom_id"] for x in lines}) != len(lines):
        raise ValueError("duplicate custom_id in batch")
    return lines, est


class BatchRun:
    def __init__(self, cfg, ledger, root: Path, key: str, kind: str, log=print):
        self.cfg, self.ledger, self.key, self.kind, self.log = cfg, ledger, key, kind, log
        self.dir = Path(root) / "batches"
        self.state_path = self.dir / f"{key}.json"

    @property
    def state(self):
        return _load(self.state_path)

    def prepare(self, items):
        if self.state is not None:
            return self.state
        lines, est = build_lines(self.cfg, items)
        inp = self.dir / f"{self.key}_input.jsonl"
        inp.parent.mkdir(parents=True, exist_ok=True)
        inp.write_text("\n".join(lines) + "\n")
        st = {"key": self.key, "kind": self.kind, "phase": "PREPARED", "n": len(lines), "input_file": inp.name,
              "custom_ids": [i[0] for i in items], "payload_hashes": [i[3] for i in items],
              "input_tokens_est_max": est, "max_output_tokens": self.cfg["max_output_tokens"],
              "model": self.cfg["model"], "prompt_version": prompts.PROMPT_VERSION, "batch_id": None,
              "input_file_id": None, "created": time.time(), "history": []}
        _save(self.state_path, st)
        return st

    def _phase(self, st, phase, **kw):
        st.update(phase=phase, **kw)
        st["history"].append([phase, time.time()])
        _save(self.state_path, st)

    def reserve(self):
        st = self.state
        if st["phase"] != "PREPARED":
            return st
        if self.key in self.ledger.entries():      # crash between the ledger write and the state write
            self._phase(st, "RESERVED", note="reservation found in ledger after restart")
            return st
        self.ledger.reserve(self.key, kind=self.kind, mode="batch", model=st["model"],
                            prompt_version=st["prompt_version"], input_tokens_est=st["input_tokens_est_max"],
                            max_output_tokens=st["max_output_tokens"], n_requests=st["n"],
                            custom_ids=st["custom_ids"], payload_hashes=st["payload_hashes"])
        self._phase(st, "RESERVED")
        return st

    def _find_existing(self, client):
        """Provider-side lookup by metadata tag (recovery of an interrupted submission)."""
        after = None
        for _ in range(20):
            page = client.batches.list(limit=100, after=after) if after else client.batches.list(limit=100)
            data = list(page.data)
            for b in data:
                if (getattr(b, "metadata", None) or {}).get("ugl_batch_key") == self.key:
                    return b
            if not getattr(page, "has_more", False) or not data:
                return None
            after = data[-1].id
        return None

    def submit(self, client):
        st = self.state
        if st["phase"] == "SUBMITTING":
            b = self._find_existing(client)
            if b is not None:
                self._phase(st, "SUBMITTED", batch_id=b.id)
                self.ledger.submitted(self.key, [b.id])
                return st
            raise RuntimeError(f"batch {self.key} interrupted during submission and not found at the provider: "
                               "manual reconciliation required before any resubmission")
        if st["phase"] != "RESERVED":
            return st
        self._phase(st, "SUBMITTING")
        f = client.files.create(file=open(self.dir / st["input_file"], "rb"), purpose="batch")
        st["input_file_id"] = f.id
        _save(self.state_path, st)
        b = client.batches.create(input_file_id=f.id, endpoint="/v1/responses",
                                  completion_window=self.cfg["batch"]["completion_window"],
                                  metadata={"ugl_batch_key": self.key},
                                  output_expires_after={"anchor": "created_at",
                                                        "seconds": int(self.cfg["batch"]["output_expires_after_s"])})
        self._phase(st, "SUBMITTED", batch_id=b.id)
        self.ledger.submitted(self.key, [b.id])
        self.log(f"batch {self.key} submitted ({st['n']} requests)")
        return st

    def poll(self, client):
        st = self.state
        if st["phase"] != "SUBMITTED":
            return st
        b = client.batches.retrieve(st["batch_id"])
        st["provider_status"] = b.status
        st["request_counts"] = getattr(b.request_counts, "model_dump", lambda: None)() if b.request_counts else None
        _save(self.state_path, st)
        if b.status in TERMINAL_PROVIDER:
            outp, errp = self.dir / f"{self.key}_output.jsonl", self.dir / f"{self.key}_errors.jsonl"
            if b.output_file_id:
                outp.write_bytes(client.files.content(b.output_file_id).read())
            if b.error_file_id:
                errp.write_bytes(client.files.content(b.error_file_id).read())
            self._phase(st, "DOWNLOADED", provider_status=b.status, output_file_id=b.output_file_id,
                        error_file_id=b.error_file_id)
        return st

    def results(self):
        """custom_id -> validated record (joined by id, never by line order)."""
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
                cid = o.get("custom_id")
                if cid in seen:
                    dups.append(cid)
                    continue
                seen.add(cid)
                resp = o.get("response") or {}
                body = resp.get("body") if resp.get("status_code") == 200 else None
                r = validate_response(body, o.get("error") or (None if body else {"code": resp.get("status_code")}))
                r["provider_request_id"] = resp.get("request_id")
                recs[cid] = r
        expected = set(st["custom_ids"])
        for cid in expected - set(recs):
            recs[cid] = {"status": "MISSING", "reason": "no output line", "usage": None, "decision": None}
        unknown = sorted(set(recs) - expected)
        return recs, {"duplicates": dups, "unknown_ids": unknown}

    def reconcile(self):
        st = self.state
        if st["phase"] != "DOWNLOADED":
            return st
        recs, chk = self.results()
        if chk["unknown_ids"]:
            raise RuntimeError(f"batch {self.key}: unknown custom ids in output")
        it = sum((r.get("usage") or {}).get("input_tokens", 0) for r in recs.values())
        ot = sum((r.get("usage") or {}).get("output_tokens", 0) for r in recs.values())
        rt = sum((r.get("usage") or {}).get("reasoning_tokens", 0) for r in recs.values())
        cost = self.ledger.reconcile(self.key, mode="batch", input_tokens=it, output_tokens=ot, reasoning_tokens=rt,
                                     reconciliation="batch usage summed over output lines")
        self._phase(st, "RECONCILED", actual_usd=cost, duplicates=chk["duplicates"],
                    status_counts={s: sum(r["status"] == s for r in recs.values()) for s in
                                   sorted({r["status"] for r in recs.values()})})
        return st

    def cleanup_provider_files(self, client):
        """Delete provider-side input/output/error files after local verification (provider retention still applies)."""
        st = self.state
        if "provider_files_deleted" in st:
            return
        done = []
        for k in ("input_file_id", "output_file_id", "error_file_id"):
            fid = st.get(k)
            if fid:
                try:
                    client.files.delete(fid)
                    done.append(k)
                except Exception as e:  # noqa: BLE001
                    self.log(f"file cleanup {k} failed: {redact(e)[:200]}")
        st["provider_files_deleted"] = done
        _save(self.state_path, st)
