"""Crash-safe application-side API budget ledger (NOT a guarantee against provider-side billing overages).

Ledger = append-only JSON-lines event log (fsync after every write) + an exclusive file lock. The current state of
every entry is the fold of its events, so an interrupted process never loses a reservation:

  reserve   -> status RESERVED  (written BEFORE any network call; holds the worst-case cost)
  submitted -> status SUBMITTED (request/batch id known; reservation still held)
  ambiguous -> status AMBIGUOUS (timeout / crash with unknown outcome; reservation still held)
  reconcile -> status RECONCILED with actual tokens and cost (reservation released, actual cost counted)
  release   -> status RELEASED  (provably never sent, e.g. failed before the network call; cost 0)

Admission rule (checked under the lock, before every request / batch submission):
  reconciled_cost + unresolved_reservations + new_maximum_cost + safety_reserve <= authorized_application_budget
Worst-case cost = estimated input tokens x input price + max_output_tokens x output price (reasoning tokens are
billed as output and are bounded by max_output_tokens); cached-input discounts are never assumed.
"""
from __future__ import annotations

import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

UNRESOLVED = ("RESERVED", "SUBMITTED", "AMBIGUOUS")
TERMINAL = ("RECONCILED", "RELEASED")


class BudgetExceeded(RuntimeError):
    pass


class LedgerError(RuntimeError):
    pass


@contextmanager
def _file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+")
    try:
        try:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        except ImportError:  # Windows (private execution context)
            import msvcrt
            f.seek(0)
            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.2)
        yield
    finally:
        try:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_UN)
        except ImportError:
            import msvcrt
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        f.close()


def estimate_tokens(text: str, bytes_per_token: float = 2.0, margin: float = 1.15, overhead: int = 64) -> int:
    """Conservative upper estimate WITHOUT a tokenizer: English/JSON averages ~3-4 bytes per token, so 2 bytes per
    token over-estimates; a further 15 % margin and a fixed per-request overhead are added."""
    return int(math.ceil(len(text.encode("utf-8")) / bytes_per_token * margin)) + int(overhead)


def price_for(pricing: dict, mode: str, input_tokens: int) -> tuple[float, float]:
    """USD per token (input, output) for `mode` in {'standard', 'batch'}; long-context multipliers applied."""
    p = pricing[mode]
    ip, op = p["input"] / 1e6, p["output"] / 1e6
    if input_tokens > pricing.get("long_context_threshold_tokens", 10 ** 12):
        ip *= pricing.get("long_context_input_multiplier", 2.0)
        op *= pricing.get("long_context_output_multiplier", 1.5)
    return ip, op


def worst_case_cost(pricing, mode, input_tokens_est: int, max_output_tokens: int) -> float:
    ip, op = price_for(pricing, mode, input_tokens_est)
    return input_tokens_est * ip + max_output_tokens * op


def actual_cost(pricing, mode, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> float:
    """Actual estimated cost from reported usage. output_tokens already INCLUDE reasoning tokens (Responses API
    usage.output_tokens); cached input is conservatively charged at the full input price."""
    ip, op = price_for(pricing, mode, input_tokens)
    return input_tokens * ip + output_tokens * op


class BudgetLedger:
    def __init__(self, path, authorized_budget_usd: float, safety_reserve_usd: float, pricing: dict):
        self.path = Path(path)
        self.lock = self.path.with_suffix(self.path.suffix + ".lock")
        self.authorized = float(authorized_budget_usd)
        self.reserve_usd = float(safety_reserve_usd)
        self.pricing = pricing
        if self.authorized <= 0 or self.reserve_usd < 0:
            raise LedgerError("invalid budget configuration")

    # ------------------------------------------------------------------ io
    def _append(self, ev: dict):
        ev = dict(ev, t=time.time())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _events(self):
        if not self.path.exists():
            return []
        out = []
        with open(self.path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    # a torn final line after a crash: everything before it is intact (fsync per event)
                    rest = f.read()
                    if rest.strip():
                        raise LedgerError(f"corrupt ledger line {i + 1} followed by more data")
                    break
        return out

    def entries(self) -> dict:
        st: dict = {}
        for ev in self._events():
            k = ev["entry_id"]
            if ev["event"] == "reserve":
                if k in st:
                    raise LedgerError(f"duplicate reservation {k}")
                st[k] = {**{x: ev.get(x) for x in ("entry_id", "kind", "mode", "model", "prompt_version",
                                                    "pricing_version", "custom_ids", "payload_hashes",
                                                    "input_tokens_est", "max_output_tokens", "n_requests",
                                                    "reserved_usd", "note")},
                         "status": "RESERVED", "retry_count": 0, "actual_usd": 0.0, "input_tokens": 0,
                         "output_tokens": 0, "reasoning_tokens": 0, "provider_ids": [], "reconciliation": None}
                continue
            e = st.get(k)
            if e is None:
                raise LedgerError(f"event for unknown entry {k}")
            if e["status"] in TERMINAL:
                raise LedgerError(f"event after terminal state for {k}")
            if ev["event"] == "submitted":
                e["status"] = "SUBMITTED"
                e["provider_ids"] = sorted(set(e["provider_ids"]) | set(ev.get("provider_ids", [])))
            elif ev["event"] == "ambiguous":
                e["status"] = "AMBIGUOUS"
                e["note"] = ev.get("note")
            elif ev["event"] == "retry":
                e["retry_count"] += 1
            elif ev["event"] == "reconcile":
                e.update(status="RECONCILED", actual_usd=float(ev["actual_usd"]), input_tokens=ev["input_tokens"],
                         output_tokens=ev["output_tokens"], reasoning_tokens=ev.get("reasoning_tokens", 0),
                         reconciliation=ev.get("reconciliation", "usage_reported"))
            elif ev["event"] == "release":
                e.update(status="RELEASED", reconciliation=ev.get("reason"))
            else:
                raise LedgerError(f"unknown event {ev['event']}")
        return st

    def summary(self) -> dict:
        st = self.entries()
        rec = sum(e["actual_usd"] for e in st.values() if e["status"] == "RECONCILED")
        unres = sum(e["reserved_usd"] for e in st.values() if e["status"] in UNRESOLVED)
        avail = self.authorized - self.reserve_usd - rec - unres
        return {"authorized_application_budget_usd": self.authorized, "safety_reserve_usd": self.reserve_usd,
                "reconciled_cost_usd": rec, "unresolved_reservations_usd": unres,
                "remaining_safe_budget_usd": max(avail, 0.0),
                "entries": len(st), "unresolved_entries": sum(e["status"] in UNRESOLVED for e in st.values()),
                "input_tokens": sum(e["input_tokens"] for e in st.values()),
                "output_tokens": sum(e["output_tokens"] for e in st.values()),
                "reasoning_tokens": sum(e["reasoning_tokens"] for e in st.values()),
                "note": "application-side estimate; NOT the provider balance and NOT a billing hard stop"}

    # ------------------------------------------------------------------ operations
    def reserve(self, entry_id: str, *, kind: str, mode: str, model: str, prompt_version: str, input_tokens_est: int,
                max_output_tokens: int, n_requests: int = 1, custom_ids=(), payload_hashes=(), note=None) -> float:
        """Atomically admit and record a worst-case reservation; raises BudgetExceeded (nothing recorded)."""
        cost = n_requests * worst_case_cost(self.pricing, mode, input_tokens_est, max_output_tokens)
        with _file_lock(self.lock):
            st = self.entries()
            if entry_id in st:
                raise LedgerError(f"entry {entry_id} already exists (duplicate submission prevented)")
            dup = set(custom_ids) & {c for e in st.values() if e["status"] != "RELEASED" for c in (e["custom_ids"] or [])}
            if dup:
                raise LedgerError(f"custom ids already reserved/sent: {sorted(dup)[:5]}")
            s = self.summary()
            if s["reconciled_cost_usd"] + s["unresolved_reservations_usd"] + cost + self.reserve_usd > self.authorized + 1e-12:
                raise BudgetExceeded(f"reservation {cost:.4f} USD exceeds remaining safe budget "
                                     f"{s['remaining_safe_budget_usd']:.4f} USD")
            self._append({"event": "reserve", "entry_id": entry_id, "kind": kind, "mode": mode, "model": model,
                          "prompt_version": prompt_version, "pricing_version": self.pricing.get("version"),
                          "custom_ids": list(custom_ids), "payload_hashes": list(payload_hashes),
                          "input_tokens_est": int(input_tokens_est), "max_output_tokens": int(max_output_tokens),
                          "n_requests": int(n_requests), "reserved_usd": cost, "note": note})
        return cost

    def _event(self, entry_id, event, **kw):
        with _file_lock(self.lock):
            st = self.entries()
            if entry_id not in st:
                raise LedgerError(f"unknown entry {entry_id}")
            if st[entry_id]["status"] in TERMINAL:
                raise LedgerError(f"entry {entry_id} already {st[entry_id]['status']}")
            self._append({"event": event, "entry_id": entry_id, **kw})

    def submitted(self, entry_id, provider_ids):
        self._event(entry_id, "submitted", provider_ids=list(provider_ids))

    def ambiguous(self, entry_id, note):
        self._event(entry_id, "ambiguous", note=note)

    def retry(self, entry_id):
        if self.entries()[entry_id]["retry_count"] >= 2:
            raise LedgerError("at most two retries per entry")
        self._event(entry_id, "retry")

    def reconcile(self, entry_id, *, mode, input_tokens, output_tokens, reasoning_tokens=0, cached_input_tokens=0,
                  reconciliation="usage_reported"):
        cost = actual_cost(self.pricing, mode, input_tokens, output_tokens, cached_input_tokens)
        self._event(entry_id, "reconcile", input_tokens=int(input_tokens), output_tokens=int(output_tokens),
                    reasoning_tokens=int(reasoning_tokens), actual_usd=cost, reconciliation=reconciliation)
        return cost

    def release(self, entry_id, reason):
        """Only for requests that provably never reached the network."""
        self._event(entry_id, "release", reason=reason)

    def export_json(self, path):
        st = self.entries()
        out = {"summary": self.summary(), "entries": list(st.values())}
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=1))
        os.replace(tmp, p)
        return out
