"""OpenAI Responses API access for the offline teacher.

Credential handling: the key is read from a private file (default ~/.config/ugl-net/openai_api_key) INSIDE the
process and passed to the SDK object only. It is never printed, logged, written to configs/notebooks, placed in
process arguments, or exported to child processes. File mode must be 0600 and the parent directory 0700.

Additional gates before ANY dataset-derived request (paid_execution_allowed):
  * configs/ugl_net/teacher_authorization.yaml written by the user with, per dataset,
    external_processing_authorized: true (+ determined_by, date, basis), and
    private_execution_context_confirmed: true, OR an explicit owner record accepting the shared-account credential
    risk (owner_risk_acceptance; the private flag is never set on the owner's behalf);
  * the environment variable UGL_ALLOW_PAID_API=1 for the controller process;
  * the exact model allowlist.
The SDK is created with max_retries=0: every retry is an explicit, ledger-accounted decision.
"""
from __future__ import annotations

import os
import re
import stat
from pathlib import Path

import yaml

from src.ugl_net.llm_teacher import prompts, schema
from src.ugl_net.llm_teacher.payload import canonical

KEY_RE = re.compile(r"sk-[A-Za-z0-9_\-]{8,}")
AUTH_FILE = Path(__file__).resolve().parents[3] / "configs/ugl_net/teacher_authorization.yaml"


class CredentialError(RuntimeError):
    pass


class NotAuthorized(RuntimeError):
    pass


def redact(text) -> str:
    return KEY_RE.sub("sk-***REDACTED***", str(text))


def key_path(cfg) -> Path:
    return Path(os.path.expanduser(os.environ.get("UGL_OPENAI_KEY_FILE", cfg.get("key_file",
                                                                                "~/.config/ugl-net/openai_api_key"))))


def check_key_file(p: Path) -> dict:
    """Metadata-only check (the key is not read)."""
    if not p.exists():
        return {"exists": False, "ok": False, "reason": "missing"}
    if os.name == "nt":
        return {"exists": True, "ok": True, "reason": "windows ACLs (not mode-checked)"}
    st, dst = p.stat(), p.parent.stat()
    ok = (stat.S_IMODE(st.st_mode) & 0o077) == 0 and (stat.S_IMODE(dst.st_mode) & 0o077) == 0
    return {"exists": True, "ok": ok, "mode": oct(stat.S_IMODE(st.st_mode)), "dir_mode": oct(stat.S_IMODE(dst.st_mode)),
            "owner_uid": st.st_uid, "process_uid": os.getuid(),
            "reason": None if ok else "key file or its directory is group/world accessible"}


def read_key(cfg) -> str:
    p = key_path(cfg)
    chk = check_key_file(p)
    if not chk["ok"]:
        raise CredentialError(f"API key file not usable: {chk['reason']}")
    k = p.read_text().strip()
    if not k or any(c.isspace() for c in k):
        raise CredentialError("API key file is empty or malformed")
    return k


def load_authorization(path: Path = AUTH_FILE) -> dict:
    if not path.exists():
        return {"datasets": {}, "private_execution_context_confirmed": False, "_missing": True}
    return yaml.safe_load(path.read_text()) or {}


def dataset_authorized(auth: dict, ds: str) -> tuple[bool, str]:
    d = (auth.get("datasets") or {}).get(ds) or {}
    if d.get("external_processing_authorized") is not True:
        return False, "external processing not authorised in teacher_authorization.yaml"
    for k in ("determined_by", "date", "basis"):
        if not d.get(k):
            return False, f"authorisation record incomplete ({k} missing)"
    return True, "authorised by user record"


def credential_context(auth: dict) -> dict:
    """PRIVATE (confirmed private context) / OWNER_ACCEPTED_SHARED_ACCOUNT_RISK (explicit, complete owner record) /
    NOT_ACCEPTED. The private-context flag is never inferred from the owner's risk acceptance."""
    if auth.get("private_execution_context_confirmed") is True:
        return {"status": "PRIVATE"}
    ra = auth.get("owner_risk_acceptance") or {}
    if ra.get("shared_account_credential_risk_accepted") is True and all(ra.get(k) for k in ("accepted_by", "date",
                                                                                            "scope")):
        return {"status": "OWNER_ACCEPTED_SHARED_ACCOUNT_RISK", "accepted_by": ra["accepted_by"], "date": ra["date"],
                "scope": ra["scope"], "private_execution_context": False}
    return {"status": "NOT_ACCEPTED"}


def paid_execution_allowed(cfg, auth: dict, ds: str) -> tuple[bool, list[str]]:
    why = []
    ok, msg = dataset_authorized(auth, ds)
    if not ok:
        why.append(f"{ds}: {msg}")
    if credential_context(auth)["status"] == "NOT_ACCEPTED":
        why.append("private execution context not confirmed (shared Linux account exposes the key file)")
    if os.environ.get("UGL_ALLOW_PAID_API") != "1":
        why.append("UGL_ALLOW_PAID_API=1 not set for this process")
    if cfg["model"] not in cfg["model_allowlist"]:
        why.append("model not in allowlist")
    kc = check_key_file(key_path(cfg))
    if not kc["ok"]:
        why.append(f"key file: {kc['reason']}")
    return not why, why


def request_body(cfg, taxonomy: str, payload: dict, reasoning_effort: str | None = None,
                 max_output_tokens: int | None = None) -> dict:
    """Responses API body. store=False; no tools; strict JSON schema; the payload is the only user content."""
    if cfg["model"] not in cfg["model_allowlist"]:
        raise NotAuthorized(f"model {cfg['model']} not in allowlist")
    return {"model": cfg["model"], "instructions": prompts.instructions(taxonomy),
            "input": [{"role": "user", "content": [{"type": "input_text", "text": canonical(payload)}]}],
            "text": schema.text_format(), "reasoning": {"effort": reasoning_effort or cfg["reasoning_effort"]},
            "max_output_tokens": int(max_output_tokens or cfg["max_output_tokens"]), "store": False}


def body_text_for_estimate(body: dict) -> str:
    import json
    return json.dumps(body, sort_keys=True)


def make_client(cfg):
    """OpenAI SDK client with automatic retries disabled. Imported lazily: inference code never imports this."""
    try:
        from openai import OpenAI
    except ImportError as e:  # pragma: no cover
        raise CredentialError("openai SDK not installed in the teacher environment") from e
    return OpenAI(api_key=read_key(cfg), max_retries=0, timeout=float(cfg.get("request_timeout_s", 120)))


def sdk_version() -> str | None:
    try:
        import openai
        return openai.__version__
    except ImportError:
        return None


def single_request(client, ledger, cfg, entry_id, custom_id, taxonomy, payload, phash, *, reasoning_effort=None,
                   max_output_tokens=None, kind="prompt_development"):
    """One synchronous (Standard-priced) request with a worst-case reservation recorded BEFORE the call.
    Network errors with unknown outcome -> AMBIGUOUS (reservation kept, never blindly retried)."""
    from src.ugl_net.llm_teacher.budget import estimate_tokens
    body = request_body(cfg, taxonomy, payload, reasoning_effort, max_output_tokens)
    te = cfg["budget"]["token_estimate"]
    est = estimate_tokens(body_text_for_estimate(body), te["bytes_per_token"], te["margin"], te["overhead_tokens"])
    ledger.reserve(entry_id, kind=kind, mode="standard", model=cfg["model"], prompt_version=prompts.PROMPT_VERSION,
                   input_tokens_est=est, max_output_tokens=body["max_output_tokens"], custom_ids=[custom_id],
                   payload_hashes=[phash])
    try:
        resp = client.responses.create(**body)
    except Exception as e:  # noqa: BLE001
        name = type(e).__name__
        if getattr(e, "status_code", None) in (400, 401, 403, 404, 409, 422, 429):
            ledger.reconcile(entry_id, mode="standard", input_tokens=0, output_tokens=0,
                             reconciliation=f"rejected by API ({e.status_code}) before generation; not billed")
        else:   # connection drop, timeout, 5xx: the request may have been processed -> keep the reservation
            ledger.ambiguous(entry_id, f"{name}: {redact(e)[:200]}")
        return {"error": {"type": name, "message": redact(e)[:500], "status_code": getattr(e, "status_code", None)}}
    body_out = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
    ledger.submitted(entry_id, [body_out.get("id")])
    u = body_out.get("usage") or {}
    ledger.reconcile(entry_id, mode="standard", input_tokens=u.get("input_tokens", 0),
                     output_tokens=u.get("output_tokens", 0),
                     reasoning_tokens=(u.get("output_tokens_details") or {}).get("reasoning_tokens", 0))
    return {"response": body_out}
