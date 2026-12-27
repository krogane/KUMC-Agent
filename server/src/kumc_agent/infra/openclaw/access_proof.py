from __future__ import annotations

from collections.abc import Mapping
import hashlib
import hmac
import json
import secrets


ACCESS_CONTEXT_SIGNING_KEY_ENV = "KUMC_OPENCLAW_ACCESS_CONTEXT_SIGNING_KEY"
RAG_ACCESS_CONTEXT_ENV = "KUMC_OPENCLAW_RAG_ACCESS_CONTEXT"
RAG_ACCESS_CONTEXT_PROOF_ENV = "KUMC_OPENCLAW_RAG_ACCESS_CONTEXT_PROOF"


def generate_access_context_signing_key() -> str:
    return secrets.token_urlsafe(32)


def sign_access_context(
    access_context: Mapping[str, object],
    *,
    signing_key: str,
) -> str:
    key = str(signing_key or "").encode("utf-8")
    if not key:
        return ""
    payload = _canonical_access_context(access_context)
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def verify_access_context_proof(
    access_context: Mapping[str, object],
    *,
    signing_key: str,
    proof: str,
) -> bool:
    provided = str(proof or "").strip().lower()
    if not provided:
        return False
    expected = sign_access_context(access_context, signing_key=signing_key)
    return bool(expected and hmac.compare_digest(expected, provided))


def _canonical_access_context(access_context: Mapping[str, object]) -> bytes:
    return json.dumps(
        dict(access_context),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
