"""Bind retained conversation state to the authenticated access boundary."""
from __future__ import annotations

import hashlib
import json

from kumc_agent.domain.models.retrieval import AccessContext


def scoped_history_key(scope: str | int | None, access: AccessContext,
                       *, source_revision: object = None) -> str:
    principal = access.as_dict()
    principal["role_ids"] = sorted(set(access.role_ids))
    payload = {"principal": principal, "source_revision": source_revision}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return f"{str(scope or 'default').strip() or 'default'}:access:{digest}"
