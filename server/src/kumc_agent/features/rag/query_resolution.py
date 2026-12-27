"""Use only an explicit contextual rewrite, keeping the original generation query."""
from __future__ import annotations

from collections.abc import Sequence
import re

from kumc_agent.domain.models.routing import RoutingDecision
from kumc_agent.features.rag.priority_context import drive_file_ids

_EXPLICIT_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


def resolve_retrieval_query(*, query: str, decision: RoutingDecision,
                            history: Sequence[object] | None, enabled: bool) -> str:
    candidate = decision.standalone_query.strip()
    if not enabled or not history or not decision.use_additional_memory or not candidate:
        return query
    # Never accept a rewrite which silently drops an explicit year in a correction.
    if not set(_EXPLICIT_YEAR.findall(query)).issubset(_EXPLICIT_YEAR.findall(candidate)):
        return query
    if not set(drive_file_ids(query)).issubset(drive_file_ids(candidate)):
        return query
    return candidate
