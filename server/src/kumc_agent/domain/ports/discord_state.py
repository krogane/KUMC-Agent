from __future__ import annotations

from typing import Protocol, Sequence

from kumc_agent.domain.models.discord_state import DiscordStateQuery, DiscordStateResult
from kumc_agent.domain.models.retrieval import AccessContext


class DiscordStatePort(Protocol):
    def query(self, queries: Sequence[DiscordStateQuery], *, access: AccessContext) -> DiscordStateResult:
        ...
