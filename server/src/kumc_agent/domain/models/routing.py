from __future__ import annotations

from dataclasses import dataclass, field
from kumc_agent.domain.models.discord_state import DiscordStateQuery


@dataclass(frozen=True)
class RoutingDecision:
    target_model: str
    recency_mode: str = "off"
    material_names: list[str] = field(default_factory=list)
    use_additional_memory: bool = False
    standalone_query: str = ""
    discord_queries: list[DiscordStateQuery] = field(default_factory=list)
