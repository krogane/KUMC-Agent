from __future__ import annotations

from typing import Protocol


class DiscordSourceStatusPort(Protocol):
    """Read the current lifecycle state for a Discord source channel."""

    def channel_status(
        self,
        *,
        guild_id: str,
        channel_id: str,
        source_revision: str | None = None,
    ) -> str | None:
        ...

    def resource_status(self, *, guild_id: str, kind: str, scope_id: str, revision: str) -> str:
        ...

    def resource_inventory(self, *, guild_id: str, kind: str) -> dict[str, str]:
        """Return scope IDs and lifecycle signatures, excluding observation time."""
        ...
