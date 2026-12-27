from __future__ import annotations

from typing import Mapping


PUBLIC_SOURCE_TYPES = frozenset(
    {"hatenablog", "crafters_colony", "x_posts"}
)
DRIVE_SOURCE_TYPES = frozenset({"docs", "sheets", "google_drive", "drive"})
DISCORD_SOURCE_TYPES = frozenset({"messages", "discord_message", "discord", "discord_state"})
PROTECTED_SOURCE_TYPES = DRIVE_SOURCE_TYPES | DISCORD_SOURCE_TYPES


def default_access_scope(
    *,
    source_type: str,
    guild_id: str = "",
) -> dict[str, object]:
    normalized_source = str(source_type or "").strip().lower()
    normalized_guild = str(guild_id or "").strip()
    if normalized_source in PUBLIC_SOURCE_TYPES:
        return {"visibility": "public"}
    if normalized_source in DRIVE_SOURCE_TYPES:
        return {"visibility": "allowed_guilds"}
    if normalized_source in DISCORD_SOURCE_TYPES:
        if normalized_guild:
            return {
                "visibility": "allowed_guilds",
                "source_guild_id": normalized_guild,
            }
        return {"visibility": "admin"}
    return {"visibility": "admin"}


def access_scope_from_metadata(
    metadata: Mapping[str, object] | None,
    *,
    source_type: str,
) -> dict[str, object]:
    values = metadata or {}
    scope = values.get("access_scope")
    if isinstance(scope, dict):
        return {str(key): item for key, item in scope.items()}
    return default_access_scope(
        source_type=source_type,
        guild_id=str(values.get("guild_id") or ""),
    )
