from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.domain.ports.source_lifecycle import DiscordSourceStatusPort
from kumc_agent.domain.policies.access_scope import (
    DISCORD_SOURCE_TYPES,
    DRIVE_SOURCE_TYPES,
    PROTECTED_SOURCE_TYPES,
    PUBLIC_SOURCE_TYPES,
)

_DENIED_INDEX_STATUSES = frozenset({"deleted", "quarantined", "permission_lost"})


@dataclass(frozen=True)
class RagAccessFilter:
    """Independent source- and question-Guild ACL for the legacy service.

    Drive content is shared by every configured question Guild. Discord content
    is limited to configured source Guilds, then shared by every configured
    question Guild. Channel/thread IDs remain provenance-only metadata.
    """

    source_guild_ids: tuple[str, ...] = tuple()
    question_guild_ids: tuple[str, ...] = tuple()
    discord_source_status: DiscordSourceStatusPort | None = None

    def allow_chunk(self, chunk: Chunk, *, access: AccessContext) -> bool:
        return self.allow_metadata(chunk.metadata or {}, access=access)

    def allow_metadata(
        self,
        metadata: dict[str, object],
        *,
        access: AccessContext,
    ) -> bool:
        if self._is_hard_denied(metadata):
            return False

        source_type = str(metadata.get("source_type") or "").strip().lower()
        scope = metadata.get("access_scope")
        if not isinstance(scope, dict):
            # Public sources remain queryable for local/public callers. Missing
            # scope on protected content is always fail-closed.
            return source_type in PUBLIC_SOURCE_TYPES
        if not self._scope_matches_source_policy(
            source_type=source_type,
            scope=scope,
        ):
            return False
        if not self._discord_lifecycle_allows(
            source_type=source_type,
            metadata=metadata,
            scope=scope,
        ):
            return False
        if not self._source_guild_is_allowed(source_type=source_type, scope=scope):
            return False
        return self._allow_scope(scope, access=access)

    def _discord_lifecycle_allows(
        self,
        *,
        source_type: str,
        metadata: dict[str, object],
        scope: dict[str, object],
    ) -> bool:
        if source_type == "discord_state" and self.discord_source_status is None:
            return False
        if source_type not in DISCORD_SOURCE_TYPES or self.discord_source_status is None:
            return True
        if source_type == "discord_state":
            from kumc_agent.infra.loaders.discord_state_store import resource_dependency
            # Aggregates may depend on several guilds and on both roles and members.
            dependencies = metadata.get("discord_state_dependencies")
            try:
                dependencies = dependencies if isinstance(dependencies, list) else [resource_dependency(metadata)]
                if not dependencies:
                    return False
                for dep in dependencies:
                    if str(dep["guild_id"]) not in self.source_guild_ids:
                        return False
                    if self.discord_source_status.resource_status(**dep) != "active":
                        return False
                for inventory in metadata.get("discord_state_inventories", []):
                    if str(inventory["guild_id"]) not in self.source_guild_ids:
                        return False
                    if self.discord_source_status.resource_inventory(
                        guild_id=inventory["guild_id"], kind=inventory["kind"]
                    ) != inventory["scopes"]:
                        return False
                return True
            except Exception:
                return False
        guild_id = str(
            metadata.get("guild_id") or scope.get("source_guild_id") or ""
        ).strip()
        channel_id = str(metadata.get("channel_id") or "").strip()
        source_revision = str(
            metadata.get("source_channel_revision") or ""
        ).strip()
        try:
            status = self.discord_source_status.channel_status(
                guild_id=guild_id,
                channel_id=channel_id,
                source_revision=source_revision,
            )
        except Exception:
            return False
        if status is None:
            return True
        return str(status).strip().lower() == "active"

    def filter_chunks(
        self,
        chunks: Sequence[Chunk],
        *,
        access: AccessContext,
    ) -> list[Chunk]:
        return [chunk for chunk in chunks if self.allow_chunk(chunk, access=access)]

    @staticmethod
    def _is_hard_denied(metadata: dict[str, object]) -> bool:
        redaction_policy = str(metadata.get("redaction_policy") or "").strip().lower()
        if redaction_policy == "deny":
            return True
        index_status = str(metadata.get("index_status") or "").strip().lower()
        return index_status in _DENIED_INDEX_STATUSES

    @staticmethod
    def _scope_matches_source_policy(
        *,
        source_type: str,
        scope: dict[str, object],
    ) -> bool:
        raw_visibility = scope.get("visibility")
        if not isinstance(raw_visibility, str) or not raw_visibility.strip():
            return False
        visibility = raw_visibility.strip().lower()
        if source_type in PUBLIC_SOURCE_TYPES:
            return visibility == "public"
        if source_type in DRIVE_SOURCE_TYPES:
            return visibility in {"allowed_guilds", "admin"}
        if source_type in DISCORD_SOURCE_TYPES:
            if visibility == "admin":
                return True
            if visibility != "allowed_guilds":
                return False
            return bool(str(scope.get("source_guild_id") or "").strip())
        return visibility == "admin"

    def _allow_scope(
        self,
        scope: dict[str, object],
        *,
        access: AccessContext,
    ) -> bool:
        visibility = str(scope.get("visibility") or "admin").strip().lower()
        if visibility == "public":
            return True
        if access.is_admin:
            return True
        if visibility == "admin":
            return False
        if visibility != "allowed_guilds":
            return False

        question_guilds = {
            str(guild_id).strip()
            for guild_id in self.question_guild_ids
            if str(guild_id).strip()
        }
        request_guild = str(access.guild_id or "").strip()
        return bool(question_guilds and request_guild in question_guilds)

    def _source_guild_is_allowed(
        self,
        *,
        source_type: str,
        scope: dict[str, object],
    ) -> bool:
        if source_type not in DISCORD_SOURCE_TYPES:
            return True
        source_guilds = {
            str(guild_id).strip()
            for guild_id in self.source_guild_ids
            if str(guild_id).strip()
        }
        source_guild = str(scope.get("source_guild_id") or "").strip()
        return bool(source_guilds and source_guild in source_guilds)


def is_protected_source_type(source_type: str) -> bool:
    return str(source_type or "").strip().lower() in PROTECTED_SOURCE_TYPES
