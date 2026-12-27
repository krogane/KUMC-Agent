from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from kumc_agent.infra.loaders.discord_lifecycle import DiscordLifecycleStore

logger = logging.getLogger(__name__)


class DiscordLoader:
    def __init__(
        self,
        *,
        bot_token: str,
        raw_dir: Path,
        source_guild_ids: list[int],
        tombstone_retention_days: int = 90,
        lifecycle_store: DiscordLifecycleStore | None = None,
        reference_metadata_enabled: bool = False,
        server_state_enabled: bool = False,
    ) -> None:
        self._bot_token = bot_token
        self._reference_metadata_enabled = reference_metadata_enabled
        self._server_state_enabled = server_state_enabled
        self._raw_dir = raw_dir
        self._source_guild_ids = source_guild_ids
        self._lifecycle_store = lifecycle_store or DiscordLifecycleStore(
            root_dir=self._raw_dir / "messages",
            tombstone_retention_days=tombstone_retention_days,
        )
        self._last_sync_id = ""

    def load(self) -> int:
        if not self._source_guild_ids:
            self._last_sync_id = self._lifecycle_store.publish_all_inactive(
                source_guild_ids=(),
                status="permission_lost",
                reason="source_guild_allow_list_empty",
            )
            return 0
        if not self._bot_token:
            self._last_sync_id = self._lifecycle_store.publish_all_inactive(
                source_guild_ids=self._source_guild_ids,
                status="quarantined",
                reason="discord_bot_token_missing",
            )
            return 0
        from kumc_agent.infra.loaders.discord_impl import (
            download_discord_messages,
        )

        stats = asyncio.run(
            download_discord_messages(
                token=self._bot_token,
                source_guild_ids=set(self._source_guild_ids),
                lifecycle_store=self._lifecycle_store,
                reference_metadata_enabled=self._reference_metadata_enabled,
                server_state_enabled=self._server_state_enabled,
            )
        )
        self._last_sync_id = str(getattr(stats, "sync_id", "") or "")
        return int(stats.messages)

    def current_sync_id(self) -> str:
        return self._lifecycle_store.current_sync_id() or self._last_sync_id

    def validate_index_artifacts(
        self,
        *,
        sync_id: str,
        chunks_path: Path,
        chunks_dir: Path,
    ) -> bool:
        return self._lifecycle_store.validate_index_artifacts(
            sync_id=sync_id,
            chunks_path=chunks_path,
            chunks_dir=chunks_dir,
        )

    def mark_index_published(
        self,
        *,
        snapshot_id: str,
        sync_id: str | None = None,
        chunks_path: Path | None = None,
        chunks_dir: Path | None = None,
    ) -> bool:
        target_sync_id = str(sync_id or "").strip() or self.current_sync_id()
        if not target_sync_id:
            return False
        try:
            marked = self._lifecycle_store.mark_index_published(
                sync_id=target_sync_id,
                snapshot_id=snapshot_id,
                chunks_path=chunks_path,
                chunks_dir=chunks_dir,
            )
            if not marked:
                logger.warning(
                    "Discord source generation was not marked published: sync_id=%s",
                    target_sync_id,
                )
        except Exception:
            # The derived index is already published at this point. Leaving the
            # source generation pending keeps changed channels fail-closed.
            logger.exception(
                "Failed to mark Discord source generation as index-published"
            )
            return False
        return marked
