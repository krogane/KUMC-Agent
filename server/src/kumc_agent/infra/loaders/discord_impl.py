from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone

import discord

from kumc_agent.domain.policies.access_scope import default_access_scope
from kumc_agent.infra.loaders.discord_lifecycle import (
    DiscordLifecycleStore,
    DiscordSyncSession,
)
from kumc_agent.utils.hashing import stable_hash
from kumc_agent.infra.loaders.discord_references import message_reference_metadata, append_reference_text

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_USER_MENTION_RE = re.compile(r"<@!?(\d+)>")


@dataclass
class FetchStats:
    guilds: int = 0
    channels: int = 0
    messages: int = 0
    new_messages: int = 0
    edited_messages: int = 0
    deleted_messages: int = 0
    permission_lost_channels: int = 0
    quarantined_channels: int = 0
    sync_id: str = ""


def _strip_urls(text: str) -> str:
    if not text:
        return ""
    cleaned = _URL_RE.sub("", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _is_human_message(message: discord.Message) -> bool:
    author = message.author
    if author is None:
        return False
    if getattr(author, "bot", False):
        return False
    if message.webhook_id is not None:
        return False
    try:
        if message.is_system():
            return False
    except AttributeError:
        pass
    message_type = getattr(message, "type", None)
    if message_type is not None:
        allowed_types = {discord.MessageType.default}
        if hasattr(discord.MessageType, "reply"):
            allowed_types.add(discord.MessageType.reply)
        if message_type not in allowed_types:
            return False
    return True


def _channel_metadata(
    *,
    guild: discord.Guild,
    channel: discord.abc.GuildChannel | discord.Thread,
    source_acl_hash: str,
) -> dict[str, object]:
    category_id = ""
    category_name = ""
    category = getattr(channel, "category", None)
    if category is not None:
        category_id = str(getattr(category, "id", "") or "")
        category_name = str(getattr(category, "name", "") or "")

    access_scope = default_access_scope(
        source_type="discord_message",
        guild_id=str(guild.id),
    )
    access_scope["source_acl_hash"] = source_acl_hash
    return {
        "guild_id": str(guild.id),
        "guild_name": guild.name,
        "channel_id": str(channel.id),
        "channel_name": channel.name,
        "category_id": category_id,
        "category_name": category_name,
        "source_type": "discord_message",
        "source_file_name": f"discord/{guild.id}/{channel.id}",
        "source_acl_hash": source_acl_hash,
        "access_scope": access_scope,
        "index_status": "active",
    }


def _message_record(
    *,
    text: str,
    message: discord.Message,
    base_metadata: dict[str, object],
    reference_metadata: dict[str, object] | None = None,
) -> dict[str, object]:
    author = message.author
    author_name = getattr(author, "display_name", getattr(author, "name", ""))
    created_at = _as_utc(message.created_at)
    edited_at_raw = getattr(message, "edited_at", None)
    edited_at = _as_utc(edited_at_raw) if edited_at_raw is not None else None
    timestamp = created_at.isoformat()
    revision = (edited_at or created_at).isoformat()
    author_id = str(getattr(author, "id", ""))
    source_checksum = stable_hash(
        json.dumps(
            {
                "message_id": str(message.id),
                "text": text,
                "author_id": author_id,
                "author_name": str(author_name or ""),
                "created_at": timestamp,
                "edited_at": edited_at.isoformat() if edited_at is not None else "",
                **({"references": reference_metadata} if reference_metadata is not None else {}),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    metadata = dict(base_metadata)
    if reference_metadata is not None:
        metadata.update(reference_metadata)
    metadata.update(
        {
            "chunk_stage": "discord_message",
            "chunk_id": int(message.id),
            "message_id": str(message.id),
            "message_timestamp": timestamp,
            "message_edited_timestamp": (
                edited_at.isoformat() if edited_at is not None else ""
            ),
            "source_revision": revision,
            "source_checksum": source_checksum,
            "author_id": author_id,
            "author_name": author_name,
        }
    )
    return {"text": text, "metadata": metadata}


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _has_read_permissions(
    channel: discord.abc.GuildChannel | discord.Thread,
    member: discord.Member,
) -> bool:
    perms = channel.permissions_for(member)
    return bool(perms.view_channel and perms.read_message_history)


def _source_acl_hash(
    channel: discord.abc.GuildChannel | discord.Thread,
    member: discord.Member,
) -> str:
    permissions = channel.permissions_for(member)
    value = getattr(permissions, "value", None)
    payload = {
        "channel_id": str(getattr(channel, "id", "") or ""),
        "permissions": str(value if value is not None else ""),
        "view_channel": bool(getattr(permissions, "view_channel", False)),
        "read_message_history": bool(
            getattr(permissions, "read_message_history", False)
        ),
    }
    return stable_hash(
        json.dumps(payload, sort_keys=True, separators=(",", ":"))
    )


def _parent_channel_id(
    channel: discord.abc.GuildChannel | discord.Thread,
) -> str:
    value = getattr(channel, "parent_id", None)
    if value is None:
        parent = getattr(channel, "parent", None)
        value = getattr(parent, "id", None)
    return str(value or "")


def _channel_type(channel: discord.abc.GuildChannel | discord.Thread) -> str:
    raw = getattr(channel, "type", None)
    if raw is not None:
        return str(raw)
    return "thread" if isinstance(channel, discord.Thread) else "text"


class _DiscordMessageCollector(discord.Client):
    _state_collector = None
    _collection_started = False

    def __init__(
        self,
        *,
        source_guild_ids: set[int],
        sync_session: DiscordSyncSession,
        reference_metadata_enabled: bool = False,
        server_state_enabled: bool = False,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self._source_guild_ids = source_guild_ids
        self._reference_metadata_enabled = reference_metadata_enabled
        self._sync_session = sync_session
        self._stats = FetchStats()
        self._error: Exception | None = None
        self._author_name_map: dict[int, dict[int, tuple[str, datetime]]] = {}
        self._guild_states: list[dict[str, object]] = []
        self._state_collector = None
        if server_state_enabled:
            from kumc_agent.infra.loaders.discord_state_collector import DiscordStateCollector
            self._state_collector = DiscordStateCollector(client=self, session=sync_session)

    @property
    def stats(self) -> FetchStats:
        return self._stats

    @property
    def error(self) -> Exception | None:
        return self._error

    @property
    def guild_states(self) -> list[dict[str, object]]:
        return [dict(row) for row in self._guild_states]

    def _author_map_for_guild(self, guild_id: int) -> dict[int, tuple[str, datetime]]:
        return self._author_name_map.setdefault(guild_id, {})

    def _get_cached_author_name(self, *, guild_id: int, author_id: int) -> str | None:
        cached = self._author_map_for_guild(guild_id).get(author_id)
        if cached is None:
            return None
        return cached[0]

    def _update_author_name(
        self,
        *,
        guild_id: int,
        author_id: int,
        author_name: str,
        observed_at: datetime | None,
    ) -> None:
        name = (author_name or "").strip()
        if not name:
            return
        timestamp = observed_at or datetime.now(timezone.utc)
        author_map = self._author_map_for_guild(guild_id)
        existing = author_map.get(author_id)
        if existing is not None:
            _, existing_ts = existing
            if existing_ts and timestamp <= existing_ts:
                return
        author_map[author_id] = (name, timestamp)

    def _cache_member_name(
        self,
        *,
        guild_id: int,
        member: discord.User | discord.Member,
        observed_at: datetime | None,
    ) -> None:
        author_id = getattr(member, "id", None)
        if author_id is None:
            return
        author_name = getattr(member, "display_name", None) or getattr(member, "name", "")
        self._update_author_name(
            guild_id=guild_id,
            author_id=int(author_id),
            author_name=str(author_name),
            observed_at=observed_at,
        )

    async def _fetch_member_name(
        self,
        *,
        guild: discord.Guild,
        author_id: int,
        observed_at: datetime | None,
    ) -> str | None:
        member = guild.get_member(author_id)
        if member is None:
            try:
                member = await guild.fetch_member(author_id)
            except Exception:
                member = None
        if member is None:
            try:
                member = await self.fetch_user(author_id)
            except Exception:
                member = None
        if member is None:
            return None
        author_name = getattr(member, "display_name", None) or getattr(member, "name", "")
        author_name = str(author_name).strip()
        if not author_name:
            return None
        self._update_author_name(
            guild_id=guild.id,
            author_id=author_id,
            author_name=author_name,
            observed_at=observed_at,
        )
        return author_name

    async def _replace_user_mentions(
        self,
        *,
        guild: discord.Guild,
        text: str,
        observed_at: datetime | None,
    ) -> str:
        if not text:
            return text
        mention_ids = _USER_MENTION_RE.findall(text)
        if not mention_ids:
            return text

        unique_ids = list(dict.fromkeys(mention_ids))
        replacements: dict[str, str] = {}
        for raw_id in unique_ids:
            try:
                author_id = int(raw_id)
            except ValueError:
                continue
            cached = self._get_cached_author_name(
                guild_id=guild.id,
                author_id=author_id,
            )
            if cached:
                replacements[raw_id] = cached
                continue
            fetched = await self._fetch_member_name(
                guild=guild,
                author_id=author_id,
                observed_at=observed_at,
            )
            if fetched:
                replacements[raw_id] = fetched

        if not replacements:
            return text

        def _sub(match: re.Match[str]) -> str:
            raw_id = match.group(1)
            replacement = replacements.get(raw_id)
            if not replacement:
                return match.group(0)
            return replacement

        return _USER_MENTION_RE.sub(_sub, text)

    async def on_ready(self) -> None:
        if self._collection_started:
            return
        self._collection_started = True
        try:
            await self._collect()
        except Exception as exc:
            logger.exception("Failed to collect Discord messages")
            self._error = exc
        finally:
            await self.close()

    async def _collect(self) -> None:
        configured_guild_ids = {str(value) for value in self._source_guild_ids}
        for (previous_guild, previous_channel), state in (
            self._sync_session.previous_channels.items()
        ):
            if previous_guild in configured_guild_ids:
                continue
            self._sync_session.stage_inactive_channel(
                guild_id=previous_guild,
                channel_id=previous_channel,
                status="permission_lost",
                reason="guild_removed_from_source_allow_list",
                previous_state=state,
            )

        guilds_by_id = {int(guild.id): guild for guild in self.guilds}
        for guild_id in sorted(self._source_guild_ids):
            guild = guilds_by_id.get(guild_id)
            if guild is None:
                self._stage_previous_guild_channels(
                    guild_id=guild_id,
                    status="permission_lost",
                    reason="configured_guild_not_visible_to_bot",
                )
                self._guild_states.append(
                    {
                        "guild_id": str(guild_id),
                        "guild_name": "",
                        "index_status": "permission_lost",
                        "reason": "configured_guild_not_visible_to_bot",
                        "observed_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
                continue
            member = await self._resolve_member(guild)
            if member is None:
                logger.warning("Quarantining guild %s: bot member not available", guild.id)
                self._stage_previous_guild_channels(
                    guild_id=guild.id,
                    status="quarantined",
                    reason="bot_member_resolution_failed",
                )
                self._guild_states.append(
                    {
                        "guild_id": str(guild.id),
                        "guild_name": str(guild.name or ""),
                        "index_status": "quarantined",
                        "reason": "bot_member_resolution_failed",
                        "observed_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
                continue
            self._stats.guilds += 1
            if self._state_collector:
                await self._state_collector.collect_guild(guild, member)
            await self._collect_guild(guild, member)
            if self._state_collector:
                self._state_collector.finish_channels(guild)
            self._guild_states.append(
                {
                    "guild_id": str(guild.id),
                    "guild_name": str(guild.name or ""),
                    "index_status": "active",
                    "reason": "",
                    "observed_at": datetime.now(timezone.utc).isoformat(),
                }
            )

    def _stage_previous_guild_channels(
        self,
        *,
        guild_id: int,
        status: str,
        reason: str,
    ) -> None:
        guild_key = str(guild_id)
        for (previous_guild, previous_channel), state in (
            self._sync_session.previous_channels.items()
        ):
            if previous_guild != guild_key:
                continue
            self._sync_session.stage_inactive_channel(
                guild_id=previous_guild,
                channel_id=previous_channel,
                status=status,
                reason=reason,
                previous_state=state,
            )

    async def _resolve_member(self, guild: discord.Guild) -> discord.Member | None:
        member = guild.me or guild.get_member(self.user.id if self.user else 0)
        if member is not None:
            return member
        if not self.user:
            return None
        try:
            return await guild.fetch_member(self.user.id)
        except Exception as exc:
            logger.warning("Failed to fetch bot member for guild %s: %s", guild.id, exc)
            return None

    async def _collect_guild(
        self,
        guild: discord.Guild,
        member: discord.Member,
    ) -> None:
        seen_channels: set[int] = set()

        for channel in guild.text_channels:
            seen_channels.add(channel.id)
            if not _has_read_permissions(channel, member):
                self._stage_channel_inactive(
                    guild=guild,
                    channel=channel,
                    status="permission_lost",
                    reason="channel_read_permission_lost",
                )
                self._stage_previous_threads_for_parent(
                    guild_id=guild.id,
                    parent_channel_id=channel.id,
                    seen_channels=seen_channels,
                    status="permission_lost",
                    reason="parent_channel_read_permission_lost",
                )
                continue
            await self._collect_channel(guild, channel, member)
            await self._collect_threads(
                guild,
                channel,
                member,
                seen_channels,
                include_private_archives=True,
            )

        if self._state_collector:
            for channel in [*getattr(guild, "voice_channels", []), *getattr(guild, "stage_channels", [])]:
                if channel.id not in seen_channels and callable(getattr(channel, "history", None)):
                    seen_channels.add(channel.id)
                    await self._collect_channel(guild, channel, member)

        for forum in getattr(guild, "forums", []) or []:
            if not _has_read_permissions(forum, member):
                self._stage_previous_threads_for_parent(
                    guild_id=guild.id,
                    parent_channel_id=forum.id,
                    seen_channels=seen_channels,
                    status="permission_lost",
                    reason="parent_forum_read_permission_lost",
                )
                continue
            await self._collect_threads(
                guild,
                forum,
                member,
                seen_channels,
                include_private_archives=False,
            )

        for thread in guild.threads:
            if thread.id in seen_channels:
                continue
            seen_channels.add(thread.id)
            if not _has_read_permissions(thread, member):
                self._stage_channel_inactive(
                    guild=guild,
                    channel=thread,
                    status="permission_lost",
                    reason="thread_read_permission_lost",
                )
                continue
            await self._collect_channel(guild, thread, member)

        guild_key = str(guild.id)
        for (previous_guild, previous_channel), state in (
            self._sync_session.previous_channels.items()
        ):
            if previous_guild != guild_key:
                continue
            try:
                channel_id = int(previous_channel)
            except ValueError:
                channel_id = -1
            if channel_id in seen_channels:
                continue
            # Discord may hide a channel entirely after permission loss. Treat an
            # absent prior channel as permission loss rather than retaining it.
            self._sync_session.stage_inactive_channel(
                guild_id=previous_guild,
                channel_id=previous_channel,
                status="permission_lost",
                reason="channel_missing_or_not_visible",
                previous_state=state,
            )
            if channel_id >= 0:
                seen_channels.add(channel_id)

    async def _collect_threads(
        self,
        guild: discord.Guild,
        channel: discord.TextChannel | discord.ForumChannel,
        member: discord.Member,
        seen_channels: set[int],
        include_private_archives: bool,
    ) -> None:
        for thread in channel.threads:
            if thread.id in seen_channels:
                continue
            seen_channels.add(thread.id)
            if not _has_read_permissions(thread, member):
                self._stage_channel_inactive(
                    guild=guild,
                    channel=thread,
                    status="permission_lost",
                    reason="thread_read_permission_lost",
                )
                continue
            await self._collect_channel(guild, thread, member)

        archived_scan_status = "active"
        archived_scan_reason = ""
        archive_modes = [(False, False)]
        if include_private_archives:
            # Listing all private archives requires Manage Threads. Bots without
            # that permission can still read the private threads they joined.
            joined_only = not getattr(channel.permissions_for(member), "manage_threads", False)
            archive_modes.append((True, joined_only))
        for private, joined in archive_modes:
            try:
                if private:
                    iterator = channel.archived_threads(limit=None, private=True, joined=joined)
                else:
                    iterator = channel.archived_threads(limit=None, private=False)
            except TypeError:
                if private:
                    archived_scan_status = "quarantined"
                    archived_scan_reason = "private_archived_thread_scan_unsupported"
                    continue
                iterator = channel.archived_threads(limit=None)
            try:
                async for thread in iterator:
                    if thread.id in seen_channels:
                        continue
                    seen_channels.add(thread.id)
                    if not _has_read_permissions(thread, member):
                        self._stage_channel_inactive(
                            guild=guild,
                            channel=thread,
                            status="permission_lost",
                            reason="archived_thread_read_permission_lost",
                        )
                        continue
                    await self._collect_channel(guild, thread, member)
            except discord.Forbidden:
                archived_scan_status = "permission_lost"
                archived_scan_reason = "archived_thread_listing_forbidden"
                if private and not joined:
                    # Permissions may change during the scan. Preserve any
                    # accessible joined archives while reporting incompleteness.
                    archive_modes.append((True, True))
                continue
            except Exception as exc:
                archived_scan_status = "quarantined"
                archived_scan_reason = "archived_thread_listing_failed"
                logger.warning(
                    "Failed to list archived threads for channel %s: %s",
                    channel.id,
                    exc,
                )

        missing_status = (
            "deleted" if archived_scan_status == "active" else archived_scan_status
        )
        if archived_scan_status != "active" and self._state_collector:
            self._state_collector.incomplete_channels(guild)
        missing_reason = (
            "thread_missing_from_full_inventory"
            if archived_scan_status == "active"
            else archived_scan_reason
        )
        self._stage_previous_threads_for_parent(
            guild_id=guild.id,
            parent_channel_id=channel.id,
            seen_channels=seen_channels,
            status=missing_status,
            reason=missing_reason,
        )

    def _stage_previous_threads_for_parent(
        self,
        *,
        guild_id: int,
        parent_channel_id: int,
        seen_channels: set[int],
        status: str,
        reason: str,
    ) -> None:
        guild_key = str(guild_id)
        parent_key = str(parent_channel_id)
        for (previous_guild, previous_channel), state in (
            self._sync_session.previous_channels.items()
        ):
            if previous_guild != guild_key:
                continue
            if str(state.get("parent_channel_id") or "") != parent_key:
                continue
            try:
                channel_id = int(previous_channel)
            except ValueError:
                channel_id = -1
            if channel_id in seen_channels:
                continue
            self._sync_session.stage_inactive_channel(
                guild_id=previous_guild,
                channel_id=previous_channel,
                status=status,
                reason=reason,
                previous_state=state,
            )
            if channel_id >= 0:
                seen_channels.add(channel_id)

    def _stage_channel_inactive(
        self,
        *,
        guild: discord.Guild,
        channel: discord.abc.GuildChannel | discord.Thread,
        status: str,
        reason: str,
    ) -> None:
        if self._state_collector:
            self._state_collector.finish_reactions(guild, channel, [], status=status, reason=reason)
        self._sync_session.stage_inactive_channel(
            guild_id=guild.id,
            channel_id=channel.id,
            status=status,
            reason=reason,
            guild_name=str(guild.name or ""),
            channel_name=str(getattr(channel, "name", "") or ""),
            parent_channel_id=_parent_channel_id(channel),
            channel_type=_channel_type(channel),
        )
        self._stats.channels += 1

    async def _collect_channel(
        self,
        guild: discord.Guild,
        channel: discord.abc.GuildChannel | discord.Thread,
        member: discord.Member,
    ) -> None:
        if not _has_read_permissions(channel, member):
            self._stage_channel_inactive(
                guild=guild,
                channel=channel,
                status="permission_lost",
                reason="channel_read_permission_lost",
            )
            return

        records: list[dict[str, object]] = []
        reaction_records: list[dict[str, object]] = []
        if self._state_collector:
            self._state_collector.observe_channel(guild, channel)
        source_acl_hash = _source_acl_hash(channel, member)
        base_metadata = _channel_metadata(
            guild=guild,
            channel=channel,
            source_acl_hash=source_acl_hash,
        )
        base_metadata["source_sync_id"] = self._sync_session.workspace.sync_id

        try:
            async for message in channel.history(
                limit=None,
                oldest_first=True,
            ):
                observed_at = _as_utc(message.created_at)
                if self._state_collector:
                    reaction_records.append(await self._state_collector.message_reactions(message))
                if not _is_human_message(message):
                    continue
                if message.author is not None:
                    self._cache_member_name(
                        guild_id=guild.id,
                        member=message.author,
                        observed_at=observed_at,
                    )
                for mentioned in getattr(message, "mentions", []) or []:
                    self._cache_member_name(
                        guild_id=guild.id,
                        member=mentioned,
                        observed_at=observed_at,
                    )
                cleaned = _strip_urls(message.content or "")
                references = message_reference_metadata(message) if self._reference_metadata_enabled else None
                if references is not None:
                    cleaned = append_reference_text(cleaned, references)
                if not cleaned:
                    continue
                cleaned = await self._replace_user_mentions(
                    guild=guild,
                    text=cleaned,
                    observed_at=observed_at,
                )
                record = _message_record(
                    text=cleaned,
                    message=message,
                    base_metadata=base_metadata,
                    reference_metadata=references,
                )
                records.append(record)
        except discord.Forbidden:
            self._stage_channel_inactive(
                guild=guild,
                channel=channel,
                status="permission_lost",
                reason="channel_history_forbidden",
            )
            return
        except Exception as exc:
            logger.warning("Failed to read channel %s: %s", channel.id, exc)
            self._stage_channel_inactive(
                guild=guild,
                channel=channel,
                status="quarantined",
                reason="channel_history_fetch_failed",
            )
            return

        try:
            result = self._sync_session.stage_active_channel(
                guild_id=guild.id,
                channel_id=channel.id,
                guild_name=str(guild.name or ""),
                channel_name=str(getattr(channel, "name", "") or ""),
                parent_channel_id=_parent_channel_id(channel),
                channel_type=_channel_type(channel),
                source_acl_hash=source_acl_hash,
                records=records,
            )
        except Exception as exc:
            logger.warning("Failed to stage channel %s: %s", channel.id, exc)
            self._stage_channel_inactive(
                guild=guild,
                channel=channel,
                status="quarantined",
                reason="channel_raw_validation_failed",
            )
            return

        self._stats.messages += len(records)
        if self._state_collector:
            self._state_collector.finish_reactions(guild, channel, reaction_records)
        self._stats.new_messages += int(result["new"])
        self._stats.edited_messages += int(result["edited"])
        self._stats.deleted_messages += int(result["deleted"])
        self._stats.channels += 1


async def download_discord_messages(
    *,
    token: str,
    source_guild_ids: set[int],
    lifecycle_store: DiscordLifecycleStore,
    reference_metadata_enabled: bool = False,
    server_state_enabled: bool = False,
) -> FetchStats:
    session = lifecycle_store.begin_sync(source_guild_ids=source_guild_ids)
    intents = discord.Intents.default()
    intents.message_content = True
    intents.guilds = True
    client = _DiscordMessageCollector(
        source_guild_ids=source_guild_ids,
        sync_session=session,
        reference_metadata_enabled=reference_metadata_enabled,
        server_state_enabled=server_state_enabled,
        intents=intents,
    )
    try:
        await client.start(token)
    except BaseException:
        session.abort()
        _publish_global_quarantine(
            lifecycle_store=lifecycle_store,
            source_guild_ids=source_guild_ids,
            reason="discord_client_start_failed",
        )
        raise
    if client.error:
        session.abort()
        _publish_global_quarantine(
            lifecycle_store=lifecycle_store,
            source_guild_ids=source_guild_ids,
            reason="discord_collection_failed",
        )
        raise client.error
    try:
        sync_id = session.finalize(guilds=client.guild_states)
    except BaseException:
        session.abort()
        _publish_global_quarantine(
            lifecycle_store=lifecycle_store,
            source_guild_ids=source_guild_ids,
            reason="discord_source_commit_failed",
        )
        raise

    stats = client.stats
    stats.sync_id = sync_id
    stats.permission_lost_channels = session.permission_lost_channels
    stats.quarantined_channels = session.quarantined_channels
    if server_state_enabled:
        logger.info("Discord state collected: resources=%s records=%s unavailable=%s",
                    len(session.resources), sum(int(row.get("record_count", 0)) for row in session.resources.values()),
                    sum(row.get("status") != "active" or not row.get("complete", True) for row in session.resources.values()))
    return stats


def _publish_global_quarantine(
    *,
    lifecycle_store: DiscordLifecycleStore,
    source_guild_ids: set[int],
    reason: str,
) -> None:
    try:
        lifecycle_store.publish_all_inactive(
            source_guild_ids=source_guild_ids,
            status="quarantined",
            reason=reason,
        )
    except Exception:
        logger.exception("Failed to publish fail-closed Discord quarantine state")
