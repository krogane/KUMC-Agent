"""Read-only Discord state collection; HTTP pagination uses discord.py's rate limiter.

The SDK's HTTP adapter is confined here. It exposes recurrence rules omitted by
ScheduledEvent and fetches members without adding privileged Gateway intents.
Discord still requires SERVER MEMBERS INTENT in the application's portal.
"""
from __future__ import annotations

from datetime import datetime, timezone
import logging

import discord

logger = logging.getLogger(__name__)


def _iso(value) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.replace(tzinfo=value.tzinfo or timezone.utc).astimezone(timezone.utc).isoformat()
    return str(value)


def _user(raw: dict, member: dict | None = None) -> dict:
    member = member or {}
    username = str(raw.get("username") or "")
    global_name = str(raw.get("global_name") or "")
    nick = str(member.get("nick") or "")
    return {"id": str(raw["id"]), "username": username, "display_name": nick or global_name or username,
            "global_name": global_name, "nick": nick, "bot": bool(raw.get("bot", False))}


def _sdk_user(user) -> dict:
    return {"id": str(user.id), "username": str(getattr(user, "name", "")),
            "display_name": str(getattr(user, "display_name", "") or getattr(user, "name", "")),
            "bot": bool(getattr(user, "bot", False))}


async def paged_users(fetch, *, page_size: int, id_of) -> list[dict]:
    rows: dict[str, dict] = {}
    after = None
    while True:
        page = await fetch(page_size, after)
        if not isinstance(page, list):
            raise ValueError("Invalid Discord list response")
        if not page:
            break
        next_after = max(int(id_of(row)) for row in page)
        if after is not None and next_after <= after:
            raise ValueError("Discord pagination did not advance")
        for row in page:
            rows[str(id_of(row))] = row
        after = next_after
        if len(page) < page_size:
            break
    return [rows[key] for key in sorted(rows, key=int)]


class DiscordStateCollector:
    def __init__(self, *, client, session) -> None:
        self.client = client
        self.session = session
        self.channels: dict[str, dict[str, dict]] = {}
        self.channel_complete: dict[str, bool] = {}

    def _stage(self, guild, kind, rows, *, scope_id="guild", status="active", reason="", complete=True):
        self.session.stage_resource(guild_id=str(guild.id), guild_name=str(guild.name), kind=kind,
                                    scope_id=str(scope_id), rows=rows, status=status, reason=reason,
                                    complete=complete)

    async def collect_guild(self, guild, bot_member) -> None:
        for kind, fetch in (("members", self._members), ("roles", self._roles), ("events", self._events)):
            try:
                rows = await fetch(guild, bot_member)
                self._stage(guild, kind, rows)
            except Exception as exc:
                logger.warning("Discord %s collection unavailable: guild=%s error=%s", kind, guild.id, type(exc).__name__)
                self._stage(guild, kind, [], status="permission_lost" if isinstance(exc, discord.Forbidden) else "quarantined",
                            reason=f"{kind}_fetch_failed:{type(exc).__name__}")
        key = str(guild.id)
        self.channels[key] = {}
        self.channel_complete[key] = True
        try:
            for channel in await guild.fetch_channels():
                if channel.permissions_for(bot_member).view_channel:
                    self.observe_channel(guild, channel)
        except Exception as exc:
            self.channel_complete[key] = False
            logger.warning("Discord channel inventory unavailable: guild=%s error=%s", guild.id, type(exc).__name__)

    async def _members(self, guild, bot_member) -> list[dict]:
        raw_rows = await paged_users(
            lambda limit, after: self.client.http.get_members(guild.id, limit, after),
            page_size=1000, id_of=lambda row: row["user"]["id"],
        )
        return [{**_user(row["user"], row), "joined_at": _iso(row.get("joined_at")),
                 "role_ids": sorted({str(guild.id), *(str(role) for role in row.get("roles", []))}),
                 "source_uri": f"https://discord.com/users/{row['user']['id']}"} for row in raw_rows]

    async def _roles(self, guild, bot_member) -> list[dict]:
        return [{"id": str(role.id), "name": role.name, "position": role.position,
                 "color": str(role.color), "permissions_value": str(role.permissions.value),
                 "permissions": sorted(name for name, enabled in role.permissions if enabled),
                 "managed": role.managed, "hoist": role.hoist, "mentionable": role.mentionable}
                for role in await guild.fetch_roles()]

    async def _events(self, guild, bot_member) -> list[dict]:
        rows = []
        for event in await self.client.http.get_scheduled_events(guild.id, True):
            channel_id = str(event.get("channel_id") or "")
            if channel_id:
                channel = guild.get_channel(int(channel_id))
                if channel is None:
                    channel = await guild.fetch_channel(int(channel_id))
                if not channel.permissions_for(bot_member).view_channel:
                    continue
            users_complete = True
            try:
                users = await paged_users(
                    lambda limit, after: self.client.http.get_scheduled_event_users(
                        guild.id, int(event["id"]), limit, True, after=after),
                    page_size=100, id_of=lambda row: row["user"]["id"],
                )
                users = [_user(row["user"], row.get("member")) for row in users]
                users_complete = len(users) == int(event.get("user_count", len(users)))
            except Exception as exc:
                logger.warning("Discord event subscribers unavailable: event=%s error=%s", event["id"], type(exc).__name__)
                users, users_complete = [], False
            rows.append({"id": str(event["id"]), "name": event["name"], "description": event.get("description") or "",
                         "start_time": _iso(event["scheduled_start_time"]), "end_time": _iso(event.get("scheduled_end_time")),
                         "status": {1: "scheduled", 2: "active", 3: "completed", 4: "canceled"}.get(event["status"], "unknown"),
                         "channel_id": channel_id, "location": (event.get("entity_metadata") or {}).get("location", ""),
                         "creator_id": str(event.get("creator_id") or ""), "creator": event.get("creator"),
                         "entity_type": event.get("entity_type"), "recurrence_rule": event.get("recurrence_rule"),
                         "interested_count": event.get("user_count"), "users": users, "users_complete": users_complete,
                         "source_uri": f"https://discord.com/events/{guild.id}/{event['id']}"})
        return rows

    def observe_channel(self, guild, channel) -> None:
        category = getattr(channel, "category", None)
        parent_id = str(getattr(channel, "parent_id", "") or getattr(category, "id", "") or "")
        row = {"id": str(channel.id), "name": str(channel.name), "type": str(getattr(channel, "type", "text")),
               "topic": str(getattr(channel, "topic", "") or ""), "parent_id": parent_id,
               "category_id": str(getattr(category, "id", "") or ""), "category_name": str(getattr(category, "name", "") or ""),
               "position": int(getattr(channel, "position", 0)), "archived": bool(getattr(channel, "archived", False)),
               "source_uri": (f"https://discord.com/channels/{guild.id}" if str(getattr(channel, "type", "")) == "category"
                              else f"https://discord.com/channels/{guild.id}/{channel.id}")}
        self.channels.setdefault(str(guild.id), {})[row["id"]] = row

    def incomplete_channels(self, guild) -> None:
        self.channel_complete[str(guild.id)] = False

    def finish_channels(self, guild) -> None:
        complete = self.channel_complete.get(str(guild.id), False)
        self._stage(guild, "channels", list(self.channels.get(str(guild.id), {}).values()),
                    complete=complete, reason="" if complete else "channel_or_archived_thread_inventory_incomplete")

    async def message_reactions(self, message) -> dict:
        reactions = []
        for reaction in getattr(message, "reactions", []):
            emoji = reaction.emoji
            for type_name, reaction_type, count in (
                ("normal", discord.ReactionType.normal, reaction.normal_count),
                ("burst", discord.ReactionType.burst, reaction.burst_count),
            ):
                if not count:
                    continue
                try:
                    # An explicit unbounded practical limit avoids the SDK's cached-count cap.
                    users = {_sdk_user(user)["id"]: _sdk_user(user) async for user in reaction.users(
                        limit=2**63 - 1, type=reaction_type)}
                    complete = len(users) == count
                except Exception as exc:
                    logger.warning("Discord reaction users unavailable: message=%s error=%s", message.id, type(exc).__name__)
                    users, complete = {}, False
                reactions.append({"emoji": str(emoji), "emoji_id": str(getattr(emoji, "id", "") or ""),
                                  "emoji_name": str(getattr(emoji, "name", emoji)), "type": type_name, "count": count,
                                  "users": [users[key] for key in sorted(users)], "users_complete": complete})
        channel = message.channel
        guild = message.guild
        return {"id": str(message.id), "channel_id": str(channel.id), "channel_name": str(channel.name),
                "author": _sdk_user(message.author), "text": str(message.content or ""),
                "created_at": _iso(message.created_at), "reactions": reactions,
                "attachments": [str(item.filename) for item in getattr(message, "attachments", [])],
                "embeds": [{"title": str(item.title or ""), "description": str(item.description or "")}
                           for item in getattr(message, "embeds", [])],
                "source_uri": f"https://discord.com/channels/{guild.id}/{channel.id}/{message.id}"}

    def finish_reactions(self, guild, channel, rows, *, status="active", reason="") -> None:
        self._stage(guild, "reactions", rows, scope_id=channel.id, status=status, reason=reason)
