from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import date, datetime
import json
from pathlib import Path
import re
import sqlite3
import unicodedata
from zoneinfo import ZoneInfo

from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.domain.models.discord_state import DiscordStateQuery, DiscordStateResult
from kumc_agent.domain.models.document import Document
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.domain.policies.access_scope import default_access_scope
from kumc_agent.infra.loaders.discord_state_store import SOURCE_TYPE, canonical, resource_dependency, resource_key
from kumc_agent.utils.hashing import stable_hash

CATALOG_NAME = "discord_state.sqlite3"
_JST = ZoneInfo("Asia/Tokyo")
_MESSAGE_URL = re.compile(r"https?://(?:(?:canary|ptb)\.)?discord(?:app)?\.com/channels/(\d+)/(\d+)/(\d+)")
_RESOURCE_URL = re.compile(r"https?://(?:(?:canary|ptb)\.)?discord(?:app)?\.com/(?:events|channels)/(\d+)/(\d+)/?(?:[?#].*)?$")


def _connect(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    if connection.execute("PRAGMA user_version").fetchone()[0] != 1:
        connection.close()
        raise ValueError("Unsupported Discord state catalog")
    return connection


def write_catalog(path: Path, documents: list[Document]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()  # Only a staging artifact; never edit a published catalog.
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA user_version=1")
        db.execute("CREATE TABLE records (document_id TEXT PRIMARY KEY, guild_id TEXT NOT NULL, kind TEXT NOT NULL, scope_id TEXT NOT NULL, entity_id TEXT NOT NULL, metadata TEXT NOT NULL, UNIQUE(guild_id,kind,scope_id,entity_id))")
        db.execute("CREATE INDEX record_scope ON records(guild_id,kind,scope_id)")
        for doc in documents:
            if doc.source_type != SOURCE_TYPE:
                continue
            meta = doc.metadata
            db.execute("INSERT INTO records VALUES (?,?,?,?,?,?)", (
                doc.id, meta["guild_id"], meta["resource_kind"], meta["resource_scope_id"],
                meta["state_data"]["id"], canonical(meta),
            ))
    validate_catalog(path, documents=documents)


def validate_catalog(path: Path, *, documents: list[Document] | None = None) -> dict[str, dict]:
    with closing(_connect(path)) as db:
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Discord catalog integrity check failed")
        records = db.execute("SELECT document_id,metadata FROM records ORDER BY document_id").fetchall()
    if documents is not None:
        expected = sorted((doc.id, canonical(doc.metadata)) for doc in documents if doc.source_type == SOURCE_TYPE)
        if records != expected:
            raise ValueError("Discord catalog does not match snapshot documents")
    grouped: dict[str, list[dict]] = {}
    for _, raw in records:
        meta = json.loads(raw)
        key = resource_key(meta["guild_id"], meta["resource_kind"], meta["resource_scope_id"])
        grouped.setdefault(key, []).append(meta)
    headers = {}
    for key, metas in grouped.items():
        header_rows = [meta for meta in metas if meta["state_data"]["id"] == "@collection"]
        if len(header_rows) != 1:
            raise ValueError("Discord catalog collection header missing")
        header = header_rows[0]
        state = header["state_data"]
        rows = sorted((meta["state_data"] for meta in metas if meta is not header), key=lambda row: str(row["id"]))
        if len(rows) != state["count"]:
            raise ValueError("Discord catalog count mismatch")
        payload = {"guild_id": header["guild_id"], "guild_name": header["guild_name"],
                   "kind": header["resource_kind"], "scope_id": header["resource_scope_id"],
                   "status": state["status"], "reason": state["reason"], "rows": rows,
                   "complete": state["complete"]}
        if stable_hash(canonical(payload)) != header["source_resource_revision"]:
            raise ValueError("Discord catalog revision mismatch")
        if any(meta["source_resource_revision"] != header["source_resource_revision"] for meta in metas):
            raise ValueError("Mixed Discord catalog revisions")
        headers[key] = header
    return headers


def validate_catalog_resources(path: Path, resources: list[dict]) -> None:
    headers = validate_catalog(path)
    expected = {resource_key(row["guild_id"], row["kind"], row["scope_id"]): row for row in resources}
    if set(headers) != set(expected):
        raise ValueError("Discord catalog resource inventory mismatch")
    for key, header in headers.items():
        if header["source_resource_revision"] != expected[key]["revision"]:
            raise ValueError("Discord catalog is from a different source generation")


def _norm(value: object) -> str:
    return unicodedata.normalize("NFKC", str(value or "")).casefold().strip()


def _selector(value: str) -> str:
    match = re.fullmatch(r"<[@#][!&]?(\d+)>", value.strip())
    if match:
        return match[1]
    profile = re.fullmatch(r"https?://discord(?:app)?\.com/users/(\d+)/?", value.strip())
    return profile[1] if profile else value.strip()


def _emoji_matches(reaction: dict, selector: str) -> bool:
    custom = re.fullmatch(r"<a?:[^:>]+:(\d+)>", selector)
    value = custom[1] if custom else selector.strip(":")
    return value in {reaction["emoji"], reaction["emoji_id"], reaction["emoji_name"]}


def _matches(rows: list[dict], selector: str) -> list[dict]:
    selector = _norm(_selector(selector))
    exact, partial = [], []
    for row in rows:
        data = row["state_data"]
        names = [_norm(data.get(field)) for field in ("id", "name", "username", "display_name", "global_name", "nick")]
        if selector in names:
            exact.append(row)
        elif any(selector in name for name in names if name):
            partial.append(row)
    return exact or partial


class _Ambiguous(ValueError):
    def __init__(self, label: str, candidates: list[dict]):
        self.label, self.candidates = label, candidates


def _one(rows: list[dict], selector: str, label: str) -> list[dict]:
    matches = _matches(rows, selector)
    if len(matches) > 1:
        raise _Ambiguous(label, matches)
    return matches


class DiscordStateRepository:
    def __init__(self, *, snapshot_resolver, lifecycle, source_guild_ids: tuple[str, ...],
                 question_guild_ids: tuple[str, ...], page_size: int = 50):
        self.resolver, self.lifecycle = snapshot_resolver, lifecycle
        self.source_guild_ids = tuple(str(value) for value in source_guild_ids)
        self.question_guild_ids = tuple(str(value) for value in question_guild_ids)
        self.page_size = max(1, min(100, page_size))

    def query(self, queries, *, access: AccessContext) -> DiscordStateResult:
        if not queries:
            return DiscordStateResult()
        if not self.source_guild_ids or not (access.is_admin or access.guild_id in self.question_guild_ids):
            return DiscordStateResult(instruction="Discordの追加情報を参照する権限がありません。情報や人数を推測しないでください。")
        chunks, instructions = [], []
        try:
            snapshot = self.resolver.pin()
            with closing(_connect(snapshot.index_dir / CATALOG_NAME)) as db:
                placeholders = ",".join("?" for _ in self.source_guild_ids)
                kinds = {query.kind for query in queries}
                for query in queries:
                    if query.role or query.kind == "members":
                        kinds.add("roles")
                    if query.member or query.kind == "roles":
                        kinds.add("members")
                    if query.channel or _MESSAGE_URL.search(query.message or query.target):
                        kinds.add("channels")
                kinds = sorted(kinds)
                kind_placeholders = ",".join("?" for _ in kinds)
                rows = [json.loads(row[0]) for row in db.execute(
                    f"SELECT metadata FROM records WHERE guild_id IN ({placeholders}) AND (entity_id='@collection' OR kind IN ({kind_placeholders}))",
                    (*self.source_guild_ids, *kinds))]
        except (OSError, sqlite3.Error, ValueError, KeyError):
            return DiscordStateResult(instruction="Discordの追加情報は未収集、または台帳を読み取れません。現在の名簿・予定・件数を推測せず、インデックス更新が必要と伝えてください。")
        for query in queries[:5]:
            try:
                chunk, instruction = self._execute(query, rows, access)
                if chunk is not None:
                    chunks.append(chunk)
                if instruction:
                    instructions.append(instruction)
            except (ValueError, KeyError, TypeError, AttributeError):
                instructions.append(f"Discord {query.kind} の検索条件または取得状態を確認できません。条件を確認し、0件と断定しないでください。")
        return DiscordStateResult(tuple(chunks), "\n".join(instructions))

    def _execute(self, query: DiscordStateQuery, all_rows: list[dict], access):
        guild_ids = set(self.source_guild_ids)
        message = query.message
        for field in ("target", "channel"):
            resource = _RESOURCE_URL.fullmatch(getattr(query, field))
            if resource:
                if resource[1] not in guild_ids:
                    return None, "指定のDiscordリンクは収集対象サーバー外です。"
                guild_ids &= {resource[1]}
                query = replace(query, **{field: resource[2]})
        match = _MESSAGE_URL.search(message or query.target)
        if match:
            if match[1] not in guild_ids:
                return None, "指定されたDiscord投稿は収集対象サーバー外です。内容を推測しないでください。"
            guild_ids &= {match[1]}
            query = replace(query, message=match[3], channel=match[2], target="" if match[0] in query.target else query.target)
        if query.guild:
            if query.guild in {"current", "このサーバー", "ここ"}:
                guild_ids &= {access.guild_id}
            else:
                guilds = {row["guild_id"]: row["guild_name"] for row in all_rows}
                exact = {key for key, name in guilds.items() if _norm(query.guild) in {_norm(key), _norm(name)}}
                matches = exact or {key for key, name in guilds.items() if _norm(query.guild) in _norm(name)}
                if len(matches) > 1:
                    return None, "サーバー名が複数に一致します。サーバーIDを確認してください。"
                guild_ids &= matches
        if not guild_ids:
            return None, "指定サーバーは収集対象として特定できません。サーバー名またはIDを確認してください。"
        scoped = [row for row in all_rows if row["guild_id"] in guild_ids]
        headers = [row for row in scoped if row["state_data"]["id"] == "@collection"]
        current_headers, unavailable = [], []
        for header in headers:
            dep = resource_dependency(header)
            if header["resource_status"] == "active" and self.lifecycle.resource_status(**dep) == "active":
                current_headers.append(header)
            else:
                unavailable.append(header)
        current_keys = {resource_key(h["guild_id"], h["resource_kind"], h["resource_scope_id"]) for h in current_headers}
        records = [row for row in scoped if row["state_data"]["id"] != "@collection" and
                   resource_key(row["guild_id"], row["resource_kind"], row["resource_scope_id"]) in current_keys]
        needed = {query.kind}
        if query.kind == "members":
            needed.add("roles")
        if query.kind == "roles":
            needed.add("members")
        if query.role:
            needed.add("roles")
        if query.member and not _selector(query.member).isdigit() and query.kind not in {"events", "reactions"}:
            needed.add("members")
        if query.channel:
            needed.add("channels")
        dependencies = [h for h in current_headers if h["resource_kind"] in needed]
        missing = {kind for kind in needed if not any(h["resource_kind"] == kind for h in dependencies)}
        if missing and not (query.kind == "roles" and missing == {"members"} and not query.member):
            return None, f"Discord {', '.join(sorted(missing))} は未収集・更新未公開・取得失敗のため確認できません。0件や不存在と断定しないでください。"
        inventories = [{"guild_id": guild, "kind": kind,
                        "scopes": self.lifecycle.resource_inventory(guild_id=guild, kind=kind)}
                       for guild in sorted(guild_ids) for kind in sorted(needed)]
        complete = not any(h["resource_kind"] in needed for h in unavailable)
        complete = complete and all(h["state_data"].get("complete", True) for h in dependencies)
        # A new scope may be collected while this pinned index still contains
        # only the prior scopes (for example, after a failed index publication).
        complete = complete and all(set(inventory["scopes"]) == {
            h["resource_scope_id"] for h in headers
            if h["guild_id"] == inventory["guild_id"] and h["resource_kind"] == inventory["kind"]
        } for inventory in inventories)
        # A configured guild with no collection must not disappear from cross-guild totals.
        complete = complete and all(any(h["guild_id"] == guild and h["resource_kind"] == kind for h in dependencies)
                                    for guild in guild_ids for kind in needed)
        candidates = [row for row in records if row["resource_kind"] == query.kind]
        if query.message:
            candidates = [r for r in candidates if r["state_data"]["id"] == _selector(query.message)]
            if not candidates:
                return self._chunk(query, {"status": "not_found", "complete": complete, "rows": []}, dependencies, inventories), (
                    "指定された投稿は収集済み台帳で確認できません。リアクション0件や投稿の不存在と断定しないでください。")
        try:
            if query.target:
                candidates = _one(candidates, query.target, "対象")
            if query.role:
                roles = _one([r for r in records if r["resource_kind"] == "roles"], query.role, "ロール")
                role_keys = {(r["guild_id"], r["state_data"]["id"]) for r in roles}
                candidates = [row for row in candidates if any((row["guild_id"], rid) in role_keys for rid in row["state_data"].get("role_ids", []))]
            if query.channel:
                channels = _one([r for r in records if r["resource_kind"] == "channels"], query.channel, "チャンネル")
                channel_keys = {(r["guild_id"], r["state_data"]["id"]) for r in channels}
                candidates = [r for r in candidates if any((r["guild_id"], str(r["state_data"].get(field, ""))) in channel_keys
                              for field in ("channel_id", "parent_id", "category_id"))]
            member_ids = set()
            if query.member:
                if query.kind == "events":
                    complete = complete and all(r["state_data"].get("users_complete", False) for r in candidates)
                if query.kind == "reactions":
                    complete = complete and all(reaction["users_complete"] for r in candidates for reaction in r["state_data"].get("reactions", []))
                if _selector(query.member).isdigit():
                    member_ids = {_selector(query.member)}
                else:
                    members = _one([r for r in records if r["resource_kind"] == "members"], query.member, "メンバー")
                    if members:
                        member_guilds = {r["guild_id"] for r in members}
                        for header in current_headers:
                            if header["resource_kind"] == "members" and header["guild_id"] in member_guilds and header not in dependencies:
                                dependencies.append(header)
                    elif query.kind in {"events", "reactions"}:
                        # Former members can still subscribe/react; those user records are
                        # authoritative even when the current member directory is unavailable.
                        related = {}
                        for row in candidates:
                            data = row["state_data"]
                            users = data.get("users", []) + [user for reaction in data.get("reactions", []) for user in reaction["users"]]
                            for user in users:
                                related[(row["guild_id"], user["id"])] = {**row, "state_data": user}
                        members = _one(list(related.values()), query.member, "登録者・反応者")
                    member_ids = {r["state_data"]["id"] for r in members}
                candidates = [row for row in candidates if self._includes_member(row, member_ids, records)]
        except _Ambiguous as exc:
            data = {"status": "ambiguous", "selector": exc.label, "candidates": [
                {"guild": row["guild_name"], "id": row["state_data"]["id"],
                 "name": row["state_data"].get("name") or row["state_data"].get("display_name")}
                for row in exc.candidates[:self.page_size]]}
            return self._chunk(query, data, dependencies, inventories), "対象が複数あります。候補の名前とIDを示し、対象の確認を求めてください。"
        if query.channel_type:
            candidates = [r for r in candidates if r["state_data"].get("type") == query.channel_type]
        if query.bot != "all":
            candidates = [r for r in candidates if bool(r["state_data"].get("bot")) == (query.bot == "bots")]
        if query.start_date or query.end_date:
            start = date.fromisoformat(query.start_date) if query.start_date else None
            end = date.fromisoformat(query.end_date) if query.end_date else None
            def in_period(row):
                raw = row["state_data"].get("start_time") or row["state_data"].get("created_at") or row["state_data"].get("joined_at")
                if not raw:
                    return False
                value = datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(_JST).date()
                return (start is None or value >= start) and (end is None or value < end)
            candidates = [r for r in candidates if in_period(r)]
        if query.kind == "reactions" and not (query.message or query.target):
            candidates = [r for r in candidates if r["state_data"].get("reactions")]
            if query.emoji:
                candidates = [r for r in candidates if any(_emoji_matches(reaction, query.emoji)
                              for reaction in r["state_data"]["reactions"])]
        candidates.sort(key=self._sort_key)
        result, complete = self._result(query, candidates, records, complete, member_ids)
        result["complete"] = complete
        result["query"] = query.as_dict()
        return self._chunk(query, result, dependencies, inventories), (
            "Discord構造化照会の件数・一覧・収集日時を優先してください。過去の発言で現在の状態を補わないでください。"
            + (" 取得範囲が不完全です。全件・総人数・0件と断定しないでください。" if not complete else "")
        )

    @staticmethod
    def _includes_member(row, ids, records):
        data = row["state_data"]
        if row["resource_kind"] == "members":
            return data["id"] in ids
        if row["resource_kind"] == "roles":
            return any(r["guild_id"] == row["guild_id"] and r["resource_kind"] == "members" and
                       r["state_data"]["id"] in ids and data["id"] in r["state_data"].get("role_ids", []) for r in records)
        users = data.get("users", []) + [u for reaction in data.get("reactions", []) for u in reaction["users"]]
        return any(user["id"] in ids for user in users)

    @staticmethod
    def _sort_key(row):
        data = row["state_data"]
        return (row["guild_id"], str(data.get("category_name", "")),
                str(data.get("start_time", "")), int(data.get("position", 0)),
                _norm(data.get("name") or data.get("display_name")), data["id"])

    def _result(self, query, candidates, records, complete, member_ids):
        summaries = []
        for row in candidates:
            data = {key: value for key, value in row["state_data"].items() if key not in {"users", "reactions"}}
            data.update(guild_id=row["guild_id"], guild_name=row["guild_name"])
            if query.kind == "roles":
                data["member_count"] = sum(r["resource_kind"] == "members" and r["guild_id"] == row["guild_id"] and
                                           data["id"] in r["state_data"].get("role_ids", []) for r in records) if complete else None
            if query.kind == "members":
                data["roles"] = [{"id": r["state_data"]["id"], "name": r["state_data"]["name"]} for r in records
                                 if r["resource_kind"] == "roles" and r["guild_id"] == row["guild_id"] and r["state_data"]["id"] in data["role_ids"]]
            summaries.append(data)
        detail = {}
        if query.kind == "members":
            detail["human_count"] = sum(not row["state_data"].get("bot", False) for row in candidates) if complete else None
            detail["bot_count"] = sum(bool(row["state_data"].get("bot", False)) for row in candidates) if complete else None
        if query.operation == "detail" and len(candidates) == 1:
            row, data = candidates[0], candidates[0]["state_data"]
            detail["entity"] = summaries[0]
            if query.kind == "roles":
                summaries = [dict(r["state_data"]) for r in records if r["resource_kind"] == "members" and
                             r["guild_id"] == row["guild_id"] and data["id"] in r["state_data"].get("role_ids", [])]
                detail["relation"] = "role_members"
            elif query.kind == "events":
                summaries = list(data.get("users", []))
                complete = complete and data.get("users_complete", False)
                detail.update(relation="interested_users", interested_count=data.get("interested_count"))
        if query.kind == "reactions":
            if len(candidates) == 1:
                detail.setdefault("entity", summaries[0])
            expanded, reaction_summaries, unique_users = [], [], set()
            for row in candidates:
                data = row["state_data"]
                for reaction in data["reactions"]:
                    if query.emoji and not _emoji_matches(reaction, query.emoji):
                        continue
                    complete = complete and reaction["users_complete"]
                    reaction_summaries.append({key: value for key, value in reaction.items() if key != "users"} | {"message_id": data["id"]})
                    for user in reaction["users"]:
                        if query.member and user["id"] not in member_ids:
                            continue
                        unique_users.add(user["id"])
                        expanded.append({"message_id": data["id"], "emoji": reaction["emoji"], "type": reaction["type"], "user": user})
            detail.update(reaction_count=sum(r["count"] for r in reaction_summaries),
                          unique_user_count=len(unique_users) if complete else None)
            if query.member:
                detail["message_reaction_count"] = detail["reaction_count"]
                detail["reaction_count"] = len(expanded) if complete else None
            if query.message or query.target or query.operation == "detail":
                detail["reactions"] = reaction_summaries
                summaries = expanded
                detail["relation"] = "reaction_users"
            else:
                for summary in summaries:
                    summary["reactions"] = [r for r in reaction_summaries if r["message_id"] == summary["id"]]
        total = len(summaries)
        start = (query.page - 1) * self.page_size
        selected = [] if query.operation == "count" else summaries[start:start + self.page_size]
        return {**detail, "total": total if complete else None, "known_count": total,
                "count_unit": detail.get("relation", query.kind),
                "page": query.page, "page_size": self.page_size,
                "range_start": start + 1 if selected else 0, "range_end": start + len(selected) if selected else 0,
                "has_more": start + self.page_size < total, "rows": selected}, complete

    def _chunk(self, query, result, headers, inventories):
        dependencies = [resource_dependency(h) for h in headers]
        observed = []
        for header, dep in zip(headers, dependencies):
            state = self.lifecycle.resource_state(guild_id=dep["guild_id"], kind=dep["kind"], scope_id=dep["scope_id"])
            timestamp = state.get("observed_at") if state and state.get("revision") == dep["revision"] else header["observed_at"]
            observed.append(datetime.fromisoformat(timestamp).astimezone(_JST).isoformat())
        result["observed_at_jst"] = {"from": min(observed), "to": max(observed)}
        identity = stable_hash(canonical({"query": query.as_dict(), "dependencies": dependencies,
                                          "inventories": inventories}))
        guild_id = headers[0]["guild_id"]
        source_uri = result.get("entity", {}).get("source_uri") or f"https://discord.com/channels/{guild_id}"
        meta = {"source_type": SOURCE_TYPE, "guild_id": guild_id, "source_uri": source_uri,
                "source_uris": list(dict.fromkeys([source_uri, *[f"https://discord.com/channels/{h['guild_id']}"
                                                               for h in headers if h["guild_id"] != guild_id]])),
                "discord_state_dependencies": dependencies, "discord_state_exact": True,
                "discord_state_inventories": inventories,
                "access_scope": default_access_scope(source_type=SOURCE_TYPE, guild_id=guild_id)}
        return Chunk(id=f"discord-query:{identity}", document_id=identity, index=0,
                     text="Discord構造化照会結果（保存された収集時点の状態）\n" + canonical(result), metadata=meta)
