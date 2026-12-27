"""Discord structured sources share the message collector's atomic generation."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Iterable

from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.domain.models.discord_state import DISCORD_STATE_KINDS
from kumc_agent.domain.models.document import Document
from kumc_agent.domain.policies.access_scope import default_access_scope
from kumc_agent.utils.hashing import stable_hash

SOURCE_TYPE = "discord_state"


def canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def resource_key(guild_id: str, kind: str, scope_id: str) -> str:
    return f"{guild_id}:{kind}:{scope_id}"


def stage_resource(session, *, guild_id: str, guild_name: str, kind: str,
                   scope_id: str = "guild", rows: list[dict], status: str = "active",
                   reason: str = "", complete: bool = True) -> None:
    guild_id, scope_id = str(guild_id), str(scope_id)
    if kind not in DISCORD_STATE_KINDS or any(
        not re.fullmatch(r"[A-Za-z0-9_-]+", part) for part in (guild_id, scope_id)
    ):
        raise ValueError("Invalid Discord resource key")
    if status not in {"active", "quarantined", "permission_lost", "deleted"}:
        raise ValueError("Invalid Discord resource status")
    if status != "active":
        rows = []
    rows = sorted(rows, key=lambda row: str(row["id"]))
    if len({str(row["id"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate Discord resource IDs")
    payload = {"guild_id": guild_id, "guild_name": guild_name, "kind": kind,
               "scope_id": scope_id, "status": status, "reason": reason, "rows": rows,
               "complete": complete and status == "active"}
    revision = stable_hash(canonical(payload))
    key = resource_key(guild_id, kind, scope_id)
    previous = session.previous_resources.get(key, {})
    pending = status == "active" and (
        previous.get("revision") != revision or previous.get("pending_index_publish", True)
    )
    path = Path("state") / guild_id / kind / f"{scope_id}.json"
    observed_at = session.store.now().isoformat()
    payload.update(revision=revision, observed_at=observed_at)
    target = session.workspace.root_dir / path
    target.parent.mkdir(parents=True, exist_ok=True)
    text = canonical(payload)
    target.write_text(text, encoding="utf-8")
    session.resources[key] = {
        "guild_id": guild_id, "guild_name": guild_name, "kind": kind, "scope_id": scope_id,
        "status": status, "reason": reason, "revision": revision, "path": path.as_posix(),
        "checksum": stable_hash(text), "observed_at": observed_at,
        "pending_index_publish": pending,
        "complete": payload["complete"],
        "record_count": len(rows),
    }


def resource_dependency(meta: dict) -> dict:
    return {"guild_id": str(meta["guild_id"]), "kind": str(meta["resource_kind"]),
            "scope_id": str(meta["resource_scope_id"]),
            "revision": str(meta["source_resource_revision"])}


def read_state_documents(active_messages_dir: Path) -> list[Document]:
    # Legacy raw directories never contain structured data.
    root = Path(active_messages_dir).parent
    manifest_path = root / "manifest.json"
    if Path(active_messages_dir).name != "active" or not manifest_path.is_file():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    documents = []
    for unit in manifest.get("resources", []):
        path = root / unit["path"]
        if path.is_symlink() or not path.resolve().is_relative_to((root / "state").resolve()):
            raise ValueError("Discord state path escaped its source generation")
        text = path.read_text(encoding="utf-8")
        if stable_hash(text) != unit["checksum"]:
            raise ValueError("Discord state source checksum mismatch")
        payload = json.loads(text)
        stable_payload = {key: value for key, value in payload.items()
                          if key not in {"revision", "observed_at"}}
        if stable_hash(canonical(stable_payload)) != unit["revision"]:
            raise ValueError("Discord state source revision mismatch")
        header = {"id": "@collection", "status": unit["status"], "reason": unit["reason"],
                  "count": len(payload["rows"]), "complete": unit.get("complete", True)}
        for row in [header, *payload["rows"]]:
            source_name = f"discord_state/{unit['guild_id']}/{unit['kind']}/{unit['scope_id']}/{row['id']}"
            uri = row.get("source_uri") or f"https://discord.com/channels/{unit['guild_id']}"
            meta = {
                "source_type": SOURCE_TYPE, "source_name": source_name, "source_file_name": source_name,
                "guild_id": unit["guild_id"], "guild_name": unit["guild_name"],
                "resource_kind": unit["kind"], "resource_scope_id": unit["scope_id"],
                "source_resource_revision": unit["revision"], "observed_at": unit["observed_at"],
                "source_revision": stable_hash(canonical(row)), "source_uri": uri,
                "resource_status": unit["status"], "index_status": unit["status"],
                "state_data": row,
                "access_scope": default_access_scope(source_type=SOURCE_TYPE, guild_id=unit["guild_id"]),
            }
            body = render_card(unit["guild_name"], unit["kind"], row)
            documents.append(Document(id=stable_hash(source_name), text=body, source_type=SOURCE_TYPE,
                                      source_name=source_name, source_uri=uri, metadata=meta))
    return documents


def render_card(guild_name: str, kind: str, row: dict) -> str:
    labels = {"events": "Discordイベント", "roles": "Discordロール", "channels": "Discordチャンネル・カテゴリー",
              "members": "Discordメンバー", "reactions": "Discordリアクション"}
    # Complete relationships remain in the catalog; embeddings do not need long lists.
    summary = dict(row)
    if "users" in summary:
        summary.pop("users")
    if "reactions" in summary:
        summary["reactions"] = [{key: value for key, value in reaction.items() if key != "users"}
                                for reaction in summary["reactions"]]
    return f"{guild_name} / {labels[kind]}\n{canonical(summary)}"


def state_chunks(documents: Iterable[Document]) -> list[Chunk]:
    chunks = []
    for doc in documents:
        if doc.source_type != SOURCE_TYPE:
            continue
        row = doc.metadata["state_data"]
        # Record zero-reaction messages in the exact catalog, without embedding every empty result.
        if doc.metadata["resource_kind"] == "reactions" and row["id"] != "@collection" and not row.get("reactions"):
            continue
        chunks.append(Chunk(id=f"discord-state:{doc.id}", document_id=doc.id, text=doc.text, index=0,
                            metadata={**doc.metadata, "chunk_stage": "discord_state"}))
    return chunks
