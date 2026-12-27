from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from typing import Iterable
import uuid

from kumc_agent.domain.models.document import Document
from kumc_agent.utils.hashing import stable_hash


SOURCE_MANIFEST_FILE_NAME = "source_manifest.json"
SOURCE_MANIFEST_SCHEMA_VERSION = 1
INDEX_PIPELINE_VERSION = 1

_VOLATILE_METADATA_KEYS = frozenset(
    {
        "file_mtime",
        "updated_at",
        "source_sync_id",
        "sync_id",
        "observed_at",
        "started_at",
        "completed_at",
        "published_at",
        "publication",
        "pending_index_publish",
        "index_input_hash",
    }
)


def _stable_json_hash(value: object) -> str:
    return stable_hash(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
    )


@dataclass(frozen=True)
class SourceItemState:
    document_id: str
    source_type: str
    source_name: str
    content_hash: str
    revision: str
    access_hash: str
    metadata_hash: str
    state_hash: str

    def as_payload(self) -> dict[str, object]:
        return {
            "document_id": self.document_id,
            "source_type": self.source_type,
            "source_name": self.source_name,
            "content_hash": self.content_hash,
            "revision": self.revision,
            "access_hash": self.access_hash,
            "metadata_hash": self.metadata_hash,
            "state_hash": self.state_hash,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> SourceItemState:
        document_id = str(payload.get("document_id") or "").strip()
        source_type = str(payload.get("source_type") or "").strip()
        source_name = str(payload.get("source_name") or "").strip()
        if not document_id or not source_type or not source_name:
            raise ValueError("Source manifest item is missing its identity")
        item = cls(
            document_id=document_id,
            source_type=source_type,
            source_name=source_name,
            content_hash=str(payload.get("content_hash") or ""),
            revision=str(payload.get("revision") or ""),
            access_hash=str(payload.get("access_hash") or ""),
            metadata_hash=str(payload.get("metadata_hash") or ""),
            state_hash=str(payload.get("state_hash") or ""),
        )
        if not item.state_hash or item.state_hash != _item_state_hash(item):
            raise ValueError("Source manifest item checksum is invalid")
        return item


@dataclass(frozen=True)
class SourceTombstone:
    document_id: str
    source_type: str
    previous_state_hash: str
    reason: str
    detected_at: str
    expires_at: str

    def as_payload(self) -> dict[str, object]:
        return {
            "document_id": self.document_id,
            "source_type": self.source_type,
            "previous_state_hash": self.previous_state_hash,
            "reason": self.reason,
            "detected_at": self.detected_at,
            "expires_at": self.expires_at,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> SourceTombstone:
        document_id = str(payload.get("document_id") or "").strip()
        if not document_id:
            raise ValueError("Source tombstone is missing document_id")
        return cls(
            document_id=document_id,
            source_type=str(payload.get("source_type") or ""),
            previous_state_hash=str(payload.get("previous_state_hash") or ""),
            reason=str(payload.get("reason") or "deleted_or_permission_lost"),
            detected_at=str(payload.get("detected_at") or ""),
            expires_at=str(payload.get("expires_at") or ""),
        )


@dataclass(frozen=True)
class SourceStateManifest:
    config_hash: str
    fingerprint: str
    items: tuple[SourceItemState, ...]
    tombstones: tuple[SourceTombstone, ...] = tuple()
    created_at: str = ""

    def as_payload(self) -> dict[str, object]:
        return {
            "schema_version": SOURCE_MANIFEST_SCHEMA_VERSION,
            "pipeline_version": INDEX_PIPELINE_VERSION,
            "created_at": self.created_at or datetime.now(timezone.utc).isoformat(),
            "config_hash": self.config_hash,
            "fingerprint": self.fingerprint,
            "source_count": len(self.items),
            "items": [item.as_payload() for item in self.items],
            "tombstones": [item.as_payload() for item in self.tombstones],
        }

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> SourceStateManifest:
        if int(payload.get("schema_version") or 0) != SOURCE_MANIFEST_SCHEMA_VERSION:
            raise ValueError("Unsupported source manifest schema")
        if int(payload.get("pipeline_version") or 0) != INDEX_PIPELINE_VERSION:
            raise ValueError("Unsupported index pipeline version")
        raw_items = payload.get("items")
        raw_tombstones = payload.get("tombstones", [])
        if not isinstance(raw_items, list) or not isinstance(raw_tombstones, list):
            raise ValueError("Source manifest collections are invalid")
        items = tuple(
            sorted(
                (
                    SourceItemState.from_payload(item)
                    for item in raw_items
                    if isinstance(item, dict)
                ),
                key=lambda item: item.document_id,
            )
        )
        if len(items) != len(raw_items):
            raise ValueError("Source manifest contains an invalid item")
        if len({item.document_id for item in items}) != len(items):
            raise ValueError("Source manifest document IDs must be unique")
        tombstones = tuple(
            sorted(
                (
                    SourceTombstone.from_payload(item)
                    for item in raw_tombstones
                    if isinstance(item, dict)
                ),
                key=lambda item: item.document_id,
            )
        )
        if len(tombstones) != len(raw_tombstones):
            raise ValueError("Source manifest contains an invalid tombstone")
        tombstone_ids = {item.document_id for item in tombstones}
        if len(tombstone_ids) != len(tombstones):
            raise ValueError("Source manifest tombstone IDs must be unique")
        if tombstone_ids & {item.document_id for item in items}:
            raise ValueError("Active source items cannot also be tombstones")
        config_hash = str(payload.get("config_hash") or "")
        fingerprint = _manifest_fingerprint(items=items, config_hash=config_hash)
        if not config_hash or str(payload.get("fingerprint") or "") != fingerprint:
            raise ValueError("Source manifest fingerprint is invalid")
        expected_count = payload.get("source_count")
        if isinstance(expected_count, int) and expected_count != len(items):
            raise ValueError("Source manifest source_count is invalid")
        return cls(
            config_hash=config_hash,
            fingerprint=fingerprint,
            items=items,
            tombstones=tombstones,
            created_at=str(payload.get("created_at") or ""),
        )

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(
            f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            with temporary.open("w", encoding="utf-8") as writer:
                writer.write(
                    json.dumps(self.as_payload(), ensure_ascii=False, indent=2)
                    + "\n"
                )
                writer.flush()
                os.fsync(writer.fileno())
            os.replace(temporary, path)
            _fsync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)
        return path


@dataclass(frozen=True)
class SourceChangeSummary:
    new: int = 0
    updated: int = 0
    permission_changed: int = 0
    deleted: int = 0
    unchanged: int = 0
    config_changed: bool = False
    tombstones_changed: bool = False
    first_manifest: bool = False

    @property
    def has_changes(self) -> bool:
        return bool(
            self.first_manifest
            or self.config_changed
            or self.new
            or self.updated
            or self.permission_changed
            or self.deleted
            or self.tombstones_changed
        )

    def as_payload(self) -> dict[str, object]:
        return {
            "new": self.new,
            "updated": self.updated,
            "permission_changed": self.permission_changed,
            "deleted": self.deleted,
            "unchanged": self.unchanged,
            "config_changed": self.config_changed,
            "tombstones_changed": self.tombstones_changed,
            "first_manifest": self.first_manifest,
            "has_changes": self.has_changes,
        }


def build_source_manifest(
    *,
    documents: Iterable[Document],
    config_payload: object,
) -> SourceStateManifest:
    items = build_source_item_states(documents)
    config_hash = _stable_json_hash(
        {
            "pipeline_version": INDEX_PIPELINE_VERSION,
            "config": config_payload,
        }
    )
    return SourceStateManifest(
        config_hash=config_hash,
        fingerprint=_manifest_fingerprint(items=items, config_hash=config_hash),
        items=items,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def build_source_item_states(
    documents: Iterable[Document],
) -> tuple[SourceItemState, ...]:
    items = tuple(
        sorted(
            (_source_item_state(document) for document in documents),
            key=lambda item: item.document_id,
        )
    )
    if len({item.document_id for item in items}) != len(items):
        raise ValueError("Source documents must have unique IDs")
    return items


def load_source_manifest(path: Path) -> SourceStateManifest:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Source manifest must be a JSON object")
    return SourceStateManifest.from_payload(payload)


def compare_source_manifests(
    *,
    previous: SourceStateManifest | None,
    current: SourceStateManifest,
) -> SourceChangeSummary:
    if previous is None:
        return SourceChangeSummary(
            new=len(current.items),
            config_changed=True,
            first_manifest=True,
        )
    previous_by_id = {item.document_id: item for item in previous.items}
    current_by_id = {item.document_id: item for item in current.items}
    new = updated = permission_changed = unchanged = 0
    for document_id, item in current_by_id.items():
        prior = previous_by_id.get(document_id)
        if prior is None:
            new += 1
        elif prior.state_hash == item.state_hash:
            unchanged += 1
        elif (
            prior.content_hash == item.content_hash
            and prior.revision == item.revision
            and prior.access_hash != item.access_hash
        ):
            permission_changed += 1
        else:
            updated += 1
    return SourceChangeSummary(
        new=new,
        updated=updated,
        permission_changed=permission_changed,
        deleted=len(set(previous_by_id) - set(current_by_id)),
        unchanged=unchanged,
        config_changed=previous.config_hash != current.config_hash,
    )


def retain_source_tombstones(
    *,
    previous: SourceStateManifest | None,
    current: SourceStateManifest,
    retention_days: int,
    now: datetime | None = None,
) -> SourceStateManifest:
    observed_at = now or datetime.now(timezone.utc)
    if observed_at.tzinfo is None:
        observed_at = observed_at.replace(tzinfo=timezone.utc)
    active_ids = {item.document_id for item in current.items}
    retained: dict[str, SourceTombstone] = {}
    if previous is not None:
        for tombstone in previous.tombstones:
            if tombstone.document_id in active_ids:
                continue
            expires_at = _parse_datetime(tombstone.expires_at)
            if expires_at is not None and expires_at > observed_at:
                retained[tombstone.document_id] = tombstone

        current_ids = {item.document_id for item in current.items}
        expires_at = observed_at + timedelta(days=max(0, int(retention_days)))
        if retention_days > 0:
            for prior in previous.items:
                if prior.document_id in current_ids:
                    continue
                retained[prior.document_id] = SourceTombstone(
                    document_id=prior.document_id,
                    source_type=prior.source_type,
                    previous_state_hash=prior.state_hash,
                    reason="deleted_or_permission_lost",
                    detected_at=observed_at.isoformat(),
                    expires_at=expires_at.isoformat(),
                )
    return replace(
        current,
        tombstones=tuple(sorted(retained.values(), key=lambda item: item.document_id)),
    )


def _source_item_state(document: Document) -> SourceItemState:
    metadata = dict(document.metadata or {})
    access_scope = metadata.get("access_scope")
    normalized_access = dict(access_scope) if isinstance(access_scope, dict) else {}
    revision = _metadata_revision(metadata)
    index_input_hash = str(metadata.get("index_input_hash") or "").strip()
    normalized_metadata = _normalize_metadata(metadata)
    item = SourceItemState(
        document_id=str(document.id),
        source_type=str(document.source_type),
        source_name=str(document.source_name),
        content_hash=index_input_hash or stable_hash(str(document.text or "")),
        revision=revision,
        access_hash=_stable_json_hash(normalized_access),
        metadata_hash=_stable_json_hash(normalized_metadata),
        state_hash="",
    )
    return replace(item, state_hash=_item_state_hash(item))


def _item_state_hash(item: SourceItemState) -> str:
    return _stable_json_hash(
        {
            "document_id": item.document_id,
            "source_type": item.source_type,
            "source_name": item.source_name,
            "content_hash": item.content_hash,
            "revision": item.revision,
            "access_hash": item.access_hash,
            "metadata_hash": item.metadata_hash,
        }
    )


def _manifest_fingerprint(
    *,
    items: tuple[SourceItemState, ...],
    config_hash: str,
) -> str:
    return _stable_json_hash(
        {
            "pipeline_version": INDEX_PIPELINE_VERSION,
            "config_hash": config_hash,
            "items": [item.state_hash for item in items],
        }
    )


def _metadata_revision(metadata: dict[str, object]) -> str:
    for key in (
        "index_revision",
        "source_channel_revision",
        "source_revision",
        "drive_modified_time",
        "hatenablog_updated_at",
        "crafters_colony_published_at",
        "modified_time",
        "revision",
    ):
        value = str(metadata.get(key) or "").strip()
        if value:
            return value
    return ""


def normalize_index_input_metadata(metadata: dict[str, object]) -> dict[str, object]:
    """Remove run-local metadata that must not invalidate an index generation."""

    return _normalize_metadata(metadata)


def normalize_index_content_metadata(
    metadata: dict[str, object],
) -> dict[str, object]:
    """Return metadata that can affect chunk text, excluding access-only state."""

    normalized = _normalize_metadata(metadata)
    for key in (
        "access_scope",
        "source_acl_hash",
        "source_channel_revision",
        "index_status",
        "redaction_policy",
    ):
        normalized.pop(key, None)
    return normalized


def _normalize_metadata(metadata: dict[str, object]) -> dict[str, object]:
    normalized: dict[str, object] = {}
    for raw_key, raw_value in metadata.items():
        key = str(raw_key)
        if key in _VOLATILE_METADATA_KEYS:
            continue
        normalized[key] = _normalize_value(raw_value)
    return normalized


def _normalize_value(value: object) -> object:
    if isinstance(value, dict):
        return _normalize_metadata({str(key): item for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item) for item in value]
    if isinstance(value, set):
        return sorted((_normalize_value(item) for item in value), key=str)
    return value


def _parse_datetime(value: str) -> datetime | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
