from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import shutil
import threading
import uuid

from kumc_agent.utils.hashing import stable_hash

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 1
_ACTIVE = "active"
_DENIED_STATUSES = frozenset({"deleted", "permission_lost", "quarantined"})


@dataclass(frozen=True)
class DiscordSyncWorkspace:
    sync_id: str
    root_dir: Path
    active_dir: Path
    source_guild_ids: tuple[str, ...]
    started_at: datetime


class DiscordLifecycleStore:
    """Generation-based raw Discord source store and lifecycle status reader.

    A source generation becomes visible through ``current.json`` only after every
    channel in that generation has been reconciled. Query-time access checks read
    the same pointer, so changed or unverified channels can be denied while the
    derived index generation is still being built.
    """

    def __init__(
        self,
        *,
        root_dir: Path,
        tombstone_retention_days: int = 90,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.tombstone_retention_days = max(0, int(tombstone_retention_days))
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._cache_lock = threading.RLock()
        self._cached_signature: tuple[object, ...] | None = None
        self._cached_statuses: dict[tuple[str, str], tuple[str, str]] = {}
        self._cached_resources: dict[tuple[str, str, str], dict[str, object]] = {}
        self._cached_authoritative = False
        self._cached_valid = False

    @property
    def pointer_path(self) -> Path:
        return self.root_dir / "current.json"

    @property
    def releases_dir(self) -> Path:
        return self.root_dir / ".releases"

    @property
    def staging_dir(self) -> Path:
        return self.root_dir / ".staging"

    def now(self) -> datetime:
        value = self._clock()
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def begin_sync(self, *, source_guild_ids: Iterable[int | str]) -> "DiscordSyncSession":
        now = self.now()
        sync_id = f"discord-{now.strftime('%Y%m%dT%H%M%S%fZ')}-{uuid.uuid4().hex[:12]}"
        workspace_root = self.staging_dir / sync_id
        active_dir = workspace_root / "active"
        active_dir.mkdir(parents=True, exist_ok=False)
        workspace = DiscordSyncWorkspace(
            sync_id=sync_id,
            root_dir=workspace_root,
            active_dir=active_dir,
            source_guild_ids=tuple(
                sorted(
                    {
                        str(value).strip()
                        for value in source_guild_ids
                        if str(value).strip()
                    }
                )
            ),
            started_at=now,
        )
        return DiscordSyncSession(store=self, workspace=workspace)

    def resolve_active_dir(self) -> Path:
        """Return the committed active raw directory, or the legacy root pre-migration."""

        if not self.pointer_path.exists():
            return self.root_dir
        snapshot = self._read_current_snapshot()
        if snapshot is None:
            raise RuntimeError("Discord source lifecycle pointer is invalid")
        _, release_dir, _ = snapshot
        active_dir = release_dir / "active"
        if not active_dir.is_dir():
            raise RuntimeError("Discord source generation has no active directory")
        return active_dir

    def current_sync_id(self) -> str:
        snapshot = self._read_current_snapshot()
        if snapshot is None:
            return ""
        pointer, _, _ = snapshot
        return str(pointer.get("sync_id") or "")

    def history_revision(self) -> str:
        """Invalidate retained answers when source visibility/revisions change."""
        statuses, authoritative, valid = self._cached_status_snapshot()
        rows = [[*key, *value] for key, value in sorted(statuses.items())]
        rows.extend([
            [row.get("guild_id"), row.get("kind"), row.get("scope_id"), row.get("revision"),
             row.get("status"), row.get("pending_index_publish")]
            for row in self.load_current_manifest().get("resources", [])
        ])
        return stable_hash(json.dumps([authoritative, valid, rows], sort_keys=True))

    def resource_state(self, *, guild_id: str, kind: str, scope_id: str) -> dict[str, object] | None:
        self._cached_status_snapshot()
        with self._cache_lock:
            row = self._cached_resources.get((guild_id, kind, scope_id))
            return dict(row) if row is not None else None

    def resource_status(self, *, guild_id: str, kind: str, scope_id: str, revision: str) -> str:
        row = self.resource_state(guild_id=guild_id, kind=kind, scope_id=scope_id)
        if not row or row.get("revision") != revision or row.get("pending_index_publish"):
            return "quarantined"
        return str(row.get("status") or "quarantined")

    def resource_inventory(self, *, guild_id: str, kind: str) -> dict[str, str]:
        self._cached_status_snapshot()
        with self._cache_lock:
            return {scope_id: stable_hash(json.dumps([
                        row.get("revision"), row.get("status"), row.get("pending_index_publish")
                    ]))
                    for (source_guild, source_kind, scope_id), row in self._cached_resources.items()
                    if source_guild == guild_id and source_kind == kind}

    def load_current_manifest(self) -> dict[str, object]:
        snapshot = self._read_current_snapshot()
        if snapshot is None:
            return {}
        return dict(snapshot[2])

    def channel_status(
        self,
        *,
        guild_id: str,
        channel_id: str,
        source_revision: str | None = None,
    ) -> str | None:
        guild = str(guild_id or "").strip()
        channel = str(channel_id or "").strip()
        if not guild or not channel:
            return "quarantined"
        if not self.pointer_path.exists():
            # Legacy raw/index data has not completed a lifecycle-aware sync.
            return "quarantined"

        statuses, authoritative, valid = self._cached_status_snapshot()
        if not valid:
            return "quarantined"
        state = statuses.get((guild, channel))
        if state is not None:
            status, expected_revision = state
            if status == _ACTIVE and source_revision is not None:
                observed_revision = str(source_revision or "").strip()
                if (
                    not observed_revision
                    or not expected_revision
                    or observed_revision != expected_revision
                ):
                    return "quarantined"
            return status
        return "quarantined" if authoritative else None

    def previous_channel_states(self) -> dict[tuple[str, str], dict[str, object]]:
        manifest = self.load_current_manifest()
        states: dict[tuple[str, str], dict[str, object]] = {}
        rows = manifest.get("channels")
        if isinstance(rows, list):
            for raw in rows:
                if not isinstance(raw, dict):
                    continue
                guild_id = str(raw.get("guild_id") or "").strip()
                channel_id = str(raw.get("channel_id") or "").strip()
                if guild_id and channel_id:
                    states[(guild_id, channel_id)] = dict(raw)
        if states or self.pointer_path.exists():
            return states
        return self._legacy_channel_states()

    def previous_channel_records(
        self,
        *,
        guild_id: str,
        channel_id: str,
    ) -> list[dict[str, object]]:
        try:
            active_dir = self.resolve_active_dir()
        except RuntimeError:
            return []
        path = active_dir / str(guild_id) / f"{channel_id}.jsonl"
        return _read_jsonl_records(path)

    def retained_tombstones(self) -> list[dict[str, object]]:
        manifest = self.load_current_manifest()
        rows = manifest.get("tombstones")
        if not isinstance(rows, list):
            return []
        now = self.now()
        retained: list[dict[str, object]] = []
        for raw in rows:
            if not isinstance(raw, dict):
                continue
            expires_at = _parse_datetime(str(raw.get("expires_at") or ""))
            if expires_at is None or expires_at <= now:
                continue
            retained.append(dict(raw))
        return retained

    def publish(
        self,
        *,
        workspace: DiscordSyncWorkspace,
        manifest: dict[str, object],
    ) -> str:
        if workspace.root_dir.parent != self.staging_dir:
            raise ValueError("Discord sync workspace is outside the staging directory")
        if workspace.root_dir.name != workspace.sync_id:
            raise ValueError("Discord sync workspace ID mismatch")
        if str(manifest.get("sync_id") or "") != workspace.sync_id:
            raise ValueError("Discord source manifest ID mismatch")

        manifest_path = workspace.root_dir / "manifest.json"
        _write_json_fsync(manifest_path, manifest)
        _fsync_tree(workspace.root_dir)

        self.releases_dir.mkdir(parents=True, exist_ok=True)
        release_dir = self.releases_dir / workspace.sync_id
        if release_dir.exists():
            raise FileExistsError(f"Discord source release already exists: {release_dir}")
        os.replace(workspace.root_dir, release_dir)
        _fsync_directory(self.releases_dir)

        committed_manifest = release_dir / "manifest.json"
        checksum = stable_hash(committed_manifest.read_text(encoding="utf-8"))
        pointer = {
            "schema_version": _SCHEMA_VERSION,
            "sync_id": workspace.sync_id,
            "release": workspace.sync_id,
            "manifest_checksum": checksum,
            "updated_at": self.now().isoformat(),
        }
        _write_json_atomic(self.pointer_path, pointer)
        self._invalidate_cache()

        try:
            self._prune_noncurrent_source_data(current_sync_id=workspace.sync_id)
        except Exception:
            logger.exception("Failed to prune superseded Discord raw source data")
        return workspace.sync_id

    def mark_index_published(
        self,
        *,
        sync_id: str,
        snapshot_id: str,
        chunks_path: Path | None = None,
        chunks_dir: Path | None = None,
    ) -> bool:
        snapshot = self._read_current_snapshot()
        if snapshot is None:
            return False
        pointer, release_dir, manifest = snapshot
        if str(pointer.get("sync_id") or "") != str(sync_id or ""):
            return False
        if (chunks_path is None) != (chunks_dir is None):
            raise ValueError(
                "Discord index validation requires both chunks_path and chunks_dir"
            )
        rows = manifest.get("channels")
        if not isinstance(rows, list):
            return False
        has_pending_channels = any(
            isinstance(raw, dict) and bool(raw.get("pending_index_publish"))
            for raw in rows
        )
        has_pending_channels = has_pending_channels or bool(manifest.get("resources"))
        if has_pending_channels and chunks_path is None:
            raise ValueError(
                "Pending Discord sources require validated index artifacts"
            )
        if chunks_path is not None and chunks_dir is not None:
            self._validate_index_artifacts(
                manifest=manifest,
                chunks_path=Path(chunks_path),
                chunks_dir=Path(chunks_dir),
            )

        published_at = self.now().isoformat()
        updated_rows: list[dict[str, object]] = []
        for raw in rows:
            if not isinstance(raw, dict):
                continue
            row = dict(raw)
            if bool(row.get("pending_index_publish")):
                row["index_status"] = _ACTIVE
                row["reason"] = ""
                row["pending_index_publish"] = False
                row["published_at"] = published_at
            updated_rows.append(row)
        manifest["channels"] = updated_rows
        for resource in manifest.get("resources", []):
            resource["pending_index_publish"] = False
        manifest["publication"] = {
            "status": "published",
            "snapshot_id": str(snapshot_id or ""),
            "published_at": published_at,
        }

        manifest_path = release_dir / "manifest.json"
        _write_json_atomic(manifest_path, manifest)
        updated_pointer = dict(pointer)
        updated_pointer["manifest_checksum"] = stable_hash(
            manifest_path.read_text(encoding="utf-8")
        )
        updated_pointer["updated_at"] = published_at
        _write_json_atomic(self.pointer_path, updated_pointer)
        self._invalidate_cache()
        return True

    def validate_index_artifacts(
        self,
        *,
        sync_id: str,
        chunks_path: Path,
        chunks_dir: Path,
    ) -> bool:
        snapshot = self._read_current_snapshot()
        if snapshot is None:
            return False
        pointer, _, manifest = snapshot
        if str(pointer.get("sync_id") or "") != str(sync_id or ""):
            return False
        self._validate_index_artifacts(
            manifest=manifest,
            chunks_path=Path(chunks_path),
            chunks_dir=Path(chunks_dir),
        )
        return True

    @staticmethod
    def _validate_index_artifacts(
        *,
        manifest: dict[str, object],
        chunks_path: Path,
        chunks_dir: Path,
    ) -> None:
        if not chunks_path.is_file() or not chunks_dir.is_dir():
            raise ValueError("Discord index artifacts are missing")
        if manifest.get("resources"):
            from kumc_agent.infra.storage.discord_state import validate_catalog_resources
            validate_catalog_resources(
                chunks_dir.parent / "index" / "discord_state.sqlite3", manifest["resources"]
            )
        resolved_chunks_dir = chunks_dir.resolve(strict=True)
        try:
            chunks_path.resolve(strict=True).relative_to(resolved_chunks_dir)
        except ValueError as exc:
            raise ValueError(
                "Discord core chunks path is outside the chunks directory"
            ) from exc

        rows = manifest.get("channels")
        if not isinstance(rows, list):
            raise ValueError("Discord lifecycle manifest has no channel states")
        channel_states: dict[tuple[str, str], dict[str, object]] = {}
        for raw in rows:
            if not isinstance(raw, dict):
                continue
            guild_id = str(raw.get("guild_id") or "").strip()
            channel_id = str(raw.get("channel_id") or "").strip()
            if guild_id and channel_id:
                channel_states[(guild_id, channel_id)] = dict(raw)

        seen_core_channels: set[tuple[str, str]] = set()
        artifact_paths = sorted(
            set(chunks_dir.rglob("*.jsonl")) | {chunks_path},
            key=lambda value: value.as_posix(),
        )
        resolved_core_path = chunks_path.resolve(strict=True)
        for path in artifact_paths:
            if path.is_symlink():
                raise ValueError(
                    f"Discord index artifact cannot be a symbolic link: {path}"
                )
            resolved_path = path.resolve(strict=True)
            try:
                resolved_path.relative_to(resolved_chunks_dir)
            except ValueError as exc:
                raise ValueError(
                    f"Discord index artifact is outside the chunks directory: {path}"
                ) from exc
            is_core = resolved_path == resolved_core_path
            for metadata in _iter_chunk_metadata(path):
                source_type = str(metadata.get("source_type") or "").strip().lower()
                source_name = str(
                    metadata.get("source_file_name")
                    or metadata.get("source_name")
                    or ""
                ).strip()
                is_discord = source_type in {
                    "discord",
                    "discord_message",
                    "messages",
                } or source_name.startswith("discord/")
                if not is_discord:
                    continue

                guild_id = str(metadata.get("guild_id") or "").strip()
                channel_id = str(metadata.get("channel_id") or "").strip()
                key = (guild_id, channel_id)
                state = channel_states.get(key)
                if state is None:
                    raise ValueError(
                        "Discord index contains an unknown lifecycle source: "
                        f"{guild_id}/{channel_id}"
                    )
                if str(state.get("observed_status") or "").strip() != _ACTIVE:
                    raise ValueError(
                        "Discord index retained an inactive source: "
                        f"{guild_id}/{channel_id}"
                    )
                expected_revision = str(
                    state.get("source_revision") or ""
                ).strip()
                observed_revision = str(
                    metadata.get("source_channel_revision") or ""
                ).strip()
                if not expected_revision or observed_revision != expected_revision:
                    raise ValueError(
                        "Discord index source revision mismatch: "
                        f"{guild_id}/{channel_id}"
                    )
                if is_core:
                    seen_core_channels.add(key)

        for key, state in channel_states.items():
            if str(state.get("observed_status") or "").strip() != _ACTIVE:
                continue
            if int(state.get("message_count") or 0) <= 0:
                continue
            if key not in seen_core_channels:
                raise ValueError(
                    "Discord active source is missing from the core index chunks: "
                    f"{key[0]}/{key[1]}"
                )

    def publish_all_inactive(
        self,
        *,
        source_guild_ids: Iterable[int | str],
        status: str,
        reason: str,
    ) -> str:
        session = self.begin_sync(source_guild_ids=source_guild_ids)
        try:
            for state in session.previous_channels.values():
                session.stage_inactive_channel(
                    guild_id=str(state.get("guild_id") or ""),
                    channel_id=str(state.get("channel_id") or ""),
                    status=status,
                    reason=reason,
                    previous_state=state,
                )
            return session.finalize(
                guilds=[
                    {
                        "guild_id": guild_id,
                        "index_status": status,
                        "reason": reason,
                        "observed_at": self.now().isoformat(),
                    }
                    for guild_id in session.workspace.source_guild_ids
                ]
            )
        except BaseException:
            session.abort()
            raise

    def discard_workspace(self, workspace: DiscordSyncWorkspace) -> None:
        if workspace.root_dir.parent != self.staging_dir:
            raise ValueError("Discord sync workspace is outside the staging directory")
        shutil.rmtree(workspace.root_dir, ignore_errors=True)

    def _legacy_channel_states(self) -> dict[tuple[str, str], dict[str, object]]:
        states: dict[tuple[str, str], dict[str, object]] = {}
        if not self.root_dir.exists():
            return states
        for guild_dir in sorted(self.root_dir.iterdir(), key=lambda value: value.name):
            if not guild_dir.is_dir() or not guild_dir.name.isdigit():
                continue
            for path in sorted(guild_dir.glob("*.jsonl"), key=lambda value: value.name):
                records = _read_jsonl_records(path)
                metadata = _first_record_metadata(records)
                guild_id = str(metadata.get("guild_id") or guild_dir.name).strip()
                channel_id = str(metadata.get("channel_id") or path.stem).strip()
                if not guild_id or not channel_id:
                    continue
                checksum = _records_checksum(records)
                states[(guild_id, channel_id)] = {
                    "source_kind": "discord_channel",
                    "external_id": _channel_external_id(guild_id, channel_id),
                    "guild_id": guild_id,
                    "guild_name": str(metadata.get("guild_name") or ""),
                    "channel_id": channel_id,
                    "channel_name": str(metadata.get("channel_name") or ""),
                    "parent_channel_id": "",
                    "channel_type": "legacy",
                    "checksum": checksum,
                    "source_revision": checksum,
                    "source_acl_hash": "",
                    "message_count": len(records),
                    "index_status": _ACTIVE,
                    "observed_status": _ACTIVE,
                    "pending_index_publish": False,
                    "reason": "legacy_import",
                }
        return states

    def _read_current_snapshot(
        self,
    ) -> tuple[dict[str, object], Path, dict[str, object]] | None:
        if not self.pointer_path.exists():
            return None
        try:
            pointer_raw = json.loads(self.pointer_path.read_text(encoding="utf-8"))
            if not isinstance(pointer_raw, dict):
                return None
            pointer = dict(pointer_raw)
            if int(pointer.get("schema_version") or 0) != _SCHEMA_VERSION:
                return None
            release_name = str(pointer.get("release") or "").strip()
            if not _is_safe_release_name(release_name):
                return None
            release_dir = self.releases_dir / release_name
            manifest_path = release_dir / "manifest.json"
            if not manifest_path.is_file():
                return None
            raw_text = manifest_path.read_text(encoding="utf-8")
            expected = str(pointer.get("manifest_checksum") or "")
            if not expected or stable_hash(raw_text) != expected:
                return None
            manifest_raw = json.loads(raw_text)
            if not isinstance(manifest_raw, dict):
                return None
            manifest = dict(manifest_raw)
            if int(manifest.get("schema_version") or 0) != _SCHEMA_VERSION:
                return None
            if str(manifest.get("sync_id") or "") != str(pointer.get("sync_id") or ""):
                return None
            return pointer, release_dir, manifest
        except Exception:
            logger.warning("Failed to read Discord source lifecycle snapshot", exc_info=True)
            return None

    def _cached_status_snapshot(
        self,
    ) -> tuple[dict[tuple[str, str], tuple[str, str]], bool, bool]:
        pointer_signature = _path_signature(self.pointer_path)
        manifest_signature: tuple[int, int] | None = None
        release_name = ""
        try:
            pointer_raw = json.loads(self.pointer_path.read_text(encoding="utf-8"))
            if isinstance(pointer_raw, dict):
                release_name = str(pointer_raw.get("release") or "")
                if _is_safe_release_name(release_name):
                    manifest_signature = _path_signature(
                        self.releases_dir / release_name / "manifest.json"
                    )
        except Exception:
            pass
        signature: tuple[object, ...] = (
            pointer_signature,
            release_name,
            manifest_signature,
        )
        with self._cache_lock:
            if signature == self._cached_signature:
                return (
                    dict(self._cached_statuses),
                    self._cached_authoritative,
                    self._cached_valid,
                )

            snapshot = self._read_current_snapshot()
            statuses: dict[tuple[str, str], tuple[str, str]] = {}
            resources: dict[tuple[str, str, str], dict[str, object]] = {}
            authoritative = True
            valid = snapshot is not None
            if snapshot is not None:
                manifest = snapshot[2]
                for row in manifest.get("resources", []):
                    if isinstance(row, dict):
                        key = (str(row.get("guild_id", "")), str(row.get("kind", "")), str(row.get("scope_id", "")))
                        resources[key] = dict(row)
                authoritative = bool(manifest.get("authoritative", True))
                rows = manifest.get("channels")
                if isinstance(rows, list):
                    for raw in rows:
                        if not isinstance(raw, dict):
                            continue
                        guild_id = str(raw.get("guild_id") or "").strip()
                        channel_id = str(raw.get("channel_id") or "").strip()
                        status = str(raw.get("index_status") or "quarantined").strip().lower()
                        if status not in {_ACTIVE, *_DENIED_STATUSES}:
                            status = "quarantined"
                        source_revision = str(raw.get("source_revision") or "").strip()
                        if guild_id and channel_id:
                            statuses[(guild_id, channel_id)] = (
                                status,
                                source_revision,
                            )
            self._cached_signature = signature
            self._cached_statuses = statuses
            self._cached_resources = resources
            self._cached_authoritative = authoritative
            self._cached_valid = valid
            return dict(statuses), authoritative, valid

    def _invalidate_cache(self) -> None:
        with self._cache_lock:
            self._cached_signature = None
            self._cached_statuses = {}
            self._cached_resources = {}
            self._cached_authoritative = False
            self._cached_valid = False

    def _prune_noncurrent_source_data(self, *, current_sync_id: str) -> None:
        if self.releases_dir.exists():
            for child in self.releases_dir.iterdir():
                if child.name == current_sync_id:
                    continue
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink(missing_ok=True)

        # The first generation migrates the old direct guild/channel layout.
        if self.root_dir.exists():
            for child in self.root_dir.iterdir():
                if child.name in {".releases", ".staging", "current.json"}:
                    continue
                if child.is_dir() and child.name.isdigit():
                    shutil.rmtree(child)
                elif child.is_file() and (
                    child.suffix == ".jsonl" or child.name.endswith(".state.json")
                ):
                    child.unlink(missing_ok=True)


class DiscordSyncSession:
    def __init__(
        self,
        *,
        store: DiscordLifecycleStore,
        workspace: DiscordSyncWorkspace,
    ) -> None:
        self.store = store
        self.workspace = workspace
        self.previous_channels = store.previous_channel_states()
        from kumc_agent.infra.loaders.discord_state_store import resource_key
        self.previous_resources = {
            resource_key(row["guild_id"], row["kind"], row["scope_id"]): row
            for row in store.load_current_manifest().get("resources", [])
        }
        self.resources: dict[str, dict[str, object]] = {}
        self.channels: dict[tuple[str, str], dict[str, object]] = {}
        self._tombstones: dict[str, dict[str, object]] = {
            str(row.get("external_id") or ""): dict(row)
            for row in store.retained_tombstones()
            if str(row.get("external_id") or "")
        }
        self.seen_messages = 0
        self.new_messages = 0
        self.edited_messages = 0
        self.deleted_messages = 0
        self.permission_lost_channels = 0
        self.quarantined_channels = 0

    def stage_resource(self, **kwargs: object) -> None:
        from kumc_agent.infra.loaders.discord_state_store import stage_resource
        stage_resource(self, **kwargs)

    def stage_active_channel(
        self,
        *,
        guild_id: int | str,
        channel_id: int | str,
        guild_name: str,
        channel_name: str,
        parent_channel_id: int | str | None,
        channel_type: str,
        source_acl_hash: str,
        records: list[dict[str, object]],
    ) -> dict[str, int | bool | str]:
        guild = _required_id(guild_id, label="guild_id")
        channel = _required_id(channel_id, label="channel_id")
        key = (guild, channel)
        if key in self.channels:
            raise ValueError(f"Discord channel staged twice: {guild}/{channel}")

        normalized_records = _validate_channel_records(
            records=records,
            guild_id=guild,
            channel_id=channel,
        )
        previous_records = self.store.previous_channel_records(
            guild_id=guild,
            channel_id=channel,
        )
        previous_by_id = _records_by_message_id(previous_records)
        current_by_id = _records_by_message_id(normalized_records)

        new_ids = set(current_by_id) - set(previous_by_id)
        deleted_ids = set(previous_by_id) - set(current_by_id)
        edited_ids = {
            message_id
            for message_id in set(current_by_id) & set(previous_by_id)
            if _record_checksum(current_by_id[message_id])
            != _record_checksum(previous_by_id[message_id])
        }

        checksum = _records_checksum(normalized_records)
        record_metadata = _first_record_metadata(normalized_records)
        source_revision = stable_hash(
            _canonical_json(
                {
                    "checksum": checksum,
                    "source_acl_hash": str(source_acl_hash or ""),
                    "guild_name": str(guild_name or ""),
                    "channel_name": str(channel_name or ""),
                    "parent_channel_id": str(parent_channel_id or ""),
                    "channel_type": str(channel_type or "text"),
                    "category_id": str(record_metadata.get("category_id") or ""),
                    "category_name": str(record_metadata.get("category_name") or ""),
                    "source_file_name": str(
                        record_metadata.get("source_file_name") or ""
                    ),
                }
            )
        )
        for record in normalized_records:
            metadata = dict(record["metadata"])
            metadata["source_channel_revision"] = source_revision
            record["metadata"] = metadata

        for message_id in sorted(deleted_ids):
            previous_checksum = _record_checksum(previous_by_id[message_id])
            self._add_tombstone(
                external_id=_message_external_id(guild, channel, message_id),
                source_kind="discord_message",
                guild_id=guild,
                channel_id=channel,
                message_id=message_id,
                status="deleted",
                reason="message_missing_from_full_reconciliation",
                previous_checksum=previous_checksum,
            )

        output_path = self.workspace.active_dir / guild / f"{channel}.jsonl"
        _write_jsonl_fsync(output_path, normalized_records)

        previous = self.previous_channels.get(key)
        previous_revision = str((previous or {}).get("source_revision") or "")
        previous_status = str((previous or {}).get("index_status") or "")
        changed = bool(
            previous is None
            or previous_status != _ACTIVE
            or previous_revision != source_revision
        )
        observed_at = self.store.now().isoformat()
        state = {
            "source_kind": "discord_channel",
            "external_id": _channel_external_id(guild, channel),
            "guild_id": guild,
            "guild_name": str(guild_name or ""),
            "channel_id": channel,
            "channel_name": str(channel_name or ""),
            "parent_channel_id": str(parent_channel_id or ""),
            "channel_type": str(channel_type or "text"),
            "checksum": checksum,
            "source_revision": source_revision,
            "source_acl_hash": str(source_acl_hash or ""),
            "message_count": len(normalized_records),
            "index_status": "quarantined" if changed else _ACTIVE,
            "observed_status": _ACTIVE,
            "pending_index_publish": changed,
            "reason": "pending_index_publish" if changed else "",
            "observed_at": observed_at,
        }
        self.channels[key] = state
        self.seen_messages += len(normalized_records)
        self.new_messages += len(new_ids)
        self.edited_messages += len(edited_ids)
        self.deleted_messages += len(deleted_ids)
        return {
            "changed": changed,
            "new": len(new_ids),
            "edited": len(edited_ids),
            "deleted": len(deleted_ids),
            "checksum": checksum,
        }

    def stage_inactive_channel(
        self,
        *,
        guild_id: int | str,
        channel_id: int | str,
        status: str,
        reason: str,
        previous_state: dict[str, object] | None = None,
        guild_name: str = "",
        channel_name: str = "",
        parent_channel_id: int | str | None = None,
        channel_type: str = "",
    ) -> None:
        guild = _required_id(guild_id, label="guild_id")
        channel = _required_id(channel_id, label="channel_id")
        normalized_status = str(status or "").strip().lower()
        if normalized_status not in _DENIED_STATUSES:
            raise ValueError(f"Invalid inactive Discord source status: {status}")
        key = (guild, channel)
        if key in self.channels:
            return
        staged_active_path = self.workspace.active_dir / guild / f"{channel}.jsonl"
        staged_active_path.unlink(missing_ok=True)
        previous = dict(previous_state or self.previous_channels.get(key) or {})
        observed_at = self.store.now().isoformat()
        state = {
            "source_kind": "discord_channel",
            "external_id": _channel_external_id(guild, channel),
            "guild_id": guild,
            "guild_name": str(guild_name or previous.get("guild_name") or ""),
            "channel_id": channel,
            "channel_name": str(channel_name or previous.get("channel_name") or ""),
            "parent_channel_id": str(
                parent_channel_id or previous.get("parent_channel_id") or ""
            ),
            "channel_type": str(channel_type or previous.get("channel_type") or ""),
            "checksum": str(previous.get("checksum") or ""),
            "source_revision": str(previous.get("source_revision") or ""),
            "source_acl_hash": str(previous.get("source_acl_hash") or ""),
            "message_count": int(previous.get("message_count") or 0),
            "index_status": normalized_status,
            "observed_status": normalized_status,
            "pending_index_publish": False,
            "reason": str(reason or normalized_status),
            "observed_at": observed_at,
        }
        self.channels[key] = state
        self._add_tombstone(
            external_id=_channel_external_id(guild, channel),
            source_kind="discord_channel",
            guild_id=guild,
            channel_id=channel,
            message_id="",
            status=normalized_status,
            reason=str(reason or normalized_status),
            previous_checksum=str(previous.get("checksum") or ""),
        )
        if normalized_status == "permission_lost":
            self.permission_lost_channels += 1
        elif normalized_status == "quarantined":
            self.quarantined_channels += 1

    def finalize(self, *, guilds: list[dict[str, object]]) -> str:
        # Any prior channel omitted by the collector is unavailable until it can
        # be positively reconciled. This is deliberately fail-closed.
        for key, previous in self.previous_channels.items():
            if key in self.channels:
                continue
            self.stage_inactive_channel(
                guild_id=key[0],
                channel_id=key[1],
                status="quarantined",
                reason="channel_not_observed_in_sync",
                previous_state=previous,
            )

        # An inaccessible previous scope is unknown, not a successfully empty
        # collection. Keep only its status so aggregate counts remain partial.
        guild_states = {str(row.get("guild_id")): row for row in guilds}
        for key, previous in self.previous_resources.items():
            guild_id = str(previous["guild_id"])
            if key in self.resources or guild_id not in self.workspace.source_guild_ids:
                continue
            state = (self.channels.get((guild_id, str(previous["scope_id"])), {})
                     if previous["kind"] == "reactions" else guild_states.get(guild_id, {}))
            status = state.get("observed_status") or state.get("index_status") or "quarantined"
            if status == "deleted":
                continue
            self.stage_resource(
                guild_id=guild_id, guild_name=str(previous.get("guild_name") or ""),
                kind=str(previous["kind"]), scope_id=str(previous["scope_id"]), rows=[],
                status=status if status in {"permission_lost", "quarantined"} else "quarantined",
                reason=str(state.get("reason") or "resource_not_observed_in_sync"),
            )

        completed_at = self.store.now()
        manifest = {
            "schema_version": _SCHEMA_VERSION,
            "sync_id": self.workspace.sync_id,
            "authoritative": True,
            "started_at": self.workspace.started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "source_guild_ids": list(self.workspace.source_guild_ids),
            "resources": sorted(self.resources.values(), key=lambda row: (row["guild_id"], row["kind"], row["scope_id"])),
            "tombstone_retention_days": self.store.tombstone_retention_days,
            "guilds": sorted(
                [dict(row) for row in guilds],
                key=lambda row: str(row.get("guild_id") or ""),
            ),
            "channels": sorted(
                [dict(row) for row in self.channels.values()],
                key=lambda row: (
                    str(row.get("guild_id") or ""),
                    str(row.get("channel_id") or ""),
                ),
            ),
            "tombstones": sorted(
                [dict(row) for row in self._tombstones.values()],
                key=lambda row: (
                    str(row.get("detected_at") or ""),
                    str(row.get("external_id") or ""),
                ),
            ),
            "stats": {
                "seen_messages": self.seen_messages,
                "new_messages": self.new_messages,
                "edited_messages": self.edited_messages,
                "deleted_messages": self.deleted_messages,
                "permission_lost_channels": self.permission_lost_channels,
                "quarantined_channels": self.quarantined_channels,
            },
            "publication": {
                "status": "pending",
                "snapshot_id": "",
                "published_at": "",
            },
        }
        return self.store.publish(workspace=self.workspace, manifest=manifest)

    def abort(self) -> None:
        self.store.discard_workspace(self.workspace)

    def _add_tombstone(
        self,
        *,
        external_id: str,
        source_kind: str,
        guild_id: str,
        channel_id: str,
        message_id: str,
        status: str,
        reason: str,
        previous_checksum: str,
    ) -> None:
        if self.store.tombstone_retention_days <= 0:
            return
        detected_at = self.store.now()
        self._tombstones[external_id] = {
            "source_kind": source_kind,
            "external_id": external_id,
            "guild_id": guild_id,
            "channel_id": channel_id,
            "message_id": message_id,
            "index_status": status,
            "reason": reason,
            "previous_checksum": previous_checksum,
            "detected_at": detected_at.isoformat(),
            "expires_at": (
                detected_at + timedelta(days=self.store.tombstone_retention_days)
            ).isoformat(),
        }


def resolve_active_discord_messages_dir(root_dir: Path) -> Path:
    return DiscordLifecycleStore(root_dir=root_dir).resolve_active_dir()


def _required_id(value: int | str, *, label: str) -> str:
    normalized = str(value or "").strip()
    if not normalized:
        raise ValueError(f"Discord {label} is required")
    return normalized


def _channel_external_id(guild_id: str, channel_id: str) -> str:
    return f"discord_channel:{guild_id}:{channel_id}"


def _message_external_id(guild_id: str, channel_id: str, message_id: str) -> str:
    return f"discord_message:{guild_id}:{channel_id}:{message_id}"


def _record_message_id(record: dict[str, object]) -> str:
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        return ""
    return str(metadata.get("message_id") or metadata.get("chunk_id") or "").strip()


def _record_checksum(record: dict[str, object]) -> str:
    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        value = str(metadata.get("source_checksum") or "").strip()
        if value:
            return value
    return stable_hash(_canonical_json(record))


def _records_by_message_id(
    records: list[dict[str, object]],
) -> dict[str, dict[str, object]]:
    output: dict[str, dict[str, object]] = {}
    for record in records:
        message_id = _record_message_id(record)
        if message_id:
            output[message_id] = record
    return output


def _records_checksum(records: list[dict[str, object]]) -> str:
    return stable_hash(
        "\n".join(
            f"{_record_message_id(record)}:{_record_checksum(record)}"
            for record in records
        )
    )


def _validate_channel_records(
    *,
    records: list[dict[str, object]],
    guild_id: str,
    channel_id: str,
) -> list[dict[str, object]]:
    normalized: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for raw in records:
        if not isinstance(raw, dict):
            raise ValueError("Discord raw record must be an object")
        record = dict(raw)
        text = record.get("text")
        metadata = record.get("metadata")
        if not isinstance(text, str) or not text.strip() or not isinstance(metadata, dict):
            raise ValueError("Discord raw record has invalid text or metadata")
        message_id = str(metadata.get("message_id") or metadata.get("chunk_id") or "").strip()
        if not message_id:
            raise ValueError("Discord raw record has no message ID")
        if message_id in seen_ids:
            raise ValueError(f"Duplicate Discord message ID: {message_id}")
        seen_ids.add(message_id)
        if str(metadata.get("guild_id") or "") != guild_id:
            raise ValueError("Discord raw record guild ID mismatch")
        if str(metadata.get("channel_id") or "") != channel_id:
            raise ValueError("Discord raw record channel ID mismatch")
        record["metadata"] = dict(metadata)
        normalized.append(record)
    return normalized


def _first_record_metadata(records: list[dict[str, object]]) -> dict[str, object]:
    for record in records:
        metadata = record.get("metadata")
        if isinstance(metadata, dict):
            return dict(metadata)
    return {}


def _read_jsonl_records(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    records: list[dict[str, object]] = []
    try:
        with path.open("r", encoding="utf-8") as fr:
            for line in fr:
                raw = line.strip()
                if not raw:
                    continue
                payload = json.loads(raw)
                if isinstance(payload, dict):
                    records.append(dict(payload))
    except Exception:
        logger.warning("Failed to read Discord raw source file %s", path, exc_info=True)
        return []
    return records


def _iter_chunk_metadata(path: Path) -> Iterable[dict[str, object]]:
    with path.open("r", encoding="utf-8") as fr:
        for line_no, line in enumerate(fr, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid index chunk JSON in {path} at line {line_no}"
                ) from exc
            if not isinstance(payload, dict):
                raise ValueError(
                    f"Invalid index chunk record in {path} at line {line_no}"
                )
            metadata = payload.get("metadata")
            if not isinstance(metadata, dict):
                continue
            yield dict(metadata)


def _write_jsonl_fsync(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fw:
        for record in records:
            fw.write(_canonical_json(record) + "\n")
        fw.flush()
        os.fsync(fw.fileno())
    _fsync_directory(path.parent)


def _write_json_fsync(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fw:
        fw.write(_canonical_json(payload))
        fw.flush()
        os.fsync(fw.fileno())
    _fsync_directory(path.parent)


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        _write_json_fsync(tmp, payload)
        os.replace(tmp, path)
        _fsync_directory(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def _canonical_json(payload: object) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _is_safe_release_name(value: str) -> bool:
    return bool(value and value not in {".", ".."} and Path(value).name == value)


def _parse_datetime(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _path_signature(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _fsync_directory(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _fsync_tree(root: Path) -> None:
    for path in sorted(root.rglob("*"), key=lambda value: value.as_posix()):
        if not path.is_file():
            continue
        try:
            with path.open("rb") as fr:
                os.fsync(fr.fileno())
        except OSError:
            pass
    for path in sorted(
        (value for value in root.rglob("*") if value.is_dir()),
        key=lambda value: len(value.parts),
        reverse=True,
    ):
        _fsync_directory(path)
    _fsync_directory(root)
