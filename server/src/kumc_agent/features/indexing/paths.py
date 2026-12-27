from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
from typing import Iterator


logger = logging.getLogger(__name__)

SNAPSHOT_MANIFEST_SCHEMA_VERSION = 1
SNAPSHOT_LAYOUT_VERSION = 1


@dataclass(frozen=True)
class IndexSnapshot:
    snapshot_id: str
    release_dir: Path
    index_dir: Path
    chunks_dir: Path
    chunks_path: Path
    documents_path: Path
    manifest_path: Path | None
    manifest_sha256: str
    is_legacy: bool = False


class IndexSnapshotResolver:
    """Resolve and pin one immutable index generation for a read operation."""

    def __init__(
        self,
        *,
        index_root: Path,
        legacy_chunks_path: Path | None = None,
        legacy_documents_path: Path | None = None,
    ) -> None:
        self._index_root = Path(index_root)
        data_dir = self._index_root.parent
        self._legacy_chunks_path = Path(
            legacy_chunks_path or data_dir / "chunks" / "chunks.jsonl"
        )
        self._legacy_documents_path = Path(
            legacy_documents_path or data_dir / "raw" / "documents.jsonl"
        )
        self._active: ContextVar[IndexSnapshot | None] = ContextVar(
            f"kumc_index_snapshot_{id(self)}",
            default=None,
        )

    @property
    def index_root(self) -> Path:
        return self._index_root

    @property
    def releases_root(self) -> Path:
        return self._index_root / "releases"

    @property
    def staging_root(self) -> Path:
        return self._index_root / "staging"

    @property
    def current_pointer(self) -> Path:
        return self._index_root / "current.json"

    @property
    def previous_pointer(self) -> Path:
        return self._index_root / "previous.json"

    def pin(self) -> IndexSnapshot:
        pinned = self._active.get()
        return pinned if pinned is not None else self.resolve()

    @contextmanager
    def pinned(self) -> Iterator[IndexSnapshot]:
        existing = self._active.get()
        if existing is not None:
            yield existing
            return
        snapshot = self.resolve()
        token = self._active.set(snapshot)
        try:
            yield snapshot
        finally:
            self._active.reset(token)

    @contextmanager
    def pinned_snapshot(self, snapshot: IndexSnapshot) -> Iterator[IndexSnapshot]:
        """Pin an already authenticated generation for one request context."""

        existing = self._active.get()
        if existing is not None:
            if existing.snapshot_id != snapshot.snapshot_id:
                raise ValueError("A different index snapshot is already pinned")
            yield existing
            return
        token = self._active.set(snapshot)
        try:
            yield snapshot
        finally:
            self._active.reset(token)

    def resolve(self) -> IndexSnapshot:
        for pointer in (self.current_pointer, self.previous_pointer):
            try:
                snapshot = self.resolve_pointer(pointer)
            except Exception:
                logger.warning(
                    "Ignoring invalid index snapshot pointer: %s",
                    pointer,
                    exc_info=True,
                )
                continue
            if snapshot is not None:
                return snapshot
        return self.legacy_snapshot()

    def resolve_pointer(self, pointer: Path) -> IndexSnapshot | None:
        if not pointer.exists():
            return None
        payload = json.loads(pointer.read_text(encoding="utf-8"))
        return self.resolve_payload(payload)

    def resolve_payload(self, payload: object) -> IndexSnapshot:
        """Resolve a pointer payload without changing the active generation."""
        if not isinstance(payload, dict):
            raise ValueError("Snapshot pointer must be a JSON object")

        snapshot_id = str(payload.get("snapshot_id") or "").strip()
        if not snapshot_id or not _is_safe_snapshot_id(snapshot_id):
            raise ValueError("Snapshot pointer contains an invalid snapshot_id")
        if payload.get("legacy") is True:
            if snapshot_id != "legacy-live":
                raise ValueError("Legacy snapshot pointer has an invalid snapshot_id")
            return self.legacy_snapshot()

        release_value = str(
            payload.get("release_path") or payload.get("path") or ""
        ).strip()
        release_dir = (
            Path(release_value)
            if release_value and Path(release_value).is_absolute()
            else self._index_root / (release_value or f"releases/{snapshot_id}")
        )
        release_dir = _confined_existing_dir(
            release_dir,
            root=self.releases_root,
        )

        manifest_path = release_dir / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError("Snapshot manifest is missing")
        manifest_sha256 = _sha256_file(manifest_path)
        expected_manifest_sha256 = str(payload.get("manifest_sha256") or "").strip()
        if not expected_manifest_sha256:
            raise ValueError("Snapshot pointer has no manifest checksum")
        if manifest_sha256 != expected_manifest_sha256:
            raise ValueError("Snapshot manifest checksum does not match the pointer")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Snapshot manifest must be a JSON object")
        if int(manifest.get("schema_version") or 0) != SNAPSHOT_MANIFEST_SCHEMA_VERSION:
            raise ValueError("Unsupported snapshot manifest schema")
        if str(manifest.get("snapshot_id") or "") != snapshot_id:
            raise ValueError("Snapshot pointer and manifest IDs do not match")
        layout = manifest.get("layout")
        if not isinstance(layout, dict):
            raise ValueError("Snapshot manifest layout is missing")
        if int(layout.get("version") or 0) != SNAPSHOT_LAYOUT_VERSION:
            raise ValueError("Unsupported snapshot artifact layout")

        index_dir = _manifest_path(
            release_dir,
            str(layout.get("index_dir") or "index"),
        )
        chunks_dir = _manifest_path(
            release_dir,
            str(layout.get("chunks_dir") or "chunks"),
        )
        chunks_path = _manifest_path(
            release_dir,
            str(layout.get("chunks_path") or "chunks/chunks.jsonl"),
        )
        documents_path = _manifest_path(
            release_dir,
            str(layout.get("documents_path") or "documents.jsonl"),
        )
        if not index_dir.is_dir() or not chunks_dir.is_dir():
            raise ValueError("Snapshot artifact directories are missing")
        if not chunks_path.is_file() or not documents_path.is_file():
            raise ValueError("Snapshot core artifacts are missing")

        return IndexSnapshot(
            snapshot_id=snapshot_id,
            release_dir=release_dir,
            index_dir=index_dir,
            chunks_dir=chunks_dir,
            chunks_path=chunks_path,
            documents_path=documents_path,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha256,
        )

    def legacy_snapshot(self) -> IndexSnapshot:
        return IndexSnapshot(
            snapshot_id="legacy-live",
            release_dir=self._index_root.parent,
            index_dir=self._index_root,
            chunks_dir=self._legacy_chunks_path.parent,
            chunks_path=self._legacy_chunks_path,
            documents_path=self._legacy_documents_path,
            manifest_path=None,
            manifest_sha256="",
            is_legacy=True,
        )


def _manifest_path(release_dir: Path, relative_value: str) -> Path:
    relative = Path(relative_value)
    if relative.is_absolute():
        raise ValueError("Snapshot manifest paths must be relative")
    candidate = (release_dir / relative).resolve()
    release_resolved = release_dir.resolve()
    try:
        candidate.relative_to(release_resolved)
    except ValueError as exc:
        raise ValueError("Snapshot manifest path escapes its release") from exc
    return candidate


def _confined_existing_dir(path: Path, *, root: Path) -> Path:
    resolved = path.resolve()
    root_resolved = root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError("Snapshot release path escapes the releases directory") from exc
    if not resolved.is_dir():
        raise ValueError("Snapshot release directory does not exist")
    return resolved


def _is_safe_snapshot_id(value: str) -> bool:
    return bool(value) and all(ch.isalnum() or ch in {"-", "_"} for ch in value)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fr:
        for block in iter(lambda: fr.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
