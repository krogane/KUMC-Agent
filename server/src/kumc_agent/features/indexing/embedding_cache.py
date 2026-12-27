from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Iterable, Protocol
import uuid

import numpy as np


@dataclass(frozen=True)
class IndexEmbeddingCacheKey:
    provider: str
    model: str
    dimensions: int
    chunk_id: str
    embedding_text_hash: str


@dataclass(frozen=True)
class IndexEmbeddingRecord:
    provider: str
    model: str
    dimensions: int
    chunk_id: str
    embedding_text_hash: str
    vector: np.ndarray
    chunk_metadata_hash: str = ""
    source_type: str = ""
    document_id: str = ""
    created_at: str = ""
    vector_sha256: str = ""

    @property
    def key(self) -> IndexEmbeddingCacheKey:
        return IndexEmbeddingCacheKey(
            provider=self.provider,
            model=self.model,
            dimensions=self.dimensions,
            chunk_id=self.chunk_id,
            embedding_text_hash=self.embedding_text_hash,
        )

    def as_payload(self) -> dict[str, object]:
        vector = np.asarray(self.vector, dtype=np.float32)
        return {
            "provider": self.provider,
            "model": self.model,
            "dimensions": int(self.dimensions),
            "chunk_id": self.chunk_id,
            "embedding_text_hash": self.embedding_text_hash,
            "vector": vector.astype(float).tolist(),
            "chunk_metadata_hash": self.chunk_metadata_hash,
            "source_type": self.source_type,
            "document_id": self.document_id,
            "created_at": self.created_at or datetime.now(timezone.utc).isoformat(),
            "vector_sha256": embedding_vector_sha256(vector),
        }

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> IndexEmbeddingRecord:
        dimensions = int(payload.get("dimensions") or 0)
        vector = np.asarray(payload.get("vector") or [], dtype=np.float32)
        if vector.ndim != 1:
            raise ValueError("Cached embedding vector must be one-dimensional")
        if dimensions <= 0 or int(vector.shape[0]) != dimensions:
            raise ValueError("Cached embedding vector dimension mismatch")
        if not bool(np.isfinite(vector).all()):
            raise ValueError("Cached embedding vector contains non-finite values")
        vector_sha256 = str(payload.get("vector_sha256") or "").strip()
        if (
            not vector_sha256
            or vector_sha256 != embedding_vector_sha256(vector)
        ):
            raise ValueError("Cached embedding vector checksum mismatch")
        provider = str(payload.get("provider") or "").strip()
        model = str(payload.get("model") or "").strip()
        chunk_id = str(payload.get("chunk_id") or "").strip()
        text_hash = str(payload.get("embedding_text_hash") or "").strip()
        if not provider or not model or not chunk_id or not text_hash:
            raise ValueError("Cached embedding record is missing key fields")
        return cls(
            provider=provider,
            model=model,
            dimensions=dimensions,
            chunk_id=chunk_id,
            embedding_text_hash=text_hash,
            vector=vector,
            chunk_metadata_hash=str(payload.get("chunk_metadata_hash") or ""),
            source_type=str(payload.get("source_type") or ""),
            document_id=str(payload.get("document_id") or ""),
            created_at=str(payload.get("created_at") or ""),
            vector_sha256=vector_sha256,
        )


@dataclass(frozen=True)
class IndexEmbeddingCacheLoadResult:
    records: dict[IndexEmbeddingCacheKey, IndexEmbeddingRecord]
    invalid_records: int = 0


class IndexEmbeddingCache(Protocol):
    def load(
        self,
        *,
        provider: str,
        model: str,
        dimensions: int,
    ) -> IndexEmbeddingCacheLoadResult:
        ...

    def save(self, records: Iterable[IndexEmbeddingRecord]) -> None:
        ...

    def replace(
        self,
        *,
        provider: str,
        model: str,
        dimensions: int,
        records: Iterable[IndexEmbeddingRecord],
    ) -> None:
        ...

    def compact(self, active_keys: Iterable[IndexEmbeddingCacheKey]) -> dict[str, object]:
        ...


@dataclass(frozen=True)
class FileIndexEmbeddingCache:
    cache_dir: Path

    def load(
        self,
        *,
        provider: str,
        model: str,
        dimensions: int,
    ) -> IndexEmbeddingCacheLoadResult:
        _assert_cache_directory_not_symlink(self.cache_dir)
        return self._load_path(
            self._path(provider=provider, model=model, dimensions=dimensions),
            provider=provider,
            model=model,
            dimensions=dimensions,
        )

    def save(self, records: Iterable[IndexEmbeddingRecord]) -> None:
        grouped: dict[tuple[str, str, int], list[IndexEmbeddingRecord]] = {}
        for record in records:
            grouped.setdefault(
                (record.provider, record.model, int(record.dimensions)),
                [],
            ).append(record)
        if not grouped:
            return
        _ensure_cache_directory(self.cache_dir)
        for (provider, model, dimensions), group in grouped.items():
            path = self._path(provider=provider, model=model, dimensions=dimensions)
            _assert_cache_file_not_symlink(path)
            descriptor = _open_cache_file(
                path,
                flags=os.O_WRONLY | os.O_APPEND | os.O_CREAT,
            )
            with os.fdopen(descriptor, "a", encoding="utf-8") as writer:
                for record in group:
                    writer.write(
                        json.dumps(record.as_payload(), ensure_ascii=False, default=str)
                        + "\n"
                    )
                writer.flush()
                os.fsync(writer.fileno())

    def replace(
        self,
        *,
        provider: str,
        model: str,
        dimensions: int,
        records: Iterable[IndexEmbeddingRecord],
    ) -> None:
        identity = (str(provider), str(model), int(dimensions))
        replacement = list(records)
        for record in replacement:
            record_identity = (
                str(record.provider),
                str(record.model),
                int(record.dimensions),
            )
            if record_identity != identity:
                raise ValueError(
                    "Replacement cache records must share the requested identity"
                )

        _ensure_cache_directory(self.cache_dir)
        path = self._path(
            provider=identity[0],
            model=identity[1],
            dimensions=identity[2],
        )
        _assert_cache_file_not_symlink(path)
        temporary = path.with_name(
            f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            descriptor = _open_cache_file(
                temporary,
                flags=os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            )
            with os.fdopen(descriptor, "w", encoding="utf-8") as writer:
                for record in replacement:
                    writer.write(
                        json.dumps(
                            record.as_payload(),
                            ensure_ascii=False,
                            default=str,
                        )
                        + "\n"
                    )
                writer.flush()
                os.fsync(writer.fileno())
            _assert_cache_file_not_symlink(path)
            os.replace(temporary, path)
            _fsync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)

    def compact(self, active_keys: Iterable[IndexEmbeddingCacheKey]) -> dict[str, object]:
        keys = set(active_keys)
        _ensure_cache_directory(self.cache_dir)
        grouped: dict[tuple[str, str, int], set[IndexEmbeddingCacheKey]] = {}
        for key in keys:
            grouped.setdefault(
                (key.provider, key.model, int(key.dimensions)),
                set(),
            ).add(key)

        active_paths = {
            self._path(provider=provider, model=model, dimensions=dimensions)
            for provider, model, dimensions in grouped
        }
        compacted_files = 0
        removed_files = 0
        kept_records = 0
        invalid_records = 0
        for path in sorted(self.cache_dir.glob("*.jsonl")):
            if path.is_symlink():
                raise ValueError(
                    f"Embedding cache file cannot be a symbolic link: {path}"
                )
            if not path.is_file():
                continue
            if path not in active_paths:
                path.unlink(missing_ok=True)
                removed_files += 1

        for (provider, model, dimensions), group_keys in grouped.items():
            path = self._path(provider=provider, model=model, dimensions=dimensions)
            _assert_cache_file_not_symlink(path)
            loaded = self._load_path(
                path,
                provider=provider,
                model=model,
                dimensions=dimensions,
            )
            invalid_records += loaded.invalid_records
            records = [
                record
                for key, record in loaded.records.items()
                if key in group_keys
            ]
            temporary = path.with_name(
                f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            )
            try:
                descriptor = _open_cache_file(
                    temporary,
                    flags=os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                )
                with os.fdopen(descriptor, "w", encoding="utf-8") as writer:
                    for record in records:
                        writer.write(
                            json.dumps(
                                record.as_payload(),
                                ensure_ascii=False,
                                default=str,
                            )
                            + "\n"
                        )
                    writer.flush()
                    os.fsync(writer.fileno())
                _assert_cache_file_not_symlink(path)
                os.replace(temporary, path)
                _fsync_directory(path.parent)
            finally:
                temporary.unlink(missing_ok=True)
            compacted_files += 1
            kept_records += len(records)
        return {
            "status": "succeeded",
            "compacted_files": compacted_files,
            "removed_files": removed_files,
            "kept_records": kept_records,
            "invalid_records": invalid_records,
        }

    def _load_path(
        self,
        path: Path,
        *,
        provider: str,
        model: str,
        dimensions: int,
    ) -> IndexEmbeddingCacheLoadResult:
        _assert_cache_directory_not_symlink(self.cache_dir)
        if path.is_symlink():
            raise ValueError(
                f"Embedding cache file cannot be a symbolic link: {path}"
            )
        if not path.exists():
            return IndexEmbeddingCacheLoadResult(records={})
        records: dict[IndexEmbeddingCacheKey, IndexEmbeddingRecord] = {}
        invalid_records = 0
        descriptor = _open_cache_file(path, flags=os.O_RDONLY)
        with os.fdopen(descriptor, "rb") as reader:
            for raw_line in reader:
                if not raw_line.strip():
                    continue
                try:
                    line = raw_line.decode("utf-8").strip()
                    payload = json.loads(line)
                    if not isinstance(payload, dict):
                        raise ValueError("Cached embedding record must be an object")
                    record = IndexEmbeddingRecord.from_payload(payload)
                except Exception:
                    invalid_records += 1
                    continue
                if (
                    record.provider != provider
                    or record.model != model
                    or int(record.dimensions) != int(dimensions)
                ):
                    continue
                records[record.key] = record
        return IndexEmbeddingCacheLoadResult(
            records=records,
            invalid_records=invalid_records,
        )

    def _path(self, *, provider: str, model: str, dimensions: int) -> Path:
        identity = f"{provider}\0{model}\0{int(dimensions)}"
        suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / (
            f"{_safe_path_part(provider)}-{_safe_path_part(model)}-"
            f"{int(dimensions)}-{suffix}.jsonl"
        )


def _assert_cache_directory_not_symlink(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(
            f"Embedding cache directory cannot be a symbolic link: {path}"
        )
    if path.exists() and not path.is_dir():
        raise ValueError(f"Embedding cache path is not a directory: {path}")


def _ensure_cache_directory(path: Path) -> None:
    _assert_cache_directory_not_symlink(path)
    path.mkdir(parents=True, exist_ok=True)
    _assert_cache_directory_not_symlink(path)


def _assert_cache_file_not_symlink(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(
            f"Embedding cache file cannot be a symbolic link: {path}"
        )
    if path.exists() and not path.is_file():
        raise ValueError(f"Embedding cache path is not a regular file: {path}")


def _open_cache_file(path: Path, *, flags: int) -> int:
    open_flags = int(flags)
    if hasattr(os, "O_NOFOLLOW"):
        open_flags |= os.O_NOFOLLOW
    try:
        return os.open(path, open_flags, 0o600)
    except OSError as exc:
        if path.is_symlink():
            raise ValueError(
                f"Embedding cache file cannot be a symbolic link: {path}"
            ) from exc
        raise


def _safe_path_part(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip())
    return safe.strip("._-") or "default"


def embedding_vector_sha256(vector: np.ndarray) -> str:
    canonical = np.asarray(vector, dtype="<f4")
    if canonical.ndim != 1:
        raise ValueError("Embedding vector checksum input must be one-dimensional")
    return hashlib.sha256(
        np.ascontiguousarray(canonical).tobytes(order="C")
    ).hexdigest()


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
