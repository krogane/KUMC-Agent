from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
from typing import Any
import uuid

import numpy as np

from kumc_agent.domain.models.document import Document
from kumc_agent.features.indexing.change_detection import (
    build_source_item_states,
    load_source_manifest,
)
from kumc_agent.features.indexing.embedding_cache import (
    embedding_vector_sha256,
)
from kumc_agent.features.indexing.keyword_payload import (
    validate_keyword_index_payload,
)
from kumc_agent.features.indexing.lock import FileIndexingLease
from kumc_agent.features.indexing.paths import (
    IndexSnapshot,
    IndexSnapshotResolver,
    SNAPSHOT_LAYOUT_VERSION,
    SNAPSHOT_MANIFEST_SCHEMA_VERSION,
)


logger = logging.getLogger(__name__)

_REQUIRED_ARTIFACTS = (
    "source_manifest.json",
    "documents.jsonl",
    "chunks/chunks.jsonl",
    "index/dense_vectors.npy",
    "index/dense_chunks.jsonl",
    "index/dense_embedding_manifest.jsonl",
    "index/bm25_tokens.json",
    "index/bm25_chunks.jsonl",
    "index/material_catalog.json",
    "index/keyword/sparse.json",
    "index/keyword/sparse_second_rec.json",
    "index/keyword/second_rec_sparse.json",
)


@dataclass(frozen=True)
class SnapshotValidationResult:
    artifact_count: int
    document_count: int
    chunk_count: int
    dense_vector_count: int
    dense_smoke_result_id: str
    sparse_smoke_result_id: str


@dataclass(frozen=True)
class SnapshotPublishResult:
    snapshot: IndexSnapshot
    previous_snapshot_id: str
    current_pointer: Path
    previous_pointer: Path


class IndexGenerationManager:
    def __init__(
        self,
        *,
        resolver: IndexSnapshotResolver,
        lock_ttl_seconds: int,
        lock_heartbeat_seconds: int,
        keep_releases: int,
    ) -> None:
        self._resolver = resolver
        self._lock_ttl_seconds = max(30, int(lock_ttl_seconds))
        self._lock_heartbeat_seconds = max(1, int(lock_heartbeat_seconds))
        self._keep_releases = max(2, int(keep_releases))

    @property
    def resolver(self) -> IndexSnapshotResolver:
        return self._resolver

    def new_run_id(self, prefix: str = "index") -> str:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        return f"{prefix}-{timestamp}-{uuid.uuid4().hex[:12]}"

    def lease(self, *, run_id: str) -> FileIndexingLease:
        return FileIndexingLease(
            path=self._resolver.index_root / "locks" / "index-build.lock",
            run_id=run_id,
            ttl_seconds=self._lock_ttl_seconds,
            heartbeat_seconds=self._lock_heartbeat_seconds,
        )

    def prepare_staging(self, *, run_id: str, seed_current: bool) -> Path:
        _validate_run_id(run_id)
        staging_dir = self._resolver.staging_root / run_id
        if staging_dir.exists():
            raise FileExistsError(f"Index staging directory already exists: {staging_dir}")
        (staging_dir / "index").mkdir(parents=True, exist_ok=False)
        (staging_dir / "chunks").mkdir(parents=True, exist_ok=False)
        if not seed_current:
            return staging_dir

        current = self._resolver.resolve()
        if current.chunks_dir.is_dir():
            shutil.copytree(
                current.chunks_dir,
                staging_dir / "chunks",
                dirs_exist_ok=True,
                copy_function=shutil.copy2,
            )
        if current.documents_path.is_file():
            shutil.copy2(current.documents_path, staging_dir / "documents.jsonl")
        return staging_dir

    def write_manifest(
        self,
        *,
        run_id: str,
        staging_dir: Path,
        build_metadata: dict[str, object],
    ) -> Path:
        artifacts: list[dict[str, object]] = []
        for path in sorted(staging_dir.rglob("*"), key=lambda value: value.as_posix()):
            if path.is_symlink():
                raise ValueError(f"Snapshot artifacts cannot be symbolic links: {path}")
            if not path.is_file() or path.name == "manifest.json":
                continue
            relative = path.relative_to(staging_dir).as_posix()
            artifacts.append(
                {
                    "path": relative,
                    "size": path.stat().st_size,
                    "sha256": _sha256_file(path),
                }
            )
        manifest = {
            "schema_version": SNAPSHOT_MANIFEST_SCHEMA_VERSION,
            "snapshot_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "layout": {
                "version": SNAPSHOT_LAYOUT_VERSION,
                "index_dir": "index",
                "chunks_dir": "chunks",
                "chunks_path": "chunks/chunks.jsonl",
                "documents_path": "documents.jsonl",
            },
            "build": build_metadata,
            "artifacts": artifacts,
        }
        manifest_path = staging_dir / "manifest.json"
        _write_json_fsync(manifest_path, manifest)
        return manifest_path

    def validate(self, *, staging_dir: Path) -> SnapshotValidationResult:
        for path in staging_dir.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"Snapshot artifacts cannot be symbolic links: {path}")
        manifest_path = staging_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Snapshot manifest must be a JSON object")
        if int(manifest.get("schema_version") or 0) != SNAPSHOT_MANIFEST_SCHEMA_VERSION:
            raise ValueError("Unsupported snapshot manifest schema")
        snapshot_id = str(manifest.get("snapshot_id") or "")
        _validate_run_id(snapshot_id)
        if snapshot_id != staging_dir.name:
            raise ValueError("Snapshot manifest ID does not match staging directory")
        layout = manifest.get("layout")
        if not isinstance(layout, dict) or layout != {
            "version": SNAPSHOT_LAYOUT_VERSION,
            "index_dir": "index",
            "chunks_dir": "chunks",
            "chunks_path": "chunks/chunks.jsonl",
            "documents_path": "documents.jsonl",
        }:
            raise ValueError("Snapshot manifest layout is invalid")
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, list):
            raise ValueError("Snapshot manifest artifacts are missing")

        artifact_paths: set[str] = set()
        for row in artifacts:
            if not isinstance(row, dict):
                raise ValueError("Snapshot manifest artifact row is invalid")
            relative = str(row.get("path") or "")
            if relative in artifact_paths:
                raise ValueError(f"Snapshot manifest contains a duplicate path: {relative}")
            path = _confined_artifact_path(staging_dir, relative)
            if path.is_symlink():
                raise ValueError(f"Snapshot artifacts cannot be symbolic links: {relative}")
            if not path.is_file():
                raise ValueError(f"Snapshot artifact is missing: {relative}")
            expected_size = row.get("size")
            if not isinstance(expected_size, int) or expected_size != path.stat().st_size:
                raise ValueError(f"Snapshot artifact size mismatch: {relative}")
            if str(row.get("sha256") or "") != _sha256_file(path):
                raise ValueError(f"Snapshot artifact checksum mismatch: {relative}")
            artifact_paths.add(relative)
        actual_artifact_paths = {
            path.relative_to(staging_dir).as_posix()
            for path in staging_dir.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        }
        if artifact_paths != actual_artifact_paths:
            raise ValueError("Snapshot manifest does not list the complete artifact set")
        missing = [path for path in _REQUIRED_ARTIFACTS if path not in artifact_paths]
        if missing:
            raise ValueError(f"Snapshot required artifacts are missing: {missing}")

        source_manifest = load_source_manifest(
            staging_dir / "source_manifest.json"
        )
        documents = _jsonl_documents(staging_dir / "documents.jsonl")
        if any(doc.source_type == "discord_state" for doc in documents) or (staging_dir / "index" / "discord_state.sqlite3").exists():
            from kumc_agent.infra.storage.discord_state import validate_catalog
            validate_catalog(staging_dir / "index" / "discord_state.sqlite3", documents=documents)
        document_ids = [document.id for document in documents]
        if len(set(document_ids)) != len(document_ids):
            raise ValueError("Snapshot document IDs must be unique")
        if build_source_item_states(documents) != source_manifest.items:
            raise ValueError(
                "Snapshot documents do not match the source manifest"
            )
        document_count = len(documents)
        generic_rows = _jsonl_chunk_rows(staging_dir / "chunks" / "chunks.jsonl")
        dense_rows = _jsonl_chunk_rows(staging_dir / "index" / "dense_chunks.jsonl")
        sparse_rows = _jsonl_chunk_rows(staging_dir / "index" / "bm25_chunks.jsonl")
        known_document_ids = set(document_ids)
        for artifact_name, rows in (
            ("generic", generic_rows),
            ("dense", dense_rows),
            ("sparse", sparse_rows),
        ):
            unknown_document_ids = sorted(
                {
                    str(row[1])
                    for row in rows
                    if str(row[1]) not in known_document_ids
                }
            )
            if unknown_document_ids:
                raise ValueError(
                    f"Snapshot {artifact_name} chunks reference unknown "
                    f"document IDs: {unknown_document_ids}"
                )
        if generic_rows != dense_rows or dense_rows != sparse_rows:
            raise ValueError("Snapshot chunks differ across retrieval artifacts")
        if document_count and not generic_rows:
            raise ValueError("Snapshot contains documents but no chunks")
        generic_ids = [str(row[0]) for row in generic_rows]
        dense_ids = [str(row[0]) for row in dense_rows]
        sparse_ids = [str(row[0]) for row in sparse_rows]
        if any(not value for value in generic_ids):
            raise ValueError("Snapshot chunk IDs cannot be empty")
        if len(set(generic_ids)) != len(generic_ids):
            raise ValueError("Snapshot chunk IDs must be unique")

        vectors = np.load(
            staging_dir / "index" / "dense_vectors.npy",
            allow_pickle=False,
        )
        if vectors.ndim != 2:
            raise ValueError("Dense vectors must be a 2-dimensional matrix")
        if int(vectors.shape[0]) != len(dense_ids):
            raise ValueError("Dense vector and chunk counts do not match")
        if not bool(np.isfinite(vectors).all()):
            raise ValueError("Dense vectors contain non-finite values")
        _validate_dense_embedding_manifest(
            staging_dir / "index" / "dense_embedding_manifest.jsonl",
            dense_rows=dense_rows,
            vectors=vectors,
        )

        tokenized = json.loads(
            (staging_dir / "index" / "bm25_tokens.json").read_text(encoding="utf-8")
        )
        if (
            not isinstance(tokenized, list)
            or len(tokenized) != len(sparse_ids)
            or any(not isinstance(row, list) for row in tokenized)
        ):
            raise ValueError("BM25 token and chunk counts do not match")

        _validate_json_collection(
            staging_dir / "index" / "material_catalog.json",
            collection_key="materials",
        )
        for corpus_name in ("sparse", "sparse_second_rec", "second_rec_sparse"):
            _validate_keyword_index_artifact(
                staging_dir / "index" / "keyword" / f"{corpus_name}.json",
                expected_corpus_name=corpus_name,
            )

        build = manifest.get("build")
        if isinstance(build, dict):
            expected_documents = build.get("documents")
            expected_chunks = build.get("chunks")
            if isinstance(expected_documents, int) and expected_documents != document_count:
                raise ValueError("Manifest document count does not match artifacts")
            if isinstance(expected_chunks, int) and expected_chunks != len(generic_ids):
                raise ValueError("Manifest chunk count does not match artifacts")
            expected_source_manifest_hash = build.get("source_manifest_hash")
            if (
                isinstance(expected_source_manifest_hash, str)
                and expected_source_manifest_hash
                and expected_source_manifest_hash != source_manifest.fingerprint
            ):
                raise ValueError(
                    "Manifest source fingerprint does not match source artifacts"
                )

        dense_result_id = ""
        sparse_result_id = ""
        if dense_ids:
            from kumc_agent.infra.retrieval.faiss import FaissLikeIndex
            from kumc_agent.infra.retrieval.sudachi_bm25 import SudachiBM25Retriever

            dense = FaissLikeIndex(index_dir=staging_dir / "index")
            dense_results = dense.search(query_vector=vectors[0], top_k=1)
            if not dense_results:
                raise ValueError("Dense smoke retrieval returned no result")
            dense_result_id = dense_results[0].chunk.id
            if dense_result_id not in set(dense_ids):
                raise ValueError("Dense smoke retrieval returned an unknown chunk")

            sparse = SudachiBM25Retriever(index_dir=staging_dir / "index")
            smoke_query = _sparse_smoke_query(tokenized)
            if not smoke_query:
                raise ValueError("Sparse smoke retrieval has no usable query token")
            sparse_results = sparse.search(smoke_query, top_k=1)
            if not sparse_results:
                raise ValueError("Sparse smoke retrieval returned no result")
            sparse_result_id = sparse_results[0].id
            if sparse_result_id not in set(sparse_ids):
                raise ValueError("Sparse smoke retrieval returned an unknown chunk")

        result = SnapshotValidationResult(
            artifact_count=len(artifact_paths),
            document_count=document_count,
            chunk_count=len(generic_ids),
            dense_vector_count=int(vectors.shape[0]),
            dense_smoke_result_id=dense_result_id,
            sparse_smoke_result_id=sparse_result_id,
        )
        _fsync_tree(staging_dir)
        return result

    def publish(
        self,
        *,
        run_id: str,
        staging_dir: Path,
    ) -> SnapshotPublishResult:
        _validate_run_id(run_id)
        _assert_direct_child(staging_dir, self._resolver.staging_root)
        if staging_dir.name != run_id:
            raise ValueError("Index staging directory does not match run_id")
        manifest_path = staging_dir / "manifest.json"
        manifest_sha256 = _sha256_file(manifest_path)
        current_payload = self._active_pointer_payload()
        previous_snapshot_id = str(current_payload.get("snapshot_id") or "")
        releases_root = self._resolver.releases_root
        releases_root.mkdir(parents=True, exist_ok=True)
        release_dir = releases_root / run_id
        if release_dir.exists():
            raise FileExistsError(f"Index release already exists: {release_dir}")
        os.replace(staging_dir, release_dir)
        _fsync_directory(releases_root)

        pointer_payload = {
            "schema_version": 1,
            "snapshot_id": run_id,
            "release_path": f"releases/{run_id}",
            "manifest_sha256": manifest_sha256,
            "previous_snapshot_id": previous_snapshot_id,
            "published_at": datetime.now(timezone.utc).isoformat(),
        }
        if current_payload:
            pointer_payload["previous"] = _pointer_target_payload(current_payload)
        snapshot = self._resolver.resolve_payload(pointer_payload)
        try:
            if current_payload:
                _write_json_atomic(
                    self._resolver.previous_pointer,
                    _pointer_target_payload(current_payload),
                )
            _write_json_atomic(self._resolver.current_pointer, pointer_payload)
        except BaseException:
            if not self._pointer_selects_snapshot(
                self._resolver.current_pointer,
                run_id,
            ):
                shutil.rmtree(release_dir, ignore_errors=True)
                _fsync_directory(releases_root)
            raise
        try:
            self._prune_releases()
        except Exception:
            logger.warning("Failed to prune old index releases", exc_info=True)
        return SnapshotPublishResult(
            snapshot=snapshot,
            previous_snapshot_id=previous_snapshot_id,
            current_pointer=self._resolver.current_pointer,
            previous_pointer=self._resolver.previous_pointer,
        )

    def rollback_to_previous(self) -> IndexSnapshot:
        current_payload = self._validated_pointer_payload(
            self._resolver.current_pointer
        )
        if not current_payload:
            raise RuntimeError("No current index snapshot is available")
        previous_payload = current_payload.get("previous")
        if not isinstance(previous_payload, dict):
            previous_payload = self._validated_pointer_payload(
                self._resolver.previous_pointer
            )
        try:
            previous = self._resolver.resolve_payload(previous_payload)
        except Exception as exc:
            raise RuntimeError("No valid previous index snapshot is available") from exc
        current_target = _pointer_target_payload(current_payload)
        _write_json_atomic(self._resolver.previous_pointer, current_target)
        rollback_payload = _pointer_target_payload(previous_payload)
        rollback_payload["previous"] = current_target
        rollback_payload["previous_snapshot_id"] = str(
            current_payload.get("snapshot_id") or ""
        )
        rollback_payload["rolled_back_at"] = datetime.now(timezone.utc).isoformat()
        rollback_payload["rolled_back_from_snapshot_id"] = str(
            current_payload.get("snapshot_id") or ""
        )
        _write_json_atomic(self._resolver.current_pointer, rollback_payload)
        return previous

    def discard_staging(self, staging_dir: Path) -> None:
        _assert_direct_child(staging_dir, self._resolver.staging_root)
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    def _validated_pointer_payload(self, path: Path) -> dict[str, Any]:
        payload = _read_pointer_payload(path)
        if not payload:
            return {}
        try:
            self._resolver.resolve_payload(payload)
        except Exception:
            logger.warning("Ignoring invalid index snapshot pointer: %s", path, exc_info=True)
            return {}
        return payload

    def _pointer_selects_snapshot(self, path: Path, snapshot_id: str) -> bool:
        try:
            snapshot = self._resolver.resolve_pointer(path)
        except Exception:
            return False
        return snapshot is not None and snapshot.snapshot_id == snapshot_id

    def _active_pointer_payload(self) -> dict[str, Any]:
        current = self._validated_pointer_payload(self._resolver.current_pointer)
        if current:
            return current
        previous = self._validated_pointer_payload(self._resolver.previous_pointer)
        if previous:
            return previous
        legacy = self._resolver.legacy_snapshot()
        if _legacy_snapshot_is_complete(legacy):
            return {
                "schema_version": 1,
                "snapshot_id": legacy.snapshot_id,
                "legacy": True,
            }
        return {}

    def _prune_releases(self) -> None:
        releases_root = self._resolver.releases_root
        if not releases_root.is_dir():
            return
        protected = {
            str(_read_pointer_payload(self._resolver.current_pointer).get("snapshot_id") or ""),
            str(_read_pointer_payload(self._resolver.previous_pointer).get("snapshot_id") or ""),
        }
        protected.discard("")
        releases = sorted(
            (path for path in releases_root.iterdir() if path.is_dir()),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
        release_names = {path.name for path in releases}
        protected.intersection_update(release_names)
        kept_unprotected = 0
        allowed_unprotected = max(0, self._keep_releases - len(protected))
        for path in releases:
            if path.name in protected:
                continue
            kept_unprotected += 1
            if kept_unprotected <= allowed_unprotected:
                continue
            try:
                shutil.rmtree(path)
            except Exception:
                logger.warning("Failed to prune old index release: %s", path, exc_info=True)


def _sparse_smoke_query(tokenized: list[object]) -> str:
    for row in tokenized:
        if not isinstance(row, list):
            continue
        tokens = [str(value).strip() for value in row if str(value).strip()]
        if tokens:
            return " ".join(tokens[:5])
    return ""


def _jsonl_documents(path: Path) -> list[Document]:
    documents: list[Document] = []
    with path.open("r", encoding="utf-8") as fr:
        for line_number, line in enumerate(fr, start=1):
            if line.strip():
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError(f"JSONL row is not an object: {path}")
                metadata = payload.get("metadata") or {}
                if not isinstance(metadata, dict):
                    raise ValueError(
                        "Document metadata is not an object: "
                        f"{path}:{line_number}"
                    )
                identity_fields = ("id", "source_type", "source_name")
                if any(
                    not isinstance(payload.get(field), str)
                    or not str(payload.get(field)).strip()
                    for field in identity_fields
                ):
                    raise ValueError(
                        "Document identity is invalid: "
                        f"{path}:{line_number}"
                    )
                text = payload.get("text")
                if not isinstance(text, str):
                    raise ValueError(
                        "Document text is invalid: "
                        f"{path}:{line_number}"
                    )
                source_uri = payload.get("source_uri", "")
                if not isinstance(source_uri, str):
                    raise ValueError(
                        "Document source_uri is invalid: "
                        f"{path}:{line_number}"
                    )
                documents.append(
                    Document(
                        id=str(payload["id"]),
                        text=text,
                        source_type=str(payload["source_type"]),
                        source_name=str(payload["source_name"]),
                        source_uri=source_uri,
                        metadata={
                            str(key): value for key, value in metadata.items()
                        },
                    )
                )
    return documents


def _jsonl_chunk_rows(
    path: Path,
) -> list[tuple[str, str, str, int, dict[str, object]]]:
    rows: list[tuple[str, str, str, int, dict[str, object]]] = []
    with path.open("r", encoding="utf-8") as fr:
        for line in fr:
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"JSONL row is not an object: {path}")
            metadata = payload.get("metadata") or {}
            if not isinstance(metadata, dict):
                raise ValueError(f"Chunk metadata is not an object: {path}")
            rows.append(
                (
                    str(payload.get("id") or ""),
                    str(payload.get("document_id") or ""),
                    str(payload.get("text") or ""),
                    int(payload.get("index") or 0),
                    metadata,
                )
            )
    return rows


def _validate_dense_embedding_manifest(
    path: Path,
    *,
    dense_rows: list[tuple[str, str, str, int, dict[str, object]]],
    vectors: np.ndarray,
) -> None:
    vector_shape = (int(vectors.shape[0]), int(vectors.shape[1]))
    dense_ids = [str(row[0]) for row in dense_rows]
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as reader:
        for line_number, line in enumerate(reader, start=1):
            if not line.strip():
                raise ValueError(
                    "Dense embedding manifest contains a blank row: "
                    f"{path}:{line_number}"
                )
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "Dense embedding manifest contains invalid JSON: "
                    f"{path}:{line_number}"
                ) from exc
            if not isinstance(payload, dict):
                raise ValueError(
                    "Dense embedding manifest row must be a JSON object: "
                    f"{path}:{line_number}"
                )
            chunk_id = payload.get("chunk_id")
            provider = payload.get("provider")
            model = payload.get("model")
            dimensions = payload.get("dimensions")
            embedding_text_hash = payload.get("embedding_text_hash")
            vector_sha256 = payload.get("vector_sha256")
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(
                    "Dense embedding manifest chunk_id cannot be empty: "
                    f"{path}:{line_number}"
                )
            if not isinstance(provider, str) or not provider.strip():
                raise ValueError(
                    "Dense embedding manifest provider cannot be empty: "
                    f"{path}:{line_number}"
                )
            if not isinstance(model, str) or not model.strip():
                raise ValueError(
                    "Dense embedding manifest model cannot be empty: "
                    f"{path}:{line_number}"
                )
            if (
                not isinstance(embedding_text_hash, str)
                or not embedding_text_hash.strip()
            ):
                raise ValueError(
                    "Dense embedding manifest text hash cannot be empty: "
                    f"{path}:{line_number}"
                )
            if not isinstance(vector_sha256, str) or not vector_sha256.strip():
                raise ValueError(
                    "Dense embedding manifest vector checksum cannot be empty: "
                    f"{path}:{line_number}"
                )
            if isinstance(dimensions, bool) or not isinstance(dimensions, int):
                raise ValueError(
                    "Dense embedding manifest dimensions must be an integer: "
                    f"{path}:{line_number}"
                )
            if dimensions != vector_shape[1]:
                raise ValueError(
                    "Dense embedding manifest dimension does not match "
                    "the dense vector matrix"
                )
            rows.append(payload)

    manifest_ids = [str(row["chunk_id"]) for row in rows]
    if len(rows) != vector_shape[0]:
        raise ValueError(
            "Dense embedding manifest row count does not match "
            "the dense vector matrix"
        )
    if manifest_ids != dense_ids:
        raise ValueError(
            "Dense embedding manifest chunk IDs do not match "
            "the dense index order"
        )
    for row_index, (manifest_row, dense_row) in enumerate(
        zip(rows, dense_rows)
    ):
        _, document_id, text, _, metadata = dense_row
        expected_text_hash = _dense_embedding_text_hash(
            text=text,
            metadata=metadata,
        )
        if str(manifest_row["embedding_text_hash"]) != expected_text_hash:
            raise ValueError(
                "Dense embedding manifest text hash does not match its chunk"
            )
        if str(manifest_row.get("document_id") or "") != document_id:
            raise ValueError(
                "Dense embedding manifest document_id does not match its chunk"
            )
        if str(manifest_row.get("source_type") or "") != str(
            metadata.get("source_type") or ""
        ):
            raise ValueError(
                "Dense embedding manifest source_type does not match its chunk"
            )
        if str(manifest_row.get("chunk_metadata_hash") or "") != _stable_json_hash(
            metadata
        ):
            raise ValueError(
                "Dense embedding manifest metadata hash does not match its chunk"
            )
        if str(manifest_row["vector_sha256"]) != embedding_vector_sha256(
            vectors[row_index]
        ):
            raise ValueError(
                "Dense embedding manifest vector checksum does not match its row"
            )
    identities = {
        (
            str(row["provider"]).strip(),
            str(row["model"]).strip(),
            int(row["dimensions"]),
        )
        for row in rows
    }
    if len(identities) > 1:
        raise ValueError(
            "Dense embedding manifest contains mixed provider/model identities"
        )


def _validate_json_collection(path: Path, *, collection_key: str) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or int(payload.get("schema_version") or 0) != 1:
        raise ValueError(f"Snapshot JSON artifact has an invalid schema: {path}")
    if not isinstance(payload.get(collection_key), list):
        raise ValueError(
            f"Snapshot JSON artifact has no {collection_key} collection: {path}"
        )


def _validate_keyword_index_artifact(
    path: Path,
    *,
    expected_corpus_name: str,
) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    try:
        validate_keyword_index_payload(payload)
    except ValueError as exc:
        raise ValueError(f"Snapshot keyword index is invalid: {path}") from exc
    if payload.get("corpus_name") != expected_corpus_name:
        raise ValueError(
            "Snapshot keyword index corpus does not match its artifact path: "
            f"{path}"
        )


def _dense_embedding_text_hash(
    *,
    text: str,
    metadata: dict[str, object],
) -> str:
    from kumc_agent.infra.indexing.chunks import (
        Chunk as LegacyChunk,
        chunk_embedding_text,
    )
    from kumc_agent.utils.hashing import stable_hash

    try:
        embedding_text = chunk_embedding_text(
            LegacyChunk(text=text, metadata=dict(metadata))
        )
    except Exception:
        embedding_text = text
    return stable_hash(embedding_text)


def _stable_json_hash(value: object) -> str:
    from kumc_agent.utils.hashing import stable_hash

    return stable_hash(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
    )


def _confined_artifact_path(root: Path, relative_value: str) -> Path:
    relative = Path(relative_value)
    if not relative_value or relative.is_absolute():
        raise ValueError("Snapshot artifact path must be relative")
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("Snapshot artifact path escapes staging") from exc
    return resolved


def _validate_run_id(run_id: str) -> None:
    if not run_id or not all(ch.isalnum() or ch in {"-", "_"} for ch in run_id):
        raise ValueError("Index generation run_id contains unsafe characters")


def _assert_direct_child(path: Path, parent: Path) -> None:
    path_resolved = path.resolve()
    parent_resolved = parent.resolve()
    if path_resolved.parent != parent_resolved:
        raise ValueError("Index staging path is outside the staging directory")


def _pointer_target_payload(payload: dict[str, Any]) -> dict[str, object]:
    keys = (
        "schema_version",
        "snapshot_id",
        "release_path",
        "manifest_sha256",
        "published_at",
        "legacy",
    )
    return {key: payload[key] for key in keys if key in payload}


def _legacy_snapshot_is_complete(snapshot: IndexSnapshot) -> bool:
    paths = (
        snapshot.documents_path,
        snapshot.chunks_path,
        snapshot.index_dir / "dense_vectors.npy",
        snapshot.index_dir / "dense_chunks.jsonl",
        snapshot.index_dir / "bm25_tokens.json",
        snapshot.index_dir / "bm25_chunks.jsonl",
        snapshot.index_dir / "material_catalog.json",
        snapshot.index_dir / "keyword" / "sparse.json",
        snapshot.index_dir / "keyword" / "sparse_second_rec.json",
        snapshot.index_dir / "keyword" / "second_rec_sparse.json",
    )
    return all(path.is_file() for path in paths)


def _read_pointer_payload(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return dict(payload) if isinstance(payload, dict) else {}


def _write_json_fsync(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fw:
        json.dump(payload, fw, ensure_ascii=False, separators=(",", ":"))
        fw.flush()
        os.fsync(fw.fileno())


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        _write_json_fsync(tmp, payload)
        os.replace(tmp, path)
        _fsync_directory(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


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
    files = sorted(
        (path for path in root.rglob("*") if path.is_file()),
        key=lambda path: path.as_posix(),
    )
    for path in files:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    directories = sorted(
        (path for path in root.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    )
    for path in directories:
        _fsync_directory(path)
    _fsync_directory(root)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fr:
        for block in iter(lambda: fr.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
