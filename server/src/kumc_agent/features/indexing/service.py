from __future__ import annotations

from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass
import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator, Literal, Sequence

import numpy as np

from kumc_agent.config.schema import RuntimeConfig
from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.domain.models.document import Document
from kumc_agent.domain.policies.access_scope import access_scope_from_metadata
from kumc_agent.domain.ports.embedders import EmbedderPort
from kumc_agent.domain.ports.llms import LLMPort
from kumc_agent.features.indexing.change_detection import (
    SOURCE_MANIFEST_FILE_NAME,
    SourceStateManifest,
    build_source_manifest,
    normalize_index_content_metadata,
)
from kumc_agent.features.indexing.embedding_cache import (
    IndexEmbeddingCache,
    IndexEmbeddingCacheKey,
    IndexEmbeddingRecord,
    embedding_vector_sha256,
)
from kumc_agent.features.indexing.keyword_payload import (
    build_keyword_index_payload,
    default_keyword_tokenize,
)
from kumc_agent.features.indexing.progress import (
    IndexProgressCallback,
    report_index_progress,
)
from kumc_agent.infra.retrieval.faiss import FaissLikeIndex
from kumc_agent.infra.retrieval.sudachi_bm25 import SudachiBM25Retriever
from kumc_agent.infra.storage.filesystem import FileSystemStorage
from kumc_agent.utils.migrate_summary_dir import summary_chunk_dir
from kumc_agent.utils.hashing import stable_hash

KEYWORD_CORPUS_SPARSE = "sparse"
KEYWORD_CORPUS_SPARSE_SECOND_REC = "sparse_second_rec"
KEYWORD_CORPUS_SECOND_REC_SPARSE = "second_rec_sparse"

logger = logging.getLogger(__name__)

INDEX_BUILD_STAGE_ORDER = (
    "first_recursive",
    "second_recursive",
    "sparse_second_recursive",
    "summary",
)
INDEX_BUILD_STAGE_NAMES = frozenset(INDEX_BUILD_STAGE_ORDER)


def validate_index_stage_names(
    stage_selection: tuple[str, ...] | None,
) -> None:
    if not stage_selection:
        return
    normalized = [str(value).strip() for value in stage_selection]
    if any(not value for value in normalized):
        raise ValueError("Index stage names cannot be empty")
    if len(set(normalized)) != len(normalized):
        raise ValueError("Index stage names cannot be duplicated")
    unknown = sorted(set(normalized) - INDEX_BUILD_STAGE_NAMES)
    if unknown:
        raise ValueError(f"Unknown index stage(s): {unknown}")

_INDEX_PROMPT_ENV_NAMES = (
    "PROMPT_LLM_CHUNK_SYSTEM_PROMPT",
    "PROMPT_SUMMERY_CHUNK_MESSAGES_TEMPLATE",
    "PROMPT_SUMMERY_CHUNK_SHEETS_TEMPLATE",
    "PROMPT_SUMMERY_CHUNK_DEFAULT_TEMPLATE",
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
class IndexBuildResult:
    loaded_sources: int
    documents: int
    chunks: int
    index_dir: Path
    snapshot_id: str = ""
    previous_snapshot_id: str = ""
    manifest_path: Path | None = None
    validation: dict[str, object] | None = None
    discord_lifecycle_reconciled: bool = False
    operation: str = "build"
    status: str = "published"
    published: bool = True
    skip_reason: str = ""
    source_manifest_hash: str = ""
    change_summary: dict[str, object] | None = None
    embedding: dict[str, object] | None = None
    embedding_cache_keys: tuple[IndexEmbeddingCacheKey, ...] = tuple()
    metadata: dict[str, object] | None = None


@dataclass(frozen=True)
class PreparedSourceState:
    documents: tuple[Document, ...]
    manifest: SourceStateManifest


@dataclass(frozen=True)
class _DenseEmbeddingBuildResult:
    matrix: np.ndarray
    metadata: dict[str, object]
    cache_keys: tuple[IndexEmbeddingCacheKey, ...] = tuple()


@dataclass(frozen=True)
class _DocumentIdentityLookup:
    document_ids: frozenset[str]
    documents_by_key: dict[tuple[str, ...], frozenset[str]]

    @classmethod
    def from_documents(
        cls,
        documents: Sequence[Document],
    ) -> _DocumentIdentityLookup:
        mutable: dict[tuple[str, ...], set[str]] = defaultdict(set)
        document_ids: set[str] = set()
        for document in documents:
            document_id = str(document.id or "").strip()
            if not document_id:
                raise ValueError("Prepared document ID cannot be empty")
            document_ids.add(document_id)
            for key in _prepared_document_identity_keys(document):
                mutable[key].add(document_id)
        return cls(
            document_ids=frozenset(document_ids),
            documents_by_key={
                key: frozenset(values) for key, values in mutable.items()
            },
        )

    def resolve(self, metadata: dict[str, object]) -> str:
        keys = _legacy_chunk_identity_keys(metadata)
        candidates_by_kind: dict[str, set[str]] = defaultdict(set)
        for key in keys:
            candidates_by_kind[key[0]].update(
                self.documents_by_key.get(key, frozenset())
            )

        canonical_document_id = str(metadata.get("document_id") or "").strip()
        if canonical_document_id:
            if canonical_document_id not in self.document_ids:
                raise ValueError(
                    "Legacy chunk references an unknown canonical document ID"
                )
            for kind in (
                "drive_file_id",
                "discord_channel",
                "hatenablog_url",
                "crafters_colony_url",
                "source_path",
                "drive_path",
            ):
                self._require_consistent(
                    canonical_document_id,
                    candidates_by_kind.get(kind, set()),
                    metadata=metadata,
                )
            return canonical_document_id

        strong_candidates = set().union(
            *(
                candidates_by_kind.get(kind, set())
                for kind in (
                    "drive_file_id",
                    "discord_channel",
                    "hatenablog_url",
                    "crafters_colony_url",
                )
            )
        )
        exact_path_candidates = set().union(
            candidates_by_kind.get("source_path", set()),
            candidates_by_kind.get("drive_path", set()),
        )
        weak_candidates = candidates_by_kind.get("x_author_handle", set())
        basename_candidates = candidates_by_kind.get("source_basename", set())

        if strong_candidates:
            candidate = self._require_unique(
                strong_candidates,
                metadata=metadata,
            )
            for kind in ("source_path", "drive_path", "x_author_handle"):
                self._require_consistent(
                    candidate,
                    candidates_by_kind.get(kind, set()),
                    metadata=metadata,
                )
            return candidate
        if exact_path_candidates:
            candidate = self._require_unique(
                exact_path_candidates,
                metadata=metadata,
            )
            self._require_consistent(
                candidate,
                weak_candidates,
                metadata=metadata,
            )
            return candidate
        if weak_candidates:
            candidate = self._require_unique(
                weak_candidates,
                metadata=metadata,
            )
            self._require_consistent(
                candidate,
                basename_candidates,
                metadata=metadata,
            )
            return candidate
        if basename_candidates:
            return self._require_unique(
                basename_candidates,
                metadata=metadata,
            )
        raise ValueError(
            "Legacy chunk cannot be matched to a prepared document: "
            f"{_legacy_chunk_identity_label(metadata)}"
        )

    @staticmethod
    def _require_unique(
        candidates: set[str],
        *,
        metadata: dict[str, object],
    ) -> str:
        if len(candidates) != 1:
            raise ValueError(
                "Legacy chunk document identity is ambiguous: "
                f"{_legacy_chunk_identity_label(metadata)}"
            )
        return next(iter(candidates))

    @staticmethod
    def _require_consistent(
        candidate: str,
        corroborating_candidates: Sequence[str],
        *,
        metadata: dict[str, object],
    ) -> None:
        candidates = set(corroborating_candidates)
        if candidates and candidate not in candidates:
            raise ValueError(
                "Legacy chunk document identity keys conflict: "
                f"{_legacy_chunk_identity_label(metadata)}"
            )


def _source_family(value: object) -> str:
    source_type = str(value or "").strip().lower()
    aliases = {
        "discord": "messages",
        "discord_message": "messages",
        "discord_messages": "messages",
        "message": "messages",
        "x": "x_posts",
        "x_post": "x_posts",
        "hatena": "hatenablog",
        "crafters": "crafters_colony",
    }
    return aliases.get(source_type, source_type)


def _normalize_identity_path(value: object) -> str:
    normalized = str(value or "").strip().replace("\\", "/")
    normalized = re.sub(r"/+", "/", normalized)
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized.strip("/")


def _strip_source_root(*, source_family: str, value: str) -> str:
    roots = {
        "docs": "docs",
        "sheets": "sheets",
        "messages": "messages",
        "x_posts": "x",
        "hatenablog": "hatenablog",
        "crafters_colony": "crafters_colony",
    }
    root = roots.get(source_family, source_family)
    prefix = f"{root}/" if root else ""
    if prefix and value.startswith(prefix):
        return value[len(prefix) :]
    return value


def _strong_document_identity_keys(
    *,
    source_family: str,
    metadata: dict[str, object],
) -> tuple[tuple[str, ...], ...]:
    keys: list[tuple[str, ...]] = []

    drive_file_id = str(metadata.get("drive_file_id") or "").strip()
    if drive_file_id and drive_file_id != "mixed":
        keys.append(("drive_file_id", drive_file_id))

    guild_id = str(metadata.get("guild_id") or "").strip()
    channel_id = str(metadata.get("channel_id") or "").strip()
    if guild_id and channel_id:
        keys.append(("discord_channel", guild_id, channel_id))

    hatenablog_url = str(metadata.get("hatenablog_url") or "").strip()
    if hatenablog_url:
        keys.append(("hatenablog_url", hatenablog_url))

    crafters_url = str(
        metadata.get("crafters_colony_article_url") or ""
    ).strip()
    if crafters_url:
        keys.append(("crafters_colony_url", crafters_url))

    x_author_handle = str(metadata.get("x_author_handle") or "").strip().lower()
    if x_author_handle:
        keys.append(("x_author_handle", x_author_handle))

    drive_path = _normalize_identity_path(
        metadata.get("drive_file_path") or metadata.get("drive_path")
    )
    if drive_path and drive_path != "mixed":
        keys.append(("drive_path", source_family, drive_path))
    return tuple(dict.fromkeys(keys))


def _source_path_identity_keys(
    *,
    source_family: str,
    values: Sequence[object],
) -> tuple[tuple[str, ...], ...]:
    exact: list[tuple[str, ...]] = []
    basenames: list[tuple[str, ...]] = []
    for raw_value in values:
        value = _normalize_identity_path(raw_value)
        if not value or value == "mixed":
            continue
        stripped = _strip_source_root(
            source_family=source_family,
            value=value,
        )
        for candidate in (value, stripped):
            if candidate:
                exact.append(("source_path", source_family, candidate))
        basename = Path(stripped or value).name
        if basename:
            basenames.append(("source_basename", source_family, basename))
    return tuple(dict.fromkeys((*exact, *basenames)))


def _prepared_document_identity_keys(
    document: Document,
) -> tuple[tuple[str, ...], ...]:
    metadata = dict(document.metadata or {})
    source_family = _source_family(document.source_type)
    return tuple(
        dict.fromkeys(
            (
                *_strong_document_identity_keys(
                    source_family=source_family,
                    metadata=metadata,
                ),
                *_source_path_identity_keys(
                    source_family=source_family,
                    values=(
                        document.source_name,
                        metadata.get("path"),
                        metadata.get("source_file_name"),
                    ),
                ),
            )
        )
    )


def _legacy_chunk_identity_keys(
    metadata: dict[str, object],
) -> tuple[tuple[str, ...], ...]:
    source_family = _source_family(metadata.get("source_type"))
    return tuple(
        dict.fromkeys(
            (
                *_strong_document_identity_keys(
                    source_family=source_family,
                    metadata=metadata,
                ),
                *_source_path_identity_keys(
                    source_family=source_family,
                    values=(
                        metadata.get("source_file_name"),
                        metadata.get("path"),
                    ),
                ),
            )
        )
    )


def _legacy_chunk_identity_label(metadata: dict[str, object]) -> str:
    source_type = str(metadata.get("source_type") or "unknown").strip()
    source_name = str(
        metadata.get("drive_file_id")
        or metadata.get("source_file_name")
        or metadata.get("path")
        or "unknown"
    ).strip()
    return f"source_type={source_type}, source={source_name}"


class IndexingService:
    def __init__(
        self,
        *,
        storage: FileSystemStorage,
        embedder: EmbedderPort,
        faiss_index: FaissLikeIndex,
        bm25_index: SudachiBM25Retriever,
        raw_dir: Path,
        app_config: RuntimeConfig,
        summary_llm: LLMPort | None = None,
        discord_messages_dir_resolver: Callable[[], Path] | None = None,
        embedding_cache: IndexEmbeddingCache | None = None,
    ) -> None:
        self._storage = storage
        self._embedder = embedder
        self._faiss_index = faiss_index
        self._bm25_index = bm25_index
        self._raw_dir = raw_dir
        self._runtime = app_config
        self._summary_llm = summary_llm
        self._discord_messages_dir_resolver = discord_messages_dir_resolver
        self._embedding_cache = embedding_cache
        self._active_index_dir = Path(
            getattr(
                self._runtime.app,
                "index_dir",
                self._runtime.app.data_dir / "index",
            )
        )
        self._chunks_root = self._runtime.app.data_dir / "chunks"
        self._first_rec_dir = self._chunks_root / "first_rec_chunk"
        self._second_rec_dir = self._chunks_root / "second_rec_chunk"
        self._sparse_second_rec_dir = self._chunks_root / "sparse_second_rec_chunk"
        self._summary_dir = summary_chunk_dir(self._chunks_root)
        self._raw_docs_dir = self._raw_dir / "docs"
        self._raw_sheets_dir = self._raw_dir / "sheets"
        self._raw_messages_dir = self._raw_dir / "messages"
        self._raw_x_dir = self._raw_dir / "x"
        self._raw_hatenablog_dir = self._raw_dir / "hatenablog"
        self._raw_crafters_colony_dir = self._raw_dir / "crafters_colony"

        self._first_rec_docs_dir = self._first_rec_dir / "docs"
        self._first_rec_sheets_dir = self._first_rec_dir / "sheets"
        self._first_rec_messages_dir = self._first_rec_dir / "messages"
        self._first_rec_x_dir = self._first_rec_dir / "x"
        self._first_rec_hatenablog_dir = self._first_rec_dir / "hatenablog"
        self._first_rec_crafters_colony_dir = self._first_rec_dir / "crafters_colony"

        self._second_rec_docs_dir = self._second_rec_dir / "docs"
        self._second_rec_sheets_dir = self._second_rec_dir / "sheets"
        self._second_rec_messages_dir = self._second_rec_dir / "messages"
        self._second_rec_x_dir = self._second_rec_dir / "x"
        self._second_rec_hatenablog_dir = self._second_rec_dir / "hatenablog"
        self._second_rec_crafters_colony_dir = self._second_rec_dir / "crafters_colony"

        self._sparse_second_rec_docs_dir = self._sparse_second_rec_dir / "docs"
        self._sparse_second_rec_sheets_dir = self._sparse_second_rec_dir / "sheets"
        self._sparse_second_rec_messages_dir = self._sparse_second_rec_dir / "messages"
        self._sparse_second_rec_x_dir = self._sparse_second_rec_dir / "x"
        self._sparse_second_rec_hatenablog_dir = self._sparse_second_rec_dir / "hatenablog"
        self._sparse_second_rec_crafters_colony_dir = (
            self._sparse_second_rec_dir / "crafters_colony"
        )

        self._summary_docs_dir = self._summary_dir / "docs"
        self._summary_sheets_dir = self._summary_dir / "sheets"
        self._summary_messages_dir = self._summary_dir / "messages"
        self._summary_x_dir = self._summary_dir / "x"
        self._summary_hatenablog_dir = self._summary_dir / "hatenablog"
        self._summary_crafters_colony_dir = self._summary_dir / "crafters_colony"

    def build(
        self,
        *,
        loaded_sources: int,
        full_rebuild: bool = False,
        stage_selection: tuple[str, ...] | None = None,
        refresh_sources: bool = True,
        allow_cancel: bool = False,
        cancel_event: threading.Event | None = None,
        artifact_root: Path | None = None,
        prepared_source_state: PreparedSourceState | None = None,
        rebuild_derived: bool = False,
        progress_callback: IndexProgressCallback | None = None,
    ) -> IndexBuildResult:
        self._validate_full_rebuild_stage_selection(
            full_rebuild=full_rebuild,
            stage_selection=stage_selection,
        )
        stage_selection = self.resolve_stage_selection(stage_selection)
        if artifact_root is None:
            raise RuntimeError(
                "Direct live index builds are disabled; use BuildIndexUsecase "
                "so artifacts are validated and published atomically."
            )
        self.prepare_build(
            full_rebuild=full_rebuild,
            refresh_sources=refresh_sources,
        )
        return self.build_from_prepared_sources(
            loaded_sources=loaded_sources,
            full_rebuild=full_rebuild,
            stage_selection=stage_selection,
            allow_cancel=allow_cancel,
            cancel_event=cancel_event,
            artifact_root=artifact_root,
            prepared_source_state=prepared_source_state,
            rebuild_derived=rebuild_derived,
            progress_callback=progress_callback,
        )

    def prepare_build(
        self,
        *,
        full_rebuild: bool = False,
        refresh_sources: bool = True,
    ) -> None:
        """Apply destructive reset flags before source loaders refresh raw data."""
        if refresh_sources:
            self._apply_raw_clear_flags(full_rebuild=full_rebuild)
        self._ensure_raw_source_dirs()

    def prepare_source_state(
        self,
        *,
        stage_selection: tuple[str, ...] | None = None,
    ) -> PreparedSourceState:
        self._ensure_legacy_prompt_env_defaults()
        documents = tuple(self._parse_documents_from_raw())
        manifest = build_source_manifest(
            documents=documents,
            config_payload=self._index_contract_payload(
                stage_selection=stage_selection,
            ),
        )
        return PreparedSourceState(documents=documents, manifest=manifest)

    def build_from_prepared_sources(
        self,
        *,
        loaded_sources: int,
        full_rebuild: bool = False,
        stage_selection: tuple[str, ...] | None = None,
        allow_cancel: bool = False,
        cancel_event: threading.Event | None = None,
        artifact_root: Path | None = None,
        prepared_source_state: PreparedSourceState | None = None,
        rebuild_derived: bool = False,
        progress_callback: IndexProgressCallback | None = None,
    ) -> IndexBuildResult:
        """Build a complete derived artifact set without publishing it."""
        self._validate_full_rebuild_stage_selection(
            full_rebuild=full_rebuild,
            stage_selection=stage_selection,
        )
        stage_selection = self.resolve_stage_selection(stage_selection)
        if artifact_root is None:
            raise RuntimeError(
                "Direct live index writes are disabled; a staging artifact_root "
                "is required."
            )
        with self._artifact_output_paths(artifact_root):
            self._apply_derived_clear_flags(
                full_rebuild=full_rebuild,
                rebuild_derived=rebuild_derived,
                stage_selection=stage_selection,
            )
            return self._build_from_active_paths(
                loaded_sources=loaded_sources,
                full_rebuild=full_rebuild,
                stage_selection=stage_selection,
                allow_cancel=allow_cancel,
                cancel_event=cancel_event,
                prepared_source_state=prepared_source_state,
                rebuild_derived=rebuild_derived,
                progress_callback=progress_callback,
            )

    def _build_from_active_paths(
        self,
        *,
        loaded_sources: int,
        full_rebuild: bool,
        stage_selection: tuple[str, ...] | None,
        allow_cancel: bool,
        cancel_event: threading.Event | None,
        prepared_source_state: PreparedSourceState | None,
        rebuild_derived: bool,
        progress_callback: IndexProgressCallback | None,
    ) -> IndexBuildResult:
        selected = {
            value.strip()
            for value in (stage_selection or ())
            if value and value.strip()
        }

        self._check_cancel(allow_cancel=allow_cancel, cancel_event=cancel_event)
        self._ensure_raw_source_dirs()

        source_state = prepared_source_state or self.prepare_source_state(
            stage_selection=stage_selection,
        )
        documents = list(source_state.documents)
        self._storage.save_documents(documents)

        source_manifest_path = self._active_index_dir.parent / SOURCE_MANIFEST_FILE_NAME
        source_state.manifest.write(source_manifest_path)

        legacy_cfg = self._build_legacy_app_config()
        self._ensure_legacy_prompt_env_defaults()
        self._run_legacy_chunk_pipeline(
            legacy_cfg=legacy_cfg,
            selected=selected,
            allow_cancel=allow_cancel,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )
        self._check_cancel(allow_cancel=allow_cancel, cancel_event=cancel_event)

        index_chunks = self._load_index_chunks_from_legacy_dirs(
            legacy_cfg=legacy_cfg,
            documents=documents,
        )
        from kumc_agent.infra.loaders.discord_state_store import state_chunks
        from kumc_agent.infra.storage.discord_state import write_catalog, CATALOG_NAME
        index_chunks.extend(state_chunks(documents))
        write_catalog(self._active_index_dir / CATALOG_NAME, documents)
        self._storage.save_chunks(index_chunks)

        report_index_progress(
            progress_callback,
            phase="embedding",
        )
        dense_embeddings = self._embed_index_chunks(
            index_chunks=index_chunks,
            full_rebuild=full_rebuild,
        )
        self._faiss_index.build(
            chunks=index_chunks,
            embeddings=dense_embeddings.matrix,
        )
        self._bm25_index.build(index_chunks)

        self._build_keyword_inverted_indexes(legacy_cfg=legacy_cfg)
        self._build_material_catalog_legacy(legacy_cfg=legacy_cfg)

        return IndexBuildResult(
            loaded_sources=loaded_sources,
            documents=len(documents),
            chunks=len(index_chunks),
            index_dir=self._active_index_dir,
            discord_lifecycle_reconciled=(
                self._discord_lifecycle_reconciliation_guaranteed(
                    selected=selected,
                    full_rebuild=full_rebuild,
                    rebuild_derived=rebuild_derived,
                )
            ),
            source_manifest_hash=source_state.manifest.fingerprint,
            embedding=dense_embeddings.metadata,
            embedding_cache_keys=dense_embeddings.cache_keys,
            metadata={
                "source_manifest_path": SOURCE_MANIFEST_FILE_NAME,
                "embedding": dense_embeddings.metadata,
            },
        )

    def update(
        self,
        *,
        loaded_sources: int,
        full_rebuild: bool = False,
        stage_selection: tuple[str, ...] | None = None,
        allow_cancel: bool = False,
        cancel_event: threading.Event | None = None,
        artifact_root: Path | None = None,
        progress_callback: IndexProgressCallback | None = None,
    ) -> IndexBuildResult:
        if full_rebuild:
            raise ValueError(
                "Index update cannot perform a full rebuild; use index build --full-rebuild"
            )
        if stage_selection:
            raise ValueError(
                "Index update cannot select partial stages; use index build --stage"
            )
        return self.build(
            loaded_sources=loaded_sources,
            full_rebuild=full_rebuild,
            stage_selection=stage_selection,
            allow_cancel=allow_cancel,
            cancel_event=cancel_event,
            artifact_root=artifact_root,
            rebuild_derived=True,
            progress_callback=progress_callback,
        )

    def _validate_full_rebuild_stage_selection(
        self,
        *,
        full_rebuild: bool,
        stage_selection: tuple[str, ...] | None,
    ) -> None:
        if full_rebuild and stage_selection:
            raise ValueError(
                "A full rebuild cannot select partial stages; "
                "run a full build without --stage"
            )
        self.validate_stage_selection(stage_selection)

    def validate_stage_selection(
        self,
        stage_selection: tuple[str, ...] | None,
    ) -> None:
        validate_index_stage_names(stage_selection)
        if not stage_selection:
            return
        stages = self._runtime.indexing.stages
        second_recursive_enabled = bool(stages.second_recursive_enabled)
        enabled = {
            "first_recursive": True,
            "second_recursive": second_recursive_enabled,
            "sparse_second_recursive": bool(
                stages.sparse_second_recursive_enabled
                and second_recursive_enabled
            ),
            "summary": bool(stages.summary_enabled),
        }
        disabled = sorted(
            value.strip()
            for value in stage_selection
            if not enabled.get(value.strip(), False)
        )
        if disabled:
            raise ValueError(
                "Selected index stage(s) are disabled by configuration: "
                f"{disabled}"
            )

    def resolve_stage_selection(
        self,
        stage_selection: tuple[str, ...] | None,
    ) -> tuple[str, ...] | None:
        """Expand a partial rebuild to all enabled downstream dependants."""

        self.validate_stage_selection(stage_selection)
        if not stage_selection:
            return None
        stages = self._runtime.indexing.stages
        selected = {value.strip() for value in stage_selection}
        dependencies = {
            "first_recursive": {
                "second_recursive",
                "sparse_second_recursive",
                "summary",
            },
            "second_recursive": {
                "sparse_second_recursive",
                "summary",
            },
        }
        enabled = {
            "first_recursive": True,
            "second_recursive": bool(stages.second_recursive_enabled),
            "sparse_second_recursive": bool(
                stages.sparse_second_recursive_enabled
                and stages.second_recursive_enabled
            ),
            "summary": bool(stages.summary_enabled),
        }
        pending = list(selected)
        while pending:
            stage = pending.pop()
            for dependant in dependencies.get(stage, set()):
                if enabled.get(dependant, False) and dependant not in selected:
                    selected.add(dependant)
                    pending.append(dependant)
        return tuple(
            stage for stage in INDEX_BUILD_STAGE_ORDER if stage in selected
        )

    def _apply_raw_clear_flags(self, *, full_rebuild: bool) -> None:
        refresh = self._runtime.indexing.refresh
        # A full index rebuild controls derived artifacts and embedding reuse;
        # it must not implicitly destroy authoritative raw source data.
        _ = full_rebuild
        if refresh.clear_raw_data:
            self._clear_raw_sources_preserving_discord_lifecycle()

    def _apply_derived_clear_flags(
        self,
        *,
        full_rebuild: bool,
        rebuild_derived: bool = False,
        stage_selection: tuple[str, ...] | None = None,
    ) -> None:
        refresh = self._runtime.indexing.refresh
        selected = set(stage_selection or ())
        use_refresh_flags = not selected
        if (
            full_rebuild
            or rebuild_derived
            or "first_recursive" in selected
            or (
                use_refresh_flags
                and refresh.clear_first_recursive_chunk_data
            )
        ):
            self._clear_dir_contents(self._first_rec_dir)
        if (
            full_rebuild
            or rebuild_derived
            or "second_recursive" in selected
            or (
                use_refresh_flags
                and refresh.clear_second_recursive_chunk_data
            )
        ):
            self._clear_dir_contents(self._second_rec_dir)
        if (
            full_rebuild
            or rebuild_derived
            or "sparse_second_recursive" in selected
            or (
                use_refresh_flags
                and refresh.clear_second_recursive_chunk_data
            )
        ):
            self._clear_dir_contents(self._sparse_second_rec_dir)
        if (
            full_rebuild
            or rebuild_derived
            or "summary" in selected
            or (use_refresh_flags and refresh.clear_summary_chunk_data)
        ):
            self._clear_dir_contents(self._summary_dir)
    @contextmanager
    def _artifact_output_paths(self, artifact_root: Path) -> Iterator[None]:
        artifact_root = Path(artifact_root)
        new_chunks_root = artifact_root / "chunks"
        new_index_dir = artifact_root / "index"
        new_chunks_root.mkdir(parents=True, exist_ok=True)
        new_index_dir.mkdir(parents=True, exist_ok=True)

        previous_chunks_root = self._chunks_root
        chunk_paths: dict[str, tuple[Path, Path]] = {}
        for name, value in vars(self).items():
            if not isinstance(value, Path):
                continue
            try:
                relative = value.relative_to(previous_chunks_root)
            except ValueError:
                continue
            chunk_paths[name] = (value, relative)

        previous_storage = self._storage
        previous_faiss = self._faiss_index
        previous_bm25 = self._bm25_index
        previous_index_dir = self._active_index_dir
        retrieval = self._runtime.features.retrieval
        try:
            # Preserve an existing staged layout. Fresh snapshots always use
            # the canonical spelling even when the live tree is legacy.
            old_summary = self._summary_dir.relative_to(previous_chunks_root)
            new_summary = summary_chunk_dir(new_chunks_root)
            for name, (_, relative) in chunk_paths.items():
                if relative.is_relative_to(old_summary):
                    setattr(self, name, new_summary / relative.relative_to(old_summary))
                else:
                    setattr(self, name, new_chunks_root / relative)
            self._active_index_dir = new_index_dir
            self._storage = FileSystemStorage(
                chunks_path=new_chunks_root / "chunks.jsonl",
                raw_dir=self._raw_dir,
                documents_path=artifact_root / "documents.jsonl",
            )
            self._faiss_index = FaissLikeIndex(index_dir=new_index_dir)
            self._bm25_index = SudachiBM25Retriever(
                index_dir=new_index_dir,
                sudachi_mode=retrieval.sudachi_mode,
                bm25_k1=retrieval.sparse_bm25_k1,
                bm25_b=retrieval.sparse_bm25_b,
                use_normalized_form=retrieval.sparse_use_normalized_form,
                remove_symbols=retrieval.sparse_remove_symbols,
            )
            yield
        finally:
            for name, (value, _) in chunk_paths.items():
                setattr(self, name, value)
            self._storage = previous_storage
            self._faiss_index = previous_faiss
            self._bm25_index = previous_bm25
            self._active_index_dir = previous_index_dir

    def _ensure_raw_source_dirs(self) -> None:
        for path in (
            self._raw_docs_dir,
            self._raw_sheets_dir,
            self._raw_messages_dir,
            self._raw_x_dir,
            self._raw_hatenablog_dir,
            self._raw_crafters_colony_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def _current_raw_messages_dir(self) -> Path:
        if self._discord_messages_dir_resolver is None:
            return self._raw_messages_dir
        return Path(self._discord_messages_dir_resolver())

    def _discord_lifecycle_reconciliation_guaranteed(
        self,
        *,
        selected: set[str],
        full_rebuild: bool,
        rebuild_derived: bool = False,
    ) -> bool:
        """Whether this build refreshed every Discord-derived artifact stage."""

        indexing = self._runtime.indexing
        stages = getattr(indexing, "stages", None)
        refresh = indexing.refresh
        second_recursive_enabled = bool(
            getattr(stages, "second_recursive_enabled", False)
        )
        requirements = [
            (
                "first_recursive",
                True,
                "clear_first_recursive_chunk_data",
                "update_first_recursive_chunk_data",
            ),
            (
                "second_recursive",
                second_recursive_enabled,
                "clear_second_recursive_chunk_data",
                "update_second_recursive_chunk_data",
            ),
            (
                "sparse_second_recursive",
                second_recursive_enabled
                and bool(
                    getattr(stages, "sparse_second_recursive_enabled", False)
                ),
                "clear_second_recursive_chunk_data",
                "update_sparse_second_recursive_chunk_data",
            ),
            (
                "summary",
                bool(getattr(stages, "summary_enabled", False)),
                "clear_summary_chunk_data",
                "update_summary_chunk_data",
            ),
        ]
        for stage_name, enabled, clear_flag, update_flag in requirements:
            if not enabled:
                continue
            if selected and stage_name not in selected:
                return False
            if full_rebuild or rebuild_derived:
                continue
            if not bool(
                getattr(refresh, clear_flag, False)
                or getattr(refresh, update_flag, False)
            ):
                return False
        return True

    def _clear_raw_sources_preserving_discord_lifecycle(self) -> None:
        """Reset refreshable raw sources without erasing lifecycle tombstones."""

        self._raw_dir.mkdir(parents=True, exist_ok=True)
        for child in self._raw_dir.iterdir():
            if child == self._raw_messages_dir:
                continue
            if child == self._raw_x_dir:
                self._clear_x_outputs_preserving_archives()
                continue
            if child.is_dir():
                self._clear_dir_contents(child)
                try:
                    child.rmdir()
                except OSError:
                    pass
            else:
                child.unlink(missing_ok=True)

    def _clear_x_outputs_preserving_archives(self) -> None:
        """Clear generated X rows without deleting local tweets*.js archives."""

        if not self._raw_x_dir.exists():
            return
        for path in self._raw_x_dir.rglob("*"):
            if not path.is_file():
                continue
            if path.name.startswith("tweets") and path.suffix.lower() == ".js":
                continue
            path.unlink()
        for path in sorted(
            (value for value in self._raw_x_dir.rglob("*") if value.is_dir()),
            reverse=True,
        ):
            try:
                path.rmdir()
            except OSError:
                continue

    def _build_legacy_app_config(self):
        from kumc_agent.infra.indexing.config import AppConfig as LegacyAppConfig

        chunking = self._runtime.indexing.chunking
        stages = self._runtime.indexing.stages
        refresh = self._runtime.indexing.refresh
        providers_llm = self._runtime.providers.llm
        retrieval = self._runtime.features.retrieval
        integrations = self._runtime.integrations

        def _model_label(path_value: str) -> str:
            cleaned = str(path_value or "").strip()
            if not cleaned:
                return ""
            return Path(cleaned).name

        return LegacyAppConfig(
            base_dir=self._runtime.base_dir,
            raw_data_dir=self._raw_dir,
            first_rec_chunk_dir=self._first_rec_dir,
            second_rec_chunk_dir=self._second_rec_dir,
            sparse_second_rec_chunk_dir=self._sparse_second_rec_dir,
            summery_chunk_dir=self._summary_dir,
            index_dir=self._active_index_dir,
            discord_bot_token=self._runtime.integrations.discord.bot_token,
            gemini_api_key=integrations.gemini_api_key,
            gemini_requests_per_minute=integrations.gemini_requests_per_minute,
            gemini_summary_requests_per_minute=(
                integrations.gemini_summary_requests_per_minute
            ),
            drive_folder_id=integrations.drive.folder_id,
            google_application_credentials=(
                integrations.drive.google_application_credentials
            ),
            drive_max_files=integrations.drive.max_files,
            crafters_colony_author_url=integrations.crafters_colony.author_url,
            crafters_colony_max_pages=integrations.crafters_colony.max_pages,
            crafters_colony_max_articles=integrations.crafters_colony.max_articles,
            pdf_ocr_model_path=integrations.drive.pdf_ocr_model_path,
            embedding_model=self._runtime.providers.embeddings.model,
            first_rec_chunk_size=chunking.first_recursive_chunk_size,
            first_rec_chunk_overlap=chunking.first_recursive_chunk_overlap,
            second_rec_enabled=stages.second_recursive_enabled,
            second_rec_chunk_size=chunking.second_recursive_chunk_size,
            second_rec_chunk_overlap=chunking.second_recursive_chunk_overlap,
            summery_enabled=stages.summary_enabled,
            summery_characters=chunking.summary_characters,
            summery_provider=chunking.summary_llm_provider,
            summery_gemini_model=chunking.summary_gemini_model,
            summery_llama_model=_model_label(chunking.summary_llama_model_path),
            summery_llama_model_path=chunking.summary_llama_model_path,
            summery_llama_ctx_size=4096,
            summery_temperature=chunking.summary_temperature,
            summery_max_output_tokens=chunking.summary_max_output_tokens,
            summery_max_retries=2,
            summery_batch_size=chunking.summary_batch_size,
            llm_provider=providers_llm.provider,
            genai_model=providers_llm.gemini_model,
            llama_model_path=providers_llm.llama_model_path,
            llama_ctx_size=4096,
            llama_gpu_layers=providers_llm.gpu_layers,
            llama_threads=providers_llm.threads,
            temperature=providers_llm.temperature,
            max_output_tokens=providers_llm.max_output_tokens,
            clear_raw_data=refresh.clear_raw_data,
            clear_first_rec_chunk_data=refresh.clear_first_recursive_chunk_data,
            clear_second_rec_chunk_data=refresh.clear_second_recursive_chunk_data,
            clear_summery_chunk_data=refresh.clear_summary_chunk_data,
            update_raw_data=refresh.update_raw_data,
            update_first_rec_chunk_data=refresh.update_first_recursive_chunk_data,
            update_second_rec_chunk_data=refresh.update_second_recursive_chunk_data,
            update_sparse_second_rec_chunk_data=(
                refresh.update_sparse_second_recursive_chunk_data
            ),
            update_summery_chunk_data=refresh.update_summary_chunk_data,
            sudachi_mode=retrieval.sudachi_mode,
            sparse_bm25_k1=retrieval.sparse_bm25_k1,
            sparse_bm25_b=retrieval.sparse_bm25_b,
            sparse_use_normalized_form=retrieval.sparse_use_normalized_form,
            sparse_remove_symbols=retrieval.sparse_remove_symbols,
        )

    def _ensure_legacy_prompt_env_defaults(self) -> None:
        defaults = {
            "PROMPT_LLM_CHUNK_SYSTEM_PROMPT": (
                "You are a careful Japanese document chunking assistant."
            ),
            "PROMPT_SUMMERY_CHUNK_MESSAGES_TEMPLATE": (
                "次の会話ログを{target_characters}文字以内で要約してください。"
                "\\n重要な人物名・日時・数値は残してください。"
                "\\n\\n本文:\\n{text}"
            ),
            "PROMPT_SUMMERY_CHUNK_SHEETS_TEMPLATE": (
                "次の表データ由来本文を{target_characters}文字以内で要約してください。"
                "\\n元ファイル: {drive_path_display}"
                "\\n\\n本文:\\n{text}"
            ),
            "PROMPT_SUMMERY_CHUNK_DEFAULT_TEMPLATE": (
                "次の本文を{target_characters}文字以内で要約してください。"
                "\\n元ファイル: {drive_path_display}"
                "\\n\\n本文:\\n{text}"
            ),
        }
        for key, value in defaults.items():
            if not os.getenv(key):
                os.environ[key] = value
        try:
            from kumc_agent.infra.indexing import config as legacy_config

            legacy_config.get_required_prompt_env.cache_clear()
        except Exception:
            logger.exception("Failed to clear legacy prompt env cache.")

    @staticmethod
    def _should_run_stage(*, stage_name: str, selected: set[str]) -> bool:
        if not selected:
            return True
        return stage_name in selected

    def _run_legacy_chunk_pipeline(
        self,
        *,
        legacy_cfg,
        selected: set[str],
        allow_cancel: bool,
        cancel_event: threading.Event | None,
        progress_callback: IndexProgressCallback | None = None,
    ) -> None:
        from kumc_agent.infra.indexing.chunking import (
            message_chunk_jsonl_dir,
            recursive_chunk_dir,
            recursive_chunk_jsonl_dir,
            sparse_chunk_jsonl_dir,
            summery_chunk_jsonl_dir,
        )
        from kumc_agent.infra.indexing.constants import (
            DOCS_SEPARATORS,
            MESSAGE_SEPARATORS,
            SHEETS_SEPARATORS,
        )

        refresh = self._runtime.indexing.refresh
        stages = self._runtime.indexing.stages
        chunking = self._runtime.indexing.chunking

        (
            initial_progress_stages,
            summary_progress_stages,
        ) = self._chunk_progress_stage_groups(selected=selected)

        def report_chunk_progress(
            *,
            phase: Literal["initial_chunk", "summary_chunk"],
            stage: str,
        ) -> None:
            group = (
                initial_progress_stages
                if phase == "initial_chunk"
                else summary_progress_stages
            )
            report_index_progress(
                progress_callback,
                phase=phase,
                item=stage,
                current=group.index(stage) + 1,
                total=len(group),
            )

        if self._should_run_stage(stage_name="first_recursive", selected=selected):
            report_chunk_progress(
                phase="initial_chunk",
                stage="first_recursive",
            )
            raw_messages_dir = self._current_raw_messages_dir()
            if raw_messages_dir.exists():
                message_chunk_jsonl_dir(
                    raw_messages_dir=raw_messages_dir,
                    chunk_dir=self._first_rec_messages_dir,
                    chunk_size=chunking.first_recursive_chunk_size,
                    chunk_overlap=chunking.first_recursive_chunk_overlap,
                    stage="first_recursive",
                    skip_existing=not refresh.clear_first_recursive_chunk_data,
                    update_existing=refresh.update_first_recursive_chunk_data,
                    sync_deleted=refresh.update_first_recursive_chunk_data,
                )
            if self._raw_x_dir.exists():
                message_chunk_jsonl_dir(
                    raw_messages_dir=self._raw_x_dir,
                    chunk_dir=self._first_rec_x_dir,
                    chunk_size=chunking.first_recursive_chunk_size,
                    chunk_overlap=chunking.first_recursive_chunk_overlap,
                    stage="first_recursive",
                    skip_existing=not refresh.clear_first_recursive_chunk_data,
                    update_existing=refresh.update_first_recursive_chunk_data,
                    sync_deleted=refresh.update_first_recursive_chunk_data,
                )
            recursive_chunk_dir(
                raw_data_dir=self._raw_docs_dir,
                chunk_dir=self._first_rec_docs_dir,
                chunk_size=chunking.first_recursive_chunk_size,
                chunk_overlap=chunking.first_recursive_chunk_overlap,
                separators=DOCS_SEPARATORS,
                source_type="docs",
                stage="first_recursive",
                skip_existing=not refresh.clear_first_recursive_chunk_data,
                update_existing=refresh.update_first_recursive_chunk_data,
                sync_deleted=refresh.update_first_recursive_chunk_data,
            )
            recursive_chunk_dir(
                raw_data_dir=self._raw_sheets_dir,
                chunk_dir=self._first_rec_sheets_dir,
                chunk_size=chunking.first_recursive_chunk_size,
                chunk_overlap=chunking.first_recursive_chunk_overlap,
                separators=SHEETS_SEPARATORS,
                source_type="sheets",
                stage="first_recursive",
                file_extensions=(".csv",),
                skip_existing=not refresh.clear_first_recursive_chunk_data,
                update_existing=refresh.update_first_recursive_chunk_data,
                sync_deleted=refresh.update_first_recursive_chunk_data,
            )
            recursive_chunk_dir(
                raw_data_dir=self._raw_hatenablog_dir,
                chunk_dir=self._first_rec_hatenablog_dir,
                chunk_size=chunking.first_recursive_chunk_size,
                chunk_overlap=chunking.first_recursive_chunk_overlap,
                separators=DOCS_SEPARATORS,
                source_type="hatenablog",
                stage="first_recursive",
                file_extensions=(".md",),
                skip_existing=not refresh.clear_first_recursive_chunk_data,
                update_existing=refresh.update_first_recursive_chunk_data,
                sync_deleted=refresh.update_first_recursive_chunk_data,
            )
            recursive_chunk_dir(
                raw_data_dir=self._raw_crafters_colony_dir,
                chunk_dir=self._first_rec_crafters_colony_dir,
                chunk_size=chunking.first_recursive_chunk_size,
                chunk_overlap=chunking.first_recursive_chunk_overlap,
                separators=DOCS_SEPARATORS,
                source_type="crafters_colony",
                stage="first_recursive",
                file_extensions=(".md",),
                skip_existing=not refresh.clear_first_recursive_chunk_data,
                update_existing=refresh.update_first_recursive_chunk_data,
                sync_deleted=refresh.update_first_recursive_chunk_data,
            )
        self._check_cancel(allow_cancel=allow_cancel, cancel_event=cancel_event)

        if (
            stages.second_recursive_enabled
            and self._should_run_stage(stage_name="second_recursive", selected=selected)
        ):
            report_chunk_progress(
                phase="initial_chunk",
                stage="second_recursive",
            )
            if self._first_rec_docs_dir.exists():
                recursive_chunk_jsonl_dir(
                    input_chunk_dir=self._first_rec_docs_dir,
                    output_chunk_dir=self._second_rec_docs_dir,
                    chunk_size=chunking.second_recursive_chunk_size,
                    chunk_overlap=chunking.second_recursive_chunk_overlap,
                    separators=DOCS_SEPARATORS,
                    stage="second_recursive",
                    skip_existing=not refresh.clear_second_recursive_chunk_data,
                    update_existing=refresh.update_second_recursive_chunk_data,
                    sync_deleted=refresh.update_second_recursive_chunk_data,
                )
            if self._first_rec_sheets_dir.exists():
                recursive_chunk_jsonl_dir(
                    input_chunk_dir=self._first_rec_sheets_dir,
                    output_chunk_dir=self._second_rec_sheets_dir,
                    chunk_size=chunking.second_recursive_chunk_size,
                    chunk_overlap=chunking.second_recursive_chunk_overlap,
                    separators=SHEETS_SEPARATORS,
                    stage="second_recursive",
                    skip_existing=not refresh.clear_second_recursive_chunk_data,
                    update_existing=refresh.update_second_recursive_chunk_data,
                    sync_deleted=refresh.update_second_recursive_chunk_data,
                )
            if self._first_rec_messages_dir.exists():
                recursive_chunk_jsonl_dir(
                    input_chunk_dir=self._first_rec_messages_dir,
                    output_chunk_dir=self._second_rec_messages_dir,
                    chunk_size=chunking.second_recursive_chunk_size,
                    chunk_overlap=chunking.second_recursive_chunk_overlap,
                    separators=MESSAGE_SEPARATORS,
                    stage="second_recursive",
                    skip_existing=not refresh.clear_second_recursive_chunk_data,
                    update_existing=refresh.update_second_recursive_chunk_data,
                    sync_deleted=refresh.update_second_recursive_chunk_data,
                )
            if self._first_rec_x_dir.exists():
                recursive_chunk_jsonl_dir(
                    input_chunk_dir=self._first_rec_x_dir,
                    output_chunk_dir=self._second_rec_x_dir,
                    chunk_size=chunking.second_recursive_chunk_size,
                    chunk_overlap=chunking.second_recursive_chunk_overlap,
                    separators=MESSAGE_SEPARATORS,
                    stage="second_recursive",
                    skip_existing=not refresh.clear_second_recursive_chunk_data,
                    update_existing=refresh.update_second_recursive_chunk_data,
                    sync_deleted=refresh.update_second_recursive_chunk_data,
                )
            if self._first_rec_hatenablog_dir.exists():
                recursive_chunk_jsonl_dir(
                    input_chunk_dir=self._first_rec_hatenablog_dir,
                    output_chunk_dir=self._second_rec_hatenablog_dir,
                    chunk_size=chunking.second_recursive_chunk_size,
                    chunk_overlap=chunking.second_recursive_chunk_overlap,
                    separators=DOCS_SEPARATORS,
                    stage="second_recursive",
                    skip_existing=not refresh.clear_second_recursive_chunk_data,
                    update_existing=refresh.update_second_recursive_chunk_data,
                    sync_deleted=refresh.update_second_recursive_chunk_data,
                )
            if self._first_rec_crafters_colony_dir.exists():
                recursive_chunk_jsonl_dir(
                    input_chunk_dir=self._first_rec_crafters_colony_dir,
                    output_chunk_dir=self._second_rec_crafters_colony_dir,
                    chunk_size=chunking.second_recursive_chunk_size,
                    chunk_overlap=chunking.second_recursive_chunk_overlap,
                    separators=DOCS_SEPARATORS,
                    stage="second_recursive",
                    skip_existing=not refresh.clear_second_recursive_chunk_data,
                    update_existing=refresh.update_second_recursive_chunk_data,
                    sync_deleted=refresh.update_second_recursive_chunk_data,
                )
        self._check_cancel(allow_cancel=allow_cancel, cancel_event=cancel_event)

        if (
            stages.second_recursive_enabled
            and stages.sparse_second_recursive_enabled
            and self._should_run_stage(
                stage_name="sparse_second_recursive",
                selected=selected,
            )
        ):
            report_chunk_progress(
                phase="initial_chunk",
                stage="sparse_second_recursive",
            )
            if stages.second_recursive_enabled:
                for input_dir, output_dir in (
                    (self._second_rec_docs_dir, self._sparse_second_rec_docs_dir),
                    (self._second_rec_sheets_dir, self._sparse_second_rec_sheets_dir),
                    (self._second_rec_messages_dir, self._sparse_second_rec_messages_dir),
                    (self._second_rec_x_dir, self._sparse_second_rec_x_dir),
                    (self._second_rec_hatenablog_dir, self._sparse_second_rec_hatenablog_dir),
                    (
                        self._second_rec_crafters_colony_dir,
                        self._sparse_second_rec_crafters_colony_dir,
                    ),
                ):
                    if not input_dir.exists():
                        continue
                    sparse_chunk_jsonl_dir(
                        input_chunk_dir=input_dir,
                        output_chunk_dir=output_dir,
                        config=legacy_cfg,
                        skip_existing=not refresh.clear_second_recursive_chunk_data,
                        update_existing=(
                            refresh.update_sparse_second_recursive_chunk_data
                        ),
                        sync_deleted=(
                            refresh.update_sparse_second_recursive_chunk_data
                        ),
                    )
        self._check_cancel(allow_cancel=allow_cancel, cancel_event=cancel_event)

        if stages.summary_enabled and self._should_run_stage(
            stage_name="summary",
            selected=selected,
        ):
            report_chunk_progress(
                phase="summary_chunk",
                stage="summary",
            )
            for input_dir, output_dir, second_dir in (
                (
                    self._first_rec_docs_dir,
                    self._summary_docs_dir,
                    self._second_rec_docs_dir if stages.second_recursive_enabled else None,
                ),
                (
                    self._first_rec_sheets_dir,
                    self._summary_sheets_dir,
                    self._second_rec_sheets_dir if stages.second_recursive_enabled else None,
                ),
                (
                    self._first_rec_messages_dir,
                    self._summary_messages_dir,
                    self._second_rec_messages_dir if stages.second_recursive_enabled else None,
                ),
                (
                    self._first_rec_x_dir,
                    self._summary_x_dir,
                    self._second_rec_x_dir if stages.second_recursive_enabled else None,
                ),
                (
                    self._first_rec_hatenablog_dir,
                    self._summary_hatenablog_dir,
                    self._second_rec_hatenablog_dir
                    if stages.second_recursive_enabled
                    else None,
                ),
                (
                    self._first_rec_crafters_colony_dir,
                    self._summary_crafters_colony_dir,
                    self._second_rec_crafters_colony_dir
                    if stages.second_recursive_enabled
                    else None,
                ),
            ):
                if not input_dir.exists():
                    continue
                summery_chunk_jsonl_dir(
                    input_chunk_dir=input_dir,
                    output_chunk_dir=output_dir,
                    second_chunk_dir=second_dir,
                    config=legacy_cfg,
                    skip_existing=not refresh.clear_summary_chunk_data,
                    update_existing=refresh.update_summary_chunk_data,
                    sync_deleted=refresh.update_summary_chunk_data,
                )
        self._check_cancel(allow_cancel=allow_cancel, cancel_event=cancel_event)

    def _chunk_progress_stage_groups(
        self,
        *,
        selected: set[str],
    ) -> tuple[list[str], list[str]]:
        stages = self._runtime.indexing.stages
        initial = ["first_recursive"]
        if stages.second_recursive_enabled:
            initial.append("second_recursive")
            if stages.sparse_second_recursive_enabled:
                initial.append("sparse_second_recursive")

        summary: list[str] = []
        if stages.summary_enabled:
            summary.append("summary")

        return (
            [
                stage
                for stage in initial
                if self._should_run_stage(stage_name=stage, selected=selected)
            ],
            [
                stage
                for stage in summary
                if self._should_run_stage(stage_name=stage, selected=selected)
            ],
        )

    def _load_index_chunks_from_legacy_dirs(
        self,
        *,
        legacy_cfg,
        documents: Sequence[Document],
    ) -> list[Chunk]:
        document_lookup = _DocumentIdentityLookup.from_documents(documents)
        base_dirs: list[Path] = []
        if legacy_cfg.second_rec_enabled:
            base_dirs.extend(
                [
                    self._second_rec_docs_dir,
                    self._second_rec_sheets_dir,
                    self._second_rec_hatenablog_dir,
                    self._second_rec_crafters_colony_dir,
                ]
            )
            if self._second_rec_messages_dir.exists():
                base_dirs.append(self._second_rec_messages_dir)
            if self._second_rec_x_dir.exists():
                base_dirs.append(self._second_rec_x_dir)
        else:
            base_dirs.extend(
                [
                    self._first_rec_docs_dir,
                    self._first_rec_sheets_dir,
                    self._first_rec_hatenablog_dir,
                    self._first_rec_crafters_colony_dir,
                ]
            )
            if self._first_rec_messages_dir.exists():
                base_dirs.append(self._first_rec_messages_dir)
            if self._first_rec_x_dir.exists():
                base_dirs.append(self._first_rec_x_dir)

        chunks: list[Chunk] = []
        chunks.extend(
            self._load_legacy_chunks_from_dirs(
                base_dirs,
                document_lookup=document_lookup,
            )
        )
        return chunks

    def _load_legacy_chunks_from_dirs(
        self,
        chunk_dirs: list[Path],
        *,
        document_lookup: _DocumentIdentityLookup | None = None,
    ) -> list[Chunk]:
        from kumc_agent.infra.indexing.chunks import load_chunks_from_dirs

        existing = [path for path in chunk_dirs if path.exists()]
        if not existing:
            return []
        legacy_chunks = load_chunks_from_dirs(existing)
        out: list[Chunk] = []
        for idx, legacy_chunk in enumerate(legacy_chunks):
            converted = self._legacy_chunk_to_domain_chunk(
                legacy_chunk=legacy_chunk,
                fallback_index=idx,
                document_lookup=document_lookup,
            )
            if converted is not None:
                out.append(converted)
        return out

    @staticmethod
    def _to_int(value: object, *, fallback: int) -> int:
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                return fallback
        return fallback

    def _legacy_chunk_uid(
        self,
        *,
        metadata: dict[str, object],
        text: str,
        fallback_index: int,
    ) -> str:
        source_type = str(metadata.get("source_type") or "").strip()
        source_name = str(
            metadata.get("drive_file_id")
            or metadata.get("source_file_name")
            or metadata.get("path")
            or ""
        ).strip()
        stage = str(metadata.get("chunk_stage") or "").strip()
        chunk_id = self._to_int(metadata.get("chunk_id"), fallback=fallback_index)
        return stable_hash(
            f"{source_type}|{source_name}|{stage}|{chunk_id}|{text[:256]}"
        )

    def _legacy_chunk_to_domain_chunk(
        self,
        *,
        legacy_chunk,
        fallback_index: int,
        document_lookup: _DocumentIdentityLookup | None = None,
    ) -> Chunk | None:
        text = str(getattr(legacy_chunk, "text", "") or "").strip()
        if not text:
            return None
        metadata = dict(getattr(legacy_chunk, "metadata", {}) or {})
        index = self._to_int(metadata.get("chunk_id"), fallback=fallback_index)
        source_type = str(metadata.get("source_type") or "").strip()
        source_name = str(
            metadata.get("drive_file_id")
            or metadata.get("source_file_name")
            or metadata.get("path")
            or ""
        ).strip()
        if not source_name:
            source_name = f"legacy:{source_type}:{index}"
        if document_lookup is not None:
            document_id = document_lookup.resolve(metadata)
        else:
            document_id = str(metadata.get("document_id") or "").strip()
            if not document_id:
                document_id = stable_hash(f"{source_type}:{source_name}")
        chunk_uid = self._legacy_chunk_uid(
            metadata=metadata,
            text=text,
            fallback_index=index,
        )
        metadata["document_id"] = document_id
        metadata["chunk_uid"] = chunk_uid
        metadata.setdefault("chunk_id", index)
        metadata["access_scope"] = access_scope_from_metadata(
            metadata,
            source_type=source_type,
        )
        return Chunk(
            id=chunk_uid,
            document_id=document_id,
            text=text,
            index=index,
            metadata=metadata,
        )

    def _chunk_embedding_text_for_dense(self, chunk: Chunk) -> str:
        from kumc_agent.infra.indexing.chunks import (
            Chunk as LegacyChunk,
            chunk_embedding_text,
        )

        try:
            return chunk_embedding_text(
                LegacyChunk(text=chunk.text, metadata=dict(chunk.metadata))
            )
        except Exception:
            logger.exception("Failed to build legacy embedding text. Falling back to chunk text.")
            return chunk.text

    def _index_contract_payload(
        self,
        *,
        stage_selection: tuple[str, ...] | None,
    ) -> dict[str, object]:
        # Stage selection is an operation detail, not an index compatibility
        # contract. Including it would make an otherwise unchanged partial
        # maintenance build look like a configuration migration.
        _ = stage_selection
        indexing = getattr(self._runtime, "indexing", None)
        embeddings = getattr(
            getattr(self._runtime, "providers", None),
            "embeddings",
            None,
        )
        retrieval = getattr(
            getattr(self._runtime, "features", None),
            "retrieval",
            None,
        )
        return {
            "chunking": _plain_config(getattr(indexing, "chunking", {})),
            "stages": _plain_config(getattr(indexing, "stages", {})),
            "embeddings": {
                "provider": str(
                    getattr(embeddings, "provider", "unknown") or "unknown"
                ),
                "model": str(
                    getattr(embeddings, "model", "unknown") or "unknown"
                ),
                "dimensions": int(
                    getattr(embeddings, "dimensions", 0) or 0
                ),
            },
            "sparse_index": {
                "sudachi_mode": str(
                    getattr(retrieval, "sudachi_mode", "C") or "C"
                ),
                "bm25_k1": float(
                    getattr(retrieval, "sparse_bm25_k1", 1.5)
                ),
                "bm25_b": float(
                    getattr(retrieval, "sparse_bm25_b", 0.75)
                ),
                "use_normalized_form": bool(
                    getattr(retrieval, "sparse_use_normalized_form", True)
                ),
                "remove_symbols": bool(
                    getattr(retrieval, "sparse_remove_symbols", True)
                ),
            },
            "prompts": {
                name: str(os.getenv(name) or "")
                for name in _INDEX_PROMPT_ENV_NAMES
            },
        }

    def assert_source_state_unchanged(
        self,
        *,
        expected: PreparedSourceState,
        stage_selection: tuple[str, ...] | None,
    ) -> None:
        observed = self.prepare_source_state(stage_selection=stage_selection)
        if observed.manifest.fingerprint != expected.manifest.fingerprint:
            raise RuntimeError("Raw source data changed while the index was being built")

    def compact_embedding_cache(
        self,
        active_keys: tuple[IndexEmbeddingCacheKey, ...],
    ) -> dict[str, object]:
        if self._embedding_cache is None or not self._embedding_cache_enabled():
            return {"status": "skipped", "reason": "cache_disabled"}
        return self._embedding_cache.compact(active_keys)

    def embedding_cache_compaction_enabled(self) -> bool:
        config = getattr(
            getattr(self._runtime, "indexing", None),
            "embedding_cache",
            None,
        )
        return bool(getattr(config, "compact_after_publish", False))

    def source_tombstone_retention_days(self) -> int:
        config = getattr(
            getattr(self._runtime, "indexing", None),
            "incremental",
            None,
        )
        return max(0, int(getattr(config, "tombstone_retention_days", 90)))

    def _embed_index_chunks(
        self,
        *,
        index_chunks: list[Chunk],
        full_rebuild: bool,
    ) -> _DenseEmbeddingBuildResult:
        embedding_section = getattr(
            getattr(self._runtime, "providers", None),
            "embeddings",
            None,
        )
        provider = str(
            getattr(embedding_section, "provider", "unknown") or "unknown"
        )
        model = str(getattr(embedding_section, "model", "unknown") or "unknown")
        configured_dimensions = int(
            getattr(embedding_section, "dimensions", 0) or 0
        )
        dense_texts = [
            self._chunk_embedding_text_for_dense(chunk)
            for chunk in index_chunks
        ]
        text_hashes = [stable_hash(text) for text in dense_texts]
        cache_enabled = bool(
            self._embedding_cache is not None
            and self._embedding_cache_enabled()
            and configured_dimensions > 0
        )
        if not cache_enabled:
            matrix = self._embed_texts(
                dense_texts,
                expected_rows=len(index_chunks),
                expected_dimensions=(
                    configured_dimensions if configured_dimensions > 0 else None
                ),
            )
            dimensions = (
                int(matrix.shape[1])
                if matrix.ndim == 2
                else configured_dimensions
            )
            self._write_dense_embedding_manifest(
                chunks=index_chunks,
                text_hashes=text_hashes,
                vectors=matrix,
                provider=provider,
                model=model,
                dimensions=dimensions,
            )
            return _DenseEmbeddingBuildResult(
                matrix=matrix,
                metadata={
                    "enabled": False,
                    "reason": (
                        "cache_disabled"
                        if self._embedding_cache is not None
                        else "cache_not_configured"
                    ),
                    "total_chunks": len(index_chunks),
                    "embedded_chunks": len(index_chunks),
                    "reused_chunks": 0,
                    "cache_misses": len(index_chunks),
                    "cache_invalid": 0,
                    "provider": provider,
                    "model": model,
                    "dimensions": dimensions,
                    "force_reembed": bool(full_rebuild),
                    "forced_reembed_chunks": (
                        len(index_chunks) if full_rebuild else 0
                    ),
                    "manifest_path": "index/dense_embedding_manifest.jsonl",
                },
            )

        assert self._embedding_cache is not None
        if full_rebuild:
            matrix = self._embed_texts(
                dense_texts,
                expected_rows=len(index_chunks),
                expected_dimensions=configured_dimensions,
            )
            cache_keys = tuple(
                IndexEmbeddingCacheKey(
                    provider=provider,
                    model=model,
                    dimensions=configured_dimensions,
                    chunk_id=chunk.id,
                    embedding_text_hash=text_hash,
                )
                for chunk, text_hash in zip(index_chunks, text_hashes)
            )
            replacement_records = tuple(
                IndexEmbeddingRecord(
                    provider=provider,
                    model=model,
                    dimensions=configured_dimensions,
                    chunk_id=chunk.id,
                    embedding_text_hash=text_hash,
                    vector=matrix[index],
                    chunk_metadata_hash=_stable_json_hash(chunk.metadata),
                    source_type=str(chunk.metadata.get("source_type") or ""),
                    document_id=chunk.document_id,
                )
                for index, (chunk, text_hash) in enumerate(
                    zip(index_chunks, text_hashes)
                )
            )
            self._embedding_cache.replace(
                provider=provider,
                model=model,
                dimensions=configured_dimensions,
                records=replacement_records,
            )
            self._write_dense_embedding_manifest(
                chunks=index_chunks,
                text_hashes=text_hashes,
                vectors=matrix,
                provider=provider,
                model=model,
                dimensions=configured_dimensions,
            )
            return _DenseEmbeddingBuildResult(
                matrix=matrix,
                metadata={
                    "enabled": True,
                    "total_chunks": len(index_chunks),
                    "embedded_chunks": len(index_chunks),
                    "reused_chunks": 0,
                    "cache_misses": len(index_chunks),
                    "cache_invalid": 0,
                    "force_reembed": True,
                    "forced_reembed_chunks": len(index_chunks),
                    "provider": provider,
                    "model": model,
                    "dimensions": configured_dimensions,
                    "manifest_path": "index/dense_embedding_manifest.jsonl",
                    "cache_write": "atomic_replace",
                },
                cache_keys=cache_keys,
            )

        cached = self._embedding_cache.load(
            provider=provider,
            model=model,
            dimensions=configured_dimensions,
        )
        matrix_rows: list[np.ndarray | None] = [None] * len(index_chunks)
        cache_keys: list[IndexEmbeddingCacheKey] = []
        missing_indices: list[int] = []
        cache_misses = 0
        reused_chunks = 0
        for index, (chunk, text_hash) in enumerate(zip(index_chunks, text_hashes)):
            key = IndexEmbeddingCacheKey(
                provider=provider,
                model=model,
                dimensions=configured_dimensions,
                chunk_id=chunk.id,
                embedding_text_hash=text_hash,
            )
            cache_keys.append(key)
            record = cached.records.get(key)
            if record is not None:
                matrix_rows[index] = np.asarray(record.vector, dtype=np.float32)
                reused_chunks += 1
                continue
            if record is None:
                cache_misses += 1
            missing_indices.append(index)

        records_to_save: list[IndexEmbeddingRecord] = []
        if missing_indices:
            new_vectors = self._embed_texts(
                [dense_texts[index] for index in missing_indices],
                expected_rows=len(missing_indices),
                expected_dimensions=configured_dimensions,
            )
            for row_index, chunk_index in enumerate(missing_indices):
                vector = new_vectors[row_index]
                matrix_rows[chunk_index] = vector
                chunk = index_chunks[chunk_index]
                records_to_save.append(
                    IndexEmbeddingRecord(
                        provider=provider,
                        model=model,
                        dimensions=configured_dimensions,
                        chunk_id=chunk.id,
                        embedding_text_hash=text_hashes[chunk_index],
                        vector=vector,
                        chunk_metadata_hash=_stable_json_hash(chunk.metadata),
                        source_type=str(
                            chunk.metadata.get("source_type") or ""
                        ),
                        document_id=chunk.document_id,
                    )
                )
        if records_to_save:
            self._embedding_cache.save(records_to_save)

        if matrix_rows:
            if any(row is None for row in matrix_rows):
                raise ValueError("Embedding cache left one or more matrix rows empty")
            matrix = np.vstack(
                [
                    np.asarray(row, dtype=np.float32)
                    for row in matrix_rows
                    if row is not None
                ]
            )
        else:
            matrix = np.empty((0, configured_dimensions), dtype=np.float32)
        if not bool(np.isfinite(matrix).all()):
            raise ValueError("Embedding matrix contains non-finite values")

        self._write_dense_embedding_manifest(
            chunks=index_chunks,
            text_hashes=text_hashes,
            vectors=matrix,
            provider=provider,
            model=model,
            dimensions=configured_dimensions,
        )
        return _DenseEmbeddingBuildResult(
            matrix=matrix,
            metadata={
                "enabled": True,
                "total_chunks": len(index_chunks),
                "embedded_chunks": len(missing_indices),
                "reused_chunks": reused_chunks,
                "cache_misses": cache_misses,
                "cache_invalid": cached.invalid_records,
                "force_reembed": bool(full_rebuild),
                "forced_reembed_chunks": (
                    len(missing_indices) if full_rebuild else 0
                ),
                "provider": provider,
                "model": model,
                "dimensions": configured_dimensions,
                "manifest_path": "index/dense_embedding_manifest.jsonl",
            },
            cache_keys=tuple(cache_keys),
        )

    def _embed_texts(
        self,
        texts: list[str],
        *,
        expected_rows: int,
        expected_dimensions: int | None,
    ) -> np.ndarray:
        if not texts:
            dimensions = max(0, int(expected_dimensions or 0))
            return np.empty((0, dimensions), dtype=np.float32)
        index_embed = getattr(self._embedder, "embed_documents_for_index", None)
        raw = index_embed(texts) if callable(index_embed) else self._embedder.embed_documents(texts)
        matrix = np.asarray(raw, dtype=np.float32)
        if matrix.ndim == 1 and expected_rows == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2:
            raise ValueError("Embedding result must be two-dimensional")
        if int(matrix.shape[0]) != int(expected_rows):
            raise ValueError("Embedding row count mismatch")
        if expected_dimensions and int(matrix.shape[1]) != int(expected_dimensions):
            raise ValueError("Embedding dimension mismatch")
        if not bool(np.isfinite(matrix).all()):
            raise ValueError("Embedding result contains non-finite values")
        return matrix

    def _write_dense_embedding_manifest(
        self,
        *,
        chunks: list[Chunk],
        text_hashes: list[str],
        vectors: np.ndarray,
        provider: str,
        model: str,
        dimensions: int,
    ) -> Path:
        path = self._active_index_dir / "dense_embedding_manifest.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as writer:
            for row_index, (chunk, text_hash) in enumerate(
                zip(chunks, text_hashes)
            ):
                writer.write(
                    json.dumps(
                        {
                            "chunk_id": chunk.id,
                            "embedding_text_hash": text_hash,
                            "provider": provider,
                            "model": model,
                            "dimensions": int(dimensions),
                            "chunk_metadata_hash": _stable_json_hash(
                                chunk.metadata
                            ),
                            "source_type": str(
                                chunk.metadata.get("source_type") or ""
                            ),
                            "document_id": chunk.document_id,
                            "vector_sha256": embedding_vector_sha256(
                                vectors[row_index]
                            ),
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
        return path

    def _embedding_cache_enabled(self) -> bool:
        config = getattr(
            getattr(self._runtime, "indexing", None),
            "embedding_cache",
            None,
        )
        return bool(getattr(config, "enabled", False))

    def _build_keyword_inverted_indexes(self, *, legacy_cfg) -> None:
        try:
            from langchain_core.documents import Document as LangDocument
            from kumc_agent.infra.indexing.chunks import load_chunks_from_dirs
            from kumc_agent.infra.indexing.keyword_inverted_index import (
                KEYWORD_CORPUS_SECOND_REC_SPARSE,
                KEYWORD_CORPUS_SPARSE,
                KEYWORD_CORPUS_SPARSE_SECOND_REC,
                build_and_save_keyword_index,
                tokenize_sparse_doc,
            )
            from kumc_agent.infra.indexing.sparse_sources import (
                second_rec_chunk_dirs,
                sparse_chunk_dirs,
                sparse_second_rec_chunk_dirs,
            )
            from kumc_agent.infra.indexing.sparse_normalizer import (
                SparseNormalizer,
                SparseNormalizerConfig,
            )
        except Exception:
            logger.exception(
                "Legacy keyword inverted index dependencies are unavailable. "
                "Falling back to a dependency-free keyword index."
            )
            from kumc_agent.infra.indexing.sparse_sources import (
                second_rec_chunk_dirs,
                sparse_chunk_dirs,
                sparse_second_rec_chunk_dirs,
            )

            self._build_keyword_indexes_payload(
                sparse_chunks=self._load_legacy_chunks_from_dirs(
                    sparse_chunk_dirs(legacy_cfg)
                ),
                sparse_second_chunks=self._load_legacy_chunks_from_dirs(
                    sparse_second_rec_chunk_dirs(legacy_cfg)
                ),
                second_chunks=self._load_legacy_chunks_from_dirs(
                    second_rec_chunk_dirs(legacy_cfg)
                ),
                k1=float(legacy_cfg.sparse_bm25_k1),
                b=float(legacy_cfg.sparse_bm25_b),
            )
            return

        normalizer = SparseNormalizer(
            config=SparseNormalizerConfig(
                sudachi_mode=legacy_cfg.sudachi_mode,
                use_normalized_form=legacy_cfg.sparse_use_normalized_form,
                remove_symbols=legacy_cfg.sparse_remove_symbols,
                remove_stopwords=False,
            )
        )

        def _tokenize(doc: LangDocument) -> list[str]:
            return tokenize_sparse_doc(
                doc,
                sparse_stage="second_recursive_sparse",
                sudachi_tokenize=normalizer.normalize_tokens,
            )

        def _docs_for_dirs(chunk_dirs: list[Path]) -> list[LangDocument]:
            existing = [value for value in chunk_dirs if value.exists()]
            if not existing:
                return []
            chunks = load_chunks_from_dirs(existing)
            docs: list[LangDocument] = []
            for idx, chunk in enumerate(chunks):
                text = str(chunk.text or "").strip()
                if not text:
                    continue
                metadata = dict(chunk.metadata or {})
                metadata["chunk_uid"] = self._legacy_chunk_uid(
                    metadata=metadata,
                    text=text,
                    fallback_index=idx,
                )
                docs.append(LangDocument(page_content=text, metadata=metadata))
            return docs

        corpus_to_dirs = (
            (KEYWORD_CORPUS_SPARSE, sparse_chunk_dirs(legacy_cfg)),
            (KEYWORD_CORPUS_SPARSE_SECOND_REC, sparse_second_rec_chunk_dirs(legacy_cfg)),
            (KEYWORD_CORPUS_SECOND_REC_SPARSE, second_rec_chunk_dirs(legacy_cfg)),
        )
        for corpus_name, chunk_dirs in corpus_to_dirs:
            docs = _docs_for_dirs(chunk_dirs)
            build_and_save_keyword_index(
                index_dir=legacy_cfg.index_dir,
                corpus_name=corpus_name,
                docs=docs,
                tokenize_doc=_tokenize,
                k1=legacy_cfg.sparse_bm25_k1,
                b=legacy_cfg.sparse_bm25_b,
            )

    def _build_material_catalog_legacy(self, *, legacy_cfg) -> None:
        try:
            from kumc_agent.infra.indexing.material_catalog import (
                build_and_save_material_catalog,
            )

            build_and_save_material_catalog(legacy_cfg)
        except Exception:
            logger.exception(
                "Legacy material catalog build failed. Falling back to basic catalog."
            )
            self._build_material_catalog(documents=self._parse_documents_from_raw())

    def _load_or_build_first_chunks(
        self,
        *,
        documents: list[Document],
        chunk_size: int,
        chunk_overlap: int,
        should_update: bool,
        force: bool,
        selected: set[str],
        allow_cancel: bool,
        cancel_event: threading.Event | None,
    ) -> list[Chunk]:
        stage_name = "first_recursive"
        if not force and not should_update and self._stage_exists(self._first_rec_dir):
            return self._load_stage_chunks(self._first_rec_dir)
        if selected and stage_name not in selected and self._stage_exists(self._first_rec_dir):
            return self._load_stage_chunks(self._first_rec_dir)
        chunks: list[Chunk] = []
        for doc in documents:
            self._check_cancel(allow_cancel=allow_cancel, cancel_event=cancel_event)
            pieces = self._split_text(
                doc.text,
                chunk_size=max(1, chunk_size),
                chunk_overlap=max(0, chunk_overlap),
            )
            for idx, piece in enumerate(pieces):
                text = piece.strip()
                if not text:
                    continue
                chunk_id = stable_hash(f"{doc.id}:first:{idx}:{text[:64]}")
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        document_id=doc.id,
                        text=text,
                        index=idx,
                        metadata={
                            "source_type": doc.source_type,
                            "source_name": doc.source_name,
                            "source_uri": doc.source_uri,
                            "source_file_name": doc.source_name,
                            "chunk_stage": "first_recursive",
                            "chunk_id": idx,
                            "updated_at": (
                                doc.updated_at.astimezone(timezone.utc).isoformat()
                                if doc.updated_at is not None
                                else ""
                            ),
                            **doc.metadata,
                        },
                    )
                )
        self._write_stage_chunks(self._first_rec_dir, chunks)
        return chunks

    def _load_or_build_second_chunks(
        self,
        *,
        first_chunks: list[Chunk],
        chunk_size: int,
        chunk_overlap: int,
        enabled: bool,
        should_update: bool,
        force: bool,
        selected: set[str],
        allow_cancel: bool,
        cancel_event: threading.Event | None,
    ) -> list[Chunk]:
        if not enabled:
            return []
        stage_name = "second_recursive"
        if not force and not should_update and self._stage_exists(self._second_rec_dir):
            return self._load_stage_chunks(self._second_rec_dir)
        if selected and stage_name not in selected and self._stage_exists(self._second_rec_dir):
            return self._load_stage_chunks(self._second_rec_dir)
        chunks: list[Chunk] = []
        out_index = 0
        for parent in first_chunks:
            self._check_cancel(allow_cancel=allow_cancel, cancel_event=cancel_event)
            pieces = self._split_text(
                parent.text,
                chunk_size=max(1, chunk_size),
                chunk_overlap=max(0, chunk_overlap),
            )
            if len(pieces) == 1 and pieces[0].strip() == parent.text.strip():
                skip_parent_context = True
            else:
                skip_parent_context = False
            for piece in pieces:
                text = piece.strip()
                if not text:
                    continue
                metadata = dict(parent.metadata)
                metadata["chunk_stage"] = "second_recursive"
                metadata["parent_chunk_id"] = parent.metadata.get("chunk_id", parent.index)
                if skip_parent_context:
                    metadata["skip_parent_context"] = True
                metadata["chunk_id"] = out_index
                chunks.append(
                    Chunk(
                        id=stable_hash(f"{parent.id}:second:{out_index}:{text[:64]}"),
                        document_id=parent.document_id,
                        text=text,
                        index=out_index,
                        metadata=metadata,
                    )
                )
                out_index += 1
        self._write_stage_chunks(self._second_rec_dir, chunks)
        return chunks

    def _load_or_build_sparse_second_chunks(
        self,
        *,
        second_chunks: list[Chunk],
        enabled: bool,
        should_update: bool,
        force: bool,
        selected: set[str],
    ) -> list[Chunk]:
        if not enabled or not second_chunks:
            return []
        stage_name = "sparse_second_recursive"
        if not force and not should_update and self._stage_exists(self._sparse_second_rec_dir):
            return self._load_stage_chunks(self._sparse_second_rec_dir)
        if selected and stage_name not in selected and self._stage_exists(self._sparse_second_rec_dir):
            return self._load_stage_chunks(self._sparse_second_rec_dir)

        chunks: list[Chunk] = []
        for idx, chunk in enumerate(second_chunks):
            tokens = [token for token in (chunk.text or "").lower().split() if token]
            if not tokens:
                continue
            metadata = dict(chunk.metadata)
            metadata["chunk_stage"] = "second_recursive_sparse"
            metadata["chunk_id"] = idx
            text = " ".join(tokens)
            chunks.append(
                Chunk(
                    id=stable_hash(f"{chunk.id}:sparse:{idx}:{text[:64]}"),
                    document_id=chunk.document_id,
                    text=text,
                    index=idx,
                    metadata=metadata,
                )
            )
        self._write_stage_chunks(self._sparse_second_rec_dir, chunks)
        return chunks

    def _load_or_build_summary_chunks(
        self,
        *,
        first_chunks: list[Chunk],
        enabled: bool,
        target_characters: int,
        should_update: bool,
        force: bool,
        selected: set[str],
    ) -> list[Chunk]:
        if not enabled:
            return []
        stage_name = "summary"
        if not force and not should_update and self._stage_exists(self._summary_dir):
            return self._load_stage_chunks(self._summary_dir)
        if selected and stage_name not in selected and self._stage_exists(self._summary_dir):
            return self._load_stage_chunks(self._summary_dir)

        limit = max(32, target_characters)
        batch_size = max(1, int(self._runtime.indexing.chunking.summary_batch_size))
        total_batches = (len(first_chunks) + batch_size - 1) // batch_size
        if total_batches > 1:
            logger.info(
                "Generating summary chunks in %d batches (batch_size=%d).",
                total_batches,
                batch_size,
            )
        summaries = [""] * len(first_chunks)
        for batch_start in range(0, len(first_chunks), batch_size):
            batch = first_chunks[batch_start : batch_start + batch_size]
            max_workers = max(1, min(len(batch), batch_size))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures: dict[Future[str], tuple[int, Chunk]] = {}
                for offset, source_chunk in enumerate(batch):
                    idx = batch_start + offset
                    futures[
                        executor.submit(
                            self._build_summary_text,
                            text=source_chunk.text or "",
                            target_characters=limit,
                        )
                    ] = (idx, source_chunk)
                for future in as_completed(futures):
                    idx, source_chunk = futures[future]
                    fallback = (source_chunk.text or "").strip()[:limit]
                    try:
                        summary_text = (future.result() or "").strip()
                    except Exception:
                        logger.exception(
                            "Summary chunk worker failed. Fallback to truncation."
                        )
                        summary_text = fallback
                    summaries[idx] = summary_text or fallback

        chunks: list[Chunk] = []
        for idx, chunk in enumerate(first_chunks):
            summary = summaries[idx]
            if not summary:
                continue
            metadata = dict(chunk.metadata)
            metadata["chunk_stage"] = "summary"
            metadata["parent_chunk_id"] = chunk.metadata.get("chunk_id", chunk.index)
            metadata["chunk_id"] = idx
            chunks.append(
                Chunk(
                    id=stable_hash(f"{chunk.id}:summary:{idx}:{summary[:64]}"),
                    document_id=chunk.document_id,
                    text=summary,
                    index=idx,
                    metadata=metadata,
                )
            )
        self._write_stage_chunks(self._summary_dir, chunks)
        return chunks

    def _build_summary_text(
        self,
        *,
        text: str,
        target_characters: int,
    ) -> str:
        source_text = (text or "").strip()
        if not source_text:
            return ""
        fallback = source_text[:target_characters]
        llm_provider = (
            self._runtime.indexing.chunking.summary_llm_provider or ""
        ).strip().lower()
        if llm_provider in {"", "none", "off", "disabled", "false", "0"}:
            return fallback
        if self._summary_llm is None:
            return fallback
        user_prompt = (
            f"次の本文を{target_characters}文字以内で要約してください。"
            "\n箇条書きにせず、重要な固有名詞・数値・日付は残してください。"
            f"\n\n本文:\n{source_text}"
        )
        try:
            summary = self._summary_llm.generate(
                system_prompt=(
                    "You summarize Japanese documents concisely and faithfully."
                ),
                user_prompt=user_prompt,
                temperature=self._runtime.indexing.chunking.summary_temperature,
                max_output_tokens=(
                    self._runtime.indexing.chunking.summary_max_output_tokens
                ),
            )
        except Exception:
            logger.exception(
                "Summary chunk generation failed. Fallback to truncation."
            )
            return fallback
        normalized = (summary or "").strip()
        if not normalized or self._is_llm_error_text(normalized):
            return fallback
        return normalized[:target_characters]

    @staticmethod
    def _is_llm_error_text(text: str) -> bool:
        return (
            "ローカルフォールバック回答" in text
            or text.endswith("回答生成に失敗しました。")
        )

    def _build_keyword_indexes_payload(
        self,
        *,
        sparse_chunks: list[Chunk],
        sparse_second_chunks: list[Chunk] | None = None,
        second_chunks: list[Chunk],
        k1: float | None = None,
        b: float | None = None,
    ) -> None:
        retrieval = getattr(
            getattr(self._runtime, "features", None),
            "retrieval",
            None,
        )
        resolved_k1 = float(
            k1
            if k1 is not None
            else getattr(retrieval, "sparse_bm25_k1", 1.5)
        )
        resolved_b = float(
            b
            if b is not None
            else getattr(retrieval, "sparse_bm25_b", 0.75)
        )
        self._write_keyword_corpus(
            corpus_name=KEYWORD_CORPUS_SPARSE,
            chunks=sparse_chunks,
            k1=resolved_k1,
            b=resolved_b,
        )
        self._write_keyword_corpus(
            corpus_name=KEYWORD_CORPUS_SPARSE_SECOND_REC,
            chunks=(
                sparse_second_chunks
                if sparse_second_chunks is not None
                else sparse_chunks
            ),
            k1=resolved_k1,
            b=resolved_b,
        )
        self._write_keyword_corpus(
            corpus_name=KEYWORD_CORPUS_SECOND_REC_SPARSE,
            chunks=second_chunks,
            k1=resolved_k1,
            b=resolved_b,
        )

    def _write_keyword_corpus(
        self,
        *,
        corpus_name: str,
        chunks: list[Chunk],
        k1: float,
        b: float,
    ) -> None:
        keyword_dir = self._active_index_dir / "keyword"
        keyword_dir.mkdir(parents=True, exist_ok=True)

        tokenize = getattr(self._bm25_index, "_tokenize", None)

        def _tokenize_keyword_doc(
            text: str,
            metadata: dict[str, object],
        ) -> list[str]:
            if str(metadata.get("chunk_stage") or "") == "second_recursive_sparse":
                return [token for token in text.split() if token]
            if callable(tokenize):
                return [
                    str(token).strip()
                    for token in tokenize(text)
                    if str(token).strip()
                ]
            return default_keyword_tokenize(text, metadata)

        payload = build_keyword_index_payload(
            docs=[
                {"page_content": chunk.text, "metadata": chunk.metadata}
                for chunk in chunks
            ],
            k1=k1,
            b=b,
            tokenize_doc=_tokenize_keyword_doc,
            corpus_name=corpus_name,
        )
        path = keyword_dir / f"{corpus_name}.json"
        path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    def _build_material_catalog(self, *, documents: list[Document]) -> None:
        materials: list[dict[str, object]] = []
        for doc in documents:
            source_key = str(doc.source_name or "").strip()
            if not source_key:
                continue
            canonical = Path(source_key).stem or source_key
            aliases = [canonical, source_key]
            materials.append(
                {
                    "material_id": f"{doc.source_type}:{source_key}",
                    "source_type": doc.source_type,
                    "source_key": source_key,
                    "canonical_name": canonical,
                    "aliases": aliases,
                    "raw_path": source_key,
                }
            )
        catalog = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "materials": materials,
        }
        path = self._active_index_dir / "material_catalog.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")

    def _parse_documents_from_raw(self) -> list[Document]:
        if not self._raw_dir.exists():
            return []

        raw_messages_dir = self._current_raw_messages_dir()
        source_specs: tuple[tuple[Path, set[str], str], ...] = (
            (self._raw_docs_dir, {".md"}, "docs"),
            (self._raw_sheets_dir, {".csv"}, "sheets"),
            (raw_messages_dir, {".jsonl"}, "messages"),
            (self._raw_x_dir, {".jsonl"}, "x_posts"),
            (self._raw_hatenablog_dir, {".md"}, "hatenablog"),
            (self._raw_crafters_colony_dir, {".md"}, "crafters_colony"),
        )

        documents: list[Document] = []
        for root_dir, extensions, default_source_type in source_specs:
            if not root_dir.exists():
                continue
            for path in sorted(root_dir.rglob("*"), key=lambda value: str(value)):
                if not path.is_file():
                    continue
                if path.name.endswith((".meta.json", ".mtime.json", ".state.json")):
                    continue
                if path.suffix.lower() not in extensions:
                    continue
                text, extracted_meta, updated_at = self._read_raw_document(path)
                if not text.strip():
                    continue
                if default_source_type == "messages":
                    source_name = "messages/" + str(path.relative_to(root_dir)).replace(
                        "\\", "/"
                    )
                else:
                    source_name = str(path.relative_to(self._raw_dir)).replace(
                        "\\", "/"
                    )
                source_type = str(extracted_meta.get("source_type") or "").strip().lower()
                if not source_type:
                    source_type = default_source_type
                doc_id = stable_hash(f"{source_type}:{source_name}")
                metadata = {"path": source_name, **extracted_meta}
                metadata["access_scope"] = access_scope_from_metadata(
                    metadata,
                    source_type=source_type,
                )
                if "source_date" not in metadata:
                    inferred_source_date = self._derive_source_date(metadata)
                    if inferred_source_date:
                        metadata["source_date"] = inferred_source_date
                documents.append(
                    Document(
                        id=doc_id,
                        text=text,
                        source_type=source_type,
                        source_name=source_name,
                        source_uri="",
                        updated_at=updated_at,
                        metadata=metadata,
                    )
                )
        from kumc_agent.infra.loaders.discord_state_store import read_state_documents
        documents.extend(read_state_documents(raw_messages_dir))
        return documents

    @staticmethod
    def _read_raw_document(path: Path) -> tuple[str, dict[str, object], datetime | None]:
        sidecar_metadata = IndexingService._read_sidecar_metadata(path)
        file_updated_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)

        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            texts: list[str] = []
            index_input_records: list[dict[str, object]] = []
            latest_line_metadata: dict[str, object] = {}
            latest_line_updated_at: datetime | None = None
            with path.open("r", encoding="utf-8") as fr:
                for line_number, line in enumerate(fr, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Raw JSONL contains invalid JSON: {path}:{line_number}"
                        ) from exc
                    if not isinstance(payload, dict):
                        raise ValueError(
                            "Raw JSONL row must be an object: "
                            f"{path}:{line_number}"
                        )
                    raw_text = payload.get("text")
                    if not isinstance(raw_text, str):
                        raise ValueError(
                            "Raw JSONL text must be a string: "
                            f"{path}:{line_number}"
                        )
                    text = raw_text.strip()
                    if not text:
                        raise ValueError(
                            "Raw JSONL text cannot be blank: "
                            f"{path}:{line_number}"
                        )
                    texts.append(text)
                    raw_metadata = payload.get("metadata")
                    if isinstance(raw_metadata, dict):
                        metadata = {
                            str(key): value
                            for key, value in raw_metadata.items()
                        }
                    else:
                        raise ValueError(
                            "Raw JSONL metadata must be an object: "
                            f"{path}:{line_number}"
                        )
                    index_input_records.append(
                        {
                            "text": text,
                            "metadata": normalize_index_content_metadata(metadata),
                        }
                    )
                    if not metadata:
                        continue
                    candidate_updated_at = IndexingService._extract_updated_at(metadata)
                    if latest_line_updated_at is None:
                        latest_line_metadata = metadata
                        latest_line_updated_at = candidate_updated_at
                        continue
                    if (
                        candidate_updated_at is not None
                        and (
                            latest_line_updated_at is None
                            or candidate_updated_at >= latest_line_updated_at
                        )
                    ):
                        latest_line_metadata = metadata
                        latest_line_updated_at = candidate_updated_at

            merged_metadata = {
                **sidecar_metadata,
                **latest_line_metadata,
                "file_mtime": file_updated_at.isoformat(),
            }
            merged_metadata["index_input_hash"] = _stable_json_hash(
                index_input_records
            )
            merged_metadata["index_revision"] = merged_metadata[
                "index_input_hash"
            ]
            updated_at = latest_line_updated_at or IndexingService._extract_updated_at(merged_metadata) or file_updated_at
            merged_metadata["updated_at"] = updated_at.isoformat()
            return "\n".join(texts), merged_metadata, updated_at

        text = path.read_text(encoding="utf-8")
        merged_metadata = {
            **sidecar_metadata,
            "file_mtime": file_updated_at.isoformat(),
        }
        updated_at = IndexingService._extract_updated_at(merged_metadata) or file_updated_at
        merged_metadata["updated_at"] = updated_at.isoformat()
        return text, merged_metadata, updated_at

    @staticmethod
    def _read_sidecar_metadata(path: Path) -> dict[str, object]:
        sidecar = path.with_suffix(path.suffix + ".meta.json")
        if not sidecar.exists():
            return {}
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Raw metadata sidecar is invalid: {sidecar}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"Raw metadata sidecar must be an object: {sidecar}")
        return {
            str(key): value
            for key, value in payload.items()
        }

    @staticmethod
    def _extract_updated_at(metadata: dict[str, object]) -> datetime | None:
        for key in (
            "updated_at",
            "message_timestamp",
            "drive_modified_time",
            "hatenablog_updated_at",
            "hatenablog_created_at",
            "crafters_colony_published_at",
            "created_at",
            "source_date",
            "first_message_date",
        ):
            value = str(metadata.get(key) or "").strip()
            if not value:
                continue
            parsed = IndexingService._parse_datetime(value)
            if parsed is not None:
                return parsed
        return None

    @staticmethod
    def _derive_source_date(metadata: dict[str, object]) -> str | None:
        updated_at = IndexingService._extract_updated_at(metadata)
        if updated_at is None:
            return None
        return updated_at.astimezone(timezone.utc).strftime("%Y/%m/%d")

    @staticmethod
    def _parse_datetime(value: str) -> datetime | None:
        raw = (value or "").strip()
        if not raw or raw == "不明":
            return None
        iso_value = raw.replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(iso_value)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        except ValueError:
            pass
        for fmt in ("%Y/%m/%d", "%Y-%m-%d", "%Y%m%d"):
            try:
                parsed = datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
                return parsed
            except ValueError:
                continue
        return None

    @staticmethod
    def _clear_dir_contents(target: Path) -> None:
        if not target.exists():
            return
        for path in target.rglob("*"):
            if path.is_file():
                path.unlink()
        for path in sorted((p for p in target.rglob("*") if p.is_dir()), reverse=True):
            try:
                path.rmdir()
            except OSError:
                continue

    @staticmethod
    def _stage_exists(stage_dir: Path) -> bool:
        return stage_dir.exists() and any(stage_dir.rglob("*.jsonl"))

    @staticmethod
    def _write_stage_chunks(stage_dir: Path, chunks: list[Chunk]) -> None:
        stage_dir.mkdir(parents=True, exist_ok=True)
        by_source: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in chunks:
            source_type = str(chunk.metadata.get("source_type") or "misc").strip().lower()
            if not source_type:
                source_type = "misc"
            by_source[source_type].append(chunk)
        for source_type, grouped in by_source.items():
            out_path = stage_dir / f"{source_type}.jsonl"
            with out_path.open("w", encoding="utf-8") as fw:
                for chunk in grouped:
                    fw.write(
                        json.dumps(
                            {
                                "id": chunk.id,
                                "document_id": chunk.document_id,
                                "text": chunk.text,
                                "index": chunk.index,
                                "metadata": chunk.metadata,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

    @staticmethod
    def _load_stage_chunks(stage_dir: Path) -> list[Chunk]:
        chunks: list[Chunk] = []
        if not stage_dir.exists():
            return chunks
        for path in sorted(stage_dir.rglob("*.jsonl")):
            with path.open("r", encoding="utf-8") as fr:
                for line in fr:
                    line = line.strip()
                    if not line:
                        continue
                    payload = json.loads(line)
                    chunks.append(
                        Chunk(
                            id=str(payload["id"]),
                            document_id=str(payload["document_id"]),
                            text=str(payload["text"]),
                            index=int(payload["index"]),
                            metadata=dict(payload.get("metadata", {})),
                        )
                    )
        return chunks

    @staticmethod
    def _check_cancel(
        *,
        allow_cancel: bool,
        cancel_event: threading.Event | None,
    ) -> None:
        if not allow_cancel:
            return
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Index build cancelled.")

    @staticmethod
    def _split_text(text: str, *, chunk_size: int, chunk_overlap: int) -> list[str]:
        value = (text or "").strip()
        if not value:
            return []
        if len(value) <= chunk_size:
            return [value]
        out: list[str] = []
        start = 0
        overlap = max(0, min(chunk_overlap, chunk_size - 1))
        while start < len(value):
            end = min(len(value), start + chunk_size)
            piece = value[start:end].strip()
            if piece:
                out.append(piece)
            if end >= len(value):
                break
            start = max(start + 1, end - overlap)
        return out


def _plain_config(value: object) -> object:
    """Convert runtime config values into a stable JSON-compatible payload."""

    if is_dataclass(value) and not isinstance(value, type):
        return _plain_config(asdict(value))
    if isinstance(value, dict):
        return {
            str(key): _plain_config(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_plain_config(item) for item in value]
    if isinstance(value, set):
        return sorted((_plain_config(item) for item in value), key=str)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dict__"):
        return _plain_config(
            {
                key: item
                for key, item in vars(value).items()
                if not str(key).startswith("_")
            }
        )
    return value
