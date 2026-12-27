from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import sys
import threading

import numpy as np

from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.features.indexing.paths import IndexSnapshot, IndexSnapshotResolver
from kumc_agent.utils.hashing import cosine_similarity_matrix

logger = logging.getLogger(__name__)

FileSignature = tuple[str, int, int]


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class FaissLikeIndex:
    def __init__(
        self,
        *,
        index_dir: Path,
        snapshot_resolver: IndexSnapshotResolver | None = None,
    ) -> None:
        self._index_dir = index_dir
        self._snapshot_resolver = snapshot_resolver or IndexSnapshotResolver(
            index_root=index_dir
        )
        self._faiss_path = self._index_dir / "dense_vectors.faiss"
        self._vectors_path = self._index_dir / "dense_vectors.npy"
        self._chunks_path = self._index_dir / "dense_chunks.jsonl"
        self._cached_index = None
        self._cached_index_signature: FileSignature | None = None
        self._cached_vectors: np.ndarray | None = None
        self._cached_vectors_signature: FileSignature | None = None
        self._cached_chunks: list[Chunk] | None = None
        self._cached_chunks_signature: FileSignature | None = None
        self._cached_chunk_positions: dict[str, int] | None = None
        self._cached_chunk_positions_signature: FileSignature | None = None
        self._cache_lock = threading.RLock()
        self._faiss_disabled_logged = False
        self._index_dir.mkdir(parents=True, exist_ok=True)

    @property
    def snapshot_resolver(self) -> IndexSnapshotResolver:
        return self._snapshot_resolver

    def invalidate_cache(self) -> None:
        with self._cache_lock:
            self._cached_index = None
            self._cached_index_signature = None
            self._cached_vectors = None
            self._cached_vectors_signature = None
            self._cached_chunks = None
            self._cached_chunks_signature = None
            self._cached_chunk_positions = None
            self._cached_chunk_positions_signature = None

    def build(self, *, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != int(embeddings.shape[0]):
            raise ValueError("Chunk count and embedding row count mismatch")
        matrix = embeddings.astype(np.float32)
        if matrix.ndim != 2:
            raise ValueError("embeddings must be 2-dimensional")
        np.save(self._vectors_path, matrix)
        with self._cache_lock:
            self._cached_vectors = matrix
            self._cached_vectors_signature = self._file_signature(self._vectors_path)

        if self._is_faiss_runtime_disabled():
            self._faiss_path.unlink(missing_ok=True)
            with self._cache_lock:
                self._cached_index = None
                self._cached_index_signature = None
        else:
            try:
                import faiss

                normalized = matrix.copy()
                if normalized.shape[0] > 0:
                    faiss.normalize_L2(normalized)
                index = faiss.IndexFlatIP(int(normalized.shape[1]))
                index.add(normalized)
                faiss.write_index(index, str(self._faiss_path))
                with self._cache_lock:
                    self._cached_index = index
                    self._cached_index_signature = self._file_signature(self._faiss_path)
            except Exception:
                self._faiss_path.unlink(missing_ok=True)
                logger.exception(
                    "FAISS index build failed. Falling back to NumPy-based dense search."
                )
                with self._cache_lock:
                    self._cached_index = None
                    self._cached_index_signature = None

        with self._chunks_path.open("w", encoding="utf-8") as fw:
            for chunk in chunks:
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
        with self._cache_lock:
            self._cached_chunks = list(chunks)
            self._cached_chunks_signature = self._file_signature(self._chunks_path)
            self._cached_chunk_positions = {
                str(chunk.id): index for index, chunk in enumerate(chunks)
            }
            self._cached_chunk_positions_signature = self._cached_chunks_signature

    def vectors_by_chunk_id(
        self,
        chunk_ids: Sequence[str],
        *,
        snapshot: IndexSnapshot | None = None,
    ) -> dict[str, np.ndarray]:
        """Return indexed vectors for chunk IDs from one pinned snapshot."""

        requested_ids = tuple(dict.fromkeys(str(chunk_id) for chunk_id in chunk_ids))
        if not requested_ids:
            return {}

        active = snapshot or self._snapshot_resolver.pin()
        chunks = self._load_chunks(active)
        matrix = self._load_vectors(active)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            logger.warning(
                "Dense vector lookup skipped because chunk/vector counts do not match."
            )
            return {}

        positions = self._load_chunk_positions(active, chunks=chunks)
        vectors: dict[str, np.ndarray] = {}
        for chunk_id in requested_ids:
            position = positions.get(chunk_id)
            if position is None or position < 0 or position >= matrix.shape[0]:
                continue
            vector = np.asarray(matrix[position], dtype=np.float32)
            if vector.ndim != 1 or not bool(np.isfinite(vector).all()):
                continue
            vectors[chunk_id] = vector
        return vectors

    def search(
        self,
        *,
        query_vector: np.ndarray,
        top_k: int,
        chunk_filter: Callable[[Chunk], bool] | None = None,
        snapshot: IndexSnapshot | None = None,
    ) -> list[SearchResult]:
        active = snapshot or self._snapshot_resolver.pin()
        chunks = self._load_chunks(active)
        limit = max(0, int(top_k))
        if not chunks or limit <= 0:
            return []

        dense_query = query_vector.astype(np.float32)
        results = self._search_faiss(
            query_vector=dense_query,
            top_k=limit,
            chunks=chunks,
            chunk_filter=chunk_filter,
            snapshot=active,
        )
        if results is not None:
            return results

        matrix = self._load_vectors(active)
        if matrix.size == 0:
            return []
        scores = cosine_similarity_matrix(dense_query, matrix)
        order = np.argsort(-scores)
        out: list[SearchResult] = []
        for raw_index in order:
            index = int(raw_index)
            if index < 0 or index >= len(chunks):
                continue
            chunk = chunks[index]
            if chunk_filter is not None and not chunk_filter(chunk):
                continue
            out.append(SearchResult(chunk=chunk, score=float(scores[index])))
            if len(out) >= limit:
                break
        return out

    def _search_faiss(
        self,
        *,
        query_vector: np.ndarray,
        top_k: int,
        chunks: list[Chunk],
        chunk_filter: Callable[[Chunk], bool] | None,
        snapshot: IndexSnapshot,
    ) -> list[SearchResult] | None:
        if top_k <= 0:
            return []
        if self._is_faiss_runtime_disabled():
            return None
        faiss_path = snapshot.index_dir / "dense_vectors.faiss"
        if not faiss_path.exists():
            return None
        try:
            import faiss
        except Exception:
            return None

        try:
            index = self._load_faiss_index(snapshot)
            if index is None:
                return None
            query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
            faiss.normalize_L2(query)
            search_k = len(chunks) if chunk_filter is not None else top_k
            scores, indices = index.search(query, search_k)
            out: list[SearchResult] = []
            if scores.shape[0] == 0 or indices.shape[0] == 0:
                return out
            for score, idx in zip(scores[0], indices[0]):
                pos = int(idx)
                if pos < 0 or pos >= len(chunks):
                    continue
                chunk = chunks[pos]
                if chunk_filter is not None and not chunk_filter(chunk):
                    continue
                out.append(SearchResult(chunk=chunk, score=float(score)))
                if len(out) >= top_k:
                    break
            return out
        except Exception:
            logger.exception(
                "FAISS search failed. Falling back to NumPy-based dense search."
            )
            return None

    def _load_faiss_index(self, snapshot: IndexSnapshot):
        if self._is_faiss_runtime_disabled():
            return None
        try:
            import faiss
        except Exception:
            return None
        faiss_path = snapshot.index_dir / "dense_vectors.faiss"
        if not faiss_path.exists():
            with self._cache_lock:
                self._cached_index = None
                self._cached_index_signature = None
            return None
        current_signature = self._file_signature(faiss_path)
        with self._cache_lock:
            cached_index = self._cached_index
            cached_signature = self._cached_index_signature
        if (
            cached_index is not None
            and cached_signature is not None
            and cached_signature == current_signature
        ):
            return cached_index
        index = faiss.read_index(str(faiss_path))
        with self._cache_lock:
            self._cached_index = index
            self._cached_index_signature = current_signature
        return index

    def _load_chunks(self, snapshot: IndexSnapshot) -> list[Chunk]:
        chunks_path = snapshot.index_dir / "dense_chunks.jsonl"
        if not chunks_path.exists():
            with self._cache_lock:
                self._cached_chunks = None
                self._cached_chunks_signature = None
                self._cached_chunk_positions = None
                self._cached_chunk_positions_signature = None
            return []
        current_signature = self._file_signature(chunks_path)
        with self._cache_lock:
            cached_chunks = self._cached_chunks
            cached_signature = self._cached_chunks_signature
        if (
            cached_chunks is not None
            and cached_signature is not None
            and cached_signature == current_signature
        ):
            return cached_chunks
        out: list[Chunk] = []
        with chunks_path.open("r", encoding="utf-8") as fr:
            for line in fr:
                payload = json.loads(line)
                out.append(
                    Chunk(
                        id=str(payload["id"]),
                        document_id=str(payload["document_id"]),
                        text=str(payload["text"]),
                        index=int(payload["index"]),
                        metadata=dict(payload.get("metadata", {})),
                    )
                )
        with self._cache_lock:
            self._cached_chunks = out
            self._cached_chunks_signature = current_signature
            self._cached_chunk_positions = None
            self._cached_chunk_positions_signature = None
        return out

    def _load_chunk_positions(
        self,
        snapshot: IndexSnapshot,
        *,
        chunks: Sequence[Chunk],
    ) -> dict[str, int]:
        chunks_path = snapshot.index_dir / "dense_chunks.jsonl"
        current_signature = self._file_signature(chunks_path)
        with self._cache_lock:
            cached_positions = self._cached_chunk_positions
            cached_signature = self._cached_chunk_positions_signature
        if (
            cached_positions is not None
            and cached_signature is not None
            and cached_signature == current_signature
        ):
            return cached_positions

        positions = {str(chunk.id): index for index, chunk in enumerate(chunks)}
        with self._cache_lock:
            self._cached_chunk_positions = positions
            self._cached_chunk_positions_signature = current_signature
        return positions

    def _load_vectors(self, snapshot: IndexSnapshot) -> np.ndarray:
        vectors_path = snapshot.index_dir / "dense_vectors.npy"
        if not vectors_path.exists():
            with self._cache_lock:
                self._cached_vectors = None
                self._cached_vectors_signature = None
            return np.empty((0, 0), dtype=np.float32)
        current_signature = self._file_signature(vectors_path)
        with self._cache_lock:
            cached_vectors = self._cached_vectors
            cached_signature = self._cached_vectors_signature
        if (
            cached_vectors is not None
            and cached_signature is not None
            and cached_signature == current_signature
        ):
            return cached_vectors
        matrix = np.load(vectors_path)
        with self._cache_lock:
            self._cached_vectors = matrix
            self._cached_vectors_signature = current_signature
        return matrix

    @staticmethod
    def _file_signature(path: Path) -> FileSignature | None:
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None
        return (str(path.resolve()), int(stat.st_mtime_ns), int(stat.st_size))

    def _is_faiss_runtime_disabled(self) -> bool:
        disabled_env = str(os.getenv("KUMC_DISABLE_FAISS_RUNTIME", "")).strip().lower()
        if disabled_env in {"1", "true", "yes", "on"}:
            return True
        if sys.platform == "darwin" and "torch" in sys.modules:
            if not self._faiss_disabled_logged:
                logger.warning(
                    "FAISS is disabled on macOS because torch is already loaded. "
                    "Using NumPy dense search fallback to avoid libomp conflicts."
                )
                self._faiss_disabled_logged = True
            return True
        return False
