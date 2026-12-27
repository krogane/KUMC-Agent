from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import re
import threading
import time
from typing import TYPE_CHECKING, overload

import numpy as np

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.utils.operation_budget import current_budget
from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.domain.ports.embedders import EmbedderPort
from kumc_agent.features.indexing.paths import IndexSnapshot
from kumc_agent.infra.retrieval.faiss import FaissLikeIndex, SearchResult
from kumc_agent.infra.retrieval.sudachi_bm25 import SudachiBM25Retriever
from kumc_agent.utils.hashing import stable_hash
from kumc_agent.utils.reference_time import reference_now
from kumc_agent.utils.search_trace import text_hash, trace_chunks, trace_event, traced_operation

if TYPE_CHECKING:
    from kumc_agent.infra.indexing.keyword_inverted_index import KeywordInvertedIndex

logger = logging.getLogger(__name__)

_YMD_SLASH_RE = re.compile(r"^(?P<y>\d{4})/(?P<m>\d{2})/(?P<d>\d{2})$")
_YMD_DASH_RE = re.compile(r"^(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})$")
_YMD_COMPACT_RE = re.compile(r"^(?P<y>\d{4})(?P<m>\d{2})(?P<d>\d{2})$")
_RECENCY_KEYS = (
    "updated_at",
    "message_timestamp",
    "drive_modified_time",
    "hatenablog_updated_at",
    "hatenablog_created_at",
    "crafters_colony_published_at",
    "first_message_date",
    "source_date",
    "created_at",
)
_SECOND_REC_SPARSE_STAGE = "second_recursive_sparse"
_KEYWORD_CORPUS_SPARSE_SECOND_REC = "sparse_second_rec"
_KEYWORD_CORPUS_SECOND_REC_SPARSE = "second_rec_sparse"
_KEYWORD_INDEX_CACHE_MAX_ENTRIES = 4


class _KeywordIndexArtifactCache:
    """Thread-safe bounded LRU for immutable keyword index artifacts."""

    def __init__(self, *, max_entries: int) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be greater than zero")
        self._max_entries = int(max_entries)
        self._entries: OrderedDict[
            tuple[str, str], KeywordInvertedIndex | None
        ] = OrderedDict()
        self._lock = threading.RLock()

    def get_or_load(
        self,
        *,
        key: tuple[str, str],
        loader: Callable[[], KeywordInvertedIndex | None],
    ) -> KeywordInvertedIndex | None:
        # Keep the lock while loading so concurrent cold requests cannot read and
        # deserialize the same large artifact more than once.
        with self._lock:
            if key in self._entries:
                cached = self._entries.pop(key)
                self._entries[key] = cached
                return cached

            loaded = loader()
            self._entries[key] = loaded
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
            return loaded

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


@dataclass(frozen=True)
class _ScoredChunk:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class RetrievalResult(Sequence[Chunk]):
    """Hybrid retrieval output carried through one pinned RAG request."""

    chunks: tuple[Chunk, ...]
    query_vector: np.ndarray | None = field(repr=False, compare=False)
    snapshot: IndexSnapshot | None

    @overload
    def __getitem__(self, index: int) -> Chunk:
        ...

    @overload
    def __getitem__(self, index: slice) -> tuple[Chunk, ...]:
        ...

    def __getitem__(self, index: int | slice) -> Chunk | tuple[Chunk, ...]:
        return self.chunks[index]

    def __len__(self) -> int:
        return len(self.chunks)


@dataclass(frozen=True)
class _DenseRetrievalResult:
    hits: list[SearchResult]
    query_vector: np.ndarray | None


class RetrievalComponent:
    def __init__(
        self,
        *,
        embedder: EmbedderPort,
        dense_index: FaissLikeIndex,
        sparse_index: SudachiBM25Retriever,
        sparse_sudachi_mode: str = "B",
        sparse_use_normalized_form: bool = True,
        sparse_remove_symbols: bool = True,
    ) -> None:
        self._embedder = embedder
        self._dense_index = dense_index
        self._sparse_index = sparse_index
        self._sparse_sudachi_mode = sparse_sudachi_mode
        self._sparse_use_normalized_form = bool(sparse_use_normalized_form)
        self._sparse_remove_symbols = bool(sparse_remove_symbols)
        self._keyword_index_cache = _KeywordIndexArtifactCache(
            max_entries=_KEYWORD_INDEX_CACHE_MAX_ENTRIES
        )

    @property
    def index_dir(self):
        return self._dense_index._index_dir  # noqa: SLF001

    @property
    def snapshot_resolver(self):
        return self._dense_index.snapshot_resolver

    def invalidate_snapshot_cache(self) -> None:
        self._dense_index.invalidate_cache()
        self._sparse_index.invalidate_cache()
        self._keyword_index_cache.clear()

    @property
    def active_snapshot(self) -> IndexSnapshot:
        return self.snapshot_resolver.pin()

    @property
    def active_index_dir(self):
        return self.active_snapshot.index_dir

    @property
    def active_chunks_dir(self):
        return self.active_snapshot.chunks_dir

    def snapshot_context(self):
        return self.snapshot_resolver.pinned()

    @traced_operation("retrieval")
    def retrieve(
        self,
        query: str,
        *,
        dense_top_k: int,
        sparse_top_k: int,
        sparse_initial_sparse_top_k: int | None = None,
        recency_mode: str = "off",
        recency_weight_soft: float = 0.20,
        recency_weight_hard: float = 0.45,
        recency_half_life_days: float = 45.0,
        mmr_lambda: float = 0.75,
        rrf_k: int = 60,
        dense_rrf_weight: float = 1.0,
        sparse_rrf_weight: float = 1.0,
        chunk_filter: Callable[[Chunk], bool] | None = None,
        snapshot: IndexSnapshot | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> RetrievalResult:
        started_at = time.perf_counter()
        self._raise_if_cancelled(cancel_token)
        active = snapshot or self.snapshot_resolver.pin()
        trace_event("retrieval.parameters", query_sha256=text_hash(query),
                    snapshot_id=getattr(active, "snapshot_id", None),
                    manifest_sha256=getattr(active, "manifest_sha256", None),
                    dense_top_k=dense_top_k, sparse_top_k=sparse_top_k,
                    recency_mode=recency_mode)
        dense_limit = max(0, int(dense_top_k))
        sparse_limit = max(0, int(sparse_top_k))
        sparse_initial_limit = max(
            0,
            sparse_limit
            if sparse_initial_sparse_top_k is None
            else int(sparse_initial_sparse_top_k),
        )

        dense_hits: list[SearchResult] = []
        sparse_hits = []
        query_vector: np.ndarray | None = None
        if dense_limit > 0 and sparse_limit > 0:
            with ThreadPoolExecutor(max_workers=3) as executor:
                dense_future = executor.submit(
                    copy_context().run,
                    self._retrieve_dense_hits,
                    query=query,
                    top_k=dense_limit,
                    chunk_filter=chunk_filter,
                    snapshot=active,
                    cancel_token=cancel_token,
                )
                sparse_future = executor.submit(
                    copy_context().run,
                    self._retrieve_sparse_hits,
                    query=query,
                    top_k=sparse_limit,
                    sparse_top_k=sparse_initial_limit,
                    chunk_filter=chunk_filter,
                    snapshot=active,
                    cancel_token=cancel_token,
                )
                try:
                    dense_result = dense_future.result()
                    dense_hits, query_vector = self._unpack_dense_result(dense_result)
                except OperationCancelled:
                    sparse_future.cancel()
                    raise
                except Exception as exc:
                    trace_event("retrieval.branch_error", branch="dense", error_type=type(exc).__name__)
                    if current_budget() is not None:
                        sparse_future.cancel()
                        raise
                    logger.exception("Dense retrieval failed.")
                    dense_hits = []
                try:
                    sparse_hits = sparse_future.result()
                except OperationCancelled:
                    raise
                except Exception as exc:
                    trace_event("retrieval.branch_error", branch="sparse", error_type=type(exc).__name__)
                    if current_budget() is not None:
                        raise
                    logger.exception("Sparse retrieval failed.")
                    sparse_hits = []
        elif dense_limit > 0:
            dense_result = self._retrieve_dense_hits(
                query=query,
                top_k=dense_limit,
                chunk_filter=chunk_filter,
                snapshot=active,
                cancel_token=cancel_token,
            )
            dense_hits, query_vector = self._unpack_dense_result(dense_result)
        elif sparse_limit > 0:
            sparse_hits = self._retrieve_sparse_hits(
                query=query,
                top_k=sparse_limit,
                sparse_top_k=sparse_initial_limit,
                chunk_filter=chunk_filter,
                snapshot=active,
                cancel_token=cancel_token,
            )

        self._raise_if_cancelled(cancel_token)
        trace_chunks("retrieval.dense_raw", [hit.chunk for hit in dense_hits],
                     scores=[hit.score for hit in dense_hits])
        trace_chunks("retrieval.sparse_raw", [chunk for chunk, _ in sparse_hits],
                     scores=[score for _, score in sparse_hits])
        dense_hits = self._apply_recency_to_dense_hits(
            dense_hits,
            mode=recency_mode,
            recency_weight_soft=recency_weight_soft,
            recency_weight_hard=recency_weight_hard,
            recency_half_life_days=recency_half_life_days,
        )
        sparse_hits = self._apply_recency_to_sparse_hits(
            sparse_hits,
            mode=recency_mode,
            recency_weight_soft=recency_weight_soft,
            recency_weight_hard=recency_weight_hard,
            recency_half_life_days=recency_half_life_days,
        )
        self._raise_if_cancelled(cancel_token)
        trace_chunks("retrieval.dense_recency", [hit.chunk for hit in dense_hits],
                     scores=[hit.score for hit in dense_hits])
        trace_chunks("retrieval.sparse_recency", [chunk for chunk, _ in sparse_hits],
                     scores=[score for _, score in sparse_hits])
        ranked = self._merge_scores(
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            rrf_k=rrf_k,
            dense_rrf_weight=dense_rrf_weight,
            sparse_rrf_weight=sparse_rrf_weight,
        )
        _ = mmr_lambda  # Applied explicitly in RagService after rerank stage.
        trace_chunks("retrieval.rrf", [item.chunk for item in ranked],
                     scores=[item.score for item in ranked],
                     elapsed_ms=round((time.perf_counter() - started_at) * 1000, 3))
        return RetrievalResult(
            chunks=tuple(item.chunk for item in ranked),
            query_vector=query_vector,
            snapshot=active,
        )

    def _retrieve_dense_hits(
        self,
        *,
        query: str,
        top_k: int,
        chunk_filter: Callable[[Chunk], bool] | None,
        snapshot: IndexSnapshot,
        cancel_token: CancellationToken | None = None,
    ) -> _DenseRetrievalResult:
        self._raise_if_cancelled(cancel_token)
        if top_k <= 0:
            return _DenseRetrievalResult(hits=[], query_vector=None)
        query_vector = np.asarray(self._embedder.embed_query(query), dtype=np.float32)
        self._raise_if_cancelled(cancel_token)
        results = self._dense_index.search(
            query_vector=query_vector,
            top_k=max(0, top_k),
            chunk_filter=chunk_filter,
            snapshot=snapshot,
        )
        self._raise_if_cancelled(cancel_token)
        return _DenseRetrievalResult(hits=results, query_vector=query_vector)

    def _retrieve_sparse_hits(
        self,
        *,
        query: str,
        top_k: int,
        sparse_top_k: int,
        chunk_filter: Callable[[Chunk], bool] | None,
        snapshot: IndexSnapshot,
        cancel_token: CancellationToken | None = None,
    ) -> list[tuple[Chunk, float]]:
        self._raise_if_cancelled(cancel_token)
        if top_k <= 0:
            return []
        sparse_hits = self._search_sparse_mixed_sources(
            query=query,
            top_k=max(0, top_k),
            sparse_top_k=max(0, sparse_top_k),
            chunk_filter=chunk_filter,
            snapshot=snapshot,
            cancel_token=cancel_token,
        )
        self._raise_if_cancelled(cancel_token)
        if sparse_hits:
            return sparse_hits
        results = self._sparse_index.search_with_scores(
            query,
            top_k=max(0, top_k),
            chunk_filter=chunk_filter,
            snapshot=snapshot,
        )
        self._raise_if_cancelled(cancel_token)
        return results

    def reorder_with_mmr(
        self,
        *,
        query: str,
        chunks: list[Chunk],
        mmr_lambda: float,
        query_vector: np.ndarray | None = None,
        snapshot: IndexSnapshot | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> list[Chunk]:
        self._raise_if_cancelled(cancel_token)
        if len(chunks) <= 1:
            return chunks
        lambda_mult = max(0.0, min(1.0, float(mmr_lambda)))
        if lambda_mult >= 0.999:
            return chunks
        if query_vector is None:
            query_vector = np.asarray(
                self._embedder.embed_query(query),
                dtype=np.float32,
            )
        else:
            query_vector = np.asarray(query_vector, dtype=np.float32)
        self._raise_if_cancelled(cancel_token)
        normalized_query_vector = query_vector.reshape(-1)
        if (
            normalized_query_vector.ndim != 1
            or normalized_query_vector.size == 0
            or not bool(np.isfinite(normalized_query_vector).all())
        ):
            return chunks
        doc_vectors = self._candidate_vectors(
            chunks=chunks,
            dimensions=int(normalized_query_vector.shape[0]),
            snapshot=snapshot,
            cancel_token=cancel_token,
        )
        if doc_vectors is None:
            return chunks
        results = self._apply_mmr(
            query_vector=normalized_query_vector,
            doc_vectors=doc_vectors,
            chunks=chunks,
            mmr_lambda=lambda_mult,
            cancel_token=cancel_token,
        )
        self._raise_if_cancelled(cancel_token)
        return results

    def _candidate_vectors(
        self,
        *,
        chunks: list[Chunk],
        dimensions: int,
        snapshot: IndexSnapshot | None,
        cancel_token: CancellationToken | None = None,
    ) -> np.ndarray | None:
        self._raise_if_cancelled(cancel_token)
        indexed: dict[str, np.ndarray] = {}
        vector_lookup = getattr(self._dense_index, "vectors_by_chunk_id", None)
        if callable(vector_lookup):
            try:
                chunk_ids = [str(chunk.id) for chunk in chunks]
                if snapshot is None:
                    indexed = vector_lookup(chunk_ids)
                else:
                    indexed = vector_lookup(chunk_ids, snapshot=snapshot)
            except OperationCancelled:
                raise
            except Exception:
                logger.exception(
                    "Indexed vector lookup failed. Re-embedding missing MMR candidates."
                )
                indexed = {}

        rows: list[np.ndarray | None] = []
        missing_positions: list[int] = []
        for position, chunk in enumerate(chunks):
            raw_vector = indexed.get(str(chunk.id))
            vector = _valid_candidate_vector(raw_vector, dimensions=dimensions)
            rows.append(vector)
            if vector is None:
                missing_positions.append(position)

        if missing_positions:
            try:
                missing_vectors = np.asarray(
                    self._embedder.embed_documents(
                        [chunks[position].text for position in missing_positions]
                    ),
                    dtype=np.float32,
                )
            except OperationCancelled:
                raise
            except Exception:
                if current_budget() is not None:
                    raise
                logger.exception(
                    "MMR candidate embedding failed. Falling back to hybrid ranking."
                )
                return None
            self._raise_if_cancelled(cancel_token)
            if missing_vectors.ndim == 1 and len(missing_positions) == 1:
                missing_vectors = missing_vectors.reshape(1, -1)
            if (
                missing_vectors.ndim != 2
                or missing_vectors.shape[0] != len(missing_positions)
                or missing_vectors.shape[1] != dimensions
                or not bool(np.isfinite(missing_vectors).all())
            ):
                return None
            for row_index, position in enumerate(missing_positions):
                rows[position] = missing_vectors[row_index]

        if any(vector is None for vector in rows):
            return None
        return np.stack([vector for vector in rows if vector is not None]).astype(
            np.float32,
            copy=False,
        )

    def rank_texts_by_dense(
        self,
        *,
        query: str,
        texts: Sequence[str],
        top_k: int = 1,
        cancel_token: CancellationToken | None = None,
    ) -> list[tuple[int, float]]:
        self._raise_if_cancelled(cancel_token)
        if not texts:
            return []
        limit = max(0, int(top_k))
        if limit <= 0:
            return []

        values = [str(text or "").strip() for text in texts]
        valid_indices = [idx for idx, text in enumerate(values) if text]
        if not valid_indices:
            return []
        valid_texts = [values[idx] for idx in valid_indices]

        try:
            query_vector = np.asarray(self._embedder.embed_query(query), dtype=np.float32)
            self._raise_if_cancelled(cancel_token)
            query_norm = _normalize_vector(query_vector.reshape(-1))
            if query_norm is None:
                return []

            doc_vectors = np.asarray(
                self._embedder.embed_documents(valid_texts),
                dtype=np.float32,
            )
            self._raise_if_cancelled(cancel_token)
            if doc_vectors.ndim == 1:
                doc_vectors = doc_vectors.reshape(1, -1)
            if doc_vectors.ndim != 2 or doc_vectors.shape[0] != len(valid_texts):
                return []
            if doc_vectors.shape[1] != query_norm.shape[0]:
                return []

            doc_norm = _normalize_matrix(doc_vectors)
            scores = doc_norm @ query_norm
            if scores.ndim != 1:
                return []

            ranked = np.argsort(scores)[::-1]
            results: list[tuple[int, float]] = []
            for pos in ranked:
                self._raise_if_cancelled(cancel_token)
                if len(results) >= limit:
                    break
                idx = valid_indices[int(pos)]
                score = float(scores[int(pos)])
                if not np.isfinite(score):
                    continue
                results.append((idx, score))
            return results
        except OperationCancelled:
            raise
        except Exception:
            logger.exception("Dense text ranking failed.")
            return []

    @staticmethod
    def _raise_if_cancelled(cancel_token: CancellationToken | None) -> None:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

    @staticmethod
    def _unpack_dense_result(
        result: _DenseRetrievalResult | Sequence[SearchResult],
    ) -> tuple[list[SearchResult], np.ndarray | None]:
        if isinstance(result, _DenseRetrievalResult):
            return result.hits, result.query_vector
        return list(result), None

    def _search_sparse_mixed_sources(
        self,
        *,
        query: str,
        top_k: int,
        sparse_top_k: int,
        chunk_filter: Callable[[Chunk], bool] | None,
        snapshot: IndexSnapshot,
        cancel_token: CancellationToken | None = None,
    ) -> list[tuple[Chunk, float]]:
        self._raise_if_cancelled(cancel_token)
        total_k = max(0, top_k)
        if total_k <= 0:
            return []
        sparse_k = min(max(0, sparse_top_k), total_k)
        second_rec_k = total_k - sparse_k

        tokens = self._query_tokens(query, cancel_token=cancel_token)
        if not tokens:
            return []

        self._raise_if_cancelled(cancel_token)
        sparse_hits = self._search_keyword_index(
            tokens=tokens,
            top_k=total_k,
            corpus_name=_KEYWORD_CORPUS_SPARSE_SECOND_REC,
            restore_sparse_stage=True,
            chunk_filter=chunk_filter,
            snapshot=snapshot,
            cancel_token=cancel_token,
        )
        self._raise_if_cancelled(cancel_token)
        second_rec_hits = self._search_keyword_index(
            tokens=tokens,
            top_k=total_k,
            corpus_name=_KEYWORD_CORPUS_SECOND_REC_SPARSE,
            restore_sparse_stage=False,
            chunk_filter=chunk_filter,
            snapshot=snapshot,
            cancel_token=cancel_token,
        )

        self._raise_if_cancelled(cancel_token)
        selected_sparse = sparse_hits[:sparse_k]
        selected_second_rec = second_rec_hits[:second_rec_k]
        merged = self._merge_sparse_hits([selected_sparse, selected_second_rec])
        if len(merged) < total_k:
            merged = self._merge_sparse_hits(
                [merged, sparse_hits[sparse_k:], second_rec_hits[second_rec_k:]]
            )
        return merged[:total_k]

    def _search_keyword_index(
        self,
        *,
        tokens: Sequence[str],
        top_k: int,
        corpus_name: str,
        restore_sparse_stage: bool,
        chunk_filter: Callable[[Chunk], bool] | None,
        snapshot: IndexSnapshot,
        cancel_token: CancellationToken | None = None,
    ) -> list[tuple[Chunk, float]]:
        self._raise_if_cancelled(cancel_token)
        if top_k <= 0 or not tokens:
            return []
        keyword_index = self._load_keyword_index_artifact(
            snapshot=snapshot,
            corpus_name=corpus_name,
        )
        self._raise_if_cancelled(cancel_token)
        if keyword_index is None or not keyword_index.docs:
            return []
        scores = keyword_index.get_scores(tokens)
        self._raise_if_cancelled(cancel_token)
        if scores is None or len(scores) == 0:
            return []

        ranked = sorted(range(len(keyword_index.docs)), key=lambda i: scores[i], reverse=True)
        hits: list[tuple[Chunk, float]] = []
        seen_ids: set[str] = set()
        second_rec_map = (
            self._second_rec_chunk_map(
                snapshot=snapshot,
                cancel_token=cancel_token,
            )
            if restore_sparse_stage
            else {}
        )
        for idx in ranked:
            self._raise_if_cancelled(cancel_token)
            score = float(scores[idx])
            if score <= 0.0:
                break
            chunk = self._keyword_doc_to_chunk(keyword_index.docs[idx])
            if restore_sparse_stage:
                chunk = self._restore_sparse_hit_chunk(
                    chunk,
                    second_rec_map=second_rec_map,
                )
            if chunk_filter is not None and not chunk_filter(chunk):
                continue
            if chunk.id in seen_ids:
                continue
            seen_ids.add(chunk.id)
            hits.append((chunk, score))
            if len(hits) >= top_k:
                break
        return hits

    def _query_tokens(
        self,
        query: str,
        *,
        cancel_token: CancellationToken | None = None,
    ) -> list[str]:
        self._raise_if_cancelled(cancel_token)
        try:
            from kumc_agent.infra.indexing.sparse_normalizer import (
                SparseNormalizer,
                SparseNormalizerConfig,
            )
        except Exception:
            result = self._sparse_index._tokenize(query)  # noqa: SLF001
            self._raise_if_cancelled(cancel_token)
            return result
        try:
            normalizer = SparseNormalizer(
                config=SparseNormalizerConfig(
                    sudachi_mode=self._sparse_sudachi_mode,
                    use_normalized_form=self._sparse_use_normalized_form,
                    remove_symbols=self._sparse_remove_symbols,
                    remove_stopwords=False,
                )
            )
            result = normalizer.normalize_tokens(query)
            self._raise_if_cancelled(cancel_token)
            return result
        except OperationCancelled:
            raise
        except Exception:
            logger.exception("Sparse query normalization failed.")
            result = self._sparse_index._tokenize(query)  # noqa: SLF001
            self._raise_if_cancelled(cancel_token)
            return result

    def _keyword_doc_to_chunk(self, doc) -> Chunk:
        metadata = dict(getattr(doc, "metadata", {}) or {})
        text = str(getattr(doc, "page_content", "") or "").strip()
        if not text:
            text = "(empty)"
        chunk_uid = str(metadata.get("chunk_uid") or "").strip()
        if not chunk_uid:
            chunk_uid = stable_hash(
                f"{metadata.get('source_type')}|{metadata.get('source_file_name')}|"
                f"{metadata.get('chunk_stage')}|{metadata.get('chunk_id')}|{text[:256]}"
            )
        source_type = str(metadata.get("source_type") or "").strip()
        source_name = str(
            metadata.get("drive_file_id")
            or metadata.get("source_file_name")
            or metadata.get("path")
            or ""
        ).strip()
        document_id = str(metadata.get("document_id") or "").strip()
        if not document_id:
            document_id = stable_hash(f"{source_type}:{source_name}")
        index = self._normalize_chunk_id(metadata.get("chunk_id")) or 0
        return Chunk(
            id=chunk_uid,
            document_id=document_id,
            text=text,
            index=index,
            metadata=metadata,
        )

    def _restore_sparse_hit_chunk(
        self,
        chunk: Chunk,
        *,
        second_rec_map: dict[tuple[object, ...], Chunk],
    ) -> Chunk:
        metadata = chunk.metadata or {}
        if str(metadata.get("chunk_stage") or "") != _SECOND_REC_SPARSE_STAGE:
            return chunk
        chunk_id = self._normalize_chunk_id(metadata.get("chunk_id"))
        if chunk_id is None:
            return chunk
        key = self._chunk_lookup_key(metadata, chunk_id=chunk_id)
        if key is None:
            return chunk
        resolved = second_rec_map.get(key)
        return resolved if resolved is not None else chunk

    def _second_rec_chunk_map(
        self,
        *,
        snapshot: IndexSnapshot,
        cancel_token: CancellationToken | None = None,
    ) -> dict[tuple[object, ...], Chunk]:
        self._raise_if_cancelled(cancel_token)
        keyword_index = self._load_keyword_index_artifact(
            snapshot=snapshot,
            corpus_name=_KEYWORD_CORPUS_SECOND_REC_SPARSE,
        )
        self._raise_if_cancelled(cancel_token)
        if keyword_index is None:
            return {}
        mapping: dict[tuple[object, ...], Chunk] = {}
        for doc in keyword_index.docs:
            self._raise_if_cancelled(cancel_token)
            chunk = self._keyword_doc_to_chunk(doc)
            chunk_id = self._normalize_chunk_id(chunk.metadata.get("chunk_id"))
            if chunk_id is None:
                continue
            key = self._chunk_lookup_key(chunk.metadata, chunk_id=chunk_id)
            if key is None:
                continue
            mapping[key] = chunk
        return mapping

    def _load_keyword_index_artifact(
        self,
        *,
        snapshot: IndexSnapshot,
        corpus_name: str,
    ) -> KeywordInvertedIndex | None:
        cache_key = (str(snapshot.snapshot_id), str(corpus_name))

        def load() -> KeywordInvertedIndex | None:
            try:
                from kumc_agent.infra.indexing.keyword_inverted_index import (
                    load_keyword_index,
                )
            except Exception:
                logger.exception("Keyword index module import failed.")
                return None
            return load_keyword_index(
                index_dir=snapshot.index_dir,
                corpus_name=corpus_name,
            )

        return self._keyword_index_cache.get_or_load(key=cache_key, loader=load)

    @staticmethod
    def _chunk_lookup_key(
        metadata: dict[str, object],
        *,
        chunk_id: int,
    ) -> tuple[object, ...] | None:
        source = metadata.get("drive_file_id") or metadata.get("source_file_name")
        if not source:
            return None
        source_type = metadata.get("source_type") or ""
        return (source_type, source, chunk_id)

    @staticmethod
    def _normalize_chunk_id(value: object) -> int | None:
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                return None
        return None

    @staticmethod
    def _merge_sparse_hits(groups: list[list[tuple[Chunk, float]]]) -> list[tuple[Chunk, float]]:
        merged: list[tuple[Chunk, float]] = []
        seen: set[str] = set()
        for group in groups:
            for chunk, score in group:
                if chunk.id in seen:
                    continue
                seen.add(chunk.id)
                merged.append((chunk, score))
        return merged

    @classmethod
    def _apply_recency_to_dense_hits(
        cls,
        dense_hits,
        *,
        mode: str,
        recency_weight_soft: float,
        recency_weight_hard: float,
        recency_half_life_days: float,
    ) -> list[_ScoredChunk]:
        scored = [
            _ScoredChunk(chunk=item.chunk, score=float(getattr(item, "score", 0.0)))
            for item in dense_hits
        ]
        normalized_mode = str(mode or "off").strip().lower()
        if normalized_mode not in {"soft", "hard"}:
            return scored
        adjusted = cls._apply_recency(
            scored,
            mode=mode,
            recency_weight_soft=recency_weight_soft,
            recency_weight_hard=recency_weight_hard,
            recency_half_life_days=recency_half_life_days,
        )
        return sorted(adjusted, key=lambda item: item.score, reverse=True)

    @classmethod
    def _apply_recency_to_sparse_hits(
        cls,
        sparse_hits: list[tuple[Chunk, float]],
        *,
        mode: str,
        recency_weight_soft: float,
        recency_weight_hard: float,
        recency_half_life_days: float,
    ) -> list[tuple[Chunk, float]]:
        scored = [
            _ScoredChunk(chunk=chunk, score=float(score))
            for chunk, score in sparse_hits
        ]
        normalized_mode = str(mode or "off").strip().lower()
        if normalized_mode not in {"soft", "hard"}:
            return sparse_hits
        adjusted = cls._apply_recency(
            scored,
            mode=mode,
            recency_weight_soft=recency_weight_soft,
            recency_weight_hard=recency_weight_hard,
            recency_half_life_days=recency_half_life_days,
        )
        adjusted.sort(key=lambda item: item.score, reverse=True)
        return [(item.chunk, item.score) for item in adjusted]

    @staticmethod
    def _merge_scores(
        *,
        dense_hits,
        sparse_hits,
        rrf_k: int = 60,
        dense_rrf_weight: float = 1.0,
        sparse_rrf_weight: float = 1.0,
    ) -> list[_ScoredChunk]:
        k = max(0.0, float(rrf_k))
        dense_weight = max(0.0, float(dense_rrf_weight))
        sparse_weight = max(0.0, float(sparse_rrf_weight))
        dense_chunks = {str(item.chunk.id): item.chunk for item in dense_hits}
        sparse_chunks = {str(chunk.id): chunk for chunk, _ in sparse_hits}

        scores: dict[str, float] = {}
        order: dict[str, int] = {}
        for rank, item in enumerate(dense_hits, start=1):
            chunk_id = str(item.chunk.id)
            order.setdefault(chunk_id, len(order))
            scores.setdefault(chunk_id, 0.0)
            scores[chunk_id] += dense_weight / (k + float(rank))
        for rank, (chunk, _) in enumerate(sparse_hits, start=1):
            chunk_id = str(chunk.id)
            order.setdefault(chunk_id, len(order))
            scores.setdefault(chunk_id, 0.0)
            scores[chunk_id] += sparse_weight / (k + float(rank))

        out: list[_ScoredChunk] = []
        for chunk_id, score in scores.items():
            chunk = dense_chunks.get(chunk_id) or sparse_chunks.get(chunk_id)
            if chunk is not None:
                out.append(_ScoredChunk(chunk=chunk, score=score))
        return sorted(
            out,
            key=lambda item: (-item.score, order.get(str(item.chunk.id), 0)),
        )

    @staticmethod
    def _apply_recency(
        scored: list[_ScoredChunk],
        *,
        mode: str,
        recency_weight_soft: float,
        recency_weight_hard: float,
        recency_half_life_days: float,
    ) -> list[_ScoredChunk]:
        normalized_mode = (mode or "off").strip().lower()
        if normalized_mode not in {"soft", "hard"}:
            return scored
        if not scored:
            return scored

        soft_weight = max(0.0, min(1.0, float(recency_weight_soft)))
        hard_weight = max(0.0, min(1.0, float(recency_weight_hard)))
        weight = soft_weight if normalized_mode == "soft" else hard_weight
        half_life_days = max(0.1, float(recency_half_life_days))
        now = reference_now()
        adjusted: list[_ScoredChunk] = []
        for item in scored:
            updated_at = _chunk_updated_at(item.chunk)
            if updated_at is None:
                recency_score = 0.5
            else:
                age_days = max(0.0, (now - updated_at).total_seconds() / 86400.0)
                recency_score = 0.5 ** (age_days / half_life_days)
            blended = ((1.0 - weight) * item.score) + (weight * recency_score)
            adjusted.append(_ScoredChunk(chunk=item.chunk, score=blended))
        return adjusted

    def _apply_mmr(
        self,
        *,
        query_vector: np.ndarray,
        doc_vectors: np.ndarray,
        chunks: list[Chunk],
        mmr_lambda: float,
        cancel_token: CancellationToken | None = None,
    ) -> list[Chunk]:
        self._raise_if_cancelled(cancel_token)
        if len(chunks) <= 1:
            return chunks
        lambda_mult = max(0.0, min(1.0, float(mmr_lambda)))
        if lambda_mult >= 0.999:
            return chunks
        try:
            doc_vectors = np.asarray(doc_vectors, dtype=np.float32)
            if doc_vectors.ndim != 2 or doc_vectors.shape[0] != len(chunks):
                return chunks
            query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
            if query.ndim != 1 or query.size == 0:
                return chunks
            if doc_vectors.shape[1] != query.shape[0]:
                return chunks
            query_norm = _normalize_vector(query)
            if query_norm is None:
                return chunks
            doc_norm = _normalize_matrix(doc_vectors)

            sim_to_query = doc_norm @ query_norm
            fixed = min(3, len(chunks))
            selected: list[int] = list(range(fixed))
            remaining = list(range(fixed, len(chunks)))

            while remaining:
                self._raise_if_cancelled(cancel_token)
                selected_vecs = doc_norm[selected]
                sims = doc_norm[remaining] @ selected_vecs.T
                max_div = sims.max(axis=1)
                scores = (lambda_mult * sim_to_query[remaining]) - (
                    (1.0 - lambda_mult) * max_div
                )
                best_pos = int(np.argmax(scores))
                selected.append(remaining.pop(best_pos))

            return [chunks[idx] for idx in selected]
        except OperationCancelled:
            raise
        except Exception:
            if current_budget() is not None:
                raise
            logger.exception("MMR ranking failed. Falling back to hybrid ranking.")
            return chunks


def _valid_candidate_vector(
    vector: object,
    *,
    dimensions: int,
) -> np.ndarray | None:
    if vector is None or dimensions <= 0:
        return None
    try:
        value = np.asarray(vector, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if (
        value.ndim != 1
        or value.shape[0] != dimensions
        or not bool(np.isfinite(value).all())
    ):
        return None
    return value


def _chunk_updated_at(chunk: Chunk) -> datetime | None:
    metadata = chunk.metadata or {}
    for key in _RECENCY_KEYS:
        raw = str(metadata.get(key) or "").strip()
        if not raw:
            continue
        parsed = _parse_datetime(raw)
        if parsed is not None:
            return parsed
    return None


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

    for pattern in (_YMD_SLASH_RE, _YMD_DASH_RE, _YMD_COMPACT_RE):
        match = pattern.match(raw)
        if match is None:
            continue
        try:
            parsed = datetime(
                int(match.group("y")),
                int(match.group("m")),
                int(match.group("d")),
                tzinfo=timezone.utc,
            )
            return parsed
        except ValueError:
            return None
    return None


def _normalize_vector(vector: np.ndarray) -> np.ndarray | None:
    norm = np.linalg.norm(vector)
    if norm == 0:
        return None
    return vector / norm


def _normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms
