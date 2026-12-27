from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.domain.models.routing import RoutingDecision
from kumc_agent.features.rag.components.retrieval import (
    RetrievalComponent,
    RetrievalResult,
)
from kumc_agent.features.rag.config import (
    RagConfig,
    RagGenerationSettings,
)
from kumc_agent.features.rag.service import RagService
from kumc_agent.infra.retrieval.faiss import SearchResult


def _chunk(chunk_id: str, *, updated_at: datetime | None = None) -> Chunk:
    metadata: dict[str, object] = {
        "source_type": "hatenablog",
        "access_scope": {"visibility": "public"},
    }
    if updated_at is not None:
        metadata["updated_at"] = updated_at.isoformat()
    return Chunk(
        id=chunk_id,
        document_id=f"doc-{chunk_id}",
        text=chunk_id,
        index=0,
        metadata=metadata,
    )


def _dense_hit(chunk: Chunk, score: float):
    return SimpleNamespace(chunk=chunk, score=score)


class _Resolver:
    @staticmethod
    def pin():
        return SimpleNamespace(index_dir=Path("."), chunks_dir=Path("."))


class _ProbeRetrieval(RetrievalComponent):
    def __init__(self, *, dense_hits, sparse_hits) -> None:  # noqa: ANN001
        self._probe_dense_hits = list(dense_hits)
        self._probe_sparse_hits = list(sparse_hits)
        self._dense_index = SimpleNamespace(snapshot_resolver=_Resolver())

    def _retrieve_dense_hits(self, **kwargs):  # noqa: ANN003
        _ = kwargs
        return list(self._probe_dense_hits)

    def _retrieve_sparse_hits(self, **kwargs):  # noqa: ANN003
        _ = kwargs
        return list(self._probe_sparse_hits)


class _CountingEmbedder:
    def __init__(self, vectors: dict[str, np.ndarray]) -> None:
        self._vectors = vectors
        self.query_calls = 0
        self.document_batches: list[list[str]] = []

    def embed_query(self, text: str):
        _ = text
        self.query_calls += 1
        return np.asarray([1.0, 0.0], dtype=np.float32)

    def embed_documents(self, texts):  # noqa: ANN001
        values = list(texts)
        self.document_batches.append(values)
        return np.asarray([self._vectors[text] for text in values], dtype=np.float32)


class _VectorIndex:
    def __init__(
        self,
        *,
        chunks: list[Chunk],
        vectors: dict[str, np.ndarray],
        snapshot: object,
        missing_ids: set[str] | None = None,
    ) -> None:
        self._index_dir = Path(".")
        self._chunks = chunks
        self._vectors = vectors
        self._snapshot = snapshot
        self._missing_ids = missing_ids or set()
        self.snapshot_resolver = SimpleNamespace(pin=lambda: snapshot)
        self.lookup_snapshots: list[object | None] = []

    def search(self, **kwargs):  # noqa: ANN003
        self.assert_snapshot(kwargs.get("snapshot"))
        return [SearchResult(chunk=chunk, score=1.0) for chunk in self._chunks]

    def vectors_by_chunk_id(self, chunk_ids, *, snapshot=None):  # noqa: ANN001
        self.assert_snapshot(snapshot)
        self.lookup_snapshots.append(snapshot)
        return {
            chunk_id: self._vectors[chunk_id]
            for chunk_id in chunk_ids
            if chunk_id not in self._missing_ids
        }

    def assert_snapshot(self, snapshot: object | None) -> None:
        if snapshot is not self._snapshot:
            raise AssertionError("retrieval and MMR must use the same snapshot")


class RetrievalRankingTests(unittest.TestCase):
    def test_mmr_reuses_query_and_index_vectors_without_document_embedding(self) -> None:
        chunks = [_chunk(f"chunk-{index}") for index in range(8)]
        vectors = {
            chunks[0].id: np.asarray([1.0, 0.0], dtype=np.float32),
            chunks[1].id: np.asarray([0.9, 0.1], dtype=np.float32),
            chunks[2].id: np.asarray([0.0, 1.0], dtype=np.float32),
            chunks[3].id: np.asarray([0.7, 0.7], dtype=np.float32),
            chunks[4].id: np.asarray([-1.0, 0.0], dtype=np.float32),
            chunks[5].id: np.asarray([0.2, 0.8], dtype=np.float32),
            chunks[6].id: np.asarray([-0.5, 0.5], dtype=np.float32),
            chunks[7].id: np.asarray([0.5, -0.5], dtype=np.float32),
        }
        text_vectors = {
            chunk.text: vectors[chunk.id]
            for chunk in chunks
        }
        snapshot = SimpleNamespace(snapshot_id="snapshot-a", index_dir=Path("."))
        embedder = _CountingEmbedder(text_vectors)
        dense_index = _VectorIndex(
            chunks=chunks,
            vectors=vectors,
            snapshot=snapshot,
        )
        retrieval = RetrievalComponent(
            embedder=embedder,  # type: ignore[arg-type]
            dense_index=dense_index,  # type: ignore[arg-type]
            sparse_index=SimpleNamespace(),  # type: ignore[arg-type]
        )

        result = retrieval.retrieve(
            "query",
            dense_top_k=8,
            sparse_top_k=0,
        )
        selected = retrieval.reorder_with_mmr(
            query="query",
            chunks=list(result.chunks),
            mmr_lambda=0.5,
            query_vector=result.query_vector,
            snapshot=result.snapshot,
        )

        self.assertEqual(embedder.query_calls, 1)
        self.assertEqual(embedder.document_batches, [])
        self.assertEqual(dense_index.lookup_snapshots, [snapshot])

        dynamic_embedder = _CountingEmbedder(text_vectors)
        dynamic_retrieval = RetrievalComponent(
            embedder=dynamic_embedder,  # type: ignore[arg-type]
            dense_index=SimpleNamespace(),  # type: ignore[arg-type]
            sparse_index=SimpleNamespace(),  # type: ignore[arg-type]
        )
        dynamically_embedded = dynamic_retrieval.reorder_with_mmr(
            query="query",
            chunks=list(result.chunks),
            mmr_lambda=0.5,
            query_vector=result.query_vector,
        )

        self.assertEqual(
            [chunk.id for chunk in selected[:8]],
            [chunk.id for chunk in dynamically_embedded[:8]],
        )
        self.assertEqual(dynamic_embedder.query_calls, 0)
        self.assertEqual(
            dynamic_embedder.document_batches,
            [[chunk.text for chunk in result.chunks]],
        )

    def test_mmr_embeds_only_candidates_missing_from_dense_index(self) -> None:
        chunks = [_chunk(f"chunk-{index}") for index in range(4)]
        vectors = {
            chunks[0].id: np.asarray([1.0, 0.0], dtype=np.float32),
            chunks[1].id: np.asarray([0.0, 1.0], dtype=np.float32),
            chunks[2].id: np.asarray([-1.0, 0.0], dtype=np.float32),
            chunks[3].id: np.asarray([0.5, 0.5], dtype=np.float32),
        }
        text_vectors = {chunk.text: vectors[chunk.id] for chunk in chunks}
        snapshot = SimpleNamespace(snapshot_id="snapshot-a", index_dir=Path("."))
        embedder = _CountingEmbedder(text_vectors)
        dense_index = _VectorIndex(
            chunks=chunks,
            vectors=vectors,
            snapshot=snapshot,
            missing_ids={chunks[3].id},
        )
        retrieval = RetrievalComponent(
            embedder=embedder,  # type: ignore[arg-type]
            dense_index=dense_index,  # type: ignore[arg-type]
            sparse_index=SimpleNamespace(),  # type: ignore[arg-type]
        )

        result = retrieval.retrieve("query", dense_top_k=4, sparse_top_k=0)
        retrieval.reorder_with_mmr(
            query="query",
            chunks=list(result.chunks),
            mmr_lambda=0.5,
            query_vector=result.query_vector,
            snapshot=result.snapshot,
        )

        self.assertEqual(embedder.query_calls, 1)
        self.assertEqual(embedder.document_batches, [[chunks[3].text]])

    def test_overlap_beats_single_backend_top_hits(self) -> None:
        dense_top = _chunk("dense-top")
        overlap = _chunk("overlap")
        sparse_top = _chunk("sparse-top")

        scored = RetrievalComponent._merge_scores(
            dense_hits=[
                _dense_hit(dense_top, 100.0),
                _dense_hit(overlap, 1.0),
            ],
            sparse_hits=[
                (sparse_top, 1000.0),
                (overlap, 1.0),
            ],
            rrf_k=60,
        )

        self.assertEqual(scored[0].chunk.id, "overlap")
        self.assertAlmostEqual(scored[0].score, 2.0 / 62.0)
        self.assertEqual([item.chunk.id for item in scored].count("overlap"), 1)

    def test_backend_weights_change_rrf_order(self) -> None:
        dense = _chunk("dense")
        sparse = _chunk("sparse")

        scored = RetrievalComponent._merge_scores(
            dense_hits=[_dense_hit(dense, 1.0)],
            sparse_hits=[(sparse, 1.0)],
            rrf_k=60,
            dense_rrf_weight=0.5,
            sparse_rrf_weight=2.0,
        )

        self.assertEqual([item.chunk.id for item in scored], ["sparse", "dense"])

    def test_tied_rrf_scores_keep_candidate_order(self) -> None:
        dense = _chunk("dense")
        sparse = _chunk("sparse")

        scored = RetrievalComponent._merge_scores(
            dense_hits=[_dense_hit(dense, 0.1)],
            sparse_hits=[(sparse, 1000.0)],
            rrf_k=60,
        )

        self.assertEqual([item.chunk.id for item in scored], ["dense", "sparse"])

    def test_retrieve_applies_recency_before_rrf_for_each_backend(self) -> None:
        now = datetime.now(timezone.utc)
        old = _chunk("old", updated_at=now - timedelta(days=365))
        new = _chunk("new", updated_at=now)

        cases = (
            {
                "dense_hits": [_dense_hit(old, 1.0), _dense_hit(new, 1.0)],
                "sparse_hits": [],
                "dense_top_k": 2,
                "sparse_top_k": 0,
            },
            {
                "dense_hits": [],
                "sparse_hits": [(old, 1.0), (new, 1.0)],
                "dense_top_k": 0,
                "sparse_top_k": 2,
            },
        )
        for case in cases:
            with self.subTest(
                dense_top_k=case["dense_top_k"],
                sparse_top_k=case["sparse_top_k"],
            ):
                retrieval = _ProbeRetrieval(
                    dense_hits=case["dense_hits"],
                    sparse_hits=case["sparse_hits"],
                )

                off = retrieval.retrieve(
                    "query",
                    dense_top_k=case["dense_top_k"],
                    sparse_top_k=case["sparse_top_k"],
                    recency_mode="off",
                )
                soft = retrieval.retrieve(
                    "query",
                    dense_top_k=case["dense_top_k"],
                    sparse_top_k=case["sparse_top_k"],
                    recency_mode="soft",
                    recency_weight_soft=0.3,
                    recency_half_life_days=30.0,
                )
                hard = retrieval.retrieve(
                    "query",
                    dense_top_k=case["dense_top_k"],
                    sparse_top_k=case["sparse_top_k"],
                    recency_mode="hard",
                    recency_weight_hard=1.0,
                    recency_half_life_days=30.0,
                )

                self.assertEqual([chunk.id for chunk in off], ["old", "new"])
                self.assertEqual([chunk.id for chunk in soft], ["new", "old"])
                self.assertEqual([chunk.id for chunk in hard], ["new", "old"])

    def test_retrieve_uses_configured_backend_weights(self) -> None:
        dense = _chunk("dense")
        sparse = _chunk("sparse")
        retrieval = _ProbeRetrieval(
            dense_hits=[_dense_hit(dense, 1.0)],
            sparse_hits=[(sparse, 1.0)],
        )

        ranked = retrieval.retrieve(
            "query",
            dense_top_k=1,
            sparse_top_k=1,
            rrf_k=60,
            dense_rrf_weight=0.25,
            sparse_rrf_weight=2.0,
        )

        self.assertEqual([chunk.id for chunk in ranked], ["sparse", "dense"])


class _RecordingRetrieval:
    def __init__(self, *, old: Chunk, new: Chunk) -> None:
        self._old = old
        self._new = new
        self.retrieve_kwargs: list[dict[str, object]] = []

    def retrieve(self, query, **kwargs):  # noqa: ANN001, ANN003, ARG002
        self.retrieve_kwargs.append(dict(kwargs))
        if kwargs.get("recency_mode") == "off":
            return [self._old, self._new]
        return [self._new, self._old]

    @staticmethod
    def reorder_with_mmr(*, query, chunks, mmr_lambda):  # noqa: ANN001, ARG004
        return list(chunks)


class _StableReranker:
    def __init__(self) -> None:
        self.calls = 0

    def score_documents(self, *, query, chunks):  # noqa: ANN001, ARG002
        self.calls += 1
        return [(1.0, index, chunk) for index, chunk in enumerate(chunks)]


class _RecordingReranker:
    def __init__(self) -> None:
        self.scored_chunk_ids: list[str] = []

    def score_documents(self, *, query, chunks):  # noqa: ANN001, ARG002
        self.scored_chunk_ids = [chunk.id for chunk in chunks]
        return [
            (float(index), index, chunk)
            for index, chunk in enumerate(chunks)
        ]


class _ReuseRecordingRetrieval:
    def __init__(self, *, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self.snapshot = SimpleNamespace(snapshot_id="snapshot-a", index_dir=Path("."))
        self.query_vector = np.asarray([1.0, 0.0], dtype=np.float32)
        self.mmr_kwargs: dict[str, object] | None = None

    @property
    def active_snapshot(self):
        return self.snapshot

    def retrieve(self, query, **kwargs):  # noqa: ANN001, ANN003
        _ = query
        if kwargs.get("snapshot") is not self.snapshot:
            raise AssertionError("service must pin retrieval to its active snapshot")
        return RetrievalResult(
            chunks=tuple(self._chunks),
            query_vector=self.query_vector,
            snapshot=self.snapshot,  # type: ignore[arg-type]
        )

    def reorder_with_mmr(self, **kwargs):  # noqa: ANN003
        self.mmr_kwargs = dict(kwargs)
        return list(kwargs["chunks"])


class _RagRouter:
    @staticmethod
    def route(query, **kwargs):  # noqa: ANN001, ANN003
        _ = query, kwargs
        return RoutingDecision(target_model="rag")


class _RagGeneration:
    @staticmethod
    def generate_rag_answer(**kwargs):  # noqa: ANN003
        _ = kwargs
        return Answer(text="ok", route="rag")


def _rag_config() -> RagConfig:
    generation = RagGenerationSettings(
        provider="test",
        temperature=0.0,
        max_output_tokens=64,
        prompt_name="test",
    )
    return RagConfig(
        top_k=2,
        dense_top_k=2,
        sparse_top_k=2,
        sparse_initial_sparse_top_k=2,
        rerank_pool_size=2,
        rrf_k=42,
        dense_rrf_weight=0.75,
        sparse_rrf_weight=1.25,
        mmr_lambda=1.0,
        recency_weight_soft=0.3,
        recency_weight_hard=0.6,
        recency_half_life_days=30.0,
        source_max_count=2,
        recency_mode="soft",
        rag_generation=generation,
        no_rag_generation=generation,
        refusal_generation=generation,
        parent_doc_enabled=False,
        history_enabled=False,
    )


class RagServiceRankingPathTests(unittest.TestCase):
    def test_rerank_pool_limits_weighted_rrf_candidates_before_scoring(self) -> None:
        chunks = [
            _chunk("first"),
            _chunk("second"),
            _chunk("third"),
            _chunk("fourth"),
        ]
        retrieval = _RecordingRetrieval(old=chunks[0], new=chunks[1])
        reranker = _RecordingReranker()
        service = RagService(
            config=_rag_config(),
            router=object(),  # type: ignore[arg-type]
            retrieval=retrieval,  # type: ignore[arg-type]
            generation=object(),  # type: ignore[arg-type]
            reranker=reranker,  # type: ignore[arg-type]
        )

        selected = service._rank_and_select_chunks(  # noqa: SLF001
            query="query",
            chunks=chunks,
            recency_mode="soft",
            force_fast_mode=False,
            access_context=AccessContext.trusted_local(principal="test"),
        )

        self.assertEqual(reranker.scored_chunk_ids, ["first", "second"])
        self.assertEqual([chunk.id for chunk in selected], ["second", "first"])

    def test_answer_passes_retrieval_query_vector_and_snapshot_to_mmr(self) -> None:
        chunks = [_chunk("first"), _chunk("second")]
        retrieval = _ReuseRecordingRetrieval(chunks=chunks)
        service = RagService(
            config=_rag_config(),
            router=_RagRouter(),  # type: ignore[arg-type]
            retrieval=retrieval,  # type: ignore[arg-type]
            generation=_RagGeneration(),  # type: ignore[arg-type]
            reranker=None,
        )

        answer = service.answer(
            query="query",
            access_context=AccessContext.trusted_local(principal="test"),
            disable_history=True,
        )

        self.assertEqual(answer.text, "ok")
        self.assertIsNotNone(retrieval.mmr_kwargs)
        assert retrieval.mmr_kwargs is not None
        self.assertIs(
            retrieval.mmr_kwargs.get("query_vector"),
            retrieval.query_vector,
        )
        self.assertIs(retrieval.mmr_kwargs.get("snapshot"), retrieval.snapshot)

    def test_recency_and_weighted_rrf_settings_reach_every_mode_path(self) -> None:
        now = datetime.now(timezone.utc)
        old = _chunk("old", updated_at=now - timedelta(days=365))
        new = _chunk("new", updated_at=now)
        access = AccessContext.trusted_local(principal="test")

        for recency_mode in ("off", "soft", "hard"):
            for reranker_enabled in (False, True):
                for force_fast_mode in (False, True):
                    with self.subTest(
                        recency_mode=recency_mode,
                        reranker_enabled=reranker_enabled,
                        force_fast_mode=force_fast_mode,
                    ):
                        retrieval = _RecordingRetrieval(old=old, new=new)
                        reranker = _StableReranker() if reranker_enabled else None
                        service = RagService(
                            config=_rag_config(),
                            router=object(),  # type: ignore[arg-type]
                            retrieval=retrieval,  # type: ignore[arg-type]
                            generation=object(),  # type: ignore[arg-type]
                            reranker=reranker,  # type: ignore[arg-type]
                        )

                        chunks = service._retrieve_chunks(  # noqa: SLF001
                            query="query",
                            recency_mode=recency_mode,
                            excluded_source_types=None,
                            access_context=access,
                        )
                        selected = service._rank_and_select_chunks(  # noqa: SLF001
                            query="query",
                            chunks=chunks,
                            recency_mode=recency_mode,
                            force_fast_mode=force_fast_mode,
                            access_context=access,
                        )

                        expected = (
                            ["old", "new"]
                            if recency_mode == "off"
                            else ["new", "old"]
                        )
                        self.assertEqual([chunk.id for chunk in selected], expected)
                        kwargs = retrieval.retrieve_kwargs[0]
                        self.assertEqual(kwargs["recency_mode"], recency_mode)
                        self.assertEqual(kwargs["rrf_k"], 42)
                        self.assertEqual(kwargs["dense_rrf_weight"], 0.75)
                        self.assertEqual(kwargs["sparse_rrf_weight"], 1.25)
                        expected_reranker_calls = int(
                            reranker_enabled and not force_fast_mode
                        )
                        self.assertEqual(
                            0 if reranker is None else reranker.calls,
                            expected_reranker_calls,
                        )


if __name__ == "__main__":
    unittest.main()
