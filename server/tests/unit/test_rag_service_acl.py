from __future__ import annotations

import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.domain.models.routing import RoutingDecision
from kumc_agent.features.rag.config import (
    RagConfig,
    RagGenerationSettings,
)
from kumc_agent.features.rag.service import RagService


def _config() -> RagConfig:
    generation = RagGenerationSettings(
        provider="test",
        temperature=0.0,
        max_output_tokens=64,
        prompt_name="test",
    )
    return RagConfig(
        top_k=10,
        dense_top_k=10,
        sparse_top_k=0,
        sparse_initial_sparse_top_k=0,
        rerank_pool_size=10,
        rrf_k=60,
        dense_rrf_weight=1.0,
        sparse_rrf_weight=1.0,
        mmr_lambda=1.0,
        recency_weight_soft=0.0,
        recency_weight_hard=0.0,
        recency_half_life_days=30.0,
        source_max_count=10,
        recency_mode="off",
        rag_generation=generation,
        no_rag_generation=generation,
        refusal_generation=generation,
        parent_doc_enabled=False,
        history_enabled=False,
        source_guild_ids=("guild-1", "guild-2"),
        question_guild_ids=("guild-1",),
    )


def _discord_chunk(chunk_id: str, *, guild_id: str, channel_id: str) -> Chunk:
    return Chunk(
        id=chunk_id,
        document_id=chunk_id,
        text=chunk_id,
        index=0,
        metadata={
            "source_type": "discord_message",
            "guild_id": guild_id,
            "channel_id": channel_id,
            "access_scope": {
                "visibility": "allowed_guilds",
                "source_guild_id": guild_id,
            },
        },
    )


class _RagRouter:
    def route(self, query, *, question_author, history):  # noqa: ANN001, ARG002
        return RoutingDecision(target_model="rag")


class _IgnoringRetrieval:
    def __init__(self, chunks: list[Chunk], index_dir: Path) -> None:
        self.chunks = chunks
        self.index_dir = index_dir
        self.received_filter = None

    def retrieve(self, query, **kwargs):  # noqa: ANN001, ANN003, ARG002
        # Deliberately ignore the predicate to verify the service-level guard.
        self.received_filter = kwargs.get("chunk_filter")
        return list(self.chunks)

    def reorder_with_mmr(self, *, query, chunks, mmr_lambda):  # noqa: ANN001, ARG002
        return list(chunks)


class _RecordingGeneration:
    def __init__(self) -> None:
        self.rag_chunks: list[Chunk] | None = None
        self.no_rag_calls = 0

    def generate_rag_answer(self, *, chunks, **kwargs):  # noqa: ANN001, ANN003
        self.rag_chunks = list(chunks)
        return Answer(text="rag", route="rag")

    def generate_no_rag(self, **kwargs):  # noqa: ANN003
        self.no_rag_calls += 1
        return Answer(text="no-rag", route="no_rag")


class _SwitchingRetrieval(_IgnoringRetrieval):
    def __init__(self, chunks: list[Chunk], index_dir: Path) -> None:
        super().__init__(chunks, index_dir)
        self.current_snapshot_id = "old-generation"
        self._pinned_snapshot_id: str | None = None
        self.snapshot_seen_by_retrieve = ""

    @contextmanager
    def snapshot_context(self):
        self._pinned_snapshot_id = self.current_snapshot_id
        try:
            yield self.active_snapshot
        finally:
            self._pinned_snapshot_id = None

    @property
    def active_snapshot(self):
        snapshot_id = self._pinned_snapshot_id or self.current_snapshot_id
        return SimpleNamespace(
            snapshot_id=snapshot_id,
            index_dir=self.index_dir,
            chunks_dir=self.index_dir.parent / "chunks",
        )

    def retrieve(self, query, **kwargs):  # noqa: ANN001, ANN003, ARG002
        snapshot = kwargs["snapshot"]
        self.snapshot_seen_by_retrieve = str(snapshot.snapshot_id)
        self.current_snapshot_id = "new-generation"
        return super().retrieve(query, **kwargs)


class RagServiceAclTests(unittest.TestCase):
    def test_answer_pins_snapshot_until_generation_finishes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            retrieval = _SwitchingRetrieval(
                [_discord_chunk("old", guild_id="guild-1", channel_id="10")],
                Path(tmp) / "index",
            )

            class _PinnedGeneration(_RecordingGeneration):
                def generate_rag_answer(self, *, chunks, **kwargs):  # noqa: ANN001, ANN003
                    self.asserted_snapshot_id = retrieval.active_snapshot.snapshot_id
                    return super().generate_rag_answer(chunks=chunks, **kwargs)

            generation = _PinnedGeneration()
            service = RagService(
                config=_config(),
                router=_RagRouter(),  # type: ignore[arg-type]
                retrieval=retrieval,  # type: ignore[arg-type]
                generation=generation,  # type: ignore[arg-type]
                reranker=None,
            )
            answer = service.answer(
                query="query",
                access_context=AccessContext(
                    user_id="user-1",
                    guild_id="guild-1",
                    channel_id="10",
                ),
                disable_history=True,
            )

        self.assertEqual(answer.text, "rag")
        self.assertEqual(retrieval.snapshot_seen_by_retrieve, "old-generation")
        self.assertEqual(generation.asserted_snapshot_id, "old-generation")
        self.assertEqual(retrieval.current_snapshot_id, "new-generation")

    def test_generation_receives_only_allowed_source_guilds_across_channels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            retrieval = _IgnoringRetrieval(
                [
                    _discord_chunk("same-current", guild_id="guild-1", channel_id="10"),
                    _discord_chunk("same-other", guild_id="guild-1", channel_id="999"),
                    _discord_chunk("other-guild", guild_id="guild-2", channel_id="10"),
                    _discord_chunk("excluded-guild", guild_id="guild-3", channel_id="10"),
                ],
                Path(tmp),
            )
            generation = _RecordingGeneration()
            service = RagService(
                config=_config(),
                router=_RagRouter(),  # type: ignore[arg-type]
                retrieval=retrieval,  # type: ignore[arg-type]
                generation=generation,  # type: ignore[arg-type]
                reranker=None,
            )

            answer = service.answer(
                query="query",
                access_context=AccessContext(
                    user_id="user-1",
                    guild_id="guild-1",
                    channel_id="10",
                ),
                disable_history=True,
            )

        self.assertEqual(answer.text, "rag")
        self.assertIsNotNone(retrieval.received_filter)
        self.assertEqual(
            [chunk.id for chunk in generation.rag_chunks or []],
            ["same-current", "same-other", "other-guild"],
        )

    def test_unallowed_request_guild_results_never_reach_rag_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            retrieval = _IgnoringRetrieval(
                [_discord_chunk("other-guild", guild_id="guild-2", channel_id="10")],
                Path(tmp),
            )
            generation = _RecordingGeneration()
            service = RagService(
                config=_config(),
                router=_RagRouter(),  # type: ignore[arg-type]
                retrieval=retrieval,  # type: ignore[arg-type]
                generation=generation,  # type: ignore[arg-type]
                reranker=None,
            )

            answer = service.answer(
                query="query",
                access_context=AccessContext(
                    user_id="user-1",
                    guild_id="guild-2",
                ),
                disable_history=True,
            )

        self.assertEqual(answer.text, "no-rag")
        self.assertIsNone(generation.rag_chunks)
        self.assertEqual(generation.no_rag_calls, 1)


if __name__ == "__main__":
    unittest.main()
