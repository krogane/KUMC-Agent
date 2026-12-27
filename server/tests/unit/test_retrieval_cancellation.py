from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.features.rag.components.retrieval import RetrievalComponent


class _CancellingEmbedder:
    def __init__(self, token: CancellationToken) -> None:
        self._token = token

    def embed_query(self, text: str):
        _ = text
        self._token.cancel()
        return [1.0]


class _CancellingMmrEmbedder:
    def __init__(self, token: CancellationToken) -> None:
        self._token = token

    def embed_query(self, text: str):
        _ = text
        return [1.0, 0.0]

    def embed_documents(self, texts):  # noqa: ANN001
        self._token.cancel()
        return [[1.0, 0.0] for _ in texts]


class _DenseIndex:
    def __init__(self) -> None:
        self.snapshot_resolver = SimpleNamespace(
            pin=lambda: SimpleNamespace(index_dir=Path("."))
        )
        self.search_called = False

    def search(self, **kwargs):  # noqa: ANN003
        _ = kwargs
        self.search_called = True
        return []


class _SparseIndex:
    pass


class RetrievalCancellationTests(unittest.TestCase):
    def test_cancellation_after_embedding_prevents_index_search(self) -> None:
        token = CancellationToken()
        dense = _DenseIndex()
        retrieval = RetrievalComponent(
            embedder=_CancellingEmbedder(token),  # type: ignore[arg-type]
            dense_index=dense,  # type: ignore[arg-type]
            sparse_index=_SparseIndex(),  # type: ignore[arg-type]
        )

        with self.assertRaises(OperationCancelled):
            retrieval.retrieve(
                "question",
                dense_top_k=1,
                sparse_top_k=0,
                cancel_token=token,
            )

        self.assertFalse(dense.search_called)

    def test_cancellation_during_mmr_is_not_converted_to_fallback_order(self) -> None:
        token = CancellationToken()
        retrieval = RetrievalComponent(
            embedder=_CancellingMmrEmbedder(token),  # type: ignore[arg-type]
            dense_index=_DenseIndex(),  # type: ignore[arg-type]
            sparse_index=_SparseIndex(),  # type: ignore[arg-type]
        )
        chunks = [
            Chunk(id="1", document_id="doc", text="one", index=0),
            Chunk(id="2", document_id="doc", text="two", index=1),
        ]

        with self.assertRaises(OperationCancelled):
            retrieval.reorder_with_mmr(
                query="question",
                chunks=chunks,
                mmr_lambda=0.5,
                cancel_token=token,
            )


if __name__ == "__main__":
    unittest.main()
