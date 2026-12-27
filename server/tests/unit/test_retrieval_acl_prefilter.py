from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.infra.retrieval.faiss import FaissLikeIndex
from kumc_agent.infra.retrieval.sudachi_bm25 import SudachiBM25Retriever


def _chunk(chunk_id: str, *, allowed: bool, text: str) -> Chunk:
    return Chunk(
        id=chunk_id,
        document_id=chunk_id,
        text=text,
        index=0,
        metadata={"allowed": allowed},
    )


class RetrievalAclPrefilterTests(unittest.TestCase):
    def test_dense_filter_runs_before_top_k(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            index = FaissLikeIndex(index_dir=Path(tmp))
            denied = _chunk("denied", allowed=False, text="best match")
            allowed = _chunk("allowed", allowed=True, text="second match")
            with patch.dict(
                os.environ,
                {"KUMC_DISABLE_FAISS_RUNTIME": "1"},
                clear=False,
            ):
                index.build(
                    chunks=[denied, allowed],
                    embeddings=np.asarray([[1.0, 0.0], [0.8, 0.2]], dtype=np.float32),
                )
                results = index.search(
                    query_vector=np.asarray([1.0, 0.0], dtype=np.float32),
                    top_k=1,
                    chunk_filter=lambda chunk: bool(chunk.metadata.get("allowed")),
                )

            self.assertEqual([item.chunk.id for item in results], ["allowed"])

            vectors = index.vectors_by_chunk_id(["allowed", "missing", "denied"])
            self.assertEqual(list(vectors), ["allowed", "denied"])
            np.testing.assert_array_equal(
                vectors["allowed"],
                np.asarray([0.8, 0.2], dtype=np.float32),
            )
            np.testing.assert_array_equal(
                vectors["denied"],
                np.asarray([1.0, 0.0], dtype=np.float32),
            )

    def test_sparse_filter_runs_before_top_k(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            index = SudachiBM25Retriever(index_dir=Path(tmp))
            denied = _chunk("denied", allowed=False, text="acl query exact")
            allowed = _chunk("allowed", allowed=True, text="acl query")
            index.build([denied, allowed])

            results = index.search(
                "acl query exact",
                top_k=1,
                chunk_filter=lambda chunk: bool(chunk.metadata.get("allowed")),
            )

            self.assertEqual([chunk.id for chunk in results], ["allowed"])
            self.assertEqual(index.search("acl", top_k=0), [])


if __name__ == "__main__":
    unittest.main()
