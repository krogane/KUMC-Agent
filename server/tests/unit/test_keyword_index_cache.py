from __future__ import annotations

import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.features.rag.components.retrieval import RetrievalComponent


class _CacheBackend:
    def __init__(self) -> None:
        self.invalidations = 0
        self._index_dir = Path(".")
        self.snapshot_resolver = SimpleNamespace()

    def invalidate_cache(self) -> None:
        self.invalidations += 1


class _KeywordIndex:
    def __init__(self) -> None:
        self.docs = [
            SimpleNamespace(
                page_content="alpha",
                metadata={
                    "chunk_uid": "chunk-1",
                    "source_type": "drive",
                    "source_file_name": "guide",
                    "chunk_id": 1,
                },
            )
        ]

    def get_scores(self, tokens: object) -> np.ndarray:
        _ = tokens
        return np.asarray([1.0], dtype=np.float32)


def _retrieval() -> tuple[RetrievalComponent, _CacheBackend, _CacheBackend]:
    dense = _CacheBackend()
    sparse = _CacheBackend()
    retrieval = RetrievalComponent(
        embedder=object(),  # type: ignore[arg-type]
        dense_index=dense,  # type: ignore[arg-type]
        sparse_index=sparse,  # type: ignore[arg-type]
    )
    return retrieval, dense, sparse


def _snapshot(snapshot_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        snapshot_id=snapshot_id,
        index_dir=Path("/index") / snapshot_id,
    )


class KeywordIndexCacheTests(unittest.TestCase):
    def test_search_and_second_rec_map_share_one_artifact_load(self) -> None:
        retrieval, _, _ = _retrieval()
        snapshot = _snapshot("snapshot-a")
        keyword_index = _KeywordIndex()

        with patch(
            "kumc_agent.infra.indexing.keyword_inverted_index.load_keyword_index",
            return_value=keyword_index,
        ) as load:
            hits = retrieval._search_keyword_index(  # noqa: SLF001
                tokens=["alpha"],
                top_k=1,
                corpus_name="second_rec_sparse",
                restore_sparse_stage=False,
                chunk_filter=None,
                snapshot=snapshot,
            )
            mapping = retrieval._second_rec_chunk_map(  # noqa: SLF001
                snapshot=snapshot
            )

        self.assertEqual([chunk.id for chunk, _ in hits], ["chunk-1"])
        self.assertEqual(mapping[("drive", "guide", 1)].id, "chunk-1")
        load.assert_called_once_with(
            index_dir=snapshot.index_dir,
            corpus_name="second_rec_sparse",
        )

    def test_cache_is_lru_bounded_to_four_snapshot_corpus_entries(self) -> None:
        retrieval, _, _ = _retrieval()
        keys = [
            (_snapshot("snapshot-a"), "corpus-1"),
            (_snapshot("snapshot-a"), "corpus-2"),
            (_snapshot("snapshot-b"), "corpus-1"),
            (_snapshot("snapshot-b"), "corpus-2"),
            (_snapshot("snapshot-c"), "corpus-1"),
        ]

        with patch(
            "kumc_agent.infra.indexing.keyword_inverted_index.load_keyword_index",
            side_effect=lambda **kwargs: object(),
        ) as load:
            for snapshot, corpus_name in keys[:4]:
                retrieval._load_keyword_index_artifact(  # noqa: SLF001
                    snapshot=snapshot,
                    corpus_name=corpus_name,
                )
            retrieval._load_keyword_index_artifact(  # noqa: SLF001
                snapshot=keys[0][0],
                corpus_name=keys[0][1],
            )
            retrieval._load_keyword_index_artifact(  # noqa: SLF001
                snapshot=keys[4][0],
                corpus_name=keys[4][1],
            )
            retrieval._load_keyword_index_artifact(  # noqa: SLF001
                snapshot=keys[1][0],
                corpus_name=keys[1][1],
            )

        self.assertEqual(load.call_count, 6)
        self.assertEqual(
            load.call_args_list[-1].kwargs,
            {
                "index_dir": keys[1][0].index_dir,
                "corpus_name": keys[1][1],
            },
        )

    def test_snapshot_cache_invalidation_clears_keyword_artifacts(self) -> None:
        retrieval, dense, sparse = _retrieval()
        snapshot = _snapshot("snapshot-a")

        with patch(
            "kumc_agent.infra.indexing.keyword_inverted_index.load_keyword_index",
            side_effect=lambda **kwargs: object(),
        ) as load:
            retrieval._load_keyword_index_artifact(  # noqa: SLF001
                snapshot=snapshot,
                corpus_name="corpus",
            )
            retrieval._load_keyword_index_artifact(  # noqa: SLF001
                snapshot=snapshot,
                corpus_name="corpus",
            )
            retrieval.invalidate_snapshot_cache()
            retrieval._load_keyword_index_artifact(  # noqa: SLF001
                snapshot=snapshot,
                corpus_name="corpus",
            )

        self.assertEqual(load.call_count, 2)
        self.assertEqual(dense.invalidations, 1)
        self.assertEqual(sparse.invalidations, 1)

    def test_concurrent_cold_access_loads_artifact_once(self) -> None:
        retrieval, _, _ = _retrieval()
        snapshot = _snapshot("snapshot-a")
        expected = object()
        load_count = 0
        count_lock = threading.Lock()
        start = threading.Barrier(8)

        def load(**kwargs: object) -> object:
            nonlocal load_count
            _ = kwargs
            with count_lock:
                load_count += 1
            time.sleep(0.05)
            return expected

        def read() -> object:
            start.wait()
            return retrieval._load_keyword_index_artifact(  # noqa: SLF001
                snapshot=snapshot,
                corpus_name="corpus",
            )

        with patch(
            "kumc_agent.infra.indexing.keyword_inverted_index.load_keyword_index",
            side_effect=load,
        ):
            with ThreadPoolExecutor(max_workers=8) as executor:
                results = list(executor.map(lambda _: read(), range(8)))

        self.assertEqual(load_count, 1)
        self.assertTrue(all(result is expected for result in results))


if __name__ == "__main__":
    unittest.main()
