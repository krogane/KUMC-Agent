from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.features.indexing.embedding_cache import (
    FileIndexEmbeddingCache,
    IndexEmbeddingRecord,
)
from kumc_agent.features.indexing.service import IndexingService
from kumc_agent.utils.hashing import stable_hash


class _Embedder:
    def __init__(self, *, dimensions: int = 3) -> None:
        self.dimensions = dimensions
        self.calls: list[list[str]] = []

    def embed_documents(self, texts):
        batch = [str(text) for text in texts]
        self.calls.append(batch)
        vectors: list[list[float]] = []
        for text in batch:
            base = float(len(text) % 10)
            vectors.append(
                [base + float(index) for index in range(self.dimensions)]
            )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text):
        _ = text
        return np.ones(self.dimensions, dtype=np.float32)


class _NonFiniteEmbedder(_Embedder):
    def embed_documents(self, texts):
        batch = [str(text) for text in texts]
        self.calls.append(batch)
        return np.full((len(batch), self.dimensions), np.nan, dtype=np.float32)


class IncrementalEmbeddingTests(unittest.TestCase):
    def _service(
        self,
        root: Path,
        *,
        embedder: _Embedder,
        provider: str = "local",
        model: str = "test-model",
        enabled: bool = True,
    ) -> IndexingService:
        runtime = SimpleNamespace(
            app=SimpleNamespace(
                data_dir=root / "data",
                index_dir=root / "index",
            ),
            providers=SimpleNamespace(
                embeddings=SimpleNamespace(
                    provider=provider,
                    model=model,
                    dimensions=embedder.dimensions,
                )
            ),
            indexing=SimpleNamespace(
                embedding_cache=SimpleNamespace(
                    enabled=enabled,
                    compact_after_publish=True,
                    force_reembed_on_full_rebuild=True,
                )
            ),
        )
        return IndexingService(
            storage=object(),  # type: ignore[arg-type]
            embedder=embedder,
            faiss_index=object(),  # type: ignore[arg-type]
            bm25_index=object(),  # type: ignore[arg-type]
            raw_dir=root / "raw",
            app_config=runtime,
            embedding_cache=FileIndexEmbeddingCache(
                root / "cache" / "index_embeddings"
            ),
        )

    @staticmethod
    def _chunk(
        chunk_id: str,
        *,
        text: str,
        acl_hash: str = "acl-1",
    ) -> Chunk:
        return Chunk(
            id=chunk_id,
            document_id="doc-1",
            text=text,
            index=0,
            metadata={
                "source_type": "docs",
                "source_file_name": "docs/example.md",
                "access_scope": {
                    "visibility": "allowed_guilds",
                    "source_acl_hash": acl_hash,
                },
            },
        )

    def test_reuses_cached_vector_for_same_text_and_acl_only_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            embedder = _Embedder()
            service = self._service(root, embedder=embedder)

            first = service._embed_index_chunks(  # noqa: SLF001
                index_chunks=[self._chunk("c1", text="同じ本文です。")],
                full_rebuild=False,
            )
            second = service._embed_index_chunks(  # noqa: SLF001
                index_chunks=[
                    self._chunk("c1", text="同じ本文です。", acl_hash="acl-2")
                ],
                full_rebuild=False,
            )

            self.assertEqual(first.metadata["embedded_chunks"], 1)
            self.assertEqual(second.metadata["embedded_chunks"], 0)
            self.assertEqual(second.metadata["reused_chunks"], 1)
            self.assertEqual(second.metadata["cache_misses"], 0)
            self.assertEqual(len(embedder.calls), 1)
            self.assertTrue(np.array_equal(first.matrix, second.matrix))

    def test_embeds_only_chunk_whose_embedding_text_changed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            embedder = _Embedder()
            service = self._service(root, embedder=embedder)
            service._embed_index_chunks(  # noqa: SLF001
                index_chunks=[
                    self._chunk("c1", text="本文1"),
                    self._chunk("c2", text="本文2"),
                ],
                full_rebuild=False,
            )

            changed = service._embed_index_chunks(  # noqa: SLF001
                index_chunks=[
                    self._chunk("c1", text="本文1"),
                    self._chunk("c2", text="変更後の本文2"),
                ],
                full_rebuild=False,
            )

            self.assertEqual(changed.metadata["embedded_chunks"], 1)
            self.assertEqual(changed.metadata["reused_chunks"], 1)
            self.assertEqual(changed.metadata["cache_misses"], 1)
            self.assertEqual(embedder.calls[-1], ["変更後の本文2"])

    def test_provider_model_and_dimension_are_cache_key_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first_embedder = _Embedder(dimensions=3)
            self._service(
                root,
                embedder=first_embedder,
                provider="local",
                model="model-a",
            )._embed_index_chunks(  # noqa: SLF001
                index_chunks=[self._chunk("c1", text="同じ本文です。")],
                full_rebuild=False,
            )

            changed_model_embedder = _Embedder(dimensions=3)
            changed_model = self._service(
                root,
                embedder=changed_model_embedder,
                provider="local",
                model="model-b",
            )._embed_index_chunks(  # noqa: SLF001
                index_chunks=[self._chunk("c1", text="同じ本文です。")],
                full_rebuild=False,
            )
            changed_provider_embedder = _Embedder(dimensions=3)
            changed_provider = self._service(
                root,
                embedder=changed_provider_embedder,
                provider="gemini",
                model="model-a",
            )._embed_index_chunks(  # noqa: SLF001
                index_chunks=[self._chunk("c1", text="同じ本文です。")],
                full_rebuild=False,
            )
            changed_dimension_embedder = _Embedder(dimensions=4)
            changed_dimension = self._service(
                root,
                embedder=changed_dimension_embedder,
                provider="local",
                model="model-a",
            )._embed_index_chunks(  # noqa: SLF001
                index_chunks=[self._chunk("c1", text="同じ本文です。")],
                full_rebuild=False,
            )

            self.assertEqual(changed_model.metadata["embedded_chunks"], 1)
            self.assertEqual(changed_model.metadata["reused_chunks"], 0)
            self.assertEqual(changed_provider.metadata["embedded_chunks"], 1)
            self.assertEqual(changed_provider.metadata["reused_chunks"], 0)
            self.assertEqual(changed_dimension.metadata["embedded_chunks"], 1)
            self.assertEqual(changed_dimension.matrix.shape, (1, 4))

    def test_full_rebuild_bypasses_cache_when_configured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            embedder = _Embedder()
            service = self._service(root, embedder=embedder)
            chunks = [self._chunk("c1", text="同じ本文です。")]
            service._embed_index_chunks(  # noqa: SLF001
                index_chunks=chunks,
                full_rebuild=False,
            )
            cache = service._embedding_cache  # noqa: SLF001
            self.assertIsInstance(cache, FileIndexEmbeddingCache)
            cache_path = cache._path(  # noqa: SLF001
                provider="local",
                model="test-model",
                dimensions=3,
            )
            cache_path.write_bytes(b"\xff\xfe corrupt cache")

            rebuilt = service._embed_index_chunks(  # noqa: SLF001
                index_chunks=chunks,
                full_rebuild=True,
            )

            self.assertEqual(rebuilt.metadata["embedded_chunks"], 1)
            self.assertEqual(rebuilt.metadata["reused_chunks"], 0)
            self.assertEqual(rebuilt.metadata["forced_reembed_chunks"], 1)
            self.assertTrue(rebuilt.metadata["force_reembed"])
            self.assertEqual(rebuilt.metadata["cache_write"], "atomic_replace")
            self.assertEqual(len(embedder.calls), 2)
            loaded = cache.load(
                provider="local",
                model="test-model",
                dimensions=3,
            )
            self.assertEqual(loaded.invalid_records, 0)
            self.assertEqual(set(loaded.records), set(rebuilt.cache_keys))

            reused = service._embed_index_chunks(  # noqa: SLF001
                index_chunks=chunks,
                full_rebuild=False,
            )
            self.assertEqual(reused.metadata["embedded_chunks"], 0)
            self.assertEqual(reused.metadata["reused_chunks"], 1)
            self.assertEqual(len(embedder.calls), 2)

    def test_invalid_dimension_and_non_finite_cache_records_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            embedder = _Embedder()
            service = self._service(root, embedder=embedder)
            chunk = self._chunk("c1", text="本文")
            dense_text = service._chunk_embedding_text_for_dense(chunk)  # noqa: SLF001
            cache = service._embedding_cache  # noqa: SLF001
            self.assertIsInstance(cache, FileIndexEmbeddingCache)
            cache_path = cache._path(  # noqa: SLF001
                provider="local",
                model="test-model",
                dimensions=3,
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            invalid_dimension = IndexEmbeddingRecord(
                provider="local",
                model="test-model",
                dimensions=2,
                chunk_id=chunk.id,
                embedding_text_hash=stable_hash(dense_text),
                vector=np.array([1.0, 2.0, 3.0], dtype=np.float32),
            ).as_payload()
            non_finite = IndexEmbeddingRecord(
                provider="local",
                model="test-model",
                dimensions=3,
                chunk_id=chunk.id,
                embedding_text_hash=stable_hash(dense_text),
                vector=np.array([1.0, np.nan, 3.0], dtype=np.float32),
            ).as_payload()
            checksum_mismatch = IndexEmbeddingRecord(
                provider="local",
                model="test-model",
                dimensions=3,
                chunk_id=chunk.id,
                embedding_text_hash=stable_hash(dense_text),
                vector=np.array([1.0, 2.0, 3.0], dtype=np.float32),
            ).as_payload()
            checksum_mismatch["vector"] = [3.0, 2.0, 1.0]
            checksumless = IndexEmbeddingRecord(
                provider="local",
                model="test-model",
                dimensions=3,
                chunk_id=chunk.id,
                embedding_text_hash=stable_hash(dense_text),
                vector=np.array([1.0, 2.0, 3.0], dtype=np.float32),
            ).as_payload()
            checksumless.pop("vector_sha256")
            cache_path.write_text(
                "{not-json}\n"
                + json.dumps(invalid_dimension, ensure_ascii=False)
                + "\n"
                + json.dumps(non_finite, ensure_ascii=False)
                + "\n"
                + json.dumps(checksum_mismatch, ensure_ascii=False)
                + "\n"
                + json.dumps(checksumless, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )

            result = service._embed_index_chunks(  # noqa: SLF001
                index_chunks=[chunk],
                full_rebuild=False,
            )

            self.assertEqual(result.metadata["cache_invalid"], 5)
            self.assertEqual(result.metadata["embedded_chunks"], 1)
            self.assertEqual(result.metadata["reused_chunks"], 0)
            self.assertEqual(len(embedder.calls), 1)

    def test_invalid_utf8_cache_record_is_treated_as_a_miss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            embedder = _Embedder()
            service = self._service(root, embedder=embedder)
            cache = service._embedding_cache  # noqa: SLF001
            self.assertIsInstance(cache, FileIndexEmbeddingCache)
            cache_path = cache._path(  # noqa: SLF001
                provider="local",
                model="test-model",
                dimensions=3,
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(b"\xff\xfe\n")

            result = service._embed_index_chunks(  # noqa: SLF001
                index_chunks=[self._chunk("c1", text="本文")],
                full_rebuild=False,
            )

            self.assertEqual(result.metadata["cache_invalid"], 1)
            self.assertEqual(result.metadata["embedded_chunks"], 1)
            self.assertEqual(result.metadata["reused_chunks"], 0)
            self.assertEqual(len(embedder.calls), 1)

    def test_non_finite_embedder_output_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            embedder = _NonFiniteEmbedder()
            service = self._service(root, embedder=embedder)

            with self.assertRaisesRegex(ValueError, "finite"):
                service._embed_index_chunks(  # noqa: SLF001
                    index_chunks=[self._chunk("c1", text="本文")],
                    full_rebuild=False,
                )

    def test_cache_can_be_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            embedder = _Embedder()
            service = self._service(root, embedder=embedder, enabled=False)
            chunks = [self._chunk("c1", text="同じ本文です。")]
            service._embed_index_chunks(  # noqa: SLF001
                index_chunks=chunks,
                full_rebuild=False,
            )
            second = service._embed_index_chunks(  # noqa: SLF001
                index_chunks=chunks,
                full_rebuild=False,
            )

            self.assertFalse(second.metadata["enabled"])
            self.assertEqual(second.metadata["reason"], "cache_disabled")
            self.assertEqual(len(embedder.calls), 2)

    def test_empty_chunk_list_does_not_call_embedder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            embedder = _Embedder(dimensions=4)
            service = self._service(root, embedder=embedder)

            result = service._embed_index_chunks(  # noqa: SLF001
                index_chunks=[],
                full_rebuild=False,
            )

            self.assertEqual(result.matrix.shape, (0, 4))
            self.assertEqual(result.metadata["total_chunks"], 0)
            self.assertEqual(result.metadata["embedded_chunks"], 0)
            self.assertEqual(result.metadata["reused_chunks"], 0)
            self.assertEqual(result.cache_keys, tuple())
            self.assertEqual(embedder.calls, [])
            manifest_path = root / str(result.metadata["manifest_path"])
            self.assertTrue(manifest_path.is_file())
            self.assertEqual(manifest_path.read_text(encoding="utf-8"), "")

    def test_compaction_keeps_active_records_and_removes_other_cache_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = FileIndexEmbeddingCache(root / "cache")
            active = IndexEmbeddingRecord(
                provider="local",
                model="model-a",
                dimensions=2,
                chunk_id="active",
                embedding_text_hash="hash-active",
                vector=np.array([1.0, 0.0], dtype=np.float32),
            )
            stale = IndexEmbeddingRecord(
                provider="local",
                model="model-a",
                dimensions=2,
                chunk_id="stale",
                embedding_text_hash="hash-stale",
                vector=np.array([0.0, 1.0], dtype=np.float32),
            )
            old_model = IndexEmbeddingRecord(
                provider="local",
                model="model-old",
                dimensions=2,
                chunk_id="old",
                embedding_text_hash="hash-old",
                vector=np.array([0.5, 0.5], dtype=np.float32),
            )
            cache.save((active, stale, old_model))

            compacted = cache.compact((active.key,))

            self.assertEqual(compacted["status"], "succeeded")
            self.assertEqual(compacted["kept_records"], 1)
            self.assertEqual(compacted["removed_files"], 1)
            loaded = cache.load(provider="local", model="model-a", dimensions=2)
            self.assertEqual(set(loaded.records), {active.key})
            self.assertFalse(
                cache._path(  # noqa: SLF001
                    provider="local",
                    model="model-old",
                    dimensions=2,
                ).exists()
            )

            emptied = cache.compact(tuple())
            self.assertEqual(emptied["status"], "succeeded")
            self.assertEqual(emptied["removed_files"], 1)
            self.assertEqual(list(cache.cache_dir.glob("*.jsonl")), [])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks are unavailable")
    def test_cache_identity_symlink_is_rejected_without_writing_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = FileIndexEmbeddingCache(root / "cache")
            cache.cache_dir.mkdir(parents=True)
            record = IndexEmbeddingRecord(
                provider="local",
                model="model-a",
                dimensions=2,
                chunk_id="chunk-1",
                embedding_text_hash="text-hash",
                vector=np.array([1.0, 0.0], dtype=np.float32),
            )
            external = root / "outside-cache.jsonl"
            external.write_text("do not modify\n", encoding="utf-8")
            cache_path = cache._path(  # noqa: SLF001
                provider="local",
                model="model-a",
                dimensions=2,
            )
            cache_path.symlink_to(external)
            operations = {
                "load": lambda: cache.load(
                    provider="local",
                    model="model-a",
                    dimensions=2,
                ),
                "save": lambda: cache.save((record,)),
                "replace": lambda: cache.replace(
                    provider="local",
                    model="model-a",
                    dimensions=2,
                    records=(record,),
                ),
                "compact": lambda: cache.compact((record.key,)),
            }

            for operation_name, operation in operations.items():
                with self.subTest(operation=operation_name):
                    with self.assertRaisesRegex(ValueError, "symbolic link"):
                        operation()
                    self.assertEqual(
                        external.read_text(encoding="utf-8"),
                        "do not modify\n",
                    )

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks are unavailable")
    def test_cache_directory_symlink_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            external = root / "outside-cache"
            external.mkdir()
            cache_dir = root / "cache-link"
            cache_dir.symlink_to(external, target_is_directory=True)
            cache = FileIndexEmbeddingCache(cache_dir)
            record = IndexEmbeddingRecord(
                provider="local",
                model="model-a",
                dimensions=2,
                chunk_id="chunk-1",
                embedding_text_hash="text-hash",
                vector=np.array([1.0, 0.0], dtype=np.float32),
            )
            operations = {
                "load": lambda: cache.load(
                    provider="local",
                    model="model-a",
                    dimensions=2,
                ),
                "save": lambda: cache.save((record,)),
                "replace": lambda: cache.replace(
                    provider="local",
                    model="model-a",
                    dimensions=2,
                    records=(record,),
                ),
                "compact": lambda: cache.compact((record.key,)),
            }

            for operation_name, operation in operations.items():
                with self.subTest(operation=operation_name):
                    with self.assertRaisesRegex(ValueError, "directory.*symbolic link"):
                        operation()
                    self.assertEqual(list(external.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
