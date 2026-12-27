from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.features.indexing.service import IndexingService
from kumc_agent.features.indexing.keyword_payload import (
    build_keyword_index_payload,
    validate_keyword_index_payload,
)


class KeywordPayloadTests(unittest.TestCase):
    def _payload(self) -> dict[str, object]:
        return build_keyword_index_payload(
            docs=[
                {"page_content": "alpha alpha beta", "metadata": {"id": "a"}},
                {"page_content": "beta gamma", "metadata": {"id": "b"}},
            ],
            k1=1.5,
            b=0.75,
            corpus_name="sparse",
            created_at="2026-08-03T00:00:00+00:00",
        )

    def test_builder_emits_complete_consistent_payload(self) -> None:
        payload = self._payload()

        self.assertEqual(payload["doc_lengths"], [3, 2])
        self.assertEqual(payload["avg_doc_len"], 2.5)
        postings = payload["postings"]
        self.assertIsInstance(postings, dict)
        assert isinstance(postings, dict)
        self.assertEqual(postings["alpha"]["entries"], [[0, 2]])
        self.assertEqual(postings["beta"]["entries"], [[0, 1], [1, 1]])
        self.assertEqual(postings["gamma"]["entries"], [[1, 1]])
        validate_keyword_index_payload(payload)

    def test_builder_default_tokenizer_matches_whitespace_fallback(self) -> None:
        payload = build_keyword_index_payload(
            docs=[{"page_content": "Alpha !!! BETA", "metadata": {}}],
            k1=1.5,
            b=0.75,
        )

        self.assertEqual(payload["doc_lengths"], [2])
        self.assertEqual(set(payload["postings"]), {"alpha", "beta"})

    def test_empty_payload_is_valid(self) -> None:
        payload = build_keyword_index_payload(
            docs=[],
            k1=1.5,
            b=0.75,
            created_at="2026-08-03T00:00:00+00:00",
        )

        self.assertEqual(payload["docs"], [])
        self.assertEqual(payload["doc_lengths"], [])
        self.assertEqual(payload["postings"], {})
        self.assertEqual(payload["avg_doc_len"], 0.0)
        validate_keyword_index_payload(payload)

    def test_rejects_missing_required_runtime_fields(self) -> None:
        for field in ("doc_lengths", "postings"):
            with self.subTest(field=field):
                payload = self._payload()
                del payload[field]
                with self.assertRaises(ValueError):
                    validate_keyword_index_payload(payload)

    def test_rejects_doc_length_size_and_average_mismatch(self) -> None:
        payload = self._payload()
        payload["doc_lengths"] = [3]
        with self.assertRaisesRegex(ValueError, "size must match"):
            validate_keyword_index_payload(payload)

        payload = self._payload()
        payload["avg_doc_len"] = 999.0
        with self.assertRaisesRegex(ValueError, "does not match doc_lengths"):
            validate_keyword_index_payload(payload)

    def test_rejects_posting_range_tf_duplicate_and_total_mismatch(self) -> None:
        mutations = (
            ("range", lambda p: p["postings"]["alpha"].update(entries=[[2, 2]])),
            ("tf", lambda p: p["postings"]["alpha"].update(entries=[[0, 0]])),
            (
                "duplicate",
                lambda p: p["postings"]["alpha"].update(entries=[[0, 1], [0, 1]]),
            ),
            ("total", lambda p: p["postings"]["alpha"].update(entries=[[0, 1]])),
        )
        for name, mutate in mutations:
            with self.subTest(name=name):
                payload = self._payload()
                mutate(payload)
                with self.assertRaises(ValueError):
                    validate_keyword_index_payload(payload)

    def test_rejects_non_finite_numbers_and_inconsistent_idf(self) -> None:
        for field in ("k1", "b", "avg_doc_len"):
            with self.subTest(field=field):
                payload = self._payload()
                payload[field] = math.nan
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    validate_keyword_index_payload(payload)

        payload = self._payload()
        payload["postings"]["alpha"]["idf"] = math.inf
        with self.assertRaisesRegex(ValueError, "must be finite"):
            validate_keyword_index_payload(payload)

        payload = self._payload()
        payload["postings"]["alpha"]["idf"] = 123.0
        with self.assertRaisesRegex(ValueError, "idf is inconsistent"):
            validate_keyword_index_payload(payload)

    def test_rejects_non_integer_values_and_duplicate_doc_ids(self) -> None:
        payload = self._payload()
        payload["doc_lengths"] = [True, 2]
        with self.assertRaisesRegex(ValueError, "non-negative integers"):
            validate_keyword_index_payload(payload)

        payload = self._payload()
        payload["postings"]["alpha"]["entries"] = [[0.0, 2]]
        with self.assertRaisesRegex(ValueError, "must be integers"):
            validate_keyword_index_payload(payload)

    def test_rejects_non_json_metadata(self) -> None:
        payload = self._payload()
        payload["docs"][0]["metadata"] = {"invalid": object()}
        with self.assertRaisesRegex(ValueError, "not strict JSON"):
            validate_keyword_index_payload(payload)

    def test_validator_does_not_mutate_payload(self) -> None:
        payload = self._payload()
        before = deepcopy(payload)
        validate_keyword_index_payload(payload)
        self.assertEqual(payload, before)

    def test_indexing_service_fallback_writes_three_runtime_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            service = IndexingService.__new__(IndexingService)
            service._active_index_dir = Path(tmp) / "index"  # type: ignore[attr-defined]
            service._runtime = SimpleNamespace(  # type: ignore[attr-defined]
                features=SimpleNamespace(
                    retrieval=SimpleNamespace(
                        sparse_bm25_k1=1.5,
                        sparse_bm25_b=0.75,
                    )
                )
            )
            service._bm25_index = SimpleNamespace(  # type: ignore[attr-defined]
                _tokenize=lambda text: text.lower().split()
            )

            def _chunk(chunk_id: str, text: str) -> Chunk:
                return Chunk(
                    id=chunk_id,
                    document_id=f"doc-{chunk_id}",
                    text=text,
                    index=0,
                    metadata={
                        "chunk_uid": chunk_id,
                        "chunk_stage": "second_recursive_sparse",
                    },
                )

            service._build_keyword_indexes_payload(  # noqa: SLF001
                sparse_chunks=[_chunk("sparse", "sparse token")],
                sparse_second_chunks=[
                    _chunk("sparse-second", "sparse-second token")
                ],
                second_chunks=[_chunk("second", "second token")],
                k1=1.5,
                b=0.75,
            )

            expected_text = {
                "sparse": "sparse token",
                "sparse_second_rec": "sparse-second token",
                "second_rec_sparse": "second token",
            }
            for corpus_name, text in expected_text.items():
                payload = json.loads(
                    (
                        service._active_index_dir  # type: ignore[attr-defined]
                        / "keyword"
                        / f"{corpus_name}.json"
                    ).read_text(encoding="utf-8")
                )
                validate_keyword_index_payload(payload)
                self.assertEqual(payload["corpus_name"], corpus_name)
                self.assertEqual(payload["docs"][0]["page_content"], text)


if __name__ == "__main__":
    unittest.main()
