from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.infra.embeddings import gemini as gemini_module
from kumc_agent.infra.embeddings import local as local_module
from kumc_agent.utils.hashing import hashed_vector


class _GeminiModels:
    def __init__(self, *, vectors=None, error: Exception | None = None) -> None:
        self._vectors = vectors or []
        self._error = error
        self.calls: list[dict[str, object]] = []

    def embed_content(self, **kwargs):
        self.calls.append(dict(kwargs))
        if self._error is not None:
            raise self._error
        embeddings = [SimpleNamespace(values=vector) for vector in self._vectors]
        return SimpleNamespace(embeddings=embeddings)


class _LocalModel:
    def __init__(self, *, vectors=None, error: Exception | None = None) -> None:
        self._vectors = vectors
        self._error = error
        self.calls: list[dict[str, object]] = []

    def encode(self, payload, **kwargs):
        self.calls.append({"payload": list(payload), **kwargs})
        if self._error is not None:
            raise self._error
        return np.asarray(self._vectors, dtype=np.float32)


class GeminiIndexEmbeddingTests(unittest.TestCase):
    def _embedder(self, *, client, model_name: str = "gemini-embedding"):
        with patch.object(
            gemini_module,
            "_gemini_embedding_client",
            return_value=client,
        ):
            return gemini_module.GeminiEmbedder(
                api_key="test-key",
                model_name=model_name,
                dimensions=3,
                requests_per_minute=0,
            )

    def test_regular_embedding_keeps_hash_fallback_when_client_is_unavailable(self) -> None:
        embedder = self._embedder(client=None)

        actual = embedder.embed_documents(["本文"])

        expected = np.vstack([hashed_vector("本文", dimensions=3)])
        self.assertTrue(np.array_equal(actual, expected))

    def test_index_embedding_rejects_unavailable_client_and_missing_model(self) -> None:
        unavailable = self._embedder(client=None)
        with self.assertRaisesRegex(RuntimeError, "client.*unavailable"):
            unavailable.embed_documents_for_index(["本文"])

        client = SimpleNamespace(models=_GeminiModels(vectors=[[1.0, 0.0, 0.0]]))
        missing_model = self._embedder(client=client, model_name="")
        with self.assertRaisesRegex(RuntimeError, "model.*not configured"):
            missing_model.embed_documents_for_index(["本文"])

    def test_index_embedding_propagates_provider_failure_without_fallback(self) -> None:
        provider_error = ValueError("provider failed")
        models = _GeminiModels(error=provider_error)
        embedder = self._embedder(client=SimpleNamespace(models=models))

        with (
            patch.object(gemini_module, "_gemini_embed_config", return_value=object()),
            patch.object(gemini_module, "wait_for_gemini_rate_limit"),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "Gemini index document embedding failed",
            ) as raised:
                embedder.embed_documents_for_index(["本文"])

        self.assertIs(raised.exception.__cause__, provider_error)

    def test_regular_embedding_still_falls_back_after_provider_failure(self) -> None:
        models = _GeminiModels(error=ValueError("provider failed"))
        embedder = self._embedder(client=SimpleNamespace(models=models))

        with (
            patch.object(gemini_module, "_gemini_embed_config", return_value=object()),
            patch.object(gemini_module, "wait_for_gemini_rate_limit"),
        ):
            with self.assertLogs(gemini_module.logger, level="ERROR"):
                actual = embedder.embed_documents(["本文"])

        expected = np.vstack([hashed_vector("本文", dimensions=3)])
        self.assertTrue(np.array_equal(actual, expected))

    def test_index_embedding_uses_provider_and_normalizes_vectors(self) -> None:
        models = _GeminiModels(vectors=[[3.0, 4.0], [0.0, 2.0]])
        embedder = self._embedder(client=SimpleNamespace(models=models))

        with (
            patch.object(gemini_module, "_gemini_embed_config", return_value="config"),
            patch.object(gemini_module, "wait_for_gemini_rate_limit"),
        ):
            actual = embedder.embed_documents_for_index(["本文", " "])

        self.assertEqual(actual.shape, (2, 3))
        self.assertTrue(np.allclose(np.linalg.norm(actual, axis=1), [1.0, 1.0]))
        self.assertEqual(models.calls[0]["contents"], ["本文", " "])
        self.assertEqual(models.calls[0]["config"], "config")

    def test_empty_index_input_does_not_require_client(self) -> None:
        embedder = self._embedder(client=None)

        actual = embedder.embed_documents_for_index([])

        self.assertEqual(actual.shape, (0, 3))


class LocalIndexEmbeddingTests(unittest.TestCase):
    def _embedder(self, *, model, model_name: str = "local-model"):
        with patch.object(
            local_module,
            "_load_sentence_transformer",
            return_value=model,
        ):
            return local_module.LocalEmbedder(
                model_name=model_name,
                dimensions=3,
            )

    def test_regular_embedding_keeps_hash_fallback_when_model_is_unavailable(self) -> None:
        embedder = self._embedder(model=None)

        actual = embedder.embed_documents(["本文"])

        expected = np.vstack([hashed_vector("本文", dimensions=3)])
        self.assertTrue(np.array_equal(actual, expected))

    def test_index_embedding_rejects_unavailable_and_unconfigured_model(self) -> None:
        unavailable = self._embedder(model=None)
        with self.assertRaisesRegex(RuntimeError, "model.*unavailable"):
            unavailable.embed_documents_for_index(["本文"])

        missing_name = self._embedder(model=object(), model_name="")
        with self.assertRaisesRegex(RuntimeError, "model.*not configured"):
            missing_name.embed_documents_for_index(["本文"])

    def test_index_embedding_propagates_model_failure_without_fallback(self) -> None:
        model_error = ValueError("model failed")
        embedder = self._embedder(model=_LocalModel(error=model_error))

        with self.assertRaisesRegex(
            RuntimeError,
            "Local index document embedding failed",
        ) as raised:
            embedder.embed_documents_for_index(["本文"])

        self.assertIs(raised.exception.__cause__, model_error)

    def test_regular_embedding_still_falls_back_after_model_failure(self) -> None:
        embedder = self._embedder(
            model=_LocalModel(error=ValueError("model failed"))
        )

        with self.assertLogs(local_module.logger, level="ERROR"):
            actual = embedder.embed_documents(["本文"])

        expected = np.vstack([hashed_vector("本文", dimensions=3)])
        self.assertTrue(np.array_equal(actual, expected))

    def test_index_embedding_uses_model_and_preserves_e5_document_prefix(self) -> None:
        model = _LocalModel(vectors=[[3.0, 4.0]])
        embedder = self._embedder(
            model=model,
            model_name="multilingual-e5-test",
        )

        actual = embedder.embed_documents_for_index(["本文"])

        self.assertEqual(actual.shape, (1, 3))
        self.assertTrue(np.allclose(np.linalg.norm(actual, axis=1), [1.0]))
        self.assertEqual(model.calls[0]["payload"], ["document: 本文"])
        self.assertTrue(model.calls[0]["normalize_embeddings"])
        self.assertTrue(model.calls[0]["convert_to_numpy"])

    def test_empty_index_input_does_not_require_model(self) -> None:
        embedder = self._embedder(model=None)

        actual = embedder.embed_documents_for_index([])

        self.assertEqual(actual.shape, (0, 3))


if __name__ == "__main__":
    unittest.main()
