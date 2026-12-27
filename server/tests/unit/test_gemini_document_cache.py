from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from kumc_agent.infra.embeddings.gemini import GeminiEmbedder


class GeminiDocumentCacheTests(unittest.TestCase):
    def make_embedder(self, capacity=2):
        client = MagicMock()
        def embed(**kw):
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[len(t), 1.0]) for t in kw["contents"]])
        client.models.embed_content.side_effect = embed
        with patch("kumc_agent.infra.embeddings.gemini._gemini_embedding_client", return_value=client):
            e = GeminiEmbedder(api_key="test", model_name="gemini-embedding-001", dimensions=2,
                               requests_per_minute=0, document_cache_max_entries=capacity)
        return e, client

    def test_same_content_reused_but_edits_and_eviction_trigger_provider(self):
        e, client = self.make_embedder()
        first = e.embed_documents_for_index(["a", "bb"])
        first[:] = 0  # Caller mutations must not poison the cache.
        result = e.embed_documents_for_index(["bb", "a"])
        self.assertTrue(np.any(result))
        self.assertEqual(client.models.embed_content.call_count, 1)
        e.embed_documents_for_index(["ccc"])
        e.embed_documents_for_index(["bb"])
        self.assertEqual(client.models.embed_content.call_count, 3)

    def test_concurrent_requests_deduplicate_and_task_types_do_not_mix(self):
        e, client = self.make_embedder()
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(e.embed_documents_for_index, [["a"], ["a"]]))
        np.testing.assert_array_equal(results[0], results[1])
        self.assertEqual(client.models.embed_content.call_count, 1)
        e.embed_query("a")
        self.assertEqual(client.models.embed_content.call_count, 2)

    def test_provider_failure_is_never_cached(self):
        e, client = self.make_embedder()
        provider = client.models.embed_content.side_effect
        client.models.embed_content.side_effect = RuntimeError("temporary")
        with self.assertRaises(RuntimeError):
            e.embed_documents_for_index(["a"])
        client.models.embed_content.side_effect = provider
        e.embed_documents_for_index(["a"])
        self.assertEqual(client.models.embed_content.call_count, 2)


if __name__ == "__main__":
    unittest.main()
