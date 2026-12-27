from __future__ import annotations

from functools import lru_cache
from collections import OrderedDict
import hashlib
import logging
import threading

import numpy as np

from kumc_agent.domain.ports.embedders import EmbedderPort
from kumc_agent.domain.cancellation import OperationCancelled
from kumc_agent.utils.operation_budget import current_budget
from kumc_agent.infra.llm.gemini_rate_limit import wait_for_gemini_rate_limit
from kumc_agent.utils.hashing import hashed_vector
from kumc_agent.utils.search_trace import trace_event, traced_operation
from kumc_agent.utils.evaluation_budget import (
    EvaluationHalted, current_evaluation_budget, text_token_ceiling,
)

logger = logging.getLogger(__name__)


class GeminiEmbedder(EmbedderPort):
    _BATCH_SIZE = 96

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        dimensions: int = 256,
        requests_per_minute: int = 60,
        limiter_name: str | None = None,
        document_cache_max_entries: int = 0,
    ) -> None:
        self._api_key = api_key
        self._model_name = model_name
        self._dimensions = max(1, dimensions)
        self._requests_per_minute = max(0, int(requests_per_minute))
        self._limiter_name = (limiter_name or "").strip()
        self._client = _gemini_embedding_client(api_key)
        self._document_cache_max_entries = max(0, int(document_cache_max_entries))
        self._document_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._document_cache_lock = threading.RLock()

    @traced_operation("embedding.query")
    def embed_query(self, text: str) -> np.ndarray:
        query = _normalize_embedding_text(text)
        trace_event("embedding.request", provider="gemini", model=self._model_name,
                    task_type="RETRIEVAL_QUERY", texts=1, characters=len(query))
        if self._client is None or not self._model_name:
            if current_evaluation_budget() is not None:
                current_evaluation_budget().stop("embedding_provider_unavailable")
                raise EvaluationHalted("embedding_provider_unavailable")
            if current_budget() is not None:
                raise RuntimeError("Gemini query embedding is unavailable")
            trace_event("embedding.fallback", reason="provider_unconfigured", backend="hashed")
            return hashed_vector(query, dimensions=self._dimensions)
        try:
            wait_for_gemini_rate_limit(
                max_requests_per_minute=self._requests_per_minute,
                limiter_name=self._limiter_name,
                cancel_token=current_budget(),
            )
            response = self._embed_content_budgeted(
                model=self._model_name,
                contents=[query],
                config=_gemini_embed_config(
                    task_type="RETRIEVAL_QUERY",
                    dimensions=self._dimensions,
                ),
            )
            vectors = _extract_gemini_embedding_vectors(response)
            if not vectors:
                raise RuntimeError("empty embedding response")
            resized = _resize_and_normalize(np.asarray(vectors, dtype=np.float32), dimensions=self._dimensions)
            return resized[0]
        except OperationCancelled:
            raise
        except Exception as exc:
            if current_evaluation_budget() is not None:
                current_evaluation_budget().stop("embedding_error:" + type(exc).__name__)
                raise EvaluationHalted("embedding_error:" + type(exc).__name__) from exc
            if current_budget() is not None:
                raise
            trace_event("embedding.fallback", reason=type(exc).__name__, backend="hashed")
            logger.exception(
                "Gemini query embedding failed. Falling back to hashed embedding."
            )
            return hashed_vector(query, dimensions=self._dimensions)

    @traced_operation("embedding.documents")
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dimensions), dtype=np.float32)
        if self._client is None or not self._model_name:
            if current_budget() is not None:
                raise RuntimeError("Gemini document embedding is unavailable")
            trace_event("embedding.fallback", reason="provider_unconfigured", backend="hashed")
            return np.vstack([hashed_vector(text, dimensions=self._dimensions) for text in texts])
        try:
            return self._embed_documents_with_provider(texts)
        except OperationCancelled:
            raise
        except Exception as exc:
            if current_budget() is not None:
                raise
            trace_event("embedding.fallback", reason=type(exc).__name__, backend="hashed")
            logger.exception(
                "Gemini document embeddings failed. Falling back to hashed embeddings."
            )
            return np.vstack([hashed_vector(text, dimensions=self._dimensions) for text in texts])

    def embed_documents_for_index(self, texts: list[str]) -> np.ndarray:
        """Embed index documents without silently changing the vector backend."""

        if not texts:
            return np.empty((0, self._dimensions), dtype=np.float32)
        if not str(self._model_name or "").strip():
            raise RuntimeError(
                "Gemini embedding model is not configured for index build"
            )
        if self._client is None:
            raise RuntimeError(
                "Gemini embedding client is unavailable for index build"
            )
        try:
            return self._embed_documents_with_provider(texts)
        except Exception as exc:
            raise RuntimeError("Gemini index document embedding failed") from exc

    def _embed_documents_with_provider(self, texts: list[str]) -> np.ndarray:
        trace_event("embedding.request", provider="gemini", model=self._model_name,
                    task_type="RETRIEVAL_DOCUMENT", texts=len(texts),
                    characters=sum(len(text) for text in texts))
        if self._client is None:
            raise RuntimeError("Gemini embedding client is unavailable")
        if not str(self._model_name or "").strip():
            raise RuntimeError("Gemini embedding model is not configured")
        normalized = [_normalize_embedding_text(text) for text in texts]
        if not self._document_cache_max_entries:
            return self._request_document_vectors(normalized)
        # This instance fixes provider/model/dimensions/task. Only vectors are
        # cached; candidates and access checks are still recomputed per query.
        keys = [hashlib.sha256(text.encode()).hexdigest() for text in normalized]
        with self._document_cache_lock:
            existing = {key: self._document_cache[key] for key in keys if key in self._document_cache}
            missing = dict.fromkeys(key for key in keys if key not in existing)
            by_key = dict(zip(keys, normalized))
            if missing:
                fresh = self._request_document_vectors([by_key[key] for key in missing])
                if not bool(np.isfinite(fresh).all()):
                    raise RuntimeError("Embedding provider returned non-finite values")
                existing.update(zip(missing, fresh))
            for key in keys:
                self._document_cache[key] = existing[key].copy()
                self._document_cache.move_to_end(key)
            while len(self._document_cache) > self._document_cache_max_entries:
                self._document_cache.popitem(last=False)
            trace_event("embedding.document_cache", hits=len(keys) - len(missing), misses=len(missing))
            return np.stack([existing[key] for key in keys]).copy()

    def _request_document_vectors(self, normalized: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(normalized), self._BATCH_SIZE):
            batch = normalized[i : i + self._BATCH_SIZE]
            wait_for_gemini_rate_limit(
                max_requests_per_minute=self._requests_per_minute,
                limiter_name=self._limiter_name,
                cancel_token=current_budget(),
            )
            response = self._embed_content_budgeted(
                model=self._model_name,
                contents=batch,
                config=_gemini_embed_config(
                    task_type="RETRIEVAL_DOCUMENT",
                    dimensions=self._dimensions,
                ),
            )
            vectors.extend(_extract_gemini_embedding_vectors(response))
        if len(vectors) != len(normalized):
            raise RuntimeError(
                "Gemini embedding response count mismatch "
                f"(requested={len(normalized)} got={len(vectors)})"
            )
        return _resize_and_normalize(
            np.asarray(vectors, dtype=np.float32),
            dimensions=self._dimensions,
        )

    def _embed_content_budgeted(self, **kwargs):
        spending = current_evaluation_budget()
        reservation = spending.reserve("gemini", self._model_name,
                                       text_token_ceiling(kwargs["contents"]), 0) if spending else None
        try:
            response = self._client.models.embed_content(**kwargs)
            if reservation:
                usage = getattr(response, "usage_metadata", None)
                count = getattr(usage, "prompt_token_count", None) if usage else None
                reservation.finish(count, 0 if isinstance(count, int) else None)
            return response
        except Exception as exc:
            if reservation:
                reservation.fail(exc)
                raise EvaluationHalted(spending.summary()["stop_reason"]) from exc
            raise


def _normalize_embedding_text(text: str | None) -> str:
    value = text if text else " "
    return value if value.strip() else " "


def _extract_gemini_embedding_vectors(response) -> list[list[float]]:
    embeddings = getattr(response, "embeddings", None) or []
    if not embeddings:
        single = getattr(response, "embedding", None)
        if single is not None:
            embeddings = [single]
    vectors: list[list[float]] = []
    for embedding in embeddings:
        values = getattr(embedding, "values", None) or []
        vectors.append([float(value) for value in values])
    return vectors


def _gemini_embed_config(*, task_type: str, dimensions: int):
    from google import genai

    kwargs = {"task_type": task_type}
    budget = current_budget()
    if budget is not None:
        kwargs["http_options"] = genai.types.HttpOptions(
            timeout=max(1, int(budget.remaining() * 1000)),
            retry_options=genai.types.HttpRetryOptions(attempts=1),
        )
    elif current_evaluation_budget() is not None:
        kwargs["http_options"] = genai.types.HttpOptions(
            timeout=120000, retry_options=genai.types.HttpRetryOptions(attempts=1),
        )
    if dimensions > 0:
        kwargs["output_dimensionality"] = int(dimensions)
    try:
        return genai.types.EmbedContentConfig(**kwargs)
    except TypeError:
        kwargs.pop("output_dimensionality", None)
        return genai.types.EmbedContentConfig(**kwargs)


@lru_cache(maxsize=1)
def _gemini_embedding_client(api_key: str):
    resolved = (api_key or "").strip()
    if not resolved:
        logger.warning(
            "Gemini API key is not configured. Falling back to hashed embeddings."
        )
        return None
    try:
        from google import genai
    except Exception:
        logger.exception(
            "google-genai import failed. Falling back to hashed embeddings."
        )
        return None
    try:
        return genai.Client(api_key=resolved)
    except Exception:
        logger.exception(
            "Failed to initialize Gemini embedding client. Falling back to hashed embeddings."
        )
        return None


def _resize_and_normalize(vectors: np.ndarray, *, dimensions: int) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise ValueError("embedding result must be 2D")
    current_dim = int(matrix.shape[1])
    if current_dim > dimensions:
        matrix = matrix[:, :dimensions]
    elif current_dim < dimensions:
        pad = np.zeros((matrix.shape[0], dimensions - current_dim), dtype=np.float32)
        matrix = np.hstack([matrix, pad])
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms
