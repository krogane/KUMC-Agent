"""Correlate search stages without logging questions, source text, or credentials."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import wraps
import fcntl
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Callable, Iterator, ParamSpec, Sequence, TypeVar
from uuid import uuid4

from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.chunk import Chunk

logger = logging.getLogger(__name__)
_P = ParamSpec("_P")
_T = TypeVar("_T")


def text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class SearchTraceRecorder:
    """Bounded JSONL sink shared by the entry point and its worker threads.

    The separate lock file stays stable across rotations, including when two
    processes use the same destination. A logging failure never fails a query.
    """

    def __init__(self, path: Path, *, runtime_fingerprint: str = "",
                 max_bytes: int = 20_000_000, backup_count: int = 3) -> None:
        self.path = path
        self.runtime_fingerprint = runtime_fingerprint
        self.max_bytes = max(1, max_bytes)
        self.backup_count = max(1, backup_count)
        self._lock = threading.Lock()
        self._failure_reported = False

    def write(self, payload: dict[str, object]) -> None:
        try:
            line = (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode()
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                lock_fd = os.open(str(self.path) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
                with os.fdopen(lock_fd, "a") as lock_file:
                    fcntl.flock(lock_file, fcntl.LOCK_EX)
                    if self.path.exists() and self.path.stat().st_size + len(line) > self.max_bytes:
                        for index in range(self.backup_count, 0, -1):
                            source = self.path if index == 1 else Path(f"{self.path}.{index - 1}")
                            if source.exists():
                                source.replace(Path(f"{self.path}.{index}"))
                    fd = os.open(self.path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
                    with os.fdopen(fd, "ab") as output:
                        output.write(line)
        except Exception as exc:
            if not self._failure_reported:
                self._failure_reported = True
                logger.warning("Search trace unavailable; answering continues. error_type=%s", type(exc).__name__)


@dataclass(frozen=True)
class TraceContext:
    request_id: str
    span_id: str
    recorder: SearchTraceRecorder | None


_CONTEXT: ContextVar[TraceContext | None] = ContextVar("search_trace", default=None)


def current_trace() -> TraceContext | None:
    return _CONTEXT.get()


def trace_enabled() -> bool:
    context = current_trace()
    return context is not None and context.recorder is not None


@contextmanager
def bind_trace(context: TraceContext | None) -> Iterator[None]:
    """Explicit propagation across a trusted worker boundary, never tool input."""
    token = _CONTEXT.set(context)
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def trace_event(event: str, **fields: object) -> None:
    context = current_trace()
    if context is None or context.recorder is None:
        return
    context.recorder.write({
        **fields,
        "schema_version": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": context.request_id,
        "span_id": context.span_id,
        "runtime_fingerprint": context.recorder.runtime_fingerprint,
        "event": event,
    })


@contextmanager
def trace_span(name: str, *, recorder: SearchTraceRecorder | None = None,
               **fields: object) -> Iterator[TraceContext]:
    parent = current_trace()
    context = TraceContext(
        request_id=parent.request_id if parent else uuid4().hex,
        span_id=uuid4().hex,
        recorder=parent.recorder if parent else recorder,
    )
    with bind_trace(context):
        start = time.perf_counter()
        trace_event(name + ".start", parent_span_id=parent.span_id if parent else None, **fields)
        try:
            yield context
        except BaseException as exc:
            trace_event(name + ".error", error_type=type(exc).__name__)
            raise
        finally:
            trace_event(name + ".end", elapsed_ms=round((time.perf_counter() - start) * 1000, 3))


def trace_chunks(event: str, chunks: Sequence[Chunk], *,
                 scores: Sequence[float] | None = None, **fields: object) -> None:
    if not trace_enabled():
        return
    candidates = []
    for rank, chunk in enumerate(chunks, 1):
        metadata = chunk.metadata or {}
        item: dict[str, object] = {
            "rank": rank, "chunk_id": chunk.id, "document_id": chunk.document_id,
            "text_sha256": text_hash(chunk.text), "characters": len(chunk.text),
            "provenance": {key: metadata[key] for key in (
                "source_type", "drive_file_id", "first_message_id", "message_id",
                "chunk_stage", "parent_chunk_id", "source_date", "first_message_date",
                "message_timestamp", "drive_modified_time", "source_revision",
                "source_checksum", "source_sync_id",
                "event_type", "event_year", "event_year_candidates", "event_year_status",
                "extraction_status",
                "publication_year", "last_message_date",
            ) if key in metadata},
        }
        if scores is not None:
            score = float(scores[rank - 1])
            item["score"] = score if math.isfinite(score) else None
        candidates.append(item)
    trace_event(event, candidates=candidates, **fields)


def traced_operation(name: str) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]:
    def decorate(function: Callable[_P, _T]) -> Callable[_P, _T]:
        @wraps(function)
        def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _T:
            with trace_span(name):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def traced_answer(answer: Answer) -> Answer:
    context = current_trace()
    if context is None:
        return answer
    trace_event(
        "answer", route=answer.route, answer_sha256=text_hash(answer.text),
        characters=len(answer.text),
        sources=[{"id": s.id, "uri_sha256": text_hash(s.uri)} for s in answer.sources],
        fallback=bool(answer.metadata.get("openclaw_fallback")),
    )
    prompt = answer.metadata.get("llm_prompt")
    if isinstance(prompt, dict):
        trace_event("generation.prompt", **{
            key + "_sha256": text_hash(str(prompt[key]))
            for key in ("system_prompt", "user_prompt") if key in prompt
        })
    return replace(answer, metadata={**answer.metadata, "request_id": context.request_id})
