from __future__ import annotations

from kumc_agent.utils.operation_budget import RetryAllowance, bind_retry_allowance

import atexit
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
import logging
from pathlib import Path
import secrets
import socket
import tempfile
import threading
import time
from typing import Callable, Iterator, Mapping

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.domain.models.source import Source
from kumc_agent.utils.reference_time import reference_now
from kumc_agent.features.indexing.paths import IndexSnapshot, IndexSnapshotResolver
from kumc_agent.infra.openclaw.rag_worker_protocol import (
    MAX_QUERY_CHARACTERS as _MAX_QUERY_CHARACTERS,
    MAX_REQUEST_BYTES as _MAX_REQUEST_BYTES,
    PROTOCOL_VERSION as _PROTOCOL_VERSION,
    RAG_WORKER_CAPABILITY_ENV,
    RAG_WORKER_SOCKET_ENV,
    RAG_WORKER_TIMEOUT_ENV,
    SOCKET_DIRECTORY_PREFIX as _SOCKET_DIRECTORY_PREFIX,
    SOCKET_FILE_NAME as _SOCKET_FILE_NAME,
    RagWorkerClientError,
    error_response as _error_response,
    receive_json_message as _receive_json_message,
    send_json_message as _send_json_message,
)
from kumc_agent.usecases.chat.answer import ChatAnswerUsecase, ChatHistoryEntry, ChatRequest
from kumc_agent.utils.memory_observability import (
    capture_memory_snapshot,
    diff_memory_snapshots,
)
from kumc_agent.utils.search_trace import TraceContext, bind_trace, current_trace, trace_span

logger = logging.getLogger(__name__)

_TOOL_RAG_PUBLIC_METADATA_KEYS = frozenset({"reason"})
_CLIENT_TIMEOUT_GRACE_SECONDS = 5.0
_PREFETCH_CANCEL_WAIT_SECONDS = 5.0
_WAIT_POLL_SECONDS = 0.05

_WORKER_STOPPED = "stopped"
_WORKER_RUNNING = "running"
_WORKER_STOPPING = "stopping"


class _LinkedCancellationToken(CancellationToken):
    """Cancellation owned by the worker and linked to its parent request."""

    def __init__(self, parent: CancellationToken | None) -> None:
        super().__init__()
        self._parent = parent

    @property
    def is_cancelled(self) -> bool:
        return super().is_cancelled or bool(
            self._parent is not None and self._parent.is_cancelled
        )

    def wait(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while True:
            if self.is_cancelled:
                return True
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                super().wait(min(0.05, remaining))
            else:
                super().wait(0.05)

    @contextmanager
    def commit_guard(self) -> Iterator[None]:
        if self._parent is None:
            with super().commit_guard():
                yield
            return
        with self._parent.commit_guard():
            with super().commit_guard():
                yield


@dataclass(frozen=True)
class _RagExecutionResult:
    answer: Answer
    cache_state: str
    elapsed_seconds: float
    queue_wait_seconds: float = 0.0


class _ExecutionAdmissionTicket:
    def __init__(
        self,
        *,
        controller: "_ExecutionAdmissionController",
        state: str,
        reserved_at: float,
    ) -> None:
        self._controller = controller
        self._state = state
        self._reserved_at = reserved_at

    @contextmanager
    def activate(self, cancel_token: CancellationToken) -> Iterator[float]:
        queue_wait_seconds = self._controller.activate(
            self,
            cancel_token=cancel_token,
        )
        try:
            yield queue_wait_seconds
        finally:
            self._controller.release(self)

    def discard(self) -> None:
        self._controller.release(self)


class _ExecutionAdmissionController:
    """Bound active and queued RAG work for one worker generation."""

    def __init__(
        self,
        *,
        max_concurrent: int,
        max_pending: int,
        queue_timeout_seconds: float,
    ) -> None:
        self._max_concurrent = max(1, int(max_concurrent))
        self._max_pending = max(0, int(max_pending))
        self._queue_timeout_seconds = max(0.0, float(queue_timeout_seconds))
        self._condition = threading.Condition(threading.Lock())
        self._active = 0
        self._pending = 0
        self._stopping = False
        self._overloaded_total = 0
        self._queue_timeout_total = 0

    def reserve(self) -> _ExecutionAdmissionTicket:
        now = time.monotonic()
        with self._condition:
            if self._stopping:
                raise RagWorkerClientError(
                    "worker_stopping",
                    "RAG worker is stopping",
                )
            if self._active < self._max_concurrent:
                self._active += 1
                state = "active"
            elif self._pending < self._max_pending:
                self._pending += 1
                state = "pending"
            else:
                self._overloaded_total += 1
                raise RagWorkerClientError(
                    "worker_overloaded",
                    "RAG worker capacity is exhausted",
                )
            return _ExecutionAdmissionTicket(
                controller=self,
                state=state,
                reserved_at=now,
            )

    def activate(
        self,
        ticket: _ExecutionAdmissionTicket,
        *,
        cancel_token: CancellationToken,
    ) -> float:
        with self._condition:
            while ticket._state == "pending":  # noqa: SLF001
                if cancel_token.is_cancelled:
                    self._release_locked(ticket)
                    raise OperationCancelled("Operation cancelled.")
                if self._stopping:
                    self._release_locked(ticket)
                    raise RagWorkerClientError(
                        "worker_stopping",
                        "RAG worker is stopping",
                    )
                elapsed = max(0.0, time.monotonic() - ticket._reserved_at)  # noqa: SLF001
                remaining = self._queue_timeout_seconds - elapsed
                if remaining <= 0:
                    self._overloaded_total += 1
                    self._queue_timeout_total += 1
                    self._release_locked(ticket)
                    raise RagWorkerClientError(
                        "worker_overloaded",
                        "RAG worker queue wait timed out",
                    )
                if self._active < self._max_concurrent:
                    self._pending -= 1
                    self._active += 1
                    ticket._state = "active"  # noqa: SLF001
                    break
                self._condition.wait(min(_WAIT_POLL_SECONDS, remaining))

            if ticket._state != "active":  # noqa: SLF001
                if cancel_token.is_cancelled:
                    raise OperationCancelled("Operation cancelled.")
                raise RagWorkerClientError(
                    "worker_stopping",
                    "RAG worker execution reservation is no longer active",
                )
            if cancel_token.is_cancelled:
                self._release_locked(ticket)
                raise OperationCancelled("Operation cancelled.")
            if self._stopping:
                self._release_locked(ticket)
                raise RagWorkerClientError(
                    "worker_stopping",
                    "RAG worker is stopping",
                )
            return max(0.0, time.monotonic() - ticket._reserved_at)  # noqa: SLF001

    def release(self, ticket: _ExecutionAdmissionTicket) -> None:
        with self._condition:
            self._release_locked(ticket)

    def stop(self) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()

    def snapshot(self) -> dict[str, int]:
        with self._condition:
            return {
                "active_executions": self._active,
                "pending_executions": self._pending,
                "overloaded_total": self._overloaded_total,
                "queue_timeout_total": self._queue_timeout_total,
            }

    def _release_locked(self, ticket: _ExecutionAdmissionTicket) -> None:
        state = ticket._state  # noqa: SLF001
        if state == "active":
            self._active = max(0, self._active - 1)
        elif state == "pending":
            self._pending = max(0, self._pending - 1)
        else:
            return
        ticket._state = "released"  # noqa: SLF001
        self._condition.notify_all()


class _SpeculativeRagExecution:
    """One cancellable RAG execution whose output is hidden until adopted."""

    def __init__(
        self,
        *,
        query: str,
        parent_cancel_token: CancellationToken | None,
        timeout_seconds: float,
        answer_stream_callback: Callable[[str], None] | None,
        runner: Callable[
            [CancellationToken, Callable[[str], None] | None],
            _RagExecutionResult,
        ],
        admission_ticket: _ExecutionAdmissionTicket,
        done_callback: Callable[[], None],
        name: str,
        defer_streaming: bool,
    ) -> None:
        self.query = str(query or "").strip()
        self._cancel_token = _LinkedCancellationToken(parent_cancel_token)
        self._timeout_seconds = max(1.0, float(timeout_seconds))
        self._answer_stream_callback = answer_stream_callback
        self._runner = runner
        self._admission_ticket = admission_ticket
        self._done_callback = done_callback
        self._defer_streaming = bool(defer_streaming)
        self._done = threading.Event()
        self._timed_out = threading.Event()
        self._state_lock = threading.Lock()
        self._streaming_enabled = False
        self._last_streamed_answer = ""
        self._result: _RagExecutionResult | None = None
        self._error: Exception | None = None
        self._done_callback_called = False
        self._thread = threading.Thread(
            target=self._run,
            name=name,
            daemon=True,
        )

    def start(self) -> None:
        try:
            self._thread.start()
        except Exception:
            self._admission_ticket.discard()
            raise

    def cancel(self) -> None:
        self._cancel_token.cancel()

    def discard_before_start(self) -> None:
        self._cancel_token.cancel()
        self._admission_ticket.discard()
        self._error = OperationCancelled("Operation cancelled.")
        self._done.set()
        self._notify_done()

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    def cancel_and_wait(self, timeout: float) -> None:
        self.cancel()
        if not self._done.wait(max(0.0, float(timeout))):
            raise RagWorkerClientError(
                "prefetch_cancel_timeout",
                "Speculative RAG did not stop before the rewritten query",
            )

    def activate_streaming(self) -> None:
        callback: Callable[[str], None] | None
        latest: str
        with self._state_lock:
            if self._streaming_enabled:
                return
            self._streaming_enabled = True
            callback = self._answer_stream_callback
            latest = self._last_streamed_answer
        if callback is not None and latest:
            self._call_stream_callback(callback, latest)

    def result(self) -> _RagExecutionResult:
        if not self._done.wait(self._timeout_seconds + _CLIENT_TIMEOUT_GRACE_SECONDS):
            self.cancel()
            raise RagWorkerClientError(
                "request_timeout",
                "RAG worker execution did not stop after its deadline",
            )
        if isinstance(self._error, OperationCancelled):
            code = "request_timeout" if self._timed_out.is_set() else "cancelled"
            raise RagWorkerClientError(code, str(self._error)) from self._error
        if isinstance(self._error, RagWorkerClientError):
            raise self._error
        if self._error is not None:
            raise RagWorkerClientError(
                "execution_failed",
                "RAG worker request failed",
            ) from self._error
        if self._cancel_token.is_cancelled:
            code = "request_timeout" if self._timed_out.is_set() else "cancelled"
            raise RagWorkerClientError(code, "Operation cancelled.")
        if self._result is None:
            raise RagWorkerClientError(
                "execution_failed",
                "RAG worker completed without a result",
            )
        return self._result

    def fallback_answer(self, *, stream: bool) -> Answer | None:
        if stream:
            self.activate_streaming()
        try:
            return self.result().answer
        except RagWorkerClientError as exc:
            logger.warning(
                "Speculative RAG is unavailable for fallback. code=%s",
                exc.code,
            )
            return None

    def _run(self) -> None:
        timer = threading.Timer(self._timeout_seconds, self._cancel_for_timeout)
        timer.daemon = True
        try:
            timer.start()
            with self._admission_ticket.activate(self._cancel_token) as queue_wait:
                self._cancel_token.raise_if_cancelled()
                if self._defer_streaming:
                    stream_callback = (
                        self._capture_streamed_answer
                        if self._answer_stream_callback is not None
                        else None
                    )
                else:
                    with self._state_lock:
                        stream_callback = (
                            self._answer_stream_callback
                            if self._streaming_enabled
                            else None
                        )
                result = self._runner(self._cancel_token, stream_callback)
                result = _RagExecutionResult(
                    answer=result.answer,
                    cache_state=result.cache_state,
                    elapsed_seconds=result.elapsed_seconds,
                    queue_wait_seconds=queue_wait,
                )
            self._cancel_token.raise_if_cancelled()
            with self._state_lock:
                self._result = result
            if self._defer_streaming:
                self._capture_streamed_answer(result.answer.text)
        except Exception as exc:
            with self._state_lock:
                self._error = exc
            if not isinstance(exc, (OperationCancelled, RagWorkerClientError)):
                logger.exception("Speculative RAG execution failed.")
        finally:
            timer.cancel()
            # release() is idempotent. This also covers failures before the
            # admission context is entered (for example immediate revocation).
            self._admission_ticket.discard()
            self._done.set()
            self._notify_done()

    def _cancel_for_timeout(self) -> None:
        self._timed_out.set()
        self._cancel_token.cancel()

    def _capture_streamed_answer(self, text: str) -> None:
        normalized = str(text or "")
        if not normalized:
            return
        callback: Callable[[str], None] | None = None
        with self._state_lock:
            if normalized == self._last_streamed_answer:
                return
            self._last_streamed_answer = normalized
            if self._streaming_enabled:
                callback = self._answer_stream_callback
        if callback is not None:
            self._call_stream_callback(callback, normalized)

    @staticmethod
    def _call_stream_callback(callback: Callable[[str], None], text: str) -> None:
        try:
            callback(text)
        except Exception:
            logger.exception("Failed to stream adopted speculative RAG answer.")

    def _notify_done(self) -> None:
        with self._state_lock:
            if self._done_callback_called:
                return
            self._done_callback_called = True
        try:
            self._done_callback()
        except Exception:
            logger.exception("Failed to finalize RAG worker execution tracking.")


@dataclass
class _VerifiedToolSources:
    values: dict[str, Source] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, sources: list[Source]) -> None:
        with self.lock:
            self.values.update((source.id, source) for source in sources)

    def snapshot(self) -> tuple[Source, ...]:
        with self.lock:
            return tuple(self.values.values())


@dataclass
class RagWorkerCapability:
    token: str = field(repr=False)
    socket_path: Path
    snapshot_id: str
    request_timeout_seconds: float
    _revoke_callback: Callable[[str], None] = field(
        repr=False,
        compare=False,
    )
    _prefetch_execution: _SpeculativeRagExecution | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    _revoke_lock: threading.Lock = field(
        default_factory=threading.Lock,
        init=False,
        repr=False,
        compare=False,
    )
    _revoked: bool = field(default=False, init=False, repr=False, compare=False)
    _verified_sources: _VerifiedToolSources = field(default_factory=_VerifiedToolSources, repr=False)

    def verified_sources(self) -> tuple[Source, ...]:
        """Canonical sources actually returned by this access-bound tool call."""
        return self._verified_sources.snapshot()

    def as_env(self) -> dict[str, str]:
        with self._revoke_lock:
            if self._revoked:
                raise RagWorkerClientError(
                    "invalid_capability",
                    "RAG worker capability has been revoked",
                )
            return {
                RAG_WORKER_SOCKET_ENV: str(self.socket_path),
                RAG_WORKER_CAPABILITY_ENV: self.token,
                RAG_WORKER_TIMEOUT_ENV: f"{self.request_timeout_seconds:.3f}",
            }

    def revoke(self) -> None:
        with self._revoke_lock:
            if self._revoked:
                return
            self._revoked = True
        if self._prefetch_execution is not None:
            self._prefetch_execution.cancel()
        self._revoke_callback(self.token)

    def fallback_answer(self, *, stream: bool = False) -> Answer | None:
        if self._prefetch_execution is None:
            return None
        return self._prefetch_execution.fallback_answer(stream=stream)


@dataclass(frozen=True)
class _CapabilityGrant:
    access_context: AccessContext
    question_author: str | None
    history_scope: str | int | None
    force_fast_mode: bool
    force_heavy_mode: bool
    parent_cancel_token: CancellationToken | None
    direct_answer_enabled: bool
    answer_stream_callback: Callable[[str], None] | None
    snapshot: IndexSnapshot
    expires_at: float
    worker_generation: int
    admission_controller: _ExecutionAdmissionController
    prefetch_execution: _SpeculativeRagExecution | None
    trace_context: TraceContext | None = None
    routing_history: tuple[ChatHistoryEntry, ...] = ()
    generation_history: tuple[ChatHistoryEntry, ...] = ()
    force_disable_additional_memory: bool = False
    question_time: datetime | None = None
    retry_allowance: RetryAllowance | None = None
    original_user_query: str | None = None
    verified_sources: _VerifiedToolSources = field(default_factory=_VerifiedToolSources)


def build_rag_tool_payload(answer: Answer) -> dict[str, object]:
    public_metadata = {
        key: answer.metadata[key]
        for key in _TOOL_RAG_PUBLIC_METADATA_KEYS
        if key in answer.metadata
    }
    evidence = answer.metadata.get("evidence_search")
    if isinstance(evidence, dict):
        # Keep the deployed plugin's strict wire contract ({reason?: string}).
        # Detailed checklists remain broker-local; expose only a bounded status.
        state = str(evidence.get("state", "unreviewed"))[:40]
        stop = str(evidence.get("stop_reason", "unknown"))[:40]
        count = evidence.get("additional_searches", 0)
        if type(count) is not int or not 0 <= count <= 2:
            count = 0
        public_metadata["reason"] = f"evidence:{state};stop:{stop};additional_searches:{count}"
    return {
        "answer": answer.text,
        "route": answer.route,
        "sources": [
            {
                "id": source.id,
                "label": source.label,
                "uri": source.uri,
            }
            for source in answer.sources
        ],
        "fast_mode": bool(answer.metadata.get("fast_mode", False)),
        "metadata": public_metadata,
    }


class OpenClawRagWorker:
    """Process-local RAG-only worker exposed through a protected Unix socket."""

    def __init__(
        self,
        *,
        chat_usecase: ChatAnswerUsecase,
        snapshot_resolver: IndexSnapshotResolver,
        invalidate_snapshot_cache: Callable[[], None],
        capability_ttl_seconds: float = 150.0,
        request_timeout_seconds: float = 120.0,
        max_concurrent_executions: int = 1,
        max_pending_executions: int = 4,
        queue_timeout_seconds: float = 0.25,
        max_connection_handlers: int = 8,
        shutdown_timeout_seconds: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._chat_usecase = chat_usecase
        self._snapshot_resolver = snapshot_resolver
        self._invalidate_snapshot_cache = invalidate_snapshot_cache
        self._capability_ttl_seconds = max(1.0, float(capability_ttl_seconds))
        self._request_timeout_seconds = max(1.0, float(request_timeout_seconds))
        self._max_concurrent_executions = max(1, int(max_concurrent_executions))
        self._max_pending_executions = max(0, int(max_pending_executions))
        self._queue_timeout_seconds = max(0.0, float(queue_timeout_seconds))
        self._max_connection_handlers = max(1, int(max_connection_handlers))
        self._shutdown_timeout_seconds = max(0.1, float(shutdown_timeout_seconds))
        self._clock = clock

        self._state_lock = threading.RLock()
        self._snapshot_condition = threading.Condition(threading.Lock())
        self._stop_event = threading.Event()
        self._stopped_event = threading.Event()
        self._stopped_event.set()
        self._lifecycle_state = _WORKER_STOPPED
        self._generation = 0
        self._server_socket: socket.socket | None = None
        self._server_thread: threading.Thread | None = None
        self._admission_controller: _ExecutionAdmissionController | None = None
        self._handler_slots: threading.BoundedSemaphore | None = None
        self._temporary_directory: tempfile.TemporaryDirectory[str] | None = None
        self._socket_path: Path | None = None
        self._grants: dict[str, _CapabilityGrant] = {}
        self._consumed_grants: dict[str, _CapabilityGrant] = {}
        self._active_tokens: dict[str, _SpeculativeRagExecution] = {}
        self._executions: set[_SpeculativeRagExecution] = set()
        self._lingering_executions: set[_SpeculativeRagExecution] = set()
        self._handler_threads: set[threading.Thread] = set()
        self._active_connections: set[socket.socket] = set()
        self._active_snapshot_id: str | None = None
        self._executing_snapshot_id: str | None = None
        self._executing_snapshot_count = 0
        self._counters: dict[str, int] = {
            "capabilities_issued_total": 0,
            "capabilities_consumed_total": 0,
            "capabilities_revoked_total": 0,
            "capabilities_expired_total": 0,
            "invalid_capabilities_total": 0,
            "handler_overloaded_total": 0,
            "executions_completed_total": 0,
            "executions_failed_total": 0,
        }
        self._atexit_registered = False

    @property
    def socket_path(self) -> Path | None:
        with self._state_lock:
            return self._socket_path

    @property
    def is_running(self) -> bool:
        with self._state_lock:
            return bool(
                self._lifecycle_state == _WORKER_RUNNING
                and self._server_socket is not None
                and self._server_thread is not None
                and self._server_thread.is_alive()
            )

    def maintenance_activity(self) -> tuple[bool, bool, bool]:
        """Used, server thread alive, and all work accounted for as idle."""
        with self._state_lock:
            idle = self._lifecycle_state in (_WORKER_STOPPED, _WORKER_RUNNING) and not any((
                self._executions, self._lingering_executions, self._active_tokens,
                self._active_connections, self._grants, self._consumed_grants, self._handler_threads,
            ))
            return self._generation > 0, self.is_running, idle

    def stats_snapshot(self) -> dict[str, object]:
        with self._state_lock:
            admission = self._admission_controller
            stats: dict[str, object] = {
                "state": self._lifecycle_state,
                "generation": self._generation,
                "active_handlers": len(self._handler_threads),
                "outstanding_capabilities": (
                    len(self._grants) + len(self._consumed_grants)
                ),
                "consumed_capabilities": len(self._consumed_grants),
                "active_capability_executions": len(self._active_tokens),
                **self._counters,
            }
        if admission is not None:
            stats.update(admission.snapshot())
        else:
            stats.update(
                {
                    "active_executions": 0,
                    "pending_executions": 0,
                    "overloaded_total": 0,
                    "queue_timeout_total": 0,
                }
            )
        return stats

    def start(self) -> Path:
        if not hasattr(socket, "AF_UNIX"):
            raise RuntimeError("Unix domain sockets are not supported on this platform")
        with self._state_lock:
            if self.is_running and self._socket_path is not None:
                return self._socket_path
            if self._lifecycle_state == _WORKER_STOPPING:
                raise RagWorkerClientError(
                    "worker_stopping",
                    "RAG worker is stopping",
                )
            self._lingering_executions = {
                execution
                for execution in self._lingering_executions
                if not execution.wait(0.0)
            }
            self._handler_threads = {
                handler for handler in self._handler_threads if handler.is_alive()
            }
            if self._lingering_executions or self._handler_threads:
                raise RagWorkerClientError(
                    "worker_stopping",
                    "Previous RAG worker work is still stopping",
                )

            temporary_directory = tempfile.TemporaryDirectory(
                prefix=_SOCKET_DIRECTORY_PREFIX
            )
            directory = Path(temporary_directory.name)
            directory.chmod(0o700)
            socket_path = directory / _SOCKET_FILE_NAME
            server_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                server_socket.bind(str(socket_path))
                socket_path.chmod(0o600)
                server_socket.listen(self._max_connection_handlers)
                server_socket.settimeout(0.2)
            except Exception:
                server_socket.close()
                temporary_directory.cleanup()
                raise

            self._stop_event.clear()
            self._stopped_event.clear()
            self._lifecycle_state = _WORKER_RUNNING
            self._generation += 1
            generation = self._generation
            admission = _ExecutionAdmissionController(
                max_concurrent=self._max_concurrent_executions,
                max_pending=self._max_pending_executions,
                queue_timeout_seconds=self._queue_timeout_seconds,
            )
            handler_slots = threading.BoundedSemaphore(
                self._max_connection_handlers
            )
            self._temporary_directory = temporary_directory
            self._socket_path = socket_path
            self._server_socket = server_socket
            self._admission_controller = admission
            self._handler_slots = handler_slots
            with self._snapshot_condition:
                self._executing_snapshot_id = None
                self._executing_snapshot_count = 0
            server_thread = threading.Thread(
                target=self._serve,
                args=(server_socket, generation, handler_slots),
                name="kumc-rag-worker",
                daemon=True,
            )
            self._server_thread = server_thread
            server_thread.start()
            if not self._atexit_registered:
                atexit.register(self.stop)
                self._atexit_registered = True
            logger.info(
                "OpenClaw RAG worker started. generation=%d socket=%s "
                "max_concurrent=%d max_pending=%d max_handlers=%d",
                generation,
                socket_path,
                self._max_concurrent_executions,
                self._max_pending_executions,
                self._max_connection_handlers,
            )
            return socket_path

    def stop(self) -> None:
        with self._state_lock:
            if self._lifecycle_state == _WORKER_STOPPED:
                return
            if self._lifecycle_state == _WORKER_STOPPING:
                stopped_event = self._stopped_event
                should_wait = True
            else:
                self._lifecycle_state = _WORKER_STOPPING
                stopped_event = self._stopped_event
                should_wait = False
        if should_wait:
            stopped_event.wait(self._shutdown_timeout_seconds)
            return

        with self._state_lock:
            server_socket = self._server_socket
            server_thread = self._server_thread
            handler_threads = tuple(self._handler_threads)
            active_connections = tuple(self._active_connections)
            tracked_executions = tuple(self._executions)
            temporary_directory = self._temporary_directory
            admission = self._admission_controller
            generation = self._generation
            was_running = server_socket is not None or server_thread is not None

            self._stop_event.set()
            if admission is not None:
                admission.stop()
            self._server_socket = None
            self._server_thread = None
            self._socket_path = None
            self._temporary_directory = None
            self._grants.clear()
            self._consumed_grants.clear()
            self._active_tokens.clear()

        executions = set(tracked_executions)
        for execution in executions:
            execution.cancel()
        with self._snapshot_condition:
            self._snapshot_condition.notify_all()
        if server_socket is not None:
            try:
                server_socket.close()
            except OSError:
                pass
        for connection in active_connections:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                connection.close()
            except OSError:
                pass
        deadline = time.monotonic() + self._shutdown_timeout_seconds
        if server_thread is not None and server_thread is not threading.current_thread():
            server_thread.join(timeout=max(0.0, deadline - time.monotonic()))
        for execution in executions:
            execution.wait(max(0.0, deadline - time.monotonic()))
        for handler_thread in handler_threads:
            if handler_thread is not threading.current_thread():
                handler_thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if temporary_directory is not None:
            temporary_directory.cleanup()
        lingering = {execution for execution in executions if not execution.wait(0.0)}
        unfinished = len(lingering)
        with self._snapshot_condition:
            if not lingering:
                self._executing_snapshot_id = None
                self._executing_snapshot_count = 0
            self._snapshot_condition.notify_all()
        with self._state_lock:
            self._lingering_executions = lingering
            self._admission_controller = None
            self._handler_slots = None
            self._lifecycle_state = _WORKER_STOPPED
            self._stopped_event.set()
        if was_running:
            logger.info(
                "OpenClaw RAG worker stopped. generation=%d unfinished_executions=%d",
                generation,
                unfinished,
            )

    def issue_capability(
        self,
        *,
        access_context: AccessContext,
        question_author: str | None,
        history_scope: str | int | None,
        force_fast_mode: bool,
        cancel_token: CancellationToken | None,
        force_heavy_mode: bool = False,
        direct_answer_enabled: bool = False,
        answer_stream_callback: Callable[[str], None] | None = None,
        prefetch_query: str | None = None,
        routing_history: tuple[ChatHistoryEntry, ...] = (),
        generation_history: tuple[ChatHistoryEntry, ...] = (),
        force_disable_additional_memory: bool = False,
    ) -> RagWorkerCapability:
        socket_path = self.start()
        with self._state_lock:
            generation = self._generation
            admission = self._admission_controller
            if (
                self._lifecycle_state != _WORKER_RUNNING
                or admission is None
                or socket_path != self._socket_path
            ):
                raise RagWorkerClientError(
                    "worker_stopping",
                    "RAG worker stopped before capability issuance",
                )
        snapshot = self._snapshot_resolver.resolve()
        token = secrets.token_urlsafe(32)
        expires_at = self._clock() + self._capability_ttl_seconds
        cleaned_prefetch_query = str(prefetch_query or "").strip()
        trace_context = current_trace()
        question_time = reference_now()
        retry_allowance = RetryAllowance()
        verified_sources = _VerifiedToolSources()
        # Freeze broker-owned history before starting speculative/socket threads.
        routing_history = tuple((q, a, tuple(sources)) for q, a, sources in routing_history)
        generation_history = tuple((q, a, tuple(sources)) for q, a, sources in generation_history)
        prefetch_execution = (
            self._create_rag_execution(
                query=cleaned_prefetch_query,
                access_context=access_context,
                question_author=question_author,
                history_scope=history_scope,
                force_fast_mode=force_fast_mode,
                force_heavy_mode=force_heavy_mode,
                parent_cancel_token=cancel_token,
                answer_stream_callback=answer_stream_callback,
                snapshot=snapshot,
                execution_kind="prefetch",
                question_time=question_time,
                admission_controller=admission,
                trace_context=trace_context,
                retry_allowance=retry_allowance,
                routing_history=routing_history,
                generation_history=generation_history,
                force_disable_additional_memory=force_disable_additional_memory,
            )
            if cleaned_prefetch_query
            else None
        )
        grant = _CapabilityGrant(
            verified_sources=verified_sources,
            original_user_query=cleaned_prefetch_query or None,
            question_time=question_time,
            access_context=access_context,
            question_author=question_author,
            history_scope=history_scope,
            force_fast_mode=bool(force_fast_mode),
            force_heavy_mode=bool(force_heavy_mode),
            parent_cancel_token=cancel_token,
            direct_answer_enabled=bool(direct_answer_enabled),
            answer_stream_callback=answer_stream_callback,
            snapshot=snapshot,
            expires_at=expires_at,
            worker_generation=generation,
            admission_controller=admission,
            prefetch_execution=prefetch_execution,
            trace_context=trace_context,
            retry_allowance=retry_allowance,
            routing_history=routing_history,
            generation_history=generation_history,
            force_disable_additional_memory=force_disable_additional_memory,
        )
        with self._state_lock:
            if (
                self._lifecycle_state != _WORKER_RUNNING
                or self._generation != generation
                or self._admission_controller is not admission
                or self._socket_path != socket_path
            ):
                if prefetch_execution is not None:
                    prefetch_execution.discard_before_start()
                raise RagWorkerClientError(
                    "worker_stopping",
                    "RAG worker stopped before capability issuance",
                )
            self._purge_expired_grants_locked()
            self._grants[token] = grant
            try:
                if prefetch_execution is not None:
                    prefetch_execution.start()
            except Exception:
                if prefetch_execution is not None:
                    prefetch_execution.discard_before_start()
                self._grants.pop(token, None)
                raise
            self._counters["capabilities_issued_total"] += 1
            logger.info(
                "OpenClaw RAG worker capability issued. generation=%d "
                "snapshot_id=%s prefetch=%s outstanding=%d",
                generation,
                snapshot.snapshot_id,
                prefetch_execution is not None,
                len(self._grants),
            )
        return RagWorkerCapability(
            token=token,
            socket_path=socket_path,
            snapshot_id=snapshot.snapshot_id,
            request_timeout_seconds=(
                self._request_timeout_seconds + _CLIENT_TIMEOUT_GRACE_SECONDS
            ),
            _revoke_callback=self.revoke_capability,
            _prefetch_execution=prefetch_execution,
            _verified_sources=verified_sources,
        )

    def revoke_capability(self, token: str) -> None:
        normalized = str(token or "").strip()
        if not normalized:
            return
        with self._state_lock:
            grant = self._grants.pop(normalized, None)
            consumed_grant = self._consumed_grants.pop(normalized, None)
            active = self._active_tokens.pop(normalized, None)
            revoked_grant = grant if grant is not None else consumed_grant
            if revoked_grant is not None or active is not None:
                self._counters["capabilities_revoked_total"] += 1
        if revoked_grant is not None and revoked_grant.prefetch_execution is not None:
            revoked_grant.prefetch_execution.cancel()
        if active is not None:
            active.cancel()

    def _serve(
        self,
        server_socket: socket.socket,
        generation: int,
        handler_slots: threading.BoundedSemaphore,
    ) -> None:
        while not self._stop_event.is_set():
            with self._state_lock:
                if (
                    self._lifecycle_state != _WORKER_RUNNING
                    or self._generation != generation
                    or self._server_socket is not server_socket
                ):
                    return
            try:
                connection, _ = server_socket.accept()
            except socket.timeout:
                with self._state_lock:
                    self._purge_expired_grants_locked()
                continue
            except OSError:
                if self._stop_event.is_set():
                    return
                logger.exception("OpenClaw RAG worker accept failed.")
                continue
            if not handler_slots.acquire(blocking=False):
                with self._state_lock:
                    self._counters["handler_overloaded_total"] += 1
                logger.warning(
                    "OpenClaw RAG worker connection rejected. "
                    "reason=worker_overloaded generation=%d",
                    generation,
                )
                try:
                    with connection:
                        connection.settimeout(0.1)
                        _send_json_message(
                            connection,
                            _error_response(
                                "worker_overloaded",
                                "RAG worker connection capacity is exhausted",
                            ),
                        )
                except OSError:
                    pass
                continue
            handler = threading.Thread(
                target=self._handle_connection_thread,
                args=(connection, handler_slots),
                name="kumc-rag-worker-request",
                daemon=True,
            )
            handler_started = False
            lifecycle_valid = False
            with self._state_lock:
                lifecycle_valid = bool(
                    self._lifecycle_state == _WORKER_RUNNING
                    and self._generation == generation
                    and self._server_socket is server_socket
                    and not self._stop_event.is_set()
                )
                if lifecycle_valid:
                    self._handler_threads.add(handler)
                    self._active_connections.add(connection)
                    try:
                        # Starting under the state lock makes registration and the
                        # stop() snapshot one atomic lifecycle transition.
                        handler.start()
                        handler_started = True
                    except Exception:
                        logger.exception(
                            "OpenClaw RAG worker handler failed to start."
                        )
                        self._handler_threads.discard(handler)
                        self._active_connections.discard(connection)
            if not handler_started:
                handler_slots.release()
                connection.close()
                if not lifecycle_valid:
                    return

    def _handle_connection_thread(
        self,
        connection: socket.socket,
        handler_slots: threading.BoundedSemaphore,
    ) -> None:
        try:
            with connection:
                connection.settimeout(self._request_timeout_seconds + 5.0)
                self._handle_connection(connection)
        finally:
            current = threading.current_thread()
            with self._state_lock:
                self._handler_threads.discard(current)
                self._active_connections.discard(connection)
            handler_slots.release()

    def _handle_connection(self, connection: socket.socket) -> None:
        try:
            request = _receive_json_message(
                connection,
                max_bytes=_MAX_REQUEST_BYTES,
            )
            response = self._execute_request(request)
        except RagWorkerClientError as exc:
            response = _error_response(exc.code, str(exc))
        except Exception:
            logger.exception("OpenClaw RAG worker request failed.")
            response = _error_response("execution_failed", "RAG worker request failed")
        try:
            _send_json_message(connection, response)
        except OSError:
            logger.debug("OpenClaw RAG worker client disconnected before response.")

    def _execute_request(self, request: Mapping[str, object]) -> dict[str, object]:
        allowed_keys = {
            "version",
            "capability",
            "query",
            "direct_answer",
            "use_original_query",
        }
        if set(request) - allowed_keys:
            raise RagWorkerClientError(
                "invalid_request",
                "RAG worker request contains unsupported fields",
            )
        raw_version = request.get("version")
        if not isinstance(raw_version, int) or isinstance(raw_version, bool):
            raise RagWorkerClientError(
                "invalid_request",
                "RAG worker protocol version is invalid",
            )
        version = raw_version
        if version != _PROTOCOL_VERSION:
            raise RagWorkerClientError(
                "unsupported_version",
                "RAG worker protocol version is unsupported",
            )
        raw_token = request.get("capability")
        raw_query = request.get("query")
        if not isinstance(raw_token, str) or not isinstance(raw_query, str):
            raise RagWorkerClientError(
                "invalid_request",
                "RAG worker capability and query must be strings",
            )
        token = raw_token.strip()
        query = raw_query.strip()
        raw_direct_answer = request.get("direct_answer", False)
        raw_use_original_query = request.get("use_original_query", False)
        if not isinstance(raw_direct_answer, bool):
            raise RagWorkerClientError(
                "invalid_request",
                "RAG worker direct_answer must be a boolean",
            )
        if not isinstance(raw_use_original_query, bool):
            raise RagWorkerClientError(
                "invalid_request",
                "RAG worker use_original_query must be a boolean",
            )
        if not token:
            raise RagWorkerClientError(
                "missing_capability",
                "RAG worker capability is required",
            )
        if not query and not raw_use_original_query:
            raise RagWorkerClientError("empty_query", "RAG query is empty")
        if len(query) > _MAX_QUERY_CHARACTERS:
            raise RagWorkerClientError("query_too_large", "RAG query is too large")

        grant = self._consume_capability(token)
        direct_answer = bool(raw_direct_answer and grant.direct_answer_enabled)
        use_original_query = bool(raw_use_original_query)
        execution = grant.prefetch_execution
        try:
            if use_original_query:
                if execution is None:
                    raise RagWorkerClientError(
                        "original_query_unavailable",
                        "The original-question RAG execution is unavailable",
                    )
                self._register_consumed_execution(token, execution)
                if direct_answer:
                    execution.activate_streaming()
            else:
                if execution is not None:
                    self._register_consumed_execution(token, execution)
                    execution.cancel_and_wait(_PREFETCH_CANCEL_WAIT_SECONDS)
                self._raise_if_consumed_capability_revoked(token)
                execution = self._create_rag_execution(
                    query=query,
                    access_context=grant.access_context,
                    question_author=grant.question_author,
                    history_scope=grant.history_scope,
                    force_fast_mode=grant.force_fast_mode,
                    force_heavy_mode=grant.force_heavy_mode,
                    parent_cancel_token=grant.parent_cancel_token,
                    answer_stream_callback=grant.answer_stream_callback,
                    snapshot=grant.snapshot,
                    execution_kind="rewritten",
                    original_user_query=grant.original_user_query,
                    question_time=grant.question_time,
                    admission_controller=grant.admission_controller,
                    trace_context=grant.trace_context,
                    retry_allowance=grant.retry_allowance,
                    routing_history=grant.routing_history,
                    generation_history=grant.generation_history,
                    force_disable_additional_memory=grant.force_disable_additional_memory,
                )
                try:
                    self._register_consumed_execution(token, execution)
                except Exception:
                    execution.discard_before_start()
                    raise
                if direct_answer:
                    execution.activate_streaming()
                execution.start()
            result = execution.result()
            grant.verified_sources.record(result.answer.sources)
            with self._state_lock:
                self._counters["executions_completed_total"] += 1
            return {
                "ok": True,
                "payload": build_rag_tool_payload(result.answer),
                "worker": {
                    "cache_state": result.cache_state,
                    "snapshot_id": grant.snapshot.snapshot_id,
                    "elapsed_seconds": result.elapsed_seconds,
                    "queue_wait_seconds": result.queue_wait_seconds,
                    "generation": grant.worker_generation,
                    "query_mode": (
                        "original" if use_original_query else "rewritten"
                    ),
                },
            }
        except Exception:
            with self._state_lock:
                self._counters["executions_failed_total"] += 1
            raise
        finally:
            with self._state_lock:
                self._active_tokens.pop(token, None)
                self._consumed_grants.pop(token, None)

    def _consume_capability(self, token: str) -> _CapabilityGrant:
        with self._state_lock:
            self._purge_expired_grants_locked()
            grant = self._grants.pop(token, None)
            if grant is None:
                self._counters["invalid_capabilities_total"] += 1
                raise RagWorkerClientError(
                    "invalid_capability",
                    "RAG worker capability is invalid, expired, or already used",
                )
            self._counters["capabilities_consumed_total"] += 1
            parent_cancelled = bool(
                grant.parent_cancel_token is not None
                and grant.parent_cancel_token.is_cancelled
            )
            if not parent_cancelled:
                self._consumed_grants[token] = grant
        if parent_cancelled:
            if grant.prefetch_execution is not None:
                grant.prefetch_execution.cancel()
            raise RagWorkerClientError("cancelled", "RAG worker request was cancelled")
        return grant

    def _register_consumed_execution(
        self,
        token: str,
        execution: _SpeculativeRagExecution,
    ) -> None:
        with self._state_lock:
            if token not in self._consumed_grants:
                code = (
                    "worker_stopping"
                    if self._lifecycle_state != _WORKER_RUNNING
                    else "cancelled"
                )
                raise RagWorkerClientError(
                    code,
                    "RAG worker capability was revoked before execution",
                )
            self._active_tokens[token] = execution

    def _raise_if_consumed_capability_revoked(self, token: str) -> None:
        with self._state_lock:
            if token in self._consumed_grants:
                return
            code = (
                "worker_stopping"
                if self._lifecycle_state != _WORKER_RUNNING
                else "cancelled"
            )
        raise RagWorkerClientError(
            code,
            "RAG worker capability was revoked before execution",
        )

    def _purge_expired_grants_locked(self) -> None:
        now = self._clock()
        expired = [
            token
            for token, grant in self._grants.items()
            if grant.expires_at <= now
        ]
        for token in expired:
            grant = self._grants.pop(token, None)
            if grant is not None and grant.prefetch_execution is not None:
                grant.prefetch_execution.cancel()
            if grant is not None:
                self._counters["capabilities_expired_total"] += 1
        if expired:
            logger.info(
                "OpenClaw RAG worker capabilities expired. count=%d outstanding=%d",
                len(expired),
                len(self._grants),
            )

    def _create_rag_execution(
        self,
        *,
        query: str,
        access_context: AccessContext,
        question_author: str | None,
        history_scope: str | int | None,
        force_fast_mode: bool,
        force_heavy_mode: bool,
        parent_cancel_token: CancellationToken | None,
        answer_stream_callback: Callable[[str], None] | None,
        snapshot: IndexSnapshot,
        execution_kind: str,
        admission_controller: _ExecutionAdmissionController,
        original_user_query: str | None = None,
        question_time: datetime | None = None,
        trace_context: TraceContext | None = None,
        retry_allowance: RetryAllowance | None = None,
        routing_history: tuple[ChatHistoryEntry, ...] = (),
        generation_history: tuple[ChatHistoryEntry, ...] = (),
        force_disable_additional_memory: bool = False,
    ) -> _SpeculativeRagExecution:
        admission_ticket = admission_controller.reserve()

        def _run(
            cancel_token: CancellationToken,
            stream_callback: Callable[[str], None] | None,
        ) -> _RagExecutionResult:
            started_at = self._clock()
            cancel_token.raise_if_cancelled()
            memory_before = capture_memory_snapshot()
            try:
                with self._snapshot_execution(
                    snapshot.snapshot_id,
                    cancel_token=cancel_token,
                ) as cache_state:
                    with self._snapshot_resolver.pinned_snapshot(snapshot):
                        answer = self._chat_usecase.execute(
                            ChatRequest(
                                original_user_query=original_user_query,
                                question_time=question_time,
                                query=query,
                                access_context=access_context,
                                question_author=question_author,
                                history_scope=history_scope,
                                force_fast_mode=force_fast_mode,
                                force_heavy_mode=force_heavy_mode,
                                disable_history=True,
                                routing_history_override=list(routing_history),
                                generation_history_override=list(generation_history),
                                force_disable_additional_memory=force_disable_additional_memory,
                                append_sources_to_response=False,
                                cancel_token=cancel_token,
                                answer_stream_callback=stream_callback,
                            )
                        )
            finally:
                memory_after = capture_memory_snapshot()
                memory_delta = diff_memory_snapshots(memory_before, memory_after)
                logger.info(
                    "OpenClaw RAG worker memory observed. kind=%s snapshot_id=%s "
                    "source=%s current_before=%s current_after=%s current_delta=%s "
                    "peak_before=%s peak_after=%s peak_delta=%s oom_delta=%d "
                    "oom_kill_delta=%d limit_event_delta=%d",
                    execution_kind,
                    snapshot.snapshot_id,
                    memory_after.source,
                    memory_before.current_bytes,
                    memory_after.current_bytes,
                    memory_delta.current_bytes_delta,
                    memory_before.peak_bytes,
                    memory_after.peak_bytes,
                    memory_delta.peak_bytes_delta,
                    memory_delta.oom_delta,
                    memory_delta.oom_kill_delta,
                    memory_delta.limit_event_delta,
                )
            cancel_token.raise_if_cancelled()
            elapsed_seconds = max(0.0, self._clock() - started_at)
            logger.info(
                "OpenClaw RAG worker completed. kind=%s cache_state=%s "
                "snapshot_id=%s elapsed_seconds=%.3f",
                execution_kind,
                cache_state,
                snapshot.snapshot_id,
                elapsed_seconds,
            )
            return _RagExecutionResult(
                answer=answer,
                cache_state=cache_state,
                elapsed_seconds=elapsed_seconds,
            )

        def _traced_run(
            cancel_token: CancellationToken,
            stream_callback: Callable[[str], None] | None,
        ) -> _RagExecutionResult:
            with bind_retry_allowance(retry_allowance), bind_trace(trace_context), trace_span(
                "worker", execution_kind=execution_kind,
                snapshot_id=snapshot.snapshot_id,
                manifest_sha256=snapshot.manifest_sha256,
            ):
                return _run(cancel_token, stream_callback)

        execution: _SpeculativeRagExecution | None = None

        def _done() -> None:
            if execution is not None:
                self._execution_finished(execution)

        execution = _SpeculativeRagExecution(
            query=query,
            parent_cancel_token=parent_cancel_token,
            timeout_seconds=self._request_timeout_seconds,
            answer_stream_callback=answer_stream_callback,
            runner=_traced_run,
            admission_ticket=admission_ticket,
            done_callback=_done,
            name=f"kumc-rag-{execution_kind}",
            defer_streaming=execution_kind == "prefetch",
        )
        with self._state_lock:
            self._executions.add(execution)
        return execution

    def _execution_finished(self, execution: _SpeculativeRagExecution) -> None:
        with self._state_lock:
            self._executions.discard(execution)
            self._lingering_executions.discard(execution)

    @contextmanager
    def _snapshot_execution(
        self,
        snapshot_id: str,
        *,
        cancel_token: CancellationToken,
    ) -> Iterator[str]:
        with self._snapshot_condition:
            while (
                self._executing_snapshot_count > 0
                and self._executing_snapshot_id != snapshot_id
            ):
                if self._stop_event.is_set():
                    raise RagWorkerClientError(
                        "worker_stopping",
                        "RAG worker is stopping",
                    )
                cancel_token.raise_if_cancelled()
                self._snapshot_condition.wait(_WAIT_POLL_SECONDS)

            previous = self._active_snapshot_id
            if previous is None:
                cache_state = "cold"
            elif previous == snapshot_id:
                cache_state = "warm"
            else:
                self._invalidate_snapshot_cache()
                cache_state = "snapshot_switch"
                logger.info(
                    "OpenClaw RAG worker snapshot switched. previous=%s current=%s",
                    previous,
                    snapshot_id,
                )
            self._active_snapshot_id = snapshot_id
            self._executing_snapshot_id = snapshot_id
            self._executing_snapshot_count += 1
        try:
            yield cache_state
        finally:
            with self._snapshot_condition:
                self._executing_snapshot_count = max(
                    0,
                    self._executing_snapshot_count - 1,
                )
                if self._executing_snapshot_count == 0:
                    self._executing_snapshot_id = None
                self._snapshot_condition.notify_all()
