from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime
import logging
import threading
from typing import Callable, Literal, Sequence
from uuid import uuid4
from urllib.parse import urlparse

from kumc_agent.domain.cancellation import CancellationToken
from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.domain.models.source import Source
from kumc_agent.domain.policies.history_scope import scoped_history_key
from kumc_agent.domain.ports.heavy_usage import (
    HeavyUsageDecision,
    HeavyUsageStorePort,
)
from kumc_agent.domain.policies.source_format import format_sources
from kumc_agent.infra.openclaw.client import OpenClawClient
from kumc_agent.infra.openclaw.rag_worker import OpenClawRagWorker
from kumc_agent.infra.openclaw.rag_worker_protocol import RagWorkerClientError
from kumc_agent.usecases.chat.answer import ChatAnswerUsecase, ChatHistoryEntry, ChatRequest
from kumc_agent.utils.search_trace import (
    SearchTraceRecorder, text_hash, trace_event, trace_span, traced_answer,
)
from kumc_agent.utils.reference_time import reference_now, reference_time

logger = logging.getLogger(__name__)

_WORKER_BACKPRESSURE_MESSAGE = (
    "現在、質問処理が混み合っています。しばらく待ってからもう一度お試しください。"
)
_WORKER_BACKPRESSURE_CODES = frozenset(
    {"worker_overloaded", "worker_stopping", "invalid_capability"}
)
_HEAVY_MODE_NOTICE = "heavyモードを使用しました。"
_HEAVY_MODE_CONFLICT_MESSAGE = "fastモードとheavyモードは同時に指定できません。"
_HEAVY_MODE_UNAVAILABLE_MESSAGE = (
    "heavyモードの使用状況を確認できないため、現在利用できません。"
)

ChatProgressStage = Literal["openclaw", "rag", "rag_result_check"]
ChatProgressCallback = Callable[[ChatProgressStage], None]
ChatAnswerStreamCallback = Callable[[str], None]


@dataclass(frozen=True)
class ChatEntryRequest:
    query: str
    access_context: AccessContext
    question_author: str | None = None
    history_scope: str | int | None = None
    force_fast_mode: bool = False
    force_heavy_mode: bool = False
    force_disable_additional_memory: bool = False
    routing_history_override: Sequence[ChatHistoryEntry] | None = None
    generation_history_override: Sequence[ChatHistoryEntry] | None = None
    append_sources_to_response: bool = True
    extra_mode_instruction: str | None = None
    cancel_token: CancellationToken | None = None
    progress_callback: ChatProgressCallback | None = None
    answer_stream_callback: ChatAnswerStreamCallback | None = None
    question_time: datetime | None = None


@dataclass(frozen=True)
class _HeavyAdmission:
    quota_exempt: bool
    decision: HeavyUsageDecision | None = None


class ChatEntryUsecase:
    def __init__(
        self,
        *,
        chat_usecase: ChatAnswerUsecase,
        openclaw_client: OpenClawClient,
        openclaw_history_max_turns: int = 6,
        openclaw_history_max_characters: int = 12_000,
        openclaw_history_user_max_characters: int = 2_000,
        openclaw_history_assistant_max_characters: int = 4_000,
        openclaw_history_source_max_count: int = 5,
        openclaw_history_source_max_characters: int = 300,
        rag_worker: OpenClawRagWorker | None = None,
        heavy_usage_store: HeavyUsageStorePort | None = None,
        heavy_daily_limit: int = 20,
        heavy_openclaw_model: str = "openai/gpt-6-luna",
        heavy_openclaw_reasoning_effort: str = "high",
        trace_recorder: SearchTraceRecorder | None = None,
    ) -> None:
        self._trace_recorder = trace_recorder
        self._chat_usecase = chat_usecase
        self._openclaw_client = openclaw_client
        self._rag_worker = rag_worker
        self._heavy_usage_store = heavy_usage_store
        self._heavy_daily_limit = max(1, int(heavy_daily_limit))
        self._heavy_openclaw_model = str(heavy_openclaw_model or "").strip()
        self._heavy_openclaw_reasoning_effort = heavy_openclaw_reasoning_effort
        self._openclaw_history_max_turns = max(0, int(openclaw_history_max_turns))
        self._openclaw_history_max_characters = max(
            0,
            int(openclaw_history_max_characters),
        )
        self._openclaw_history_user_max_characters = max(
            0,
            int(openclaw_history_user_max_characters),
        )
        self._openclaw_history_assistant_max_characters = max(
            0,
            int(openclaw_history_assistant_max_characters),
        )
        self._openclaw_history_source_max_count = max(
            0,
            int(openclaw_history_source_max_count),
        )
        self._openclaw_history_source_max_characters = max(
            0,
            int(openclaw_history_source_max_characters),
        )
        self._openclaw_histories: dict[str, deque[ChatHistoryEntry]] = {}
        self._openclaw_history_lock = threading.Lock()
        self._openclaw_execution_locks: dict[str, threading.Lock] = {}

    def execute(self, request: ChatEntryRequest) -> Answer:
        with reference_time(request.question_time), trace_span(
            "chat", recorder=self._trace_recorder,
            query_sha256=text_hash(request.query or ""),
            query_characters=len(request.query or ""),
            access_sha256=text_hash(str(sorted(request.access_context.as_dict().items()))),
            history_scope_sha256=text_hash(str(request.history_scope)),
            fast_mode=request.force_fast_mode, heavy_mode=request.force_heavy_mode,
            question_time=reference_now().isoformat(),
        ):
            return traced_answer(self._execute(request))

    def _execute(self, request: ChatEntryRequest) -> Answer:
        self._raise_if_cancelled(request.cancel_token)
        cleaned_query = (request.query or "").strip()
        if request.force_fast_mode and request.force_heavy_mode:
            return Answer(
                text=_HEAVY_MODE_CONFLICT_MESSAGE,
                route="invalid_mode",
                metadata={
                    "reason": "fast_heavy_mode_conflict",
                    "heavy_mode_requested": True,
                    "heavy_mode": False,
                    "heavy_quota_exempt": bool(request.access_context.is_admin),
                    "heavy_usage_date": None,
                    "heavy_usage_used": None,
                    "heavy_usage_limit": self._heavy_daily_limit,
                    "heavy_usage_remaining": None,
                    "heavy_rejection_reason": "fast_heavy_mode_conflict",
                },
            )

        if not cleaned_query:
            return Answer(
                text="",
                route="none",
                metadata={
                    "reason": "empty_query",
                    "heavy_mode_requested": bool(request.force_heavy_mode),
                    "heavy_mode": False,
                    "heavy_quota_exempt": bool(
                        request.force_heavy_mode and request.access_context.is_admin
                    ),
                    "heavy_usage_date": None,
                    "heavy_usage_used": None,
                    "heavy_usage_limit": self._heavy_daily_limit,
                    "heavy_usage_remaining": None,
                    "heavy_rejection_reason": (
                        "empty_query" if request.force_heavy_mode else None
                    ),
                },
            )

        admission: _HeavyAdmission | None = None
        effective_request = request
        if request.force_heavy_mode:
            admission, rejection = self._admit_heavy_request(request)
            if rejection is not None:
                return rejection
            if request.answer_stream_callback is not None:
                effective_request = replace(
                    request,
                    answer_stream_callback=self._heavy_stream_callback(
                        request.answer_stream_callback
                    ),
                )

        answer = self._execute_admitted(
            request=effective_request,
            cleaned_query=cleaned_query,
        )
        if admission is None:
            metadata = dict(answer.metadata)
            metadata.setdefault("heavy_mode_requested", False)
            metadata.setdefault("heavy_mode", False)
            metadata.setdefault("heavy_quota_exempt", False)
            metadata.setdefault("heavy_usage_date", None)
            metadata.setdefault("heavy_usage_used", None)
            metadata.setdefault("heavy_usage_limit", self._heavy_daily_limit)
            metadata.setdefault("heavy_usage_remaining", None)
            metadata.setdefault("heavy_rejection_reason", None)
            return replace(answer, metadata=metadata)
        return self._decorate_heavy_answer(answer=answer, admission=admission)

    def _execute_admitted(
        self,
        *,
        request: ChatEntryRequest,
        cleaned_query: str,
    ) -> Answer:

        if not self._openclaw_client.enabled:
            answer = self._execute_fallback(
                request=request,
                cleaned_query=cleaned_query,
                session_id=None,
                routing_history=request.routing_history_override,
                generation_history=request.generation_history_override,
            )
            self._raise_if_cancelled(request.cancel_token)
            return answer

        scope_resolver = getattr(self._chat_usecase, "conversation_scope", None)
        session_id = (
            scope_resolver(request.history_scope, request.access_context)
            if callable(scope_resolver)
            else scoped_history_key(request.history_scope, request.access_context)
        )
        execution_lock = self._openclaw_execution_lock(session_id=session_id)
        if request.cancel_token is None:
            with execution_lock:
                return self._execute_openclaw_turn(
                    request=request,
                    cleaned_query=cleaned_query,
                    session_id=session_id,
                )

        while not execution_lock.acquire(timeout=0.1):
            request.cancel_token.raise_if_cancelled()
        try:
            request.cancel_token.raise_if_cancelled()
            return self._execute_openclaw_turn(
                request=request,
                cleaned_query=cleaned_query,
                session_id=session_id,
            )
        finally:
            execution_lock.release()

    def _execute_openclaw_turn(
        self,
        *,
        request: ChatEntryRequest,
        cleaned_query: str,
        session_id: str,
    ) -> Answer:
        stored_history = self._openclaw_history_snapshot(session_id=session_id)
        routing_history = (
            request.routing_history_override
            if request.routing_history_override is not None
            else stored_history
        )
        generation_history = (
            request.generation_history_override
            if request.generation_history_override is not None
            else stored_history
        )
        trace_event("chat.history", routing_turns=len(routing_history),
                    generation_turns=len(generation_history))
        user_context: dict[str, object] = {
            "question_time": reference_now().isoformat(),
            "question_author": request.question_author or "",
            "history_scope": session_id,
            "force_fast_mode": bool(request.force_fast_mode),
            "rag_prefetch_available": False,
            "routing_history": self._serialize_openclaw_history(routing_history),
            "generation_history": self._serialize_openclaw_history(
                generation_history
            ),
        }
        capability = None
        if self._rag_worker is not None:
            try:
                capability = self._rag_worker.issue_capability(
                    access_context=request.access_context,
                    question_author=request.question_author,
                    history_scope=session_id,
                    force_fast_mode=request.force_fast_mode,
                    force_heavy_mode=request.force_heavy_mode,
                    cancel_token=request.cancel_token,
                    direct_answer_enabled=bool(
                        getattr(
                            self._openclaw_client,
                            "rag_direct_answer_enabled",
                            False,
                        )
                    ),
                    answer_stream_callback=request.answer_stream_callback,
                    prefetch_query=cleaned_query,
                    routing_history=tuple(
                        (item["user"], item["assistant"], tuple(item["sources"]))
                        for item in user_context["routing_history"]
                    ),
                    generation_history=tuple(
                        (item["user"], item["assistant"], tuple(item["sources"]))
                        for item in user_context["generation_history"]
                    ),
                    force_disable_additional_memory=request.force_disable_additional_memory,
                )
            except RagWorkerClientError as exc:
                if exc.code in _WORKER_BACKPRESSURE_CODES:
                    logger.warning(
                        "RAG worker rejected capability issuance. code=%s",
                        exc.code,
                    )
                    return self._worker_backpressure_answer(
                        request=request,
                        reason=exc.code,
                    )
                logger.exception(
                    "Unable to issue a RAG worker capability; bypassing "
                    "OpenClaw and using broker-local RAG."
                )
                return self._execute_worker_unavailable_fallback(
                    request=request,
                    cleaned_query=cleaned_query,
                    session_id=session_id,
                    stored_history=stored_history,
                )
            except Exception:
                logger.exception(
                    "Unable to issue a RAG worker capability; bypassing OpenClaw and using broker-local RAG."
                )
                return self._execute_worker_unavailable_fallback(
                    request=request,
                    cleaned_query=cleaned_query,
                    session_id=session_id,
                    stored_history=stored_history,
                )
            if capability is None:
                logger.error(
                    "RAG worker returned no capability; bypassing OpenClaw and using broker-local RAG."
                )
                return self._execute_worker_unavailable_fallback(
                    request=request,
                    cleaned_query=cleaned_query,
                    session_id=session_id,
                    stored_history=stored_history,
                )
        if capability is not None:
            user_context["rag_prefetch_available"] = True

        run_turn_kwargs: dict[str, object] = {
            "query": cleaned_query,
            # The broker supplies bounded, access-scoped history explicitly.
            # Do not let the CLI silently replay an older persistent transcript.
            "session_id": f"{session_id}:turn:{uuid4().hex}",
            "user_context": user_context,
        }
        if capability is not None:
            try:
                run_turn_kwargs["rag_worker_env"] = capability.as_env()
            except RagWorkerClientError as exc:
                logger.warning(
                    "Unable to materialize the RAG worker capability. code=%s",
                    exc.code,
                )
                capability.revoke()
                if exc.code in _WORKER_BACKPRESSURE_CODES:
                    return self._worker_backpressure_answer(
                        request=request,
                        reason=exc.code,
                    )
                return self._execute_worker_unavailable_fallback(
                    request=request,
                    cleaned_query=cleaned_query,
                    session_id=session_id,
                    stored_history=stored_history,
                )
            except Exception:
                logger.exception(
                    "Unable to materialize the RAG worker capability; "
                    "bypassing OpenClaw and using broker-local RAG."
                )
                capability.revoke()
                return self._execute_worker_unavailable_fallback(
                    request=request,
                    cleaned_query=cleaned_query,
                    session_id=session_id,
                    stored_history=stored_history,
                )
        if request.cancel_token is not None:
            run_turn_kwargs["cancel_token"] = request.cancel_token
        if request.progress_callback is not None:
            run_turn_kwargs["progress_callback"] = request.progress_callback
        if request.answer_stream_callback is not None:
            run_turn_kwargs["answer_stream_callback"] = request.answer_stream_callback
        if request.force_heavy_mode:
            run_turn_kwargs["model_override"] = self._heavy_openclaw_model
            run_turn_kwargs["reasoning_effort_override"] = (
                self._heavy_openclaw_reasoning_effort
            )
        self._report_progress(request, "openclaw")
        prefetched_fallback: Answer | None = None
        verified_sources: tuple[Source, ...] | None = None
        fallback_progress_reported = False
        try:
            response = self._openclaw_client.run_turn(**run_turn_kwargs)
            source_snapshot = getattr(capability, "verified_sources", None)
            if callable(source_snapshot):
                verified_sources = source_snapshot()
            if not response.ok and capability is not None:
                fallback_answer = getattr(capability, "fallback_answer", None)
                if callable(fallback_answer):
                    fallback_progress_reported = True
                    self._report_progress(request, "rag")
                    try:
                        prefetched_fallback = fallback_answer(
                            stream=request.answer_stream_callback is not None,
                        )
                    except Exception:
                        logger.exception(
                            "Unable to adopt speculative RAG after OpenClaw failure."
                        )
        finally:
            if capability is not None:
                capability.revoke()
        self._raise_if_cancelled(request.cancel_token)
        if response.ok and response.result is not None:
            answer = self._to_answer(
                response.result.text,
                payload=response.result.payload,
                session_id=session_id,
                append_sources_to_response=request.append_sources_to_response,
                verified_sources=verified_sources,
                trusted_history_urls=tuple(url for _, _, urls in stored_history for url in urls),
            )
            self._raise_if_cancelled(request.cancel_token)
            self._record_openclaw_history_if_active(
                session_id=session_id,
                query=cleaned_query,
                answer=answer,
                cancel_token=request.cancel_token,
            )
            return answer

        if response.failure is not None:
            trace_event("chat.fallback", reason=response.failure.reason,
                        prefetch_available=prefetched_fallback is not None)
            stderr_preview = " ".join(
                (response.failure.stderr or "").strip().splitlines()[:2]
            ).strip()
            logger.warning(
                "OpenClaw unavailable. Falling back to local chat path. reason=%s detail=%s stderr=%s",
                response.failure.reason,
                response.failure.detail,
                stderr_preview,
            )

        if prefetched_fallback is not None:
            return self._finalize_prefetched_fallback(
                request=request,
                query=cleaned_query,
                session_id=session_id,
                answer=prefetched_fallback,
            )

        if capability is not None:
            # A capability always owns the speculative broker-local RAG. If that
            # bounded execution also failed, starting an unadmitted duplicate here
            # would bypass max_concurrent/max_pending and recreate the OOM path.
            return self._worker_backpressure_answer(
                request=request,
                reason="worker_execution_unavailable",
                report_progress=not fallback_progress_reported,
            )

        fallback_routing_history = request.routing_history_override
        fallback_generation_history = request.generation_history_override
        if fallback_routing_history is None and stored_history:
            fallback_routing_history = stored_history
        if fallback_generation_history is None and stored_history:
            fallback_generation_history = stored_history
        return self._execute_fallback(
            request=request,
            cleaned_query=cleaned_query,
            session_id=session_id,
            routing_history=fallback_routing_history,
            generation_history=fallback_generation_history,
            report_progress=not fallback_progress_reported,
        )

    def _execute_worker_unavailable_fallback(
        self,
        *,
        request: ChatEntryRequest,
        cleaned_query: str,
        session_id: str,
        stored_history: Sequence[ChatHistoryEntry],
    ) -> Answer:
        routing_history = request.routing_history_override
        generation_history = request.generation_history_override
        if routing_history is None and stored_history:
            routing_history = stored_history
        if generation_history is None and stored_history:
            generation_history = stored_history
        answer = self._execute_fallback(
            request=request,
            cleaned_query=cleaned_query,
            session_id=session_id,
            routing_history=routing_history,
            generation_history=generation_history,
        )
        metadata = dict(answer.metadata)
        metadata["openclaw_worker_unavailable"] = True
        return replace(answer, metadata=metadata)

    def _worker_backpressure_answer(
        self,
        *,
        request: ChatEntryRequest,
        reason: str,
        report_progress: bool = True,
    ) -> Answer:
        self._raise_if_cancelled(request.cancel_token)
        if report_progress:
            self._report_progress(request, "rag")
        normalized_reason = str(reason or "worker_overloaded")
        return Answer(
            text=_WORKER_BACKPRESSURE_MESSAGE,
            route="none",
            sources=[],
            metadata={
                "reason": normalized_reason,
                "retryable": True,
                "openclaw_worker_unavailable": True,
                "openclaw_worker_overloaded": normalized_reason
                == "worker_overloaded",
            },
        )

    def _execute_fallback(
        self,
        *,
        request: ChatEntryRequest,
        cleaned_query: str,
        session_id: str | None,
        routing_history: Sequence[ChatHistoryEntry] | None,
        generation_history: Sequence[ChatHistoryEntry] | None,
        report_progress: bool = True,
    ) -> Answer:
        fallback_request = ChatRequest(
            question_time=reference_now(),
            query=cleaned_query,
            access_context=request.access_context,
            question_author=request.question_author,
            history_scope=request.history_scope,
            force_fast_mode=request.force_fast_mode,
            force_heavy_mode=request.force_heavy_mode,
            force_disable_additional_memory=request.force_disable_additional_memory,
            routing_history_override=routing_history,
            generation_history_override=generation_history,
            append_sources_to_response=request.append_sources_to_response,
            extra_mode_instruction=request.extra_mode_instruction,
            disable_history=False,
            cancel_token=request.cancel_token,
            answer_stream_callback=request.answer_stream_callback,
        )
        self._raise_if_cancelled(request.cancel_token)
        if report_progress:
            self._report_progress(request, "rag")
        fallback_answer = self._chat_usecase.execute(fallback_request)
        self._raise_if_cancelled(request.cancel_token)
        if session_id is None:
            return fallback_answer
        self._record_openclaw_history_if_active(
            session_id=session_id,
            query=cleaned_query,
            answer=fallback_answer,
            cancel_token=request.cancel_token,
        )
        metadata = dict(fallback_answer.metadata)
        metadata["openclaw_fallback"] = True
        return replace(fallback_answer, metadata=metadata)

    def _admit_heavy_request(
        self,
        request: ChatEntryRequest,
    ) -> tuple[_HeavyAdmission | None, Answer | None]:
        if request.access_context.is_admin:
            return _HeavyAdmission(quota_exempt=True), None

        principal_id = str(request.access_context.user_id or "").strip()
        if not principal_id or self._heavy_usage_store is None:
            return None, self._heavy_unavailable_answer()
        try:
            decision = self._heavy_usage_store.consume(
                principal_id=principal_id,
                daily_limit=self._heavy_daily_limit,
            )
        except Exception:
            logger.exception("Unable to check heavy-mode daily usage quota.")
            return None, self._heavy_unavailable_answer()
        if decision.allowed:
            return _HeavyAdmission(quota_exempt=False, decision=decision), None
        return None, Answer(
            text=(
                "本日のheavyモードの使用上限"
                f"（{decision.limit}回）に達しました。"
                "翌日0:00（JST）以降に再度お試しください。"
            ),
            route="heavy_limit",
            metadata={
                "reason": "heavy_daily_limit",
                "heavy_mode_requested": True,
                "heavy_mode": False,
                "heavy_quota_exempt": False,
                "heavy_usage_date": decision.usage_date,
                "heavy_usage_used": decision.used,
                "heavy_usage_limit": decision.limit,
                "heavy_usage_remaining": decision.remaining,
                "heavy_rejection_reason": "heavy_daily_limit",
            },
        )

    def _heavy_unavailable_answer(self) -> Answer:
        return Answer(
            text=_HEAVY_MODE_UNAVAILABLE_MESSAGE,
            route="heavy_unavailable",
            metadata={
                "reason": "heavy_usage_unavailable",
                "heavy_mode_requested": True,
                "heavy_mode": False,
                "heavy_quota_exempt": False,
                "heavy_usage_date": None,
                "heavy_usage_used": None,
                "heavy_usage_limit": self._heavy_daily_limit,
                "heavy_usage_remaining": None,
                "heavy_rejection_reason": "heavy_usage_unavailable",
            },
        )

    @staticmethod
    def _heavy_stream_callback(
        callback: ChatAnswerStreamCallback,
    ) -> ChatAnswerStreamCallback:
        def _report(text: str) -> None:
            normalized = str(text or "")
            if not normalized:
                return
            if normalized.startswith(_HEAVY_MODE_NOTICE):
                callback(normalized)
                return
            callback(f"{_HEAVY_MODE_NOTICE}\n\n{normalized}")

        return _report

    def _decorate_heavy_answer(
        self,
        *,
        answer: Answer,
        admission: _HeavyAdmission,
    ) -> Answer:
        text = answer.text
        if not text:
            text = _HEAVY_MODE_NOTICE
        elif not text.startswith(_HEAVY_MODE_NOTICE):
            text = f"{_HEAVY_MODE_NOTICE}\n\n{text}"
        metadata = dict(answer.metadata)
        metadata.update(
            {
                "heavy_mode_requested": True,
                "heavy_mode": True,
                "heavy_quota_exempt": admission.quota_exempt,
                "heavy_usage_date": None,
                "heavy_usage_used": None,
                "heavy_usage_limit": self._heavy_daily_limit,
                "heavy_usage_remaining": None,
                "heavy_rejection_reason": None,
            }
        )
        if admission.decision is not None:
            metadata.update(
                {
                    "heavy_usage_date": admission.decision.usage_date,
                    "heavy_usage_used": admission.decision.used,
                    "heavy_usage_remaining": admission.decision.remaining,
                }
            )
        return replace(answer, text=text, metadata=metadata)

    def _finalize_prefetched_fallback(
        self,
        *,
        request: ChatEntryRequest,
        query: str,
        session_id: str,
        answer: Answer,
    ) -> Answer:
        self._raise_if_cancelled(request.cancel_token)
        final_text = answer.text
        if request.append_sources_to_response and "主な情報源:" not in final_text:
            final_text = final_text + format_sources(answer.sources)
        metadata = dict(answer.metadata)
        metadata["openclaw_fallback"] = True
        metadata["openclaw_prefetched_rag"] = True
        finalized = replace(answer, text=final_text, metadata=metadata)
        self._record_openclaw_history_if_active(
            session_id=session_id,
            query=query,
            answer=finalized,
            cancel_token=request.cancel_token,
        )
        return finalized

    def _record_openclaw_history_if_active(
        self,
        *,
        session_id: str,
        query: str,
        answer: Answer,
        cancel_token: CancellationToken | None,
    ) -> None:
        if cancel_token is None:
            self._record_openclaw_history(
                session_id=session_id,
                query=query,
                answer=answer,
            )
            return
        with cancel_token.commit_guard():
            self._record_openclaw_history(
                session_id=session_id,
                query=query,
                answer=answer,
            )

    @staticmethod
    def _raise_if_cancelled(cancel_token: CancellationToken | None) -> None:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

    @staticmethod
    def _report_progress(
        request: ChatEntryRequest,
        stage: ChatProgressStage,
    ) -> None:
        callback = request.progress_callback
        if callback is None:
            return
        try:
            callback(stage)
        except Exception:
            logger.exception("Failed to report chat progress. stage=%s", stage)

    def _openclaw_execution_lock(self, *, session_id: str) -> threading.Lock:
        with self._openclaw_history_lock:
            execution_lock = self._openclaw_execution_locks.get(session_id)
            if execution_lock is None:
                execution_lock = threading.Lock()
                self._openclaw_execution_locks[session_id] = execution_lock
            return execution_lock

    def _openclaw_history_snapshot(self, *, session_id: str) -> list[ChatHistoryEntry]:
        with self._openclaw_history_lock:
            history = self._openclaw_histories.get(session_id)
            return list(history) if history is not None else []

    def _record_openclaw_history(
        self,
        *,
        session_id: str,
        query: str,
        answer: Answer,
    ) -> None:
        user_text = (query or "").strip()
        assistant_text = (answer.text or "").strip()
        if not user_text or not assistant_text:
            return
        source_labels = [
            self._history_source(source)
            for source in answer.sources
            if (source.label or source.uri or source.id).strip()
        ]
        entry: ChatHistoryEntry = (user_text, assistant_text, source_labels)
        with self._openclaw_history_lock:
            history = self._openclaw_histories.get(session_id)
            if history is None:
                history = deque(maxlen=self._openclaw_history_max_turns)
                self._openclaw_histories[session_id] = history
            history.append(entry)

    @staticmethod
    def _history_source(source: Source) -> str:
        label = (source.label or source.uri or source.id).strip()
        uri = (source.uri or "").strip()
        if uri.startswith(("https://", "http://")) and uri not in label:
            return f"{label} ({uri})"
        return label

    def _serialize_openclaw_history(
        self,
        history: Sequence[ChatHistoryEntry] | None,
    ) -> list[dict[str, object]]:
        if not history or self._openclaw_history_max_turns <= 0:
            return []

        normalized: list[dict[str, object]] = []
        for item in list(history)[-self._openclaw_history_max_turns :]:
            try:
                user_text, assistant_text, raw_sources = item
            except (TypeError, ValueError):
                continue
            user_value = self._truncate_history_value(
                user_text,
                max_characters=self._openclaw_history_user_max_characters,
            )
            assistant_value = self._truncate_history_value(
                assistant_text,
                max_characters=self._openclaw_history_assistant_max_characters,
            )
            sources: list[str] = []
            if isinstance(raw_sources, str):
                source_candidates = [raw_sources]
            else:
                try:
                    source_candidates = list(raw_sources or [])
                except TypeError:
                    source_candidates = []
            for source in source_candidates[: self._openclaw_history_source_max_count]:
                source_value = self._truncate_history_value(
                    source,
                    max_characters=self._openclaw_history_source_max_characters,
                )
                if source_value:
                    sources.append(source_value)
            if not user_value and not assistant_value:
                continue
            normalized.append(
                {
                    "user": user_value,
                    "assistant": assistant_value,
                    "sources": sources,
                }
            )

        selected: list[dict[str, object]] = []
        consumed_characters = 0
        for item in reversed(normalized):
            sources = item["sources"]
            source_characters = (
                sum(len(value) for value in sources)
                if isinstance(sources, list)
                else 0
            )
            item_characters = (
                len(str(item["user"]))
                + len(str(item["assistant"]))
                + source_characters
            )
            if (
                consumed_characters + item_characters
                > self._openclaw_history_max_characters
            ):
                break
            selected.append(item)
            consumed_characters += item_characters
        selected.reverse()
        return selected

    @staticmethod
    def _truncate_history_value(value: object, *, max_characters: int) -> str:
        normalized = str(value or "").strip()
        if len(normalized) <= max_characters:
            return normalized
        if max_characters <= 1:
            return normalized[:max_characters]
        return normalized[: max_characters - 1] + "…"

    def _to_answer(
        self,
        text: str,
        *,
        payload: dict[str, object],
        session_id: str,
        append_sources_to_response: bool,
        verified_sources: tuple[Source, ...] | None = None,
        trusted_history_urls: tuple[str, ...] = (),
    ) -> Answer:
        direct_rag_answer = bool(
            payload.get("direct_rag_answer") is True
            or (
                isinstance(payload.get("metadata"), dict)
                and payload["metadata"].get("openclaw_direct_rag_answer") is True
            )
        )
        route = (
            str(payload.get("route") or "rag").strip() or "rag"
            if direct_rag_answer
            else "openclaw"
        )
        metadata = dict(payload.get("metadata") or {}) if isinstance(payload.get("metadata"), dict) else {}
        metadata.pop("routing_decision", None)
        if "fast_mode" not in metadata and "fastmode" in metadata:
            metadata["fast_mode"] = metadata.get("fastmode")
        fast_mode_value = payload.get("fast_mode")
        if fast_mode_value is None:
            fast_mode_value = payload.get("fastmode")
        if fast_mode_value is not None and "fast_mode" not in metadata:
            metadata["fast_mode"] = fast_mode_value
        if "rag_query" in payload and "rag_query" not in metadata:
            metadata["rag_query"] = payload.get("rag_query")
        if "rag_iterations" in payload and "rag_iterations" not in metadata:
            metadata["rag_iterations"] = payload.get("rag_iterations")
        openclaw_payload = dict(payload)
        openclaw_payload.pop("route", None)
        openclaw_payload.pop("routing_decision", None)
        metadata["openclaw_payload"] = openclaw_payload
        metadata["openclaw_session_id"] = session_id

        parsed_sources: list[Source] = []
        raw_sources = payload.get("sources")
        if isinstance(raw_sources, list):
            for item in raw_sources:
                if not isinstance(item, dict):
                    continue
                label = str(item.get("label") or "").strip()
                source_id = str(item.get("id") or label).strip()
                uri = str(item.get("uri") or "").strip()
                if not label and not source_id:
                    continue
                parsed_sources.append(
                    Source(
                        id=source_id or label,
                        label=label or source_id,
                        uri=uri,
                    )
                )

        final_text = text
        if verified_sources is not None:
            by_id = {source.id: source for source in verified_sources}
            by_uri = {source.uri: source for source in verified_sources if source.uri}
            protected_hosts = {"discord.com", "www.discord.com", "drive.google.com", "docs.google.com",
                               "canva.com", "www.canva.com"}
            canonical_sources = []
            repaired = dropped = 0
            for source in parsed_sources:
                canonical = by_id.get(source.id) or by_uri.get(source.uri)
                if canonical is not None:
                    if source.uri and canonical.uri and source.uri != canonical.uri:
                        final_text = final_text.replace(source.uri, canonical.uri)
                        repaired += 1
                    canonical_sources.append(canonical)
                elif (urlparse(source.uri).hostname in protected_hosts
                      and source.uri not in trusted_history_urls):
                    # The native model cannot invent a protected source citation.
                    if source.uri:
                        final_text = final_text.replace(source.uri, "（参照先を確認できません）")
                    dropped += 1
                else:
                    canonical_sources.append(source)
            parsed_sources = list(dict.fromkeys(canonical_sources))
            metadata["canonical_source_repairs"] = repaired
            metadata["unverified_source_drops"] = dropped
        if append_sources_to_response and "主な情報源:" not in final_text:
            final_text = final_text + format_sources(parsed_sources)

        return Answer(
            text=final_text,
            route=route,
            sources=parsed_sources,
            metadata=metadata,
        )

    @staticmethod
    def _normalize_history_scope(history_scope: str | int | None) -> str:
        if history_scope is None:
            return "default"
        value = str(history_scope).strip()
        return value or "default"
