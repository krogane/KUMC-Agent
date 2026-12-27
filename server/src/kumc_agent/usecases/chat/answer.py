from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Sequence

from kumc_agent.domain.cancellation import CancellationToken
from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.features.rag.service import RagService

ChatHistoryEntry = tuple[str, str, Sequence[str]]
ChatAnswerStreamCallback = Callable[[str], None]


@dataclass(frozen=True)
class ChatRequest:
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
    disable_history: bool = False
    cancel_token: CancellationToken | None = None
    answer_stream_callback: ChatAnswerStreamCallback | None = None
    question_time: datetime | None = None
    original_user_query: str | None = None


class ChatAnswerUsecase:
    def __init__(self, *, rag_service: RagService) -> None:
        self._rag_service = rag_service

    def conversation_scope(self, history_scope: str | int | None,
                           access_context: AccessContext) -> str:
        return self._rag_service.conversation_scope(history_scope, access_context)

    def execute(self, request: ChatRequest) -> Answer:
        answer_kwargs = {
            "query": request.query,
            "question_author": request.question_author,
            "history_scope": request.history_scope,
            "force_fast_mode": request.force_fast_mode,
            "force_heavy_mode": request.force_heavy_mode,
            "force_disable_additional_memory": request.force_disable_additional_memory,
            "routing_history_override": request.routing_history_override,
            "generation_history_override": request.generation_history_override,
            "append_sources_to_response": request.append_sources_to_response,
            "extra_mode_instruction": request.extra_mode_instruction,
            "disable_history": request.disable_history,
            "access_context": request.access_context,
        }
        if request.cancel_token is not None:
            answer_kwargs["cancel_token"] = request.cancel_token
        if request.question_time is not None:
            answer_kwargs["question_time"] = request.question_time
        if request.original_user_query is not None:
            answer_kwargs["original_user_query"] = request.original_user_query
        if request.answer_stream_callback is not None:
            answer_kwargs["answer_stream_callback"] = request.answer_stream_callback
        return self._rag_service.answer(
            **answer_kwargs,
        )
