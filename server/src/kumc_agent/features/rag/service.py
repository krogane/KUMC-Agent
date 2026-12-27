from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from functools import lru_cache
import json
import logging
from pathlib import Path
import re
from typing import Callable, Sequence
import unicodedata

import numpy as np

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.domain.models.routing import RoutingDecision
from kumc_agent.domain.ports.discord_state import DiscordStatePort
from kumc_agent.domain.ports.source_lifecycle import DiscordSourceStatusPort
from kumc_agent.domain.policies.refusal import REFUSAL_MESSAGE
from kumc_agent.domain.policies.history_scope import scoped_history_key
from kumc_agent.features.indexing.paths import IndexSnapshot
from kumc_agent.features.rag.access import RagAccessFilter
from kumc_agent.features.rag.config import RagConfig
from kumc_agent.features.rag.evidence import EvidenceReviewer, search_with_evidence
from kumc_agent.features.rag.query_resolution import resolve_retrieval_query
from kumc_agent.features.rag.priority_context import (
    named_file_candidates, recent_message_candidates, referenced_file_ids,
    requests_named_file, resolve_date_window,
)
from kumc_agent.features.rag.temporal import (
    enrich_temporal_metadata, order_temporal_candidates,
    resolve_temporal_intent, temporal_relation,
)
from kumc_agent.features.rag.components.generation import GenerationComponent
from kumc_agent.features.rag.components.retrieval import (
    RetrievalComponent,
    RetrievalResult,
)
from kumc_agent.features.rag.components.routing import QueryRouter
from kumc_agent.infra.retrieval.cross_encoder import CrossEncoderReranker
from kumc_agent.utils.migrate_summary_dir import summary_chunk_dir
from kumc_agent.utils.search_trace import (
    SearchTraceRecorder, text_hash, trace_chunks, trace_event, trace_span, traced_answer,
)
from kumc_agent.utils.reference_time import reference_time

logger = logging.getLogger(__name__)

ChatHistoryEntry = tuple[str, str, Sequence[str]]
AnswerStreamCallback = Callable[[str], None]
_MATERIAL_SEARCH_EXCLUDED_SOURCE_TYPES = frozenset(
    {"messages", "discord_message", "x_posts"}
)
_MATERIAL_NAME_SEPARATORS_RE = re.compile(r"[\s/\\_.\-:：,，、]+")
_MATERIAL_NAME_NOISE_RE = re.compile(r"[^0-9a-zぁ-んァ-ン一-龠々ー]+")
_MATERIAL_DATE_RE = re.compile(
    r"(?P<y>\d{4})\D{0,3}(?P<m>\d{1,2})\D{0,3}(?P<d>\d{1,2})"
)
_MATERIAL_VARIANT_FILLERS = ("例会", "定例会", "meeting", "mtg", "ミーティング")
_MATERIAL_LABEL_PREFIXES = ("議事録",)


@dataclass(frozen=True)
class _MaterialCatalogEntry:
    material_id: str
    source_type: str
    source_key: str
    canonical_name: str
    aliases: tuple[str, ...]
    raw_path: str


class RagService:
    _discord_state: DiscordStatePort | None = None

    def __init__(
        self,
        *,
        config: RagConfig,
        router: QueryRouter,
        retrieval: RetrievalComponent,
        generation: GenerationComponent,
        reranker: CrossEncoderReranker | None,
        discord_source_status: DiscordSourceStatusPort | None = None,
        trace_recorder: SearchTraceRecorder | None = None,
        evidence_reviewer: EvidenceReviewer | None = None,
        discord_state: DiscordStatePort | None = None,
    ) -> None:
        self._trace_recorder = trace_recorder
        self._config = config
        self._router = router
        self._retrieval = retrieval
        self._generation = generation
        self._reranker = reranker
        self._evidence_reviewer = evidence_reviewer
        self._discord_state = discord_state
        self._access_filter = RagAccessFilter(
            source_guild_ids=tuple(config.source_guild_ids),
            question_guild_ids=tuple(config.question_guild_ids),
            discord_source_status=discord_source_status,
        )
        self._chat_histories: dict[str, deque[ChatHistoryEntry]] = {}

    def invalidate_snapshot_cache(self) -> None:
        invalidate_retrieval = getattr(
            self._retrieval,
            "invalidate_snapshot_cache",
            None,
        )
        if callable(invalidate_retrieval):
            invalidate_retrieval()
        self._second_rec_chunk_map_cached.cache_clear()
        self._first_rec_chunk_map_cached.cache_clear()
        self._summary_chunk_map_cached.cache_clear()
        self._material_catalog_entries_cached.cache_clear()

    def conversation_scope(self, history_scope: str | int | None,
                           access_context: AccessContext) -> str:
        snapshot = getattr(self._retrieval, "active_snapshot", None)
        lifecycle = self._access_filter.discord_source_status
        revision = getattr(lifecycle, "history_revision", None)
        if lifecycle is not None and not callable(revision):
            # A lifecycle reader without revision support cannot attest old
            # answers. Give this call a new scope instead of retaining them.
            from uuid import uuid4
            lifecycle_revision = uuid4().hex
        else:
            lifecycle_revision = revision() if callable(revision) else None
        return scoped_history_key(history_scope, access_context, source_revision={
            "snapshot": getattr(snapshot, "manifest_sha256", None),
            "lifecycle": lifecycle_revision,
            "source_guilds": sorted(self._config.source_guild_ids),
            "question_guilds": sorted(self._config.question_guild_ids),
        })

    def answer(
        self,
        *,
        query: str,
        access_context: AccessContext,
        question_author: str | None = None,
        history_scope: str | int | None = None,
        force_fast_mode: bool = False,
        force_heavy_mode: bool = False,
        force_disable_additional_memory: bool = False,
        routing_history_override: Sequence[ChatHistoryEntry] | None = None,
        generation_history_override: Sequence[ChatHistoryEntry] | None = None,
        append_sources_to_response: bool = True,
        extra_mode_instruction: str | None = None,
        disable_history: bool = False,
        cancel_token: CancellationToken | None = None,
        answer_stream_callback: AnswerStreamCallback | None = None,
        question_time: datetime | None = None,
        original_user_query: str | None = None,
    ) -> Answer:
        self._raise_if_cancelled(cancel_token)
        snapshot_context = getattr(self._retrieval, "snapshot_context", None)
        context = snapshot_context() if callable(snapshot_context) else nullcontext()
        with reference_time(question_time), context as snapshot, trace_span(
            "rag", recorder=self._trace_recorder,
            query_sha256=text_hash(query or ""), query_characters=len(query or ""),
            disable_history=disable_history,
            force_disable_additional_memory=force_disable_additional_memory,
        ):
            trace_event("rag.snapshot", snapshot_id=getattr(snapshot, "snapshot_id", None),
                        manifest_sha256=getattr(snapshot, "manifest_sha256", None))
            return traced_answer(self._answer_with_pinned_snapshot(
                original_user_query=original_user_query,
                query=query,
                access_context=access_context,
                question_author=question_author,
                history_scope=self.conversation_scope(history_scope, access_context),
                force_fast_mode=force_fast_mode,
                force_heavy_mode=force_heavy_mode,
                force_disable_additional_memory=force_disable_additional_memory,
                routing_history_override=routing_history_override,
                generation_history_override=generation_history_override,
                append_sources_to_response=append_sources_to_response,
                extra_mode_instruction=extra_mode_instruction,
                disable_history=disable_history,
                cancel_token=cancel_token,
                answer_stream_callback=answer_stream_callback,
            ))

    def _answer_with_pinned_snapshot(
        self,
        *,
        query: str,
        access_context: AccessContext,
        original_user_query: str | None = None,
        question_author: str | None = None,
        history_scope: str | int | None = None,
        force_fast_mode: bool = False,
        force_heavy_mode: bool = False,
        force_disable_additional_memory: bool = False,
        routing_history_override: Sequence[ChatHistoryEntry] | None = None,
        generation_history_override: Sequence[ChatHistoryEntry] | None = None,
        append_sources_to_response: bool = True,
        extra_mode_instruction: str | None = None,
        disable_history: bool = False,
        cancel_token: CancellationToken | None = None,
        answer_stream_callback: AnswerStreamCallback | None = None,
    ) -> Answer:
        self._raise_if_cancelled(cancel_token)
        cleaned_query = (query or "").strip()
        answer_query = (original_user_query or cleaned_query).strip()
        if not cleaned_query:
            return Answer(text="", route="none", metadata={"reason": "empty_query"})

        if force_fast_mode:
            routing_history = []
            decision = RoutingDecision(target_model="rag")
            if self._discord_state is not None:
                if routing_history_override is not None:
                    routing_history = list(routing_history_override)
                elif not disable_history:
                    routing_history = self._history_for_prompt(limit=self._config.prompt_default_turns,
                                                               include_sources=False, history_scope=history_scope)
                decision = self._router.route(answer_query, question_author=question_author,
                                               history=routing_history, cancel_token=cancel_token)
        else:
            routing_history: Sequence[ChatHistoryEntry] | None
            if routing_history_override is not None:
                routing_history = list(routing_history_override)
            elif disable_history:
                routing_history = []
            else:
                routing_history = self._history_for_prompt(
                    limit=self._config.prompt_default_turns,
                    include_sources=False,
                    history_scope=history_scope,
                )
            route_kwargs: dict[str, object] = {
                "question_author": question_author,
                "history": routing_history,
            }
            if cancel_token is not None:
                route_kwargs["cancel_token"] = cancel_token
            decision = self._router.route(answer_query, **route_kwargs)
        trace_event("routing.raw", target_model=decision.target_model,
                    discord_query_kinds=[query.kind for query in decision.discord_queries],
                    recency_mode=decision.recency_mode,
                    use_additional_memory=decision.use_additional_memory,
                    material_name_hashes=[text_hash(name) for name in decision.material_names],
                    history_turns=0 if force_fast_mode else len(routing_history or []))
        self._raise_if_cancelled(cancel_token)
        if decision.target_model == "refusal":
            if answer_stream_callback is not None:
                answer_stream_callback(REFUSAL_MESSAGE)
            return self._finalize_answer(
                query=answer_query,
                answer=Answer(
                    text=REFUSAL_MESSAGE,
                    route="refusal",
                    sources=[],
                    metadata={"reason": "refusal_policy"},
                ),
                routing_decision=decision,
                force_fast_mode=force_fast_mode,
                force_heavy_mode=force_heavy_mode,
                history_scope=history_scope,
                disable_history=disable_history,
                cancel_token=cancel_token,
            )
        if force_disable_additional_memory and decision.use_additional_memory:
            decision = replace(decision, use_additional_memory=False)

        if generation_history_override is not None:
            generation_history = list(generation_history_override)
        elif disable_history:
            generation_history = []
        else:
            generation_history = self._history_for_prompt(
                limit=(
                    self._config.prompt_additional_turns
                    if decision.use_additional_memory
                    else self._config.prompt_default_turns
                ),
                include_sources=False,
                history_scope=history_scope,
            )

        trace_event("routing.effective", target_model=decision.target_model,
                    recency_mode=decision.recency_mode,
                    use_additional_memory=decision.use_additional_memory,
                    generation_history_turns=len(generation_history or []))
        retrieval_query = resolve_retrieval_query(
            query=cleaned_query, decision=decision, history=routing_history,
            enabled=self._config.resolve_followups,
        )
        temporal_intent = self._temporal_intent(answer_query) or self._temporal_intent(retrieval_query)
        date_window = resolve_date_window(answer_query) if self._config.recent_message_candidates_enabled else None
        if date_window is not None:
            extra_mode_instruction = "\n".join(filter(None, [extra_mode_instruction, date_window.description()]))
        if temporal_intent is not None:
            period = temporal_intent.description()
            retrieval_query = f"{retrieval_query}（{period}）"
            extra_mode_instruction = "\n".join(filter(None, [extra_mode_instruction, period]))
            trace_event("query.temporal", event_type=temporal_intent.event_type,
                        field=temporal_intent.field, years=list(temporal_intent.years),
                        recruitment_years=list(temporal_intent.recruitment_years))
        trace_event("query.resolved", changed=retrieval_query != cleaned_query,
                    original_sha256=text_hash(cleaned_query),
                    resolved_sha256=text_hash(retrieval_query))

        if decision.target_model == "no_rag":
            no_rag_generation = self._config.no_rag_generation
            answer = self._generation.generate_no_rag(
                query=answer_query,
                history=generation_history,
                provider=no_rag_generation.provider,
                temperature=no_rag_generation.temperature,
                max_output_tokens=no_rag_generation.max_output_tokens,
                answer_prompt_name=no_rag_generation.prompt_name,
                extra_mode_instruction=extra_mode_instruction,
                json_max_retries=self._config.answer_json_max_retries,
                cancel_token=cancel_token,
                answer_stream_callback=answer_stream_callback,
                force_heavy_mode=force_heavy_mode,
            )
            return self._finalize_answer(
                query=answer_query,
                answer=answer,
                routing_decision=decision,
                force_fast_mode=force_fast_mode,
                force_heavy_mode=force_heavy_mode,
                history_scope=history_scope,
                disable_history=disable_history,
                cancel_token=cancel_token,
            )

        discord_result = None
        if self._discord_state is not None and decision.discord_queries:
            self._raise_if_cancelled(cancel_token)
            discord_result = self._discord_state.query(decision.discord_queries, access=access_context)
            extra_mode_instruction = "\n".join(filter(None, [extra_mode_instruction, discord_result.instruction]))

        self._prepare_reranker_runtime(
            force_fast_mode=force_fast_mode,
            cancel_token=cancel_token,
        )
        effective_recency_mode = self._resolve_recency_mode(decision.recency_mode)
        mmr_query_vector = None
        mmr_snapshot = None
        if decision.target_model == "material_search":
            chunks = self._retrieve_material_route_chunks(
                query=retrieval_query,
                decision=decision,
                recency_mode=effective_recency_mode,
                force_fast_mode=force_fast_mode,
                access_context=access_context,
                cancel_token=cancel_token,
            )
            material_route = True
        else:
            retrieval_result = self._retrieve_chunks(
                query=retrieval_query,
                recency_mode=effective_recency_mode,
                excluded_source_types=None,
                access_context=access_context,
                cancel_token=cancel_token,
            )
            if isinstance(retrieval_result, RetrievalResult):
                chunks = list(retrieval_result.chunks)
                mmr_query_vector = retrieval_result.query_vector
                mmr_snapshot = retrieval_result.snapshot
            else:
                chunks = list(retrieval_result)
            material_route = False

        priority_chunks = self._priority_context(
            query=answer_query, history=routing_history,
            use_history=decision.use_additional_memory,
            access_context=access_context, date_window=date_window,
        )
        chunks = self._rank_and_select_chunks(
            query=retrieval_query,
            target_temporal_intent=temporal_intent,
            chunks=chunks,
            recency_mode=effective_recency_mode,
            force_fast_mode=force_fast_mode,
            access_context=access_context,
            query_vector=mmr_query_vector,
            snapshot=mmr_snapshot,
            cancel_token=cancel_token,
            priority_chunks=priority_chunks,
        )
        evidence_result = None
        exact_chunks = list(discord_result.chunks) if discord_result else []
        if exact_chunks:
            chunks = exact_chunks + chunks
        if self._config.evidence.enabled and self._evidence_reviewer is not None:
            def retry_retrieve(next_query: str, token: CancellationToken) -> list[Chunk]:
                result = self._retrieve_chunks(
                    query=next_query, recency_mode=effective_recency_mode,
                    excluded_source_types=None, access_context=access_context, cancel_token=token,
                )
                return self._rank_and_select_chunks(
                    query=next_query, chunks=list(result.chunks) if isinstance(result, RetrievalResult) else list(result),
                    target_temporal_intent=temporal_intent,
                    recency_mode=effective_recency_mode, force_fast_mode=force_fast_mode,
                    access_context=access_context, cancel_token=token,
                    query_vector=result.query_vector if isinstance(result, RetrievalResult) else None,
                    snapshot=result.snapshot if isinstance(result, RetrievalResult) else None,
                    priority_chunks=priority_chunks,
                )
            evidence_result = search_with_evidence(
                query=retrieval_query, initial_query=retrieval_query, chunks=chunks,
                settings=self._config.evidence, reviewer=self._evidence_reviewer,
                retrieve=retry_retrieve,
                filter_access=lambda values: self._filter_chunks_by_access(list(values), access_context=access_context),
                render=self._generation._chunk_to_context,
                context_max_characters=self._config.context_max_characters, cancel_token=cancel_token,
            )
            chunks = list(evidence_result.chunks)
            extra_mode_instruction = "\n".join(filter(None, [
                extra_mode_instruction, evidence_result.generation_instruction(),
            ]))
        # Defense in depth: every context is checked again immediately before
        # it can be passed to the answer model.
        if exact_chunks:
            exact_ids = {chunk.id for chunk in exact_chunks}
            chunks = exact_chunks + [chunk for chunk in chunks if chunk.id not in exact_ids]
        chunks = self._filter_chunks_by_access(chunks, access_context=access_context)
        trace_chunks("context.final", chunks)

        if not chunks:
            no_rag_generation = self._config.no_rag_generation
            answer = self._generation.generate_no_rag(
                query=answer_query,
                history=generation_history,
                provider=no_rag_generation.provider,
                temperature=no_rag_generation.temperature,
                max_output_tokens=no_rag_generation.max_output_tokens,
                answer_prompt_name=no_rag_generation.prompt_name,
                extra_mode_instruction=extra_mode_instruction,
                json_max_retries=self._config.answer_json_max_retries,
                cancel_token=cancel_token,
                answer_stream_callback=answer_stream_callback,
                force_heavy_mode=force_heavy_mode,
            )
            if evidence_result is not None:
                answer = replace(answer, metadata={**answer.metadata, "evidence_search": evidence_result.metadata()})
            return self._finalize_answer(
                query=answer_query,
                answer=answer,
                routing_decision=decision,
                force_fast_mode=force_fast_mode,
                force_heavy_mode=force_heavy_mode,
                history_scope=history_scope,
                disable_history=disable_history,
                cancel_token=cancel_token,
            )

        rag_generation = self._config.rag_generation
        answer = self._generation.generate_rag_answer(
            query=answer_query,
            chunks=chunks,
            history=generation_history,
            provider=rag_generation.provider,
            temperature=rag_generation.temperature,
            max_output_tokens=rag_generation.max_output_tokens,
            answer_prompt_name=rag_generation.prompt_name,
            append_sources_to_response=append_sources_to_response,
            extra_mode_instruction=extra_mode_instruction,
            json_max_retries=self._config.answer_json_max_retries,
            force_all_sources=material_route and not self._config.material_name_candidates_enabled,
            cancel_token=cancel_token,
            answer_stream_callback=answer_stream_callback,
            force_heavy_mode=force_heavy_mode,
        )
        if material_route:
            answer = replace(answer, route="material_search")
        if evidence_result is not None:
            answer = replace(answer, metadata={**answer.metadata, "evidence_search": evidence_result.metadata()})
        return self._finalize_answer(
            query=answer_query,
            answer=answer,
            routing_decision=decision,
            force_fast_mode=force_fast_mode,
            force_heavy_mode=force_heavy_mode,
            history_scope=history_scope,
            disable_history=disable_history,
            cancel_token=cancel_token,
        )

    def _retrieve_chunks(
        self,
        *,
        query: str,
        recency_mode: str,
        excluded_source_types: set[str] | None,
        access_context: AccessContext,
        cancel_token: CancellationToken | None = None,
    ) -> RetrievalResult:
        self._raise_if_cancelled(cancel_token)
        pinned_snapshot = getattr(self._retrieval, "active_snapshot", None)
        return self._retrieve_single_query_chunks(
            query=query,
            recency_mode=recency_mode,
            excluded_source_types=excluded_source_types,
            access_context=access_context,
            snapshot=pinned_snapshot,
            cancel_token=cancel_token,
        )

    def _retrieve_single_query_chunks(
        self,
        *,
        query: str,
        recency_mode: str,
        excluded_source_types: set[str] | None,
        access_context: AccessContext,
        snapshot: IndexSnapshot | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> RetrievalResult:
        self._raise_if_cancelled(cancel_token)
        retrieve_kwargs: dict[str, object] = {
            "dense_top_k": self._config.dense_top_k,
            "sparse_top_k": self._config.sparse_top_k,
            "sparse_initial_sparse_top_k": self._config.sparse_initial_sparse_top_k,
            "recency_mode": recency_mode,
            "recency_weight_soft": self._config.recency_weight_soft,
            "recency_weight_hard": self._config.recency_weight_hard,
            "recency_half_life_days": self._config.recency_half_life_days,
            "rrf_k": self._config.rrf_k,
            "dense_rrf_weight": self._config.dense_rrf_weight,
            "sparse_rrf_weight": self._config.sparse_rrf_weight,
            "mmr_lambda": self._config.mmr_lambda,
            "chunk_filter": lambda chunk: self._access_filter.allow_chunk(
                chunk,
                access=access_context,
            ),
        }
        if snapshot is not None:
            retrieve_kwargs["snapshot"] = snapshot
        if cancel_token is not None:
            retrieve_kwargs["cancel_token"] = cancel_token
        retrieved = self._retrieval.retrieve(query, **retrieve_kwargs)
        self._raise_if_cancelled(cancel_token)
        if isinstance(retrieved, RetrievalResult):
            retrieval_result = retrieved
        else:
            retrieval_result = RetrievalResult(
                chunks=tuple(retrieved),
                query_vector=None,
                snapshot=None,
            )
        chunks = self._filter_chunks_by_access(
            self._filter_chunks_by_source_type(
                retrieval_result.chunks,
                excluded_source_types=excluded_source_types,
            ),
            access_context=access_context,
        )
        return RetrievalResult(
            chunks=tuple(chunks),
            query_vector=retrieval_result.query_vector,
            snapshot=retrieval_result.snapshot,
        )

    def _retrieve_material_route_chunks(
        self,
        *,
        query: str,
        decision: RoutingDecision,
        recency_mode: str,
        force_fast_mode: bool,
        access_context: AccessContext,
        cancel_token: CancellationToken | None = None,
    ) -> list[Chunk]:
        self._raise_if_cancelled(cancel_token)
        excluded_source_types = set(_MATERIAL_SEARCH_EXCLUDED_SOURCE_TYPES)
        matched_entries = self._match_material_entries(
            material_names=decision.material_names,
            query=query,
            excluded_source_types=excluded_source_types,
            access_context=access_context,
            cancel_token=cancel_token,
        )
        trace_event("material.matches", material_ids=[entry.material_id for entry in matched_entries])
        if self._config.material_name_candidates_enabled:
            # Literal name matches are candidates, not proof that a single
            # semantically nearest filename answers the question. Keep eligible
            # cross-document/Discord evidence available to the normal ranker.
            broad = list(self._retrieve_chunks(
                query=query, recency_mode=recency_mode, excluded_source_types=None,
                access_context=access_context, cancel_token=cancel_token,
            ).chunks)
            named = self._build_material_context_chunks(
                query=query, entries=matched_entries, searched_chunks=[],
                force_fast_mode=force_fast_mode, access_context=access_context,
                cancel_token=cancel_token,
            ) if matched_entries else []
            trace_event("material.candidate_policy", literal_match_count=len(matched_entries),
                        dense_name_lock=False, cross_source_count=len(broad))
            return [*named, *broad]
        if not matched_entries:
            dense_name_contexts = self._material_name_dense_fallback_contexts(
                material_names=decision.material_names,
                query=query,
                excluded_source_types=excluded_source_types,
                force_fast_mode=force_fast_mode,
                access_context=access_context,
                cancel_token=cancel_token,
            )
            if dense_name_contexts:
                trace_chunks("material.dense_name_fallback", dense_name_contexts)
                return dense_name_contexts
            return list(
                self._retrieve_chunks(
                    query=query,
                    recency_mode=recency_mode,
                    excluded_source_types=excluded_source_types,
                    access_context=access_context,
                    cancel_token=cancel_token,
                ).chunks
            )

        material_keys = {
            self._normalize_material_key(entry.source_type, entry.source_key)
            for entry in matched_entries
        }
        searched = self._retrieve_material_limited_chunks(
            query=query,
            material_keys=material_keys,
            excluded_source_types=excluded_source_types,
            recency_mode=recency_mode,
            access_context=access_context,
            cancel_token=cancel_token,
        )
        if not searched:
            direct_contexts = self._build_material_context_chunks(
                query=query,
                entries=matched_entries,
                searched_chunks=[],
                force_fast_mode=force_fast_mode,
                access_context=access_context,
                cancel_token=cancel_token,
            )
            if direct_contexts:
                return direct_contexts
            dense_name_contexts = self._material_name_dense_fallback_contexts(
                material_names=decision.material_names,
                query=query,
                excluded_source_types=excluded_source_types,
                force_fast_mode=force_fast_mode,
                access_context=access_context,
                cancel_token=cancel_token,
            )
            if dense_name_contexts:
                return dense_name_contexts
            return list(
                self._retrieve_chunks(
                    query=query,
                    recency_mode=recency_mode,
                    excluded_source_types=excluded_source_types,
                    access_context=access_context,
                    cancel_token=cancel_token,
                ).chunks
            )

        contexts = self._build_material_context_chunks(
            query=query,
            entries=matched_entries,
            searched_chunks=searched,
            force_fast_mode=force_fast_mode,
            access_context=access_context,
            cancel_token=cancel_token,
        )
        if contexts:
            return contexts
        dense_name_contexts = self._material_name_dense_fallback_contexts(
            material_names=decision.material_names,
            query=query,
            excluded_source_types=excluded_source_types,
            force_fast_mode=force_fast_mode,
            access_context=access_context,
            cancel_token=cancel_token,
        )
        if dense_name_contexts:
            return dense_name_contexts
        return list(
            self._retrieve_chunks(
                query=query,
                recency_mode=recency_mode,
                excluded_source_types=excluded_source_types,
                access_context=access_context,
                cancel_token=cancel_token,
            ).chunks
        )

    def _priority_context(self, *, query, history, use_history, access_context, date_window=None) -> list[Chunk]:
        file_ids = referenced_file_ids(query, history, use_history=use_history) if self._config.reference_candidates_enabled else ()
        named_file_request = self._config.reference_candidates_enabled and requests_named_file(query) and not file_ids
        if not file_ids and date_window is None and not named_file_request:
            return []
        # The same pinned snapshot and lifecycle/ACL checks as normal retrieval.
        available = self._filter_chunks_by_access(list(self._first_rec_chunk_map().values()), access_context=access_context)
        priority = []
        for file_id in file_ids[:self._config.material_search_max_names]:
            matches = [chunk for chunk in available if chunk.metadata.get("drive_file_id") == file_id]
            if matches:
                chunk = min(matches, key=lambda value: value.index)
                priority.append(replace(chunk, metadata={**chunk.metadata,
                    "query_reference_match": "exact_file_id", "skip_parent_context": True}))
        if named_file_request:
            priority.extend(named_file_candidates(available, query=query, limit=self._config.material_search_max_names))
        if date_window is not None:
            priority.extend(recent_message_candidates(available, query=query, window=date_window,
                lookback_days=self._config.recent_message_lookback_days,
                limit=self._config.recent_message_max_candidates))
        trace_chunks("retrieval.priority_context", priority)
        return priority

    def _rank_and_select_chunks(
        self,
        *,
        query: str,
        chunks: list[Chunk],
        recency_mode: str,
        force_fast_mode: bool,
        access_context: AccessContext,
        query_vector: np.ndarray | None = None,
        snapshot: IndexSnapshot | None = None,
        cancel_token: CancellationToken | None = None,
        target_temporal_intent=None,
        priority_chunks: Sequence[Chunk] = (),
    ) -> list[Chunk]:
        self._raise_if_cancelled(cancel_token)
        priority_chunks = self._filter_chunks_by_access(list(priority_chunks), access_context=access_context)
        if not chunks and not priority_chunks:
            return []

        ranked = self._filter_chunks_by_access(
            chunks,
            access_context=access_context,
        )
        trace_chunks("ranking.access_filtered", ranked)
        if self._reranker is not None and ranked and not force_fast_mode:
            pool_size = max(0, int(self._config.rerank_pool_size))
            if pool_size > 0:
                ranked = ranked[:pool_size]
            scored = self._reranker.score_documents(query=query, chunks=ranked)
            self._raise_if_cancelled(cancel_token)
            scored.sort(key=lambda item: (-item[0], item[1]))
            ranked = [chunk for _, _, chunk in scored]
            trace_chunks("ranking.reranked", ranked, scores=[score for score, _, _ in scored])
        _ = recency_mode  # Applied before weighted RRF in RetrievalComponent.

        ranked = self._apply_parent_chunk_cap(ranked)
        trace_chunks("ranking.parent_cap", ranked)

        intent = target_temporal_intent or self._temporal_intent(query)
        if intent is not None:
            ranked = [enrich_temporal_metadata(chunk) for chunk in ranked]
            ranked = order_temporal_candidates(ranked, intent)
            trace_chunks("ranking.temporal", ranked,
                         relations=[temporal_relation(chunk, intent) for chunk in ranked])

        if force_fast_mode or not self._config.mmr_enabled:
            selected = ranked
        else:
            mmr_kwargs: dict[str, object] = {
                "query": query,
                "chunks": ranked,
                "mmr_lambda": self._config.mmr_lambda,
            }
            if cancel_token is not None:
                mmr_kwargs["cancel_token"] = cancel_token
            if query_vector is not None:
                mmr_kwargs["query_vector"] = query_vector
                if snapshot is not None:
                    mmr_kwargs["snapshot"] = snapshot
            selected = self._retrieval.reorder_with_mmr(**mmr_kwargs)
            if intent is not None:
                selected = order_temporal_candidates(selected, intent)

        # Exact references and bounded recent messages do not need embedding or
        # MMR. Add them after MMR so neither diversity nor rerank pooling can
        # remove the explicitly referenced file or the current announcement.
        priority_keys = {self._chunk_doc_key(chunk) for chunk in priority_chunks}
        selected = [*priority_chunks, *(chunk for chunk in selected if self._chunk_doc_key(chunk) not in priority_keys)]
        selected = selected[:max(0, int(self._config.top_k))]

        self._raise_if_cancelled(cancel_token)
        trace_chunks("ranking.selected", selected, fast_mode=force_fast_mode)
        result = self._filter_chunks_by_access(
            self._append_parent_chunks(selected),
            access_context=access_context,
        )
        if intent is not None:
            result = [enrich_temporal_metadata(chunk) for chunk in result]
            result = [replace(chunk, metadata={**chunk.metadata,
                "query_period_relation": temporal_relation(chunk, intent)}) for chunk in result]
        if self._config.context_max_characters > 0:
            # Allocate children first. Do not cut text in the middle of a table,
            # negation or reply; oversized parents can be omitted as a unit.
            child_keys = {self._chunk_doc_key(chunk) for chunk in selected}
            priority = sorted(result, key=lambda chunk: self._chunk_doc_key(chunk) not in child_keys)
            remaining = self._config.context_max_characters
            accepted: set[tuple[object, ...]] = set()
            seen_text: set[tuple[str, str]] = set()
            for chunk in priority:
                text_key = (chunk.document_id, text_hash(chunk.text))
                if text_key in seen_text:
                    continue
                seen_text.add(text_key)
                cost = len(self._generation._chunk_to_context(chunk)) + 24
                if cost <= remaining:
                    remaining -= cost
                    accepted.add(self._chunk_doc_key(chunk))
            result = [chunk for chunk in result if self._chunk_doc_key(chunk) in accepted]
            trace_event("context.budget", unit="rendered_characters", limit=self._config.context_max_characters,
                        used=self._config.context_max_characters - remaining,
                        kept=len(result), dropped=len(priority)-len(result))
        trace_chunks("ranking.parents_expanded", result)
        return result

    def _temporal_intent(self, query: str):
        if not self._config.temporal_ranking_enabled:
            return None
        return resolve_temporal_intent(
            query, fiscal_start_month=self._config.fiscal_year_start_month,
            publication_year_offset=self._config.encyclopedia_publication_year_offset,
        )

    def _prepare_reranker_runtime(
        self,
        *,
        force_fast_mode: bool,
        cancel_token: CancellationToken | None = None,
    ) -> None:
        self._raise_if_cancelled(cancel_token)
        if force_fast_mode or self._reranker is None:
            return
        prepare_runtime = getattr(self._reranker, "prepare_runtime", None)
        if not callable(prepare_runtime):
            return
        try:
            prepare_runtime()
        except Exception:
            logger.debug("Failed to preload reranker runtime.", exc_info=True)
        self._raise_if_cancelled(cancel_token)

    def _resolve_recency_mode(self, recency_mode: str) -> str:
        normalized = str(recency_mode or "").strip().lower()
        if normalized in {"off", "soft", "hard"}:
            return normalized
        fallback = str(self._config.recency_mode or "off").strip().lower()
        if fallback in {"off", "soft", "hard"}:
            return fallback
        return "off"

    def _apply_parent_chunk_cap(self, chunks: list[Chunk]) -> list[Chunk]:
        if not chunks:
            return []
        cap = int(self._config.parent_chunk_cap)
        if cap <= 0:
            return chunks

        counts: dict[tuple[object, ...], int] = {}
        capped: list[Chunk] = []
        for chunk in chunks:
            key = self._parent_cap_key(chunk)
            count = counts.get(key, 0)
            if count >= cap:
                continue
            counts[key] = count + 1
            capped.append(chunk)
        return capped

    def _parent_cap_key(self, chunk: Chunk) -> tuple[object, ...]:
        metadata = chunk.metadata or {}
        parent_id = self._normalize_chunk_id(metadata.get("parent_chunk_id"))
        if parent_id is None:
            return ("self", self._chunk_doc_key(chunk))
        key = self._chunk_lookup_key(metadata, parent_id)
        if key is None:
            return ("self", self._chunk_doc_key(chunk))
        return ("parent",) + key

    def _append_parent_chunks(
        self,
        chunks: list[Chunk],
    ) -> list[Chunk]:
        if not chunks or not self._config.parent_doc_enabled:
            return chunks

        ordered: list[Chunk] = []
        seen: set[tuple[object, ...]] = set()
        for chunk in chunks:
            key = self._chunk_doc_key(chunk)
            if key not in seen:
                seen.add(key)
                ordered.append(chunk)
            for candidate in self._parent_candidates_for_chunk(chunk):
                candidate_key = self._chunk_doc_key(candidate)
                if candidate_key in seen:
                    continue
                seen.add(candidate_key)
                ordered.append(candidate)
        return ordered

    def _parent_candidates_for_chunk(self, chunk: Chunk) -> list[Chunk]:
        metadata = chunk.metadata or {}
        if self._metadata_flag_enabled(metadata.get("skip_parent_context")):
            return []
        stage = metadata.get("chunk_stage")
        if stage == "second_recursive":
            first_parent_id = self._normalize_chunk_id(metadata.get("parent_chunk_id"))
            if first_parent_id is None:
                return []
            return self._first_or_summary_candidates(
                metadata=metadata,
                first_parent_id=first_parent_id,
            )
        return []

    def _first_or_summary_candidates(
        self,
        *,
        metadata: dict[str, object],
        first_parent_id: int,
    ) -> list[Chunk]:
        key = self._chunk_lookup_key(metadata, first_parent_id)
        if key is None:
            return []
        summary_chunks = self._summary_chunk_map().get(key)
        if summary_chunks and self._config.parent_context_mode == "summary_preferred":
            return list(summary_chunks)
        first_chunk = self._first_rec_chunk_map().get(key)
        if first_chunk is None:
            return []
        if summary_chunks and self._config.parent_context_mode == "verified_summary":
            expected = text_hash(first_chunk.text)
            if all(summary.metadata.get("summary_source_sha256") == expected
                   and summary.metadata.get("summary_model")
                   and summary.metadata.get("summary_prompt_sha256")
                   and summary.metadata.get("summary_generated_at") for summary in summary_chunks):
                return list(summary_chunks)
        return [first_chunk]

    def _second_rec_chunk_map(self) -> dict[tuple[object, ...], Chunk]:
        snapshot_id, chunks_root = self._active_chunks_snapshot()
        return self._second_rec_chunk_map_cached(snapshot_id, chunks_root)

    @lru_cache(maxsize=4)
    def _second_rec_chunk_map_cached(
        self,
        snapshot_id: str,
        chunks_root: Path,
    ) -> dict[tuple[object, ...], Chunk]:
        _ = snapshot_id
        return self._chunk_map_for_stage(chunks_root / "second_rec_chunk")

    def _first_rec_chunk_map(self) -> dict[tuple[object, ...], Chunk]:
        snapshot_id, chunks_root = self._active_chunks_snapshot()
        return self._first_rec_chunk_map_cached(snapshot_id, chunks_root)

    @lru_cache(maxsize=4)
    def _first_rec_chunk_map_cached(
        self,
        snapshot_id: str,
        chunks_root: Path,
    ) -> dict[tuple[object, ...], Chunk]:
        _ = snapshot_id
        return self._chunk_map_for_stage(chunks_root / "first_rec_chunk")

    def _summary_chunk_map(self) -> dict[tuple[object, ...], list[Chunk]]:
        snapshot_id, chunks_root = self._active_chunks_snapshot()
        return self._summary_chunk_map_cached(snapshot_id, chunks_root)

    @lru_cache(maxsize=4)
    def _summary_chunk_map_cached(
        self,
        snapshot_id: str,
        chunks_root: Path,
    ) -> dict[tuple[object, ...], list[Chunk]]:
        _ = snapshot_id
        stage_dir = summary_chunk_dir(chunks_root)
        chunks = self._load_stage_chunks(stage_dir)
        mapping: dict[tuple[object, ...], list[Chunk]] = {}
        for chunk in chunks:
            metadata = chunk.metadata or {}
            parent_id = self._normalize_chunk_id(metadata.get("parent_chunk_id"))
            if parent_id is None:
                continue
            key = self._chunk_lookup_key(metadata, parent_id)
            if key is None:
                continue
            mapping.setdefault(key, []).append(chunk)
        return mapping

    def _active_chunks_snapshot(self) -> tuple[str, Path]:
        snapshot = getattr(self._retrieval, "active_snapshot", None)
        if snapshot is not None:
            return str(snapshot.snapshot_id), Path(snapshot.chunks_dir)
        return "legacy-live", self._chunks_root_dir()

    def _chunk_map_for_stage(self, stage_dir: Path) -> dict[tuple[object, ...], Chunk]:
        chunks = self._load_stage_chunks(stage_dir)
        mapping: dict[tuple[object, ...], Chunk] = {}
        for chunk in chunks:
            metadata = chunk.metadata or {}
            chunk_id = self._normalize_chunk_id(metadata.get("chunk_id"))
            if chunk_id is None:
                continue
            key = self._chunk_lookup_key(metadata, chunk_id)
            if key is None or key in mapping:
                continue
            mapping[key] = chunk
        return mapping

    @staticmethod
    def _load_stage_chunks(stage_dir: Path) -> list[Chunk]:
        if not stage_dir.exists():
            return []
        chunks: list[Chunk] = []
        for path in sorted(stage_dir.rglob("*.jsonl")):
            try:
                with path.open("r", encoding="utf-8") as fr:
                    for line in fr:
                        raw = line.strip()
                        if not raw:
                            continue
                        payload = json.loads(raw)
                        if not isinstance(payload, dict):
                            continue
                        metadata = payload.get("metadata")
                        if not isinstance(metadata, dict):
                            metadata = {}
                        document_id = str(payload.get("document_id") or metadata.get("document_id") or "")
                        if not document_id:
                            source = metadata.get("drive_file_id") or metadata.get("source_file_name") or str(path)
                            document_id = text_hash(f"{metadata.get('source_type')}:{source}")
                        chunk_text = str(payload.get("text") or "")
                        chunk_id = str(payload.get("id") or "") or text_hash(
                            f"{document_id}:{metadata.get('chunk_stage')}:{metadata.get('chunk_id')}:{chunk_text}"
                        )
                        chunks.append(
                            Chunk(
                                id=chunk_id,
                                document_id=document_id,
                                text=chunk_text,
                                index=int(payload.get("index") or metadata.get("chunk_id") or 0),
                                metadata={str(key): value for key, value in metadata.items()},
                            )
                        )
            except Exception:
                logger.exception("Failed to load stage chunks from %s", path)
        return chunks

    def _chunks_root_dir(self) -> Path:
        active_chunks_dir = getattr(self._retrieval, "active_chunks_dir", None)
        if active_chunks_dir is not None:
            return Path(active_chunks_dir)
        return self._retrieval.index_dir.parent / "chunks"

    @staticmethod
    def _chunk_lookup_key(
        metadata: dict[str, object],
        chunk_id: int,
    ) -> tuple[object, ...] | None:
        source = metadata.get("drive_file_id") or metadata.get("source_file_name")
        if not source:
            return None
        source_type = metadata.get("source_type") or ""
        return (source_type, source, chunk_id)

    @staticmethod
    def _normalize_chunk_id(value: object) -> int | None:
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                return None
        return None

    @staticmethod
    def _metadata_flag_enabled(value: object) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value != 0
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return False

    @staticmethod
    def _chunk_doc_key(chunk: Chunk) -> tuple[object, ...]:
        metadata = chunk.metadata or {}
        stage = metadata.get("chunk_stage")
        source = metadata.get("drive_file_id") or metadata.get("source_file_name")
        chunk_id = metadata.get("chunk_id")
        if stage or source or chunk_id:
            return (stage, source, chunk_id)
        return ("content", chunk.text)

    @staticmethod
    def _normalize_source_type_filters(
        source_types: set[str] | None,
    ) -> set[str]:
        if not source_types:
            return set()
        normalized: set[str] = set()
        for value in source_types:
            source_type = str(value or "").strip().lower()
            if source_type:
                normalized.add(source_type)
        return normalized

    def _filter_chunks_by_source_type(
        self,
        chunks: Sequence[Chunk],
        *,
        excluded_source_types: set[str] | None,
    ) -> list[Chunk]:
        excluded = self._normalize_source_type_filters(excluded_source_types)
        if not excluded:
            return list(chunks)
        filtered: list[Chunk] = []
        for chunk in chunks:
            source_type = str((chunk.metadata or {}).get("source_type") or "").strip().lower()
            if source_type in excluded:
                continue
            filtered.append(chunk)
        return filtered

    def _filter_chunks_by_access(
        self,
        chunks: Sequence[Chunk],
        *,
        access_context: AccessContext,
    ) -> list[Chunk]:
        return self._access_filter.filter_chunks(chunks, access=access_context)

    def _normalize_material_name(self, value: str) -> str:
        variants = self._material_name_variants(value)
        return variants[0] if variants else ""

    def _material_name_variants(self, value: str) -> tuple[str, ...]:
        base = self._material_name_base(value)
        if not base:
            return tuple()

        candidates: list[str] = [base]
        for filler in _MATERIAL_VARIANT_FILLERS:
            if filler in base:
                candidates.append(base.replace(filler, ""))
        for label_prefix in _MATERIAL_LABEL_PREFIXES:
            if base.startswith(label_prefix):
                candidates.append(base[len(label_prefix) :])
            if base.endswith(label_prefix):
                candidates.append(base[: -len(label_prefix)])

        deduped: list[str] = []
        seen: set[str] = set()
        for candidate in candidates:
            normalized = self._material_name_base(candidate)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            deduped.append(normalized)
        return tuple(deduped)

    @staticmethod
    def _material_name_base(value: str) -> str:
        text = unicodedata.normalize("NFKC", str(value or "")).casefold()
        text = text.replace("\\", "/")
        text = _MATERIAL_DATE_RE.sub(
            lambda match: (
                f"{int(match.group('y')):04d}"
                f"{int(match.group('m')):02d}"
                f"{int(match.group('d')):02d}"
            ),
            text,
        )
        text = _MATERIAL_NAME_SEPARATORS_RE.sub(" ", text).strip()
        text = _MATERIAL_NAME_NOISE_RE.sub("", text)
        return text

    @staticmethod
    def _normalize_material_key(
        source_type: str,
        source_key: str,
    ) -> tuple[str, str]:
        return (
            str(source_type or "").strip().lower(),
            str(source_key or "").strip().casefold(),
        )

    def _metadata_material_key(
        self,
        metadata: dict[str, object] | None,
    ) -> tuple[str, str] | None:
        if not metadata:
            return None
        source_type = str(metadata.get("source_type") or "").strip().lower()
        if not source_type:
            return None
        source_key = str(
            metadata.get("drive_file_id") or metadata.get("source_file_name") or ""
        ).strip()
        if not source_key:
            return None
        return self._normalize_material_key(source_type, source_key)

    def _chunk_matches_material_keys(
        self,
        *,
        chunk: Chunk,
        material_keys: set[tuple[str, str]] | None,
        excluded_source_types: set[str] | None,
    ) -> bool:
        excluded = self._normalize_source_type_filters(excluded_source_types)
        metadata = chunk.metadata or {}
        if excluded:
            source_type = str(metadata.get("source_type") or "").strip().lower()
            if source_type in excluded:
                return False
        if not material_keys:
            return True
        key = self._metadata_material_key(metadata)
        return key in material_keys if key is not None else False

    def _material_catalog_entries(self) -> tuple[_MaterialCatalogEntry, ...]:
        snapshot = getattr(self._retrieval, "active_snapshot", None)
        if snapshot is not None:
            return self._material_catalog_entries_cached(
                str(snapshot.snapshot_id),
                Path(snapshot.index_dir),
            )
        return self._material_catalog_entries_cached(
            "legacy-live",
            Path(self._retrieval.index_dir),
        )

    @lru_cache(maxsize=4)
    def _material_catalog_entries_cached(
        self,
        snapshot_id: str,
        index_dir: Path,
    ) -> tuple[_MaterialCatalogEntry, ...]:
        _ = snapshot_id
        path = index_dir / "material_catalog.json"
        if not path.exists():
            return tuple()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            logger.exception("Failed to load material catalog: %s", path)
            return tuple()
        if not isinstance(payload, dict):
            return tuple()
        materials = payload.get("materials")
        if not isinstance(materials, list):
            return tuple()

        entries: list[_MaterialCatalogEntry] = []
        for row in materials:
            if not isinstance(row, dict):
                continue
            aliases_raw = row.get("aliases")
            aliases: list[str] = []
            if isinstance(aliases_raw, list):
                aliases = [str(value) for value in aliases_raw if str(value).strip()]
            entry = _MaterialCatalogEntry(
                material_id=str(row.get("material_id") or ""),
                source_type=str(row.get("source_type") or ""),
                source_key=str(row.get("source_key") or ""),
                canonical_name=str(row.get("canonical_name") or ""),
                aliases=tuple(aliases),
                raw_path=str(row.get("raw_path") or ""),
            )
            if not entry.material_id or not entry.source_type or not entry.source_key:
                continue
            entries.append(entry)
        return tuple(entries)

    def _allow_material_entry(
        self,
        entry: _MaterialCatalogEntry,
        *,
        access_context: AccessContext,
    ) -> bool:
        material_key = self._normalize_material_key(
            entry.source_type,
            entry.source_key,
        )
        first_chunks = self._first_rec_chunks_for_material_key(material_key)
        if first_chunks:
            return any(
                self._access_filter.allow_chunk(chunk, access=access_context)
                for chunk in first_chunks
            )
        # Catalog rows do not carry ACL metadata. Missing protected metadata
        # therefore fails closed; known public source types remain available.
        return self._access_filter.allow_metadata(
            {"source_type": entry.source_type},
            access=access_context,
        )

    def _match_material_entries(
        self,
        *,
        material_names: Sequence[str],
        query: str,
        excluded_source_types: set[str],
        access_context: AccessContext,
        cancel_token: CancellationToken | None = None,
    ) -> list[_MaterialCatalogEntry]:
        self._raise_if_cancelled(cancel_token)
        max_names = max(1, int(self._config.material_search_max_names))
        excluded = self._normalize_source_type_filters(excluded_source_types)
        normalized_names: list[tuple[str, ...]] = []
        seen_names: set[str] = set()
        for raw in material_names:
            variants = self._material_name_variants(raw)
            if not variants:
                continue
            canonical = variants[0]
            if canonical in seen_names:
                continue
            seen_names.add(canonical)
            normalized_names.append(variants)
            if len(normalized_names) >= max_names:
                break
        if not normalized_names:
            return []

        entries = [
            entry
            for entry in self._material_catalog_entries()
            if str(entry.source_type or "").strip().lower() not in excluded
            and self._allow_material_entry(entry, access_context=access_context)
        ]
        if not entries:
            return []

        def aliases(entry: _MaterialCatalogEntry) -> tuple[str, ...]:
            values = [entry.canonical_name, *entry.aliases]
            deduped: list[str] = []
            seen_aliases: set[str] = set()
            for value in values:
                for normalized in self._material_name_variants(value):
                    if normalized in seen_aliases:
                        continue
                    seen_aliases.add(normalized)
                    deduped.append(normalized)
            return tuple(deduped)

        aliases_by_entry = {entry.material_id: aliases(entry) for entry in entries}

        strict_matches: list[_MaterialCatalogEntry] = []
        for name_variants in normalized_names:
            name_set = set(name_variants)
            for entry in entries:
                alias_values = aliases_by_entry.get(entry.material_id, tuple())
                if any(alias in name_set for alias in alias_values):
                    strict_matches.append(entry)
        if strict_matches:
            return self._dedupe_material_entries(strict_matches, limit=max_names)

        partial_matches: list[_MaterialCatalogEntry] = []
        for name_variants in normalized_names:
            for entry in entries:
                alias_values = aliases_by_entry.get(entry.material_id, tuple())
                if any(
                    (name in alias) or (alias in name)
                    for name in name_variants
                    for alias in alias_values
                ):
                    partial_matches.append(entry)
        deduped_partial_matches = self._dedupe_material_entries(partial_matches, limit=None)
        if self._config.material_name_candidates_enabled:
            return deduped_partial_matches[:max_names]
        if len(deduped_partial_matches) <= 1:
            return deduped_partial_matches

        selected = self._select_partial_material_match_by_semantic(
            query=query,
            entries=deduped_partial_matches,
            excluded_source_types=excluded_source_types,
            access_context=access_context,
            cancel_token=cancel_token,
        )
        if selected is not None:
            return [selected]
        return deduped_partial_matches[:max_names]

    def _dedupe_material_entries(
        self,
        entries: Sequence[_MaterialCatalogEntry],
        *,
        limit: int | None,
    ) -> list[_MaterialCatalogEntry]:
        deduped: list[_MaterialCatalogEntry] = []
        seen_ids: set[str] = set()
        resolved_limit = max(1, int(limit)) if limit is not None else None
        for entry in entries:
            if entry.material_id in seen_ids:
                continue
            seen_ids.add(entry.material_id)
            deduped.append(entry)
            if resolved_limit is not None and len(deduped) >= resolved_limit:
                break
        return deduped

    def _select_partial_material_match_by_semantic(
        self,
        *,
        query: str,
        entries: Sequence[_MaterialCatalogEntry],
        excluded_source_types: set[str],
        access_context: AccessContext,
        cancel_token: CancellationToken | None = None,
    ) -> _MaterialCatalogEntry | None:
        self._raise_if_cancelled(cancel_token)
        cleaned_query = (query or "").strip()
        if not cleaned_query or len(entries) <= 1:
            return None

        material_keys = {
            self._normalize_material_key(entry.source_type, entry.source_key)
            for entry in entries
        }
        ranked = self._retrieve_filtered_candidates(
            query=cleaned_query,
            dense_top_k=max(1, self._config.dense_top_k),
            sparse_top_k=max(1, self._config.sparse_top_k),
            material_keys=material_keys,
            excluded_source_types=excluded_source_types,
            access_context=access_context,
            cancel_token=cancel_token,
        )
        if not ranked:
            return None
        top_key = self._metadata_material_key(ranked[0].metadata or {})
        if top_key is None:
            return None
        for entry in entries:
            entry_key = self._normalize_material_key(entry.source_type, entry.source_key)
            if entry_key == top_key:
                return entry
        return None

    def _material_name_dense_fallback_contexts(
        self,
        *,
        material_names: Sequence[str],
        query: str,
        excluded_source_types: set[str],
        force_fast_mode: bool,
        access_context: AccessContext,
        cancel_token: CancellationToken | None = None,
    ) -> list[Chunk]:
        self._raise_if_cancelled(cancel_token)
        selected = self._select_material_entry_by_dense_name(
            material_names=material_names,
            excluded_source_types=excluded_source_types,
            access_context=access_context,
            cancel_token=cancel_token,
        )
        if selected is None:
            return []
        return self._build_material_context_chunks(
            query=query,
            entries=[selected],
            searched_chunks=[],
            force_fast_mode=force_fast_mode,
            access_context=access_context,
            cancel_token=cancel_token,
        )

    def _select_material_entry_by_dense_name(
        self,
        *,
        material_names: Sequence[str],
        excluded_source_types: set[str],
        access_context: AccessContext,
        cancel_token: CancellationToken | None = None,
    ) -> _MaterialCatalogEntry | None:
        self._raise_if_cancelled(cancel_token)
        dense_ranker = getattr(self._retrieval, "rank_texts_by_dense", None)
        if not callable(dense_ranker):
            return None

        excluded = self._normalize_source_type_filters(excluded_source_types)
        entries = [
            entry
            for entry in self._material_catalog_entries()
            if str(entry.source_type or "").strip().lower() not in excluded
            and self._allow_material_entry(entry, access_context=access_context)
        ]
        if not entries:
            return None

        dense_queries: list[str] = []
        seen_queries: set[str] = set()
        for value in material_names:
            for candidate in self._material_name_variants(value):
                if not candidate or candidate in seen_queries:
                    continue
                seen_queries.add(candidate)
                dense_queries.append(candidate)
        if not dense_queries:
            return None

        texts = [self._material_entry_dense_text(entry) for entry in entries]
        best: tuple[float, _MaterialCatalogEntry] | None = None
        for dense_query in dense_queries:
            rank_kwargs: dict[str, object] = {
                "query": dense_query,
                "texts": texts,
                "top_k": 1,
            }
            if cancel_token is not None:
                rank_kwargs["cancel_token"] = cancel_token
            ranked = dense_ranker(**rank_kwargs)
            self._raise_if_cancelled(cancel_token)
            if not ranked:
                continue
            index, score = ranked[0]
            if index < 0 or index >= len(entries):
                continue
            candidate = entries[index]
            trace_event("material.dense_name_choice", query_sha256=text_hash(dense_query),
                        material_id=candidate.material_id, score=float(score),
                        candidate_count=len(entries))
            if best is None or score > best[0]:
                best = (score, candidate)
        return best[1] if best is not None else None

    @staticmethod
    def _material_entry_dense_text(entry: _MaterialCatalogEntry) -> str:
        parts = [entry.canonical_name, entry.source_key, *entry.aliases]
        values: list[str] = []
        seen: set[str] = set()
        for value in parts:
            text = str(value or "").strip()
            if not text or text in seen:
                continue
            seen.add(text)
            values.append(text)
        return "\n".join(values)

    def _retrieve_material_limited_chunks(
        self,
        *,
        query: str,
        material_keys: set[tuple[str, str]],
        excluded_source_types: set[str],
        recency_mode: str,
        access_context: AccessContext,
        cancel_token: CancellationToken | None = None,
    ) -> list[Chunk]:
        self._raise_if_cancelled(cancel_token)
        chunks = self._retrieve_filtered_candidates(
            query=query,
            dense_top_k=self._config.dense_top_k,
            sparse_top_k=self._config.sparse_top_k,
            material_keys=material_keys,
            excluded_source_types=excluded_source_types,
            recency_mode=recency_mode,
            access_context=access_context,
            cancel_token=cancel_token,
        )
        if chunks:
            return chunks
        return self._retrieve_filtered_candidates(
            query=query,
            dense_top_k=self._config.dense_top_k,
            sparse_top_k=0,
            material_keys=material_keys,
            excluded_source_types=excluded_source_types,
            recency_mode=recency_mode,
            access_context=access_context,
            cancel_token=cancel_token,
        )

    def _retrieve_filtered_candidates(
        self,
        *,
        query: str,
        dense_top_k: int,
        sparse_top_k: int,
        material_keys: set[tuple[str, str]] | None,
        excluded_source_types: set[str] | None,
        access_context: AccessContext,
        recency_mode: str = "off",
        cancel_token: CancellationToken | None = None,
    ) -> list[Chunk]:
        self._raise_if_cancelled(cancel_token)
        results: list[Chunk] = []
        seen: set[tuple[object, ...]] = set()
        target = max(1, dense_top_k)
        effective_recency_mode = self._resolve_recency_mode(recency_mode)
        for mult in (1, 2, 4, 8):
            self._raise_if_cancelled(cancel_token)
            dense_k = max(0, int(dense_top_k) * mult)
            sparse_k = max(0, int(sparse_top_k) * mult)
            retrieve_kwargs: dict[str, object] = {
                "dense_top_k": dense_k,
                "sparse_top_k": sparse_k,
                "recency_mode": effective_recency_mode,
                "recency_weight_soft": self._config.recency_weight_soft,
                "recency_weight_hard": self._config.recency_weight_hard,
                "recency_half_life_days": self._config.recency_half_life_days,
                "rrf_k": self._config.rrf_k,
                "dense_rrf_weight": self._config.dense_rrf_weight,
                "sparse_rrf_weight": self._config.sparse_rrf_weight,
                "mmr_lambda": self._config.mmr_lambda,
                "chunk_filter": lambda chunk: self._access_filter.allow_chunk(
                    chunk,
                    access=access_context,
                ),
            }
            if cancel_token is not None:
                retrieve_kwargs["cancel_token"] = cancel_token
            candidates = self._retrieval.retrieve(query, **retrieve_kwargs)
            self._raise_if_cancelled(cancel_token)
            for chunk in candidates:
                if not self._access_filter.allow_chunk(chunk, access=access_context):
                    continue
                if not self._chunk_matches_material_keys(
                    chunk=chunk,
                    material_keys=material_keys,
                    excluded_source_types=excluded_source_types,
                ):
                    continue
                key = self._chunk_doc_key(chunk)
                if key in seen:
                    continue
                seen.add(key)
                results.append(chunk)
                if len(results) >= target:
                    return results
        return results

    def _build_material_context_chunks(
        self,
        *,
        query: str,
        entries: Sequence[_MaterialCatalogEntry],
        searched_chunks: Sequence[Chunk],
        force_fast_mode: bool,
        access_context: AccessContext,
        cancel_token: CancellationToken | None = None,
    ) -> list[Chunk]:
        self._raise_if_cancelled(cancel_token)
        _ = query
        allowed_entries = [
            entry
            for entry in entries
            if self._allow_material_entry(entry, access_context=access_context)
        ]
        if not allowed_entries:
            return []

        entry_by_key = {
            self._normalize_material_key(entry.source_type, entry.source_key): entry
            for entry in allowed_entries
        }
        docs_by_key: dict[tuple[str, str], list[Chunk]] = {}
        ordered_keys: list[tuple[str, str]] = []
        seen_keys: set[tuple[str, str]] = set()
        for chunk in self._filter_chunks_by_access(
            searched_chunks,
            access_context=access_context,
        ):
            key = self._metadata_material_key(chunk.metadata or {})
            if key is None or key not in entry_by_key:
                continue
            docs_by_key.setdefault(key, []).append(chunk)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            ordered_keys.append(key)
        if not ordered_keys:
            ordered_keys = list(entry_by_key.keys())

        contexts: list[Chunk] = []
        char_limit = max(1, int(self._config.material_full_text_char_limit))
        for key in ordered_keys:
            self._raise_if_cancelled(cancel_token)
            entry = entry_by_key.get(key)
            if entry is None:
                continue
            representative_metadata = self._representative_metadata_for_material(
                material_key=key,
                searched_chunks=docs_by_key.get(key) or [],
                entry=entry,
            )
            raw_text = self._read_material_raw_text(entry)
            if raw_text and len(raw_text) < char_limit:
                contexts.append(
                    Chunk(
                        id=f"material:{entry.material_id}:raw",
                        document_id=f"material:{entry.material_id}",
                        text=raw_text,
                        index=0,
                        metadata=representative_metadata,
                    )
                )
                continue

            fallback = self._first_rec_chunks_for_material_key(key)
            if not fallback:
                fallback = docs_by_key.get(key) or []
            fallback = self._filter_chunks_by_access(
                fallback,
                access_context=access_context,
            )
            dense_contexts = self._select_dense_chunks_with_char_limit(
                query=query,
                chunks=fallback,
                char_limit=char_limit,
                fallback_metadata=representative_metadata,
                cancel_token=cancel_token,
            )
            if dense_contexts:
                contexts.extend(dense_contexts)
                continue
            if force_fast_mode or self._reranker is None or len(fallback) <= 1:
                contexts.extend(list(fallback[:3]))
            else:
                reranked = self._reranker.rerank(
                    query=query,
                    chunks=list(fallback),
                    top_k=min(3, len(fallback)),
                )
                self._raise_if_cancelled(cancel_token)
                contexts.extend(reranked)

        self._raise_if_cancelled(cancel_token)
        return self._filter_chunks_by_access(
            self._merge_unique_chunks(contexts),
            access_context=access_context,
        )

    def _select_dense_chunks_with_char_limit(
        self,
        *,
        query: str,
        chunks: Sequence[Chunk],
        char_limit: int,
        fallback_metadata: dict[str, object],
        cancel_token: CancellationToken | None = None,
    ) -> list[Chunk]:
        self._raise_if_cancelled(cancel_token)
        limit = max(1, int(char_limit))
        candidates = [chunk for chunk in chunks if (chunk.text or "").strip()]
        if not candidates:
            return []

        ordered = list(candidates)
        dense_ranker = getattr(self._retrieval, "rank_texts_by_dense", None)
        if callable(dense_ranker):
            texts = [chunk.text for chunk in candidates]
            rank_kwargs: dict[str, object] = {
                "query": query,
                "texts": texts,
                "top_k": len(texts),
            }
            if cancel_token is not None:
                rank_kwargs["cancel_token"] = cancel_token
            ranked = dense_ranker(**rank_kwargs)
            self._raise_if_cancelled(cancel_token)
            ranked_chunks: list[Chunk] = []
            seen_indices: set[int] = set()
            for index, _score in ranked:
                if index in seen_indices:
                    continue
                if index < 0 or index >= len(candidates):
                    continue
                seen_indices.add(index)
                ranked_chunks.append(candidates[index])
            if ranked_chunks:
                ordered = ranked_chunks

        selected: list[Chunk] = []
        used_chars = 0
        for chunk in ordered:
            remaining = limit - used_chars
            if remaining <= 0:
                break
            text = chunk.text or ""
            if not text.strip():
                continue
            if len(text) <= remaining:
                selected.append(self._with_fallback_metadata(chunk, fallback_metadata))
                used_chars += len(text)
                continue
            truncated = text[:remaining].rstrip()
            if not truncated:
                break
            selected.append(
                self._with_fallback_metadata(
                    replace(chunk, text=truncated),
                    fallback_metadata,
                )
            )
            used_chars += len(truncated)
            break
        return selected

    @staticmethod
    def _with_fallback_metadata(chunk: Chunk, fallback_metadata: dict[str, object]) -> Chunk:
        if not fallback_metadata:
            return chunk
        metadata = dict(chunk.metadata or {})
        if not metadata:
            metadata = dict(fallback_metadata)
        else:
            for key, value in fallback_metadata.items():
                metadata.setdefault(key, value)
        return replace(chunk, metadata=metadata)

    def _first_rec_chunks_for_material_key(
        self,
        material_key: tuple[str, str],
    ) -> list[Chunk]:
        matched: list[tuple[int, Chunk]] = []
        for key, chunk in self._first_rec_chunk_map().items():
            if len(key) < 3:
                continue
            source_type = str(key[0] or "")
            source_key = str(key[1] or "")
            normalized = self._normalize_material_key(source_type, source_key)
            if normalized != material_key:
                continue
            chunk_id_raw = key[2]
            try:
                chunk_id = int(chunk_id_raw)
            except (TypeError, ValueError):
                chunk_id = len(matched)
            matched.append((chunk_id, chunk))
        matched.sort(key=lambda item: item[0])
        return [chunk for _, chunk in matched]

    def _representative_metadata_for_material(
        self,
        *,
        material_key: tuple[str, str],
        searched_chunks: Sequence[Chunk],
        entry: _MaterialCatalogEntry,
    ) -> dict[str, object]:
        first_chunks = self._first_rec_chunks_for_material_key(material_key)
        if first_chunks:
            metadata = dict(first_chunks[0].metadata or {})
        elif searched_chunks:
            metadata = dict(searched_chunks[0].metadata or {})
        else:
            metadata = {}
        metadata.setdefault("source_type", entry.source_type)
        metadata.setdefault("source_file_name", entry.source_key)
        return metadata

    def _read_material_raw_text(self, entry: _MaterialCatalogEntry) -> str:
        if not entry.raw_path:
            return ""
        raw_path = Path(entry.raw_path)
        candidates: list[Path] = []
        if raw_path.is_absolute():
            candidates.append(raw_path)
        else:
            base_dir = self._base_dir()
            data_dir = self._retrieval.index_dir.parent
            raw_dir = self._raw_data_dir()
            candidates.extend(
                [
                    base_dir / raw_path,  # Legacy catalog stores path relative to base dir.
                    data_dir / raw_path,
                    raw_dir / raw_path,
                ]
            )

        seen: set[Path] = set()
        for path in candidates:
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if not resolved.exists() or not resolved.is_file():
                continue
            try:
                return resolved.read_text(encoding="utf-8").strip()
            except UnicodeDecodeError:
                return resolved.read_text(encoding="utf-8", errors="replace").strip()
            except Exception:
                logger.warning(
                    "Failed to read material raw file: %s",
                    resolved,
                    exc_info=True,
                )
                return ""
        return ""

    def _base_dir(self) -> Path:
        return self._retrieval.index_dir.parent.parent

    def _raw_data_dir(self) -> Path:
        return self._retrieval.index_dir.parent / "raw"

    @staticmethod
    def _merge_unique_chunks(chunks: Sequence[Chunk]) -> list[Chunk]:
        merged: list[Chunk] = []
        seen: set[tuple[object, ...]] = set()
        for chunk in chunks:
            key = RagService._chunk_doc_key(chunk)
            if key in seen:
                continue
            seen.add(key)
            merged.append(chunk)
        return merged

    def _finalize_answer(
        self,
        *,
        query: str,
        answer: Answer,
        routing_decision: RoutingDecision,
        force_fast_mode: bool,
        force_heavy_mode: bool,
        history_scope: str | int | None,
        disable_history: bool,
        cancel_token: CancellationToken | None = None,
    ) -> Answer:
        self._raise_if_cancelled(cancel_token)
        text = answer.text
        if force_fast_mode and text and answer.route != "refusal":
            text = f"{self._config.fast_model_notice}\n\n{text}"
        metadata = dict(answer.metadata)
        metadata["routing_decision"] = {
            "target_model": routing_decision.target_model,
            "recency_mode": routing_decision.recency_mode,
            "material_names": list(routing_decision.material_names),
            "use_additional_memory": routing_decision.use_additional_memory,
            "standalone_query": routing_decision.standalone_query,
        }
        metadata["fast_mode"] = force_fast_mode
        metadata["heavy_mode"] = force_heavy_mode
        finalized = replace(answer, text=text, metadata=metadata)
        self._raise_if_cancelled(cancel_token)
        if not disable_history:
            if cancel_token is None:
                self._record_history(
                    query=query,
                    answer=finalized.text,
                    sources=[source.label for source in finalized.sources],
                    history_scope=history_scope,
                )
            else:
                with cancel_token.commit_guard():
                    self._record_history(
                        query=query,
                        answer=finalized.text,
                        sources=[source.label for source in finalized.sources],
                        history_scope=history_scope,
                    )
        self._raise_if_cancelled(cancel_token)
        return finalized

    @staticmethod
    def _raise_if_cancelled(cancel_token: CancellationToken | None) -> None:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

    def _history_for_prompt(
        self,
        *,
        limit: int,
        include_sources: bool,
        history_scope: str | int | None,
    ) -> list[ChatHistoryEntry] | None:
        if not self._config.history_enabled:
            return None
        history_bucket = self._history_bucket(history_scope=history_scope)
        if limit <= 0 or history_bucket.maxlen == 0:
            return []
        selected = list(history_bucket)
        if len(selected) > limit:
            selected = selected[-limit:]
        if include_sources:
            return selected
        return [(user, assistant, []) for user, assistant, _ in selected]

    def _record_history(
        self,
        *,
        query: str,
        answer: str,
        sources: Sequence[str],
        history_scope: str | int | None,
    ) -> None:
        if not self._config.history_enabled:
            return
        history_bucket = self._history_bucket(history_scope=history_scope)
        user_text = (query or "").strip()
        assistant_text = (answer or "").strip()
        if not user_text or not assistant_text:
            return
        history_bucket.append((user_text, assistant_text, list(sources)))

    def _history_bucket(
        self,
        *,
        history_scope: str | int | None,
    ) -> deque[ChatHistoryEntry]:
        key = self._normalize_history_scope(history_scope)
        bucket = self._chat_histories.get(key)
        if bucket is not None:
            return bucket
        bucket = deque(maxlen=max(0, self._config.history_max_turns))
        self._chat_histories[key] = bucket
        return bucket

    @staticmethod
    def _normalize_history_scope(history_scope: str | int | None) -> str:
        if history_scope is None:
            return "__default__"
        value = str(history_scope).strip()
        return value or "__default__"
