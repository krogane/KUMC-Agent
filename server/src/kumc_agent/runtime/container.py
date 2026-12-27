from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from kumc_agent.config.load import load_runtime_config
from kumc_agent.config.schema import RuntimeConfig
from kumc_agent.domain.ports.llms import LLMPort
from kumc_agent.features.indexing.embedding_cache import FileIndexEmbeddingCache
from kumc_agent.features.indexing.paths import IndexSnapshotResolver
from kumc_agent.features.indexing.service import IndexingService
from kumc_agent.features.indexing.snapshot import IndexGenerationManager
from kumc_agent.features.rag.components.generation import GenerationComponent
from kumc_agent.features.rag.components.retrieval import RetrievalComponent
from kumc_agent.features.rag.components.routing import QueryRouter
from kumc_agent.features.rag.config import (
    EvidenceSearchSettings,
    RagConfig,
    RagGenerationSettings,
    RagPromptTextSettings,
)
from kumc_agent.features.rag.evidence import EvidenceReviewer, REVIEW_SCHEMA
from kumc_agent.features.rag.service import RagService
from kumc_agent.infra.embeddings.gemini import GeminiEmbedder
from kumc_agent.infra.embeddings.local import LocalEmbedder
from kumc_agent.infra.llm.gemini import GeminiLLM
from kumc_agent.infra.llm.gemini_rate_limit import (
    embedding_rate_limiter_name,
    index_summary_rate_limiter_name,
)
from kumc_agent.infra.llm.llama_cpp import LlamaCppLLM
from kumc_agent.infra.llm.openai_responses import ANSWER_JSON_SCHEMA, OpenAIResponsesLLM
from kumc_agent.infra.loaders.crafters_colony import CraftersColonyLoader
from kumc_agent.infra.loaders.discord import DiscordLoader
from kumc_agent.infra.loaders.discord_lifecycle import DiscordLifecycleStore
from kumc_agent.infra.storage.discord_state import DiscordStateRepository
from kumc_agent.infra.loaders.google_drive import GoogleDriveLoader
from kumc_agent.infra.loaders.hatenablog import HatenaBlogLoader
from kumc_agent.infra.openclaw.client import OpenClawClient
from kumc_agent.infra.openclaw.rag_worker import OpenClawRagWorker
from kumc_agent.infra.loaders.x import XPostsLoader
from kumc_agent.infra.retrieval.cross_encoder import CrossEncoderReranker
from kumc_agent.infra.retrieval.faiss import FaissLikeIndex
from kumc_agent.infra.retrieval.sudachi_bm25 import SudachiBM25Retriever
from kumc_agent.infra.storage.filesystem import FilePromptRepository, FileSystemStorage
from kumc_agent.infra.storage.heavy_usage import SQLiteHeavyUsageStore
from kumc_agent.runtime.context import RuntimeContext
from kumc_agent.usecases.chat.answer import ChatAnswerUsecase
from kumc_agent.usecases.chat.entry import ChatEntryUsecase
from kumc_agent.usecases.chat.route import ChatRouteUsecase
from kumc_agent.usecases.eval.ragas import EvaluateRagasUsecase
from kumc_agent.usecases.indexing.build import BuildIndexUsecase
from kumc_agent.usecases.indexing.rollback import RollbackIndexUsecase
from kumc_agent.usecases.indexing.update import UpdateIndexUsecase
from kumc_agent.usecases.warmup.run import WarmupUsecase
from kumc_agent.utils.reproducibility import runtime_fingerprint
from kumc_agent.utils.search_trace import SearchTraceRecorder


def _build_llm_for_route(
    *,
    provider: str,
    openai_model: str,
    gemini_model: str,
    llama_model_path: str,
    openai_api_key: str,
    gemini_api_key: str,
    gemini_requests_per_minute: int,
    reasoning_effort: str,
) -> LLMPort:
    normalized = (provider or "").strip().lower()
    if normalized in {"llama", "llama_cpp"}:
        return LlamaCppLLM(model_path=llama_model_path)
    if normalized == "openai":
        return OpenAIResponsesLLM(
            api_key=openai_api_key,
            model=openai_model,
            reasoning_effort=reasoning_effort,
            json_schema_name="answer",
            json_schema=ANSWER_JSON_SCHEMA,
        )
    if normalized == "gemini":
        return GeminiLLM(
            api_key=gemini_api_key,
            model=gemini_model,
            requests_per_minute=gemini_requests_per_minute,
        )
    raise ValueError(
        "Unsupported RAG generation provider. Use 'openai', 'gemini', or 'llama_cpp'."
    )


def _build_indexing_stage_llm(
    *,
    provider: str,
    gemini_model: str,
    llama_model_path: str,
    gemini_api_key: str,
    gemini_requests_per_minute: int,
    limiter_name: str = "",
) -> LLMPort | None:
    normalized = (provider or "").strip().lower()
    if normalized in {"", "none", "off", "disabled", "false", "0"}:
        return None
    if normalized in {"llama", "llama_cpp"}:
        if not llama_model_path:
            return None
        return LlamaCppLLM(model_path=llama_model_path)
    if normalized == "gemini":
        if not gemini_api_key:
            return None
        kwargs: dict[str, object] = {
            "api_key": gemini_api_key,
            "model": gemini_model,
            "requests_per_minute": gemini_requests_per_minute,
        }
        if limiter_name:
            kwargs["limiter_name"] = limiter_name
        return GeminiLLM(**kwargs)
    raise ValueError(
        "Unsupported indexing stage llm provider. Use 'none', 'gemini', or 'llama'."
    )


def _build_summary_chunk_llm(config: RuntimeConfig) -> LLMPort | None:
    chunking = config.indexing.chunking
    return _build_indexing_stage_llm(
        provider=chunking.summary_llm_provider,
        gemini_model=chunking.summary_gemini_model,
        llama_model_path=chunking.summary_llama_model_path,
        gemini_api_key=config.integrations.gemini_api_key,
        gemini_requests_per_minute=config.integrations.gemini_summary_requests_per_minute,
        limiter_name=index_summary_rate_limiter_name(),
    )


def build_runtime_context(
    *,
    base_dir: Path | None = None,
    before_initialize: Callable[[RuntimeConfig], None] | None = None,
) -> RuntimeContext:
    config = load_runtime_config(base_dir=base_dir)
    if before_initialize is not None:
        before_initialize(config)
    trace_recorder = (
        SearchTraceRecorder(
            config.ops.search_trace_path,
            runtime_fingerprint=runtime_fingerprint(config),
            max_bytes=config.ops.search_trace_max_bytes,
            backup_count=config.ops.search_trace_backup_count,
        ) if config.ops.search_trace_enabled else None
    )
    discord_lifecycle_store = DiscordLifecycleStore(
        root_dir=config.app.raw_dir / "messages",
        tombstone_retention_days=(
            config.integrations.discord.tombstone_retention_days
        ),
    )

    if config.providers.embeddings.provider == "gemini":
        embedder = GeminiEmbedder(
            api_key=config.integrations.gemini_api_key,
            model_name=config.providers.embeddings.model,
            dimensions=config.providers.embeddings.dimensions,
            document_cache_max_entries=config.providers.embeddings.document_cache_max_entries,
            requests_per_minute=config.integrations.gemini_embedding_requests_per_minute,
            limiter_name=embedding_rate_limiter_name(),
        )
    else:
        embedder = LocalEmbedder(
            model_name=config.providers.embeddings.model,
            dimensions=config.providers.embeddings.dimensions,
        )

    rag_llm = _build_llm_for_route(
        provider=config.rag.generation.rag.provider,
        openai_model=config.rag.generation.rag.openai_model,
        gemini_model=config.rag.generation.rag.gemini_model,
        llama_model_path=config.rag.generation.rag.llama_model_path,
        openai_api_key=config.integrations.openai_api_key,
        gemini_api_key=config.integrations.gemini_api_key,
        gemini_requests_per_minute=config.integrations.gemini_requests_per_minute,
        reasoning_effort=config.rag.generation.rag.thinking_level,
    )
    no_rag_llm = _build_llm_for_route(
        provider=config.rag.generation.no_rag.provider,
        openai_model=config.rag.generation.no_rag.openai_model,
        gemini_model=config.rag.generation.no_rag.gemini_model,
        llama_model_path=config.rag.generation.no_rag.llama_model_path,
        openai_api_key=config.integrations.openai_api_key,
        gemini_api_key=config.integrations.gemini_api_key,
        gemini_requests_per_minute=config.integrations.gemini_requests_per_minute,
        reasoning_effort=config.rag.generation.no_rag.thinking_level,
    )
    refusal_llm = _build_llm_for_route(
        provider=config.rag.generation.refusal.provider,
        openai_model=config.rag.generation.refusal.openai_model,
        gemini_model=config.rag.generation.refusal.gemini_model,
        llama_model_path=config.rag.generation.refusal.llama_model_path,
        openai_api_key=config.integrations.openai_api_key,
        gemini_api_key=config.integrations.gemini_api_key,
        gemini_requests_per_minute=config.integrations.gemini_requests_per_minute,
        reasoning_effort=config.rag.generation.refusal.thinking_level,
    )
    heavy_llm = _build_llm_for_route(
        provider="openai",
        openai_model=config.heavy.rag.openai_model,
        gemini_model="",
        llama_model_path="",
        openai_api_key=config.integrations.openai_api_key,
        gemini_api_key="",
        gemini_requests_per_minute=1,
        reasoning_effort=config.heavy.rag.reasoning_effort,
    )
    summary_chunk_llm = _build_summary_chunk_llm(config)

    snapshot_resolver = IndexSnapshotResolver(
        index_root=config.app.index_dir,
        legacy_chunks_path=config.app.chunks_path,
        legacy_documents_path=config.app.raw_dir / "documents.jsonl",
    )
    storage = FileSystemStorage(
        chunks_path=config.app.chunks_path,
        raw_dir=config.app.raw_dir,
        snapshot_resolver=snapshot_resolver,
    )
    dense_index = FaissLikeIndex(
        index_dir=config.app.index_dir,
        snapshot_resolver=snapshot_resolver,
    )
    sparse_index = SudachiBM25Retriever(
        index_dir=config.app.index_dir,
        sudachi_mode=config.features.retrieval.sudachi_mode,
        bm25_k1=config.features.retrieval.sparse_bm25_k1,
        bm25_b=config.features.retrieval.sparse_bm25_b,
        use_normalized_form=config.features.retrieval.sparse_use_normalized_form,
        remove_symbols=config.features.retrieval.sparse_remove_symbols,
        snapshot_resolver=snapshot_resolver,
    )

    retrieval_component = RetrievalComponent(
        embedder=embedder,
        dense_index=dense_index,
        sparse_index=sparse_index,
        sparse_sudachi_mode=config.features.retrieval.sudachi_mode,
        sparse_use_normalized_form=config.features.retrieval.sparse_use_normalized_form,
        sparse_remove_symbols=config.features.retrieval.sparse_remove_symbols,
    )

    reranker = (
        CrossEncoderReranker(model_name=config.providers.reranker.model)
        if config.providers.reranker.enabled
        else None
    )

    prompt_repo = FilePromptRepository(config.base_dir / "assets" / "prompts")
    generation_component = GenerationComponent(
        llm=rag_llm,
        no_rag_llm=no_rag_llm,
        refusal_llm=refusal_llm,
        heavy_llm=heavy_llm,
        prompts=prompt_repo,
        source_max_count=config.app.source_max_count,
        raw_dir=config.app.raw_dir,
        discord_messages_dir_resolver=(
            discord_lifecycle_store.resolve_active_dir
        ),
        prompt_texts=RagPromptTextSettings(
            empty_context=config.rag.prompt_texts.empty_context,
            empty_history=config.rag.prompt_texts.empty_history,
            history_user_prefix=config.rag.prompt_texts.history_user_prefix,
            history_assistant_prefix=config.rag.prompt_texts.history_assistant_prefix,
            history_sources_label=config.rag.prompt_texts.history_sources_label,
            gemini_header_chat_history=config.rag.prompt_texts.gemini_header_chat_history,
            gemini_header_retry_history=config.rag.prompt_texts.gemini_header_retry_history,
            gemini_header_circle_info=config.rag.prompt_texts.gemini_header_circle_info,
            gemini_header_context=config.rag.prompt_texts.gemini_header_context,
            gemini_header_output_format=config.rag.prompt_texts.gemini_header_output_format,
            gemini_header_instructions=config.rag.prompt_texts.gemini_header_instructions,
            gemini_header_question=config.rag.prompt_texts.gemini_header_question,
            llama_header_question=config.rag.prompt_texts.llama_header_question,
            llama_header_previous_attempt=config.rag.prompt_texts.llama_header_previous_attempt,
            llama_header_circle_info=config.rag.prompt_texts.llama_header_circle_info,
            llama_header_context=config.rag.prompt_texts.llama_header_context,
            llama_header_output_format=config.rag.prompt_texts.llama_header_output_format,
            llama_header_instructions=config.rag.prompt_texts.llama_header_instructions,
        ),
    )

    router = QueryRouter(
        prompts_dir=config.base_dir / "assets" / "prompts",
        routing_enabled=config.rag.routing.enabled,
        provider=config.rag.routing.provider,
        openai_model=config.rag.routing.openai_model,
        gemini_model=config.rag.routing.gemini_model,
        llama_model_path=config.rag.routing.llama_model_path,
        prompt_name=config.rag.routing.prompt_name,
        temperature=config.rag.routing.temperature,
        max_new_tokens=config.rag.routing.max_new_tokens,
        log_enabled=config.rag.routing.log_enabled,
        material_search_max_names=config.rag.routing.material_search_max_names,
        llm_threads=config.providers.llm.threads,
        llm_gpu_layers=config.providers.llm.gpu_layers,
        llm_ctx_size=4096,
        gemini_api_key=config.integrations.gemini_api_key,
        gemini_requests_per_minute=config.integrations.gemini_requests_per_minute,
        openai_api_key=config.integrations.openai_api_key,
        reasoning_effort=config.rag.routing.reasoning_effort,
    )

    rag_service = RagService(
        config=RagConfig(
            evidence=EvidenceSearchSettings(
                enabled=config.rag.evidence.enabled,
                max_additional_searches=config.rag.evidence.max_additional_searches,
                budget_seconds=config.rag.evidence.budget_seconds,
                review_max_characters=config.rag.evidence.review_max_characters,
                final_max_contexts=config.rag.evidence.final_max_contexts,
            ),
            top_k=config.features.retrieval.top_k,
            dense_top_k=config.features.retrieval.dense_top_k,
            sparse_top_k=config.features.retrieval.sparse_top_k,
            sparse_initial_sparse_top_k=(
                config.features.retrieval.sparse_initial_sparse_top_k
            ),
            rerank_pool_size=config.features.retrieval.rerank_pool_size,
            rrf_k=config.features.retrieval.rrf_k,
            dense_rrf_weight=config.features.retrieval.dense_rrf_weight,
            sparse_rrf_weight=config.features.retrieval.sparse_rrf_weight,
            mmr_lambda=config.features.retrieval.mmr_lambda,
            recency_weight_soft=config.features.retrieval.recency_weight_soft,
            recency_weight_hard=config.features.retrieval.recency_weight_hard,
            recency_half_life_days=config.features.retrieval.recency_half_life_days,
            source_max_count=config.app.source_max_count,
            recency_mode=config.features.recency_mode,
            rag_generation=RagGenerationSettings(
                provider=config.rag.generation.rag.provider,
                temperature=config.rag.generation.rag.temperature,
                max_output_tokens=config.rag.generation.rag.max_output_tokens,
                prompt_name=config.rag.generation.rag.prompt_name,
            ),
            no_rag_generation=RagGenerationSettings(
                provider=config.rag.generation.no_rag.provider,
                temperature=config.rag.generation.no_rag.temperature,
                max_output_tokens=config.rag.generation.no_rag.max_output_tokens,
                prompt_name=config.rag.generation.no_rag.prompt_name,
            ),
            refusal_generation=RagGenerationSettings(
                provider=config.rag.generation.refusal.provider,
                temperature=config.rag.generation.refusal.temperature,
                max_output_tokens=config.rag.generation.refusal.max_output_tokens,
                prompt_name=config.rag.generation.refusal.prompt_name,
            ),
            material_search_max_names=config.rag.routing.material_search_max_names,
            parent_doc_enabled=config.features.retrieval.parent_doc_enabled,
            material_name_candidates_enabled=config.features.retrieval.material_name_candidates_enabled,
            temporal_ranking_enabled=config.features.retrieval.temporal_ranking_enabled,
            reference_candidates_enabled=config.features.retrieval.reference_candidates_enabled,
            recent_message_candidates_enabled=config.features.retrieval.recent_message_candidates_enabled,
            recent_message_lookback_days=config.features.retrieval.recent_message_lookback_days,
            recent_message_max_candidates=config.features.retrieval.recent_message_max_candidates,
            mmr_enabled=config.features.retrieval.mmr_enabled,
            parent_context_mode=config.features.retrieval.parent_context_mode,
            context_max_characters=config.features.retrieval.context_max_characters,
            fiscal_year_start_month=config.features.retrieval.fiscal_year_start_month,
            encyclopedia_publication_year_offset=config.features.retrieval.encyclopedia_publication_year_offset,
            parent_chunk_cap=config.features.retrieval.parent_chunk_cap,
            material_full_text_char_limit=(
                config.features.retrieval.material_full_text_char_limit
            ),
            answer_json_max_retries=config.rag.answer_json_max_retries,
            history_enabled=config.rag.history.enabled,
            history_max_turns=config.rag.history.max_turns,
            prompt_default_turns=config.rag.history.prompt_default_turns,
            resolve_followups=config.rag.history.resolve_followups,
            prompt_additional_turns=config.rag.history.prompt_additional_turns,
            fast_model_notice=config.rag.fast_model_notice,
            source_guild_ids=tuple(
                str(value)
                for value in config.integrations.discord.source_guild_allow_list
            ),
            question_guild_ids=tuple(
                str(value)
                for value in config.security.discord_question_guild_allow_list
            ),
        ),
        router=router,
        retrieval=retrieval_component,
        generation=generation_component,
        reranker=reranker,
        discord_source_status=discord_lifecycle_store,
        discord_state=(DiscordStateRepository(
            snapshot_resolver=snapshot_resolver, lifecycle=discord_lifecycle_store,
            source_guild_ids=tuple(str(value) for value in config.integrations.discord.source_guild_allow_list),
            question_guild_ids=tuple(str(value) for value in config.security.discord_question_guild_allow_list),
            page_size=config.integrations.discord.state_page_size,
        ) if config.integrations.discord.server_state_enabled else None),
        trace_recorder=trace_recorder,
        evidence_reviewer=EvidenceReviewer(
            llm=OpenAIResponsesLLM(
                api_key=config.integrations.openai_api_key,
                model=config.rag.evidence.openai_model,
                reasoning_effort=config.rag.evidence.reasoning_effort,
                json_schema_name="evidence_review", json_schema=REVIEW_SCHEMA,
            ),
            prompt=prompt_repo.get(config.rag.evidence.prompt_name),
            max_output_tokens=config.rag.evidence.max_output_tokens,
        ) if config.rag.evidence.enabled else None,
    )

    indexing_service = IndexingService(
        storage=storage,
        embedder=embedder,
        faiss_index=dense_index,
        bm25_index=sparse_index,
        raw_dir=config.app.raw_dir,
        app_config=config,
        summary_llm=summary_chunk_llm,
        discord_messages_dir_resolver=(
            discord_lifecycle_store.resolve_active_dir
        ),
        embedding_cache=(
            FileIndexEmbeddingCache(
                config.app.cache_dir / "index_embeddings"
            )
            if config.indexing.embedding_cache.enabled
            else None
        ),
    )

    drive_loader = GoogleDriveLoader(
        metadata_cards_enabled=config.integrations.drive.metadata_cards_enabled,
        folder_id=config.integrations.drive.folder_id,
        credentials_path=config.integrations.drive.google_application_credentials,
        raw_dir=config.app.raw_dir,
        max_files=config.integrations.drive.max_files,
        batch_size=config.integrations.drive.batch_size,
        download_max_retries=config.integrations.drive.download_max_retries,
        download_retry_initial_delay_seconds=(
            config.integrations.drive.download_retry_initial_delay_seconds
        ),
        download_retry_max_delay_seconds=(
            config.integrations.drive.download_retry_max_delay_seconds
        ),
        download_retry_backoff_multiplier=(
            config.integrations.drive.download_retry_backoff_multiplier
        ),
        pdf_ocr_model_path=config.integrations.drive.pdf_ocr_model_path,
    )
    discord_loader = DiscordLoader(
        server_state_enabled=config.integrations.discord.server_state_enabled,
        reference_metadata_enabled=config.integrations.discord.reference_metadata_enabled,
        bot_token=config.integrations.discord.bot_token,
        raw_dir=config.app.raw_dir,
        source_guild_ids=config.integrations.discord.source_guild_allow_list,
        tombstone_retention_days=(
            config.integrations.discord.tombstone_retention_days
        ),
        lifecycle_store=discord_lifecycle_store,
    )
    hatena_loader = HatenaBlogLoader(raw_dir=config.app.raw_dir)
    crafters_loader = CraftersColonyLoader(
        raw_dir=config.app.raw_dir,
        author_url=config.integrations.crafters_colony.author_url,
        max_pages=config.integrations.crafters_colony.max_pages,
        max_articles=config.integrations.crafters_colony.max_articles,
    )
    x_loader = XPostsLoader(raw_dir=config.app.raw_dir)

    generation_manager = IndexGenerationManager(
        resolver=snapshot_resolver,
        lock_ttl_seconds=config.indexing.publish.lock_ttl_seconds,
        lock_heartbeat_seconds=config.indexing.publish.lock_heartbeat_seconds,
        keep_releases=config.indexing.publish.keep_releases,
    )
    build_index_usecase = BuildIndexUsecase(
        indexing_service=indexing_service,
        drive_loader=drive_loader,
        discord_loader=discord_loader,
        hatenablog_loader=hatena_loader,
        crafters_colony_loader=crafters_loader,
        x_loader=x_loader,
        generation_manager=generation_manager,
    )

    chat_answer_usecase = ChatAnswerUsecase(rag_service=rag_service)
    rag_worker = (
        OpenClawRagWorker(
            chat_usecase=chat_answer_usecase,
            snapshot_resolver=snapshot_resolver,
            invalidate_snapshot_cache=rag_service.invalidate_snapshot_cache,
            capability_ttl_seconds=(
                config.integrations.openclaw.rag_worker_capability_ttl_seconds
            ),
            request_timeout_seconds=(
                config.integrations.openclaw.rag_worker_request_timeout_seconds
            ),
            max_concurrent_executions=(
                config.integrations.openclaw.rag_worker_max_concurrent_executions
            ),
            max_pending_executions=(
                config.integrations.openclaw.rag_worker_max_pending_executions
            ),
            queue_timeout_seconds=(
                config.integrations.openclaw.rag_worker_queue_timeout_seconds
            ),
            max_connection_handlers=(
                config.integrations.openclaw.rag_worker_max_connection_handlers
            ),
            shutdown_timeout_seconds=(
                config.integrations.openclaw.rag_worker_shutdown_timeout_seconds
            ),
        )
        if (
            config.integrations.openclaw.enabled
            and config.integrations.openclaw.rag_worker_enabled
        )
        else None
    )
    openclaw_client = OpenClawClient(
        enabled=config.integrations.openclaw.enabled,
        agent=config.integrations.openclaw.agent,
        model=config.integrations.openclaw.model,
        reasoning_effort=config.integrations.openclaw.reasoning_effort,
        openai_api_key=config.integrations.openai_api_key,
        config_dir=config.integrations.openclaw.config_dir,
        timeout_seconds=config.integrations.openclaw.timeout_seconds,
        rag_direct_answer_enabled=(
            config.integrations.openclaw.rag_direct_answer_enabled
        ),
    )
    chat_entry_usecase = ChatEntryUsecase(
        chat_usecase=chat_answer_usecase,
        openclaw_client=openclaw_client,
        openclaw_history_max_turns=config.integrations.openclaw.history_max_turns,
        openclaw_history_max_characters=(
            config.integrations.openclaw.history_max_characters
        ),
        openclaw_history_user_max_characters=(
            config.integrations.openclaw.history_user_max_characters
        ),
        openclaw_history_assistant_max_characters=(
            config.integrations.openclaw.history_assistant_max_characters
        ),
        openclaw_history_source_max_count=(
            config.integrations.openclaw.history_source_max_count
        ),
        openclaw_history_source_max_characters=(
            config.integrations.openclaw.history_source_max_characters
        ),
        rag_worker=rag_worker,
        heavy_usage_store=SQLiteHeavyUsageStore(
            config.app.data_dir / "ops" / "heavy_usage.sqlite3"
        ),
        heavy_daily_limit=config.heavy.daily_limit,
        heavy_openclaw_model=config.heavy.openclaw_model,
        heavy_openclaw_reasoning_effort=config.heavy.openclaw_reasoning_effort,
        trace_recorder=trace_recorder,
    )
    chat_route_usecase = ChatRouteUsecase(router=router)
    warmup_usecase = WarmupUsecase(
        config=config,
        embedder=embedder,
        reranker=reranker,
        route_usecase=chat_route_usecase,
        rag_llm=rag_llm,
        no_rag_llm=no_rag_llm,
        refusal_llm=refusal_llm,
    )
    return RuntimeContext(
        config=config,
        chat_answer=chat_answer_usecase,
        chat_entry=chat_entry_usecase,
        chat_route=chat_route_usecase,
        warmup=warmup_usecase,
        build_index=build_index_usecase,
        update_index=UpdateIndexUsecase(
            build_usecase=build_index_usecase,
            indexing_service=indexing_service,
        ),
        rollback_index=RollbackIndexUsecase(
            generation_manager=generation_manager,
        ),
        eval_ragas=EvaluateRagasUsecase(
            chat_usecase=chat_answer_usecase,
            gemini_api_key=config.integrations.gemini_api_key,
            ragas_gemini_model=config.providers.llm.gemini_model,
            ragas_gemini_requests_per_minute=config.integrations.gemini_ragas_requests_per_minute,
            ragas_gemini_embedding_requests_per_minute=(
                config.integrations.gemini_ragas_embedding_requests_per_minute
            ),
            default_answer_generation_batch_size=(
                config.ops.ragas_answer_generation_batch_size
            ),
            default_ragas_batch_size=config.ops.ragas_batch_size,
            default_ragas_max_workers=config.ops.ragas_max_workers,
            default_ragas_timeout_seconds=config.ops.ragas_timeout_seconds,
            default_ragas_max_retries=config.ops.ragas_max_retries,
            default_answer_cache_enabled=config.ops.ragas_answer_cache_enabled,
            default_answer_cache_path=config.ops.ragas_answer_cache_path,
            default_disable_history_for_eval=config.ops.ragas_disable_history_for_eval,
            eval_answer_relevancy_enabled=config.ops.ragas_metrics.answer_relevancy_enabled,
            eval_faithfulness_enabled=config.ops.ragas_metrics.faithfulness_enabled,
            eval_context_precision_enabled=config.ops.ragas_metrics.context_precision_enabled,
            eval_context_recall_enabled=config.ops.ragas_metrics.context_recall_enabled,
        ),
        rag_worker=rag_worker,
    )
