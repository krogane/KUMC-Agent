from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppSection:
    command_prefix: str
    index_command_prefix: str
    max_input_characters: int
    log_level: str
    data_dir: Path
    raw_dir: Path
    chunks_path: Path
    index_dir: Path
    eval_dir: Path
    cache_dir: Path
    answer_record_log_path: Path

    source_max_count: int


@dataclass(frozen=True)
class ModelSection:
    root_dir: Path
    llm_dir: Path
    embedding_dir: Path
    cross_encoder_dir: Path
    ocr_dir: Path


@dataclass(frozen=True)
class LLMSection:
    provider: str
    gemini_model: str
    llama_model_path: str
    temperature: float
    max_output_tokens: int
    thinking_level: str
    threads: int
    gpu_layers: int


@dataclass(frozen=True)
class EmbeddingSection:
    provider: str
    model: str
    dimensions: int
    document_cache_max_entries: int = 0


@dataclass(frozen=True)
class RerankerSection:
    model: str
    enabled: bool


@dataclass(frozen=True)
class FunctionCallSection:
    enabled: bool
    provider: str
    gemini_model: str
    llama_model_path: str


@dataclass(frozen=True)
class ProviderSection:
    llm: LLMSection
    embeddings: EmbeddingSection
    reranker: RerankerSection
    function_call: FunctionCallSection


@dataclass(frozen=True)
class SecuritySection:
    maintenance_command_author_ids: list[int]
    discord_question_guild_allow_list: list[int]


@dataclass(frozen=True)
class SchedulerSection:
    auto_index_enabled: bool
    auto_index_time: str
    auto_index_weekdays: list[int]
    auto_index_catch_up_window_minutes: int
    auto_index_retry_initial_delay_seconds: float
    auto_index_retry_max_delay_seconds: float
    auto_index_retry_backoff_multiplier: float


@dataclass(frozen=True)
class RetrievalSection:
    top_k: int
    dense_top_k: int
    sparse_top_k: int
    sparse_initial_sparse_top_k: int
    rerank_pool_size: int
    rrf_k: int
    dense_rrf_weight: float
    sparse_rrf_weight: float
    mmr_lambda: float
    recency_weight_soft: float
    recency_weight_hard: float
    recency_half_life_days: float
    parent_doc_enabled: bool
    parent_chunk_cap: int
    material_full_text_char_limit: int
    sudachi_mode: str
    sparse_bm25_k1: float
    sparse_bm25_b: float
    sparse_use_normalized_form: bool
    sparse_remove_symbols: bool
    material_name_candidates_enabled: bool = False
    temporal_ranking_enabled: bool = False
    reference_candidates_enabled: bool = False
    recent_message_candidates_enabled: bool = False
    recent_message_lookback_days: int = 14
    recent_message_max_candidates: int = 8
    fiscal_year_start_month: int = 4
    encyclopedia_publication_year_offset: int = 1
    mmr_enabled: bool = True
    parent_context_mode: str = "summary_preferred"
    context_max_characters: int = 0


@dataclass(frozen=True)
class SourcesSection:
    drive: bool
    discord: bool
    hatenablog: bool
    crafters_colony: bool
    x: bool


@dataclass(frozen=True)
class FeatureSection:
    rag: bool
    indexing: bool
    eval: bool
    http: bool
    recency_mode: str
    sources: SourcesSection
    retrieval: RetrievalSection


@dataclass(frozen=True)
class RagRoutingSection:
    enabled: bool
    provider: str
    openai_model: str
    gemini_model: str
    llama_model_path: str
    prompt_name: str
    reasoning_effort: str
    temperature: float
    max_new_tokens: int
    log_enabled: bool
    material_search_max_names: int


@dataclass(frozen=True)
class RagHistorySection:
    enabled: bool
    max_turns: int
    prompt_default_turns: int
    prompt_additional_turns: int
    special_channel_history_limit: int
    special_channel_names: list[str]
    special_channel_custom_instruction: str
    resolve_followups: bool = True


@dataclass(frozen=True)
class RagGenerationProfileSection:
    provider: str
    openai_model: str
    gemini_model: str
    llama_model_path: str
    temperature: float
    max_output_tokens: int
    thinking_level: str
    prompt_name: str


@dataclass(frozen=True)
class RagGenerationSection:
    rag: RagGenerationProfileSection
    no_rag: RagGenerationProfileSection
    refusal: RagGenerationProfileSection


@dataclass(frozen=True)
class RagPromptTextSection:
    empty_context: str
    empty_history: str
    history_user_prefix: str
    history_assistant_prefix: str
    history_sources_label: str
    gemini_header_chat_history: str
    gemini_header_retry_history: str
    gemini_header_circle_info: str
    gemini_header_context: str
    gemini_header_output_format: str
    gemini_header_instructions: str
    gemini_header_question: str
    llama_header_question: str
    llama_header_previous_attempt: str
    llama_header_circle_info: str
    llama_header_context: str
    llama_header_output_format: str
    llama_header_instructions: str


@dataclass(frozen=True)
class RagEvidenceSection:
    enabled: bool = False
    openai_model: str = "gpt-6-luna"
    reasoning_effort: str = "none"
    prompt_name: str = "evidence_review"
    max_output_tokens: int = 2048
    max_additional_searches: int = 2
    budget_seconds: float = 40.0
    review_max_characters: int = 20000
    final_max_contexts: int = 12


@dataclass(frozen=True)
class RagSection:
    routing: RagRoutingSection
    history: RagHistorySection
    generation: RagGenerationSection
    prompt_texts: RagPromptTextSection
    fast_model_notice: str
    answer_json_max_retries: int
    evidence: RagEvidenceSection = RagEvidenceSection()


@dataclass(frozen=True)
class HeavyRagSection:
    openai_model: str
    reasoning_effort: str


@dataclass(frozen=True)
class HeavySection:
    command_prefix: str
    daily_limit: int
    openclaw_model: str
    rag: HeavyRagSection
    openclaw_reasoning_effort: str = "high"


@dataclass(frozen=True)
class IndexingChunkingSection:
    first_recursive_chunk_size: int
    first_recursive_chunk_overlap: int
    second_recursive_chunk_size: int
    second_recursive_chunk_overlap: int
    summary_characters: int
    summary_batch_size: int
    summary_llm_provider: str
    summary_gemini_model: str
    summary_llama_model_path: str
    summary_temperature: float
    summary_max_output_tokens: int
    summary_thinking_level: str


@dataclass(frozen=True)
class IndexingStagesSection:
    second_recursive_enabled: bool
    sparse_second_recursive_enabled: bool
    summary_enabled: bool


@dataclass(frozen=True)
class IndexingRefreshSection:
    clear_raw_data: bool
    clear_first_recursive_chunk_data: bool
    clear_second_recursive_chunk_data: bool
    clear_summary_chunk_data: bool
    update_raw_data: bool
    update_first_recursive_chunk_data: bool
    update_second_recursive_chunk_data: bool
    update_sparse_second_recursive_chunk_data: bool
    update_summary_chunk_data: bool


@dataclass(frozen=True)
class IndexingPublishSection:
    lock_ttl_seconds: int
    lock_heartbeat_seconds: int
    keep_releases: int


@dataclass(frozen=True)
class IndexingEmbeddingCacheSection:
    enabled: bool
    compact_after_publish: bool


@dataclass(frozen=True)
class IndexingIncrementalSection:
    tombstone_retention_days: int


@dataclass(frozen=True)
class IndexingSection:
    chunking: IndexingChunkingSection
    stages: IndexingStagesSection
    refresh: IndexingRefreshSection
    publish: IndexingPublishSection
    embedding_cache: IndexingEmbeddingCacheSection
    incremental: IndexingIncrementalSection


@dataclass(frozen=True)
class OpsRagasMetricsSection:
    answer_relevancy_enabled: bool
    faithfulness_enabled: bool
    context_precision_enabled: bool
    context_recall_enabled: bool


@dataclass(frozen=True)
class OpsSection:
    warmup_interval_minutes: int
    index_update_estimate_min_minutes: int
    index_update_estimate_max_minutes: int
    ragas_answer_generation_batch_size: int
    ragas_batch_size: int
    ragas_max_workers: int
    ragas_timeout_seconds: float
    ragas_max_retries: int
    ragas_answer_cache_enabled: bool
    ragas_answer_cache_path: Path
    ragas_disable_history_for_eval: bool
    ragas_metrics: OpsRagasMetricsSection
    answer_record_log_enabled: bool
    answer_record_log_path: Path
    search_trace_enabled: bool = False
    search_trace_path: Path = Path("logs/search_trace.jsonl")
    search_trace_max_bytes: int = 20_000_000
    search_trace_backup_count: int = 3


@dataclass(frozen=True)
class IntegrationDiscordSection:
    bot_token: str
    source_guild_allow_list: list[int]
    tombstone_retention_days: int
    stream_edit_interval_seconds: float
    reference_metadata_enabled: bool = False
    server_state_enabled: bool = False
    state_page_size: int = 50


@dataclass(frozen=True)
class IntegrationOpenClawSection:
    enabled: bool
    agent: str
    model: str
    config_dir: Path
    timeout_seconds: float
    rag_worker_enabled: bool
    rag_direct_answer_enabled: bool
    rag_worker_capability_ttl_seconds: float
    rag_worker_request_timeout_seconds: float
    rag_worker_max_concurrent_executions: int
    rag_worker_max_pending_executions: int
    rag_worker_queue_timeout_seconds: float
    rag_worker_max_connection_handlers: int
    rag_worker_shutdown_timeout_seconds: float
    history_max_turns: int
    history_max_characters: int
    history_user_max_characters: int
    history_assistant_max_characters: int
    history_source_max_count: int
    history_source_max_characters: int
    reasoning_effort: str = "low"


@dataclass(frozen=True)
class IntegrationDriveSection:
    folder_id: str
    google_application_credentials: str
    max_files: int
    batch_size: int
    download_max_retries: int
    download_retry_initial_delay_seconds: float
    download_retry_max_delay_seconds: float
    download_retry_backoff_multiplier: float
    pdf_ocr_model_path: str
    metadata_cards_enabled: bool = False


@dataclass(frozen=True)
class IntegrationCraftersColonySection:
    author_url: str
    max_pages: int
    max_articles: int


@dataclass(frozen=True)
class IntegrationSection:
    discord: IntegrationDiscordSection
    openclaw: IntegrationOpenClawSection
    drive: IntegrationDriveSection
    crafters_colony: IntegrationCraftersColonySection
    openai_api_key: str
    gemini_api_key: str
    gemini_requests_per_minute: int
    gemini_embedding_requests_per_minute: int
    gemini_summary_requests_per_minute: int
    gemini_ragas_requests_per_minute: int
    gemini_ragas_embedding_requests_per_minute: int


@dataclass(frozen=True)
class RuntimeConfig:
    base_dir: Path
    app: AppSection
    providers: ProviderSection
    security: SecuritySection
    scheduler: SchedulerSection
    features: FeatureSection
    rag: RagSection
    heavy: HeavySection
    indexing: IndexingSection
    ops: OpsSection
    integrations: IntegrationSection
    model: ModelSection

    @property
    def is_discord_enabled(self) -> bool:
        return self.features.rag and bool(self.integrations.discord.bot_token)

    @property
    def required_env_missing(self) -> list[str]:
        missing: list[str] = []
        if not self.integrations.discord.bot_token:
            missing.append("KUMC_DISCORD_BOT_TOKEN")
        if not self.integrations.gemini_api_key and self.providers.llm.provider == "gemini":
            missing.append("KUMC_GEMINI_API_KEY")
        generation_profiles = (
            self.rag.generation.rag,
            self.rag.generation.no_rag,
            self.rag.generation.refusal,
        )
        uses_openai = any(
            profile.provider.strip().lower() == "openai"
            for profile in generation_profiles
        ) or (
            self.rag.routing.enabled
            and self.rag.routing.provider.strip().lower() == "openai"
        )
        if uses_openai and not self.integrations.openai_api_key:
            missing.append("KUMC_OPENAI_API_KEY")
        if not self.integrations.drive.folder_id:
            missing.append("KUMC_DRIVE_FOLDER_ID")
        return missing
