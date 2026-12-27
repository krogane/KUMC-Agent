from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.config.load import ConfigLoadError, load_runtime_config


class ConfigLoadingTests(unittest.TestCase):
    def test_blank_openclaw_model_inherits_yaml_but_nonempty_override_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self._prepare_base(base)
            model_config = base / "configs/ops/model.yaml"
            model_config.write_text(model_config.read_text() + "\nintegrations:\n  openclaw:\n    model: openai/from-yaml\n")
            # Keep this independent of the developer's real .env.
            for value in ("", "  ", "openai/explicit-test-model"):
                with self.subTest(value=value), patch.dict(os.environ, {
                    **self._required_test_env(), "KUMC_OPENCLAW_MODEL": value,
                }, clear=True):
                    config = load_runtime_config(base_dir=base)
                    expected = value if value.strip() else "openai/from-yaml"
                    self.assertEqual(config.integrations.openclaw.model, expected)

    def _prepare_base(self, base: Path) -> None:
        (base / "configs" / "ops").mkdir(parents=True)

        (base / "configs" / "ops" / "app.yaml").write_text(
            dedent(
                """
                app:
                  command_prefix: "/ai"
                  index_command_prefix: "/ai build-index"
                  max_input_characters: 1024
                  log_level: "INFO"
                  data_dir: "data"
                  raw_dir: "data/raw"
                  chunks_path: "data/chunks/chunks.jsonl"
                  index_dir: "data/index"
                  eval_dir: "data/eval"
                  cache_dir: "data/cache"
                  answer_record_log_path: "logs/answer_records.jsonl"
                  source_max_count: 3
                rag:
                  prompt_texts:
                    empty_context: "(コンテキストなし)"
                    empty_history: "(履歴なし)"
                    history_user_prefix: "ユーザー: "
                    history_assistant_prefix: "アシスタント: "
                    history_sources_label: "参照ソース:"
                    gemini_header_chat_history: "# チャット履歴"
                    gemini_header_retry_history: "# 再検索前の質問と回答"
                    gemini_header_circle_info: "# サークルの基本情報"
                    gemini_header_context: "# コンテキスト"
                    gemini_header_output_format: "# 出力形式"
                    gemini_header_instructions: "## 指示"
                    gemini_header_question: "# ユーザーの質問"
                    llama_header_question: "### Question"
                    llama_header_previous_attempt: "### Previous attempt (Question/Answer)"
                    llama_header_circle_info: "### サークルの基本情報"
                    llama_header_context: "### Context"
                    llama_header_output_format: "### Output format"
                    llama_header_instructions: "## 指示"
                  generation:
                    rag:
                      provider: "gemini"
                      gemini_model: "gemini-x"
                      llama_model_path: "model.gguf"
                      temperature: 0.0
                      max_output_tokens: 128
                      thinking_level: "minimal"
                      prompt_name: "answer_rag"
                    no_rag:
                      provider: "gemini"
                      gemini_model: "gemini-x"
                      llama_model_path: "model.gguf"
                      temperature: 0.0
                      max_output_tokens: 128
                      thinking_level: "minimal"
                      prompt_name: "answer_no_rag"
                    refusal:
                      provider: "gemini"
                      gemini_model: "gemini-x"
                      llama_model_path: "model.gguf"
                      temperature: 0.0
                      max_output_tokens: 128
                      thinking_level: "minimal"
                      prompt_name: "answer_refusal"
                indexing:
                  chunking:
                    summary_batch_size: 1
                    summary_llm_provider: "gemini"
                    summary_gemini_model: "gemini-summary"
                    summary_llama_model_path: "summary.gguf"
                    summary_temperature: 0.1
                    summary_max_output_tokens: 96
                    summary_thinking_level: "minimal"
                ops:
                  warmup_interval_minutes: 60
                  index_update_estimate_min_minutes: 30
                  index_update_estimate_max_minutes: 60
                  ragas_answer_generation_batch_size: 10
                  ragas_batch_size: 10
                  ragas_max_workers: 4
                  ragas_timeout_seconds: 180.0
                  ragas_max_retries: 2
                  ragas_answer_cache_enabled: true
                  ragas_answer_cache_path: "data/eval/cache/ragas_answers.jsonl"
                  ragas_disable_history_for_eval: true
                  ragas_metrics:
                    answer_relevancy_enabled: true
                    faithfulness_enabled: true
                    context_precision_enabled: true
                    context_recall_enabled: true
                  answer_record_log_enabled: true
                  answer_record_log_path: "logs/answer_records.jsonl"
                integrations:
                  discord:
                    bot_token: ""
                    source_guild_allow_list: []
                    stream_edit_interval_seconds: 0.5
                  drive:
                    folder_id: ""
                    google_application_credentials: ""
                    max_files: 0
                    batch_size: 20
                    download_max_retries: 3
                    download_retry_initial_delay_seconds: 0.5
                    download_retry_max_delay_seconds: 8.0
                    download_retry_backoff_multiplier: 2.0
                  crafters_colony:
                    author_url: ""
                    max_pages: 100
                    max_articles: 0
                  openai_api_key: ""
                  gemini_api_key: ""
                  gemini_requests_per_minute: 60
                  gemini_embedding_requests_per_minute: 9
                  gemini_summary_requests_per_minute: 8
                  gemini_ragas_requests_per_minute: 10
                  gemini_ragas_embedding_requests_per_minute: 11
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )
        (base / "configs" / "ops" / "providers.yaml").write_text(
            dedent(
                """
                providers:
                  llm:
                    provider: "gemini"
                    gemini_model: "gemini-x"
                    llama_model_path: "model.gguf"
                    temperature: 0.0
                    max_output_tokens: 128
                    thinking_level: "minimal"
                    threads: 4
                    gpu_layers: 0
                  embeddings:
                    provider: "local"
                    model: "e5"
                    dimensions: 64
                  reranker:
                    model: "cross"
                    enabled: true
                  function_call:
                    enabled: true
                    provider: "gemini"
                    gemini_model: "gemini-x"
                    llama_model_path: "fc.gguf"
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )
        (base / "configs" / "ops" / "security.yaml").write_text(
            "security:\n  maintenance_command_author_ids: []\n  discord_question_guild_allow_list: []\n",
            encoding="utf-8",
        )
        (base / "configs" / "ops" / "scheduler.yaml").write_text(
            "scheduler:\n  auto_index_enabled: false\n  auto_index_time: '03:00'\n  auto_index_weekdays: [0,1,2]\n",
            encoding="utf-8",
        )
        (base / "configs" / "ops" / "features.yaml").write_text(
            dedent(
                """
                features:
                  rag: true
                  indexing: true
                  eval: true
                  http: false
                  recency_mode: "off"
                  sources:
                    drive: false
                    discord: false
                    hatenablog: false
                    crafters_colony: false
                  retrieval:
                    top_k: 5
                    dense_top_k: 5
                    sparse_top_k: 5
                    rerank_pool_size: 10
                    rrf_k: 55
                    dense_rrf_weight: 0.75
                    sparse_rrf_weight: 1.25
                    mmr_lambda: 0.5
                    recency_weight_soft: 0.2
                    recency_weight_hard: 0.5
                    recency_half_life_days: 30.0
                    sudachi_mode: "B"
                    sparse_bm25_k1: 1.5
                    sparse_bm25_b: 0.75
                    sparse_use_normalized_form: true
                    sparse_remove_symbols: true
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )
        (base / "configs" / "ops" / "model.yaml").write_text(
            dedent(
                """
                model:
                  root_dir: "model"
                  llm_dir: "model/llm"
                  embedding_dir: "model/embedding"
                  cross_encoder_dir: "model/cross-encoder"
                  ocr_dir: "model/ocr"
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _required_test_env() -> dict[str, str]:
        return {
            "KUMC_DISCORD_BOT_TOKEN": "token",
            "KUMC_GEMINI_API_KEY": "key",
            "KUMC_DRIVE_FOLDER_ID": "folder",
        }

    def test_heavy_defaults_are_backfilled_for_legacy_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self._prepare_base(base)
            with patch.dict(os.environ, self._required_test_env(), clear=False):
                config = load_runtime_config(base_dir=base)

        self.assertEqual(config.heavy.command_prefix, "/heavy")
        self.assertEqual(config.heavy.daily_limit, 20)
        self.assertEqual(config.heavy.openclaw_model, "openai/gpt-6-luna")
        self.assertEqual(config.heavy.rag.openai_model, "gpt-6-luna")
        self.assertEqual(config.heavy.rag.reasoning_effort, "high")

    def test_custom_heavy_config_is_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self._prepare_base(base)
            app_path = base / "configs" / "ops" / "app.yaml"
            app_path.write_text(
                app_path.read_text(encoding="utf-8")
                + dedent(
                    """
                    heavy:
                      command_prefix: "/deep"
                      daily_limit: 7
                      openclaw_model: "openai/custom-sol"
                      rag:
                        openai_model: "custom-sol"
                        reasoning_effort: "medium"
                    """
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, self._required_test_env(), clear=False):
                config = load_runtime_config(base_dir=base)

        self.assertEqual(config.heavy.command_prefix, "/deep")
        self.assertEqual(config.heavy.daily_limit, 7)
        self.assertEqual(config.heavy.openclaw_model, "openai/custom-sol")
        self.assertEqual(config.heavy.rag.openai_model, "custom-sol")
        self.assertEqual(config.heavy.rag.reasoning_effort, "medium")

    def test_invalid_heavy_config_is_rejected(self) -> None:
        invalid_sections = {
            "zero limit": "daily_limit: 0",
            "non integer limit": 'daily_limit: "many"',
            "fractional limit": "daily_limit: 1.5",
            "missing slash": 'command_prefix: "heavy"',
            "whitespace prefix": 'command_prefix: "/heavy mode"',
            "empty OpenClaw model": 'openclaw_model: ""',
            "empty RAG model": 'rag:\n    openai_model: ""',
            "invalid RAG section": 'rag: "invalid"',
        }
        for label, setting in invalid_sections.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                self._prepare_base(base)
                app_path = base / "configs" / "ops" / "app.yaml"
                app_path.write_text(
                    app_path.read_text(encoding="utf-8")
                    + f"heavy:\n  {setting}\n",
                    encoding="utf-8",
                )
                with patch.dict(
                    os.environ,
                    self._required_test_env(),
                    clear=False,
                ):
                    with self.assertRaises(ConfigLoadError):
                        load_runtime_config(base_dir=base)

    def test_priority_ops_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self._prepare_base(base)
            with patch.dict(
                os.environ,
                {
                    "KUMC_DISCORD_BOT_TOKEN": "token",
                    "KUMC_DISCORD_SOURCE_GUILD_ALLOW_LIST": "101,202",
                    "KUMC_DISCORD_QUESTION_GUILD_ALLOW_LIST": "303,404",
                    "KUMC_OPENCLAW_ENABLED": "0",
                    "KUMC_OPENCLAW_AGENT": "ops-agent",
                    "KUMC_OPENCLAW_MODEL": "gemini/gemini-3-flash-preview",
                    "KUMC_OPENAI_API_KEY": "openai-key",
                    "KUMC_GEMINI_API_KEY": "key",
                    "KUMC_GEMINI_REQUESTS_PER_MINUTE": "12",
                    "KUMC_GEMINI_EMBEDDING_REQUESTS_PER_MINUTE": "6",
                    "KUMC_GEMINI_SUMMARY_REQUESTS_PER_MINUTE": "7",
                    "KUMC_GEMINI_RAGAS_REQUESTS_PER_MINUTE": "5",
                    "KUMC_GEMINI_RAGAS_EMBEDDING_REQUESTS_PER_MINUTE": "4",
                    "KUMC_INDEXING_SUMMARY_BATCH_SIZE": "3",
                    "KUMC_DRIVE_FOLDER_ID": "folder",
                    "KUMC_GOOGLE_APPLICATION_CREDENTIALS": ".secrets/google-sa.json",
                    "KUMC_DRIVE_BATCH_SIZE": "11",
                    "KUMC_DRIVE_DOWNLOAD_MAX_RETRIES": "4",
                    "KUMC_DRIVE_DOWNLOAD_RETRY_INITIAL_DELAY_SECONDS": "0.25",
                    "KUMC_DRIVE_DOWNLOAD_RETRY_MAX_DELAY_SECONDS": "5",
                    "KUMC_DRIVE_DOWNLOAD_RETRY_BACKOFF_MULTIPLIER": "1.5",
                    "KUMC_RAGAS_ANSWER_GENERATION_BATCH_SIZE": "8",
                    "KUMC_RAGAS_BATCH_SIZE": "4",
                    "KUMC_RAGAS_MAX_WORKERS": "6",
                    "KUMC_RAGAS_TIMEOUT_SECONDS": "90",
                    "KUMC_RAGAS_MAX_RETRIES": "1",
                    "KUMC_RAGAS_ANSWER_CACHE_ENABLED": "0",
                    "KUMC_RAGAS_ANSWER_CACHE_PATH": "data/eval/cache/custom_ragas_answers.jsonl",
                    "KUMC_RAGAS_DISABLE_HISTORY_FOR_EVAL": "0",
                    "KUMC_RAGAS_METRIC_ANSWER_RELEVANCY_ENABLED": "0",
                    "KUMC_RAGAS_METRIC_FAITHFULNESS_ENABLED": "1",
                    "KUMC_RAGAS_METRIC_CONTEXT_PRECISION_ENABLED": "0",
                    "KUMC_RAGAS_METRIC_CONTEXT_RECALL_ENABLED": "1",
                    "KUMC_RETRIEVAL_TOP_K": "9",
                    "KUMC_RETRIEVAL_RECENCY_WEIGHT_SOFT": "0.33",
                    "KUMC_RETRIEVAL_RECENCY_WEIGHT_HARD": "0.66",
                    "KUMC_RETRIEVAL_RECENCY_HALF_LIFE_DAYS": "22",
                    "SUDACHI_MODE": "A",
                    "SPARSE_BM25_K1": "1.8",
                    "SPARSE_BM25_B": "0.7",
                    "SPARSE_USE_NORMALIZED_FORM": "0",
                    "SPARSE_REMOVE_SYMBOLS": "0",
                },
                clear=False,
            ):
                config = load_runtime_config(base_dir=base)

            self.assertEqual(config.features.retrieval.top_k, 9)
            self.assertEqual(config.features.retrieval.rrf_k, 55)
            self.assertEqual(config.features.retrieval.dense_rrf_weight, 0.75)
            self.assertEqual(config.features.retrieval.sparse_rrf_weight, 1.25)
            self.assertEqual(config.features.retrieval.recency_weight_soft, 0.33)
            self.assertEqual(config.features.retrieval.recency_weight_hard, 0.66)
            self.assertEqual(config.features.retrieval.recency_half_life_days, 22.0)
            self.assertEqual(config.features.retrieval.sudachi_mode, "A")
            self.assertEqual(config.features.retrieval.sparse_bm25_k1, 1.8)
            self.assertEqual(config.features.retrieval.sparse_bm25_b, 0.7)
            self.assertFalse(config.features.retrieval.sparse_use_normalized_form)
            self.assertFalse(config.features.retrieval.sparse_remove_symbols)
            self.assertEqual(config.integrations.discord.bot_token, "token")
            self.assertEqual(
                config.integrations.discord.source_guild_allow_list,
                [101, 202],
            )
            self.assertEqual(
                config.integrations.discord.tombstone_retention_days,
                90,
            )
            self.assertEqual(
                config.integrations.discord.stream_edit_interval_seconds,
                0.5,
            )
            self.assertEqual(
                config.security.discord_question_guild_allow_list,
                [303, 404],
            )
            self.assertEqual(config.scheduler.auto_index_catch_up_window_minutes, 360)
            self.assertEqual(
                config.scheduler.auto_index_retry_initial_delay_seconds,
                60.0,
            )
            self.assertEqual(
                config.scheduler.auto_index_retry_max_delay_seconds,
                900.0,
            )
            self.assertEqual(
                config.scheduler.auto_index_retry_backoff_multiplier,
                2.0,
            )
            self.assertFalse(config.integrations.openclaw.enabled)
            self.assertEqual(config.integrations.openclaw.agent, "ops-agent")
            self.assertEqual(
                config.integrations.openclaw.model,
                "gemini/gemini-3-flash-preview",
            )
            self.assertEqual(config.integrations.openai_api_key, "openai-key")
            self.assertEqual(
                config.integrations.openclaw.config_dir,
                base / "configs" / "openclaw",
            )
            self.assertEqual(config.integrations.gemini_requests_per_minute, 12)
            self.assertEqual(config.integrations.gemini_embedding_requests_per_minute, 6)
            self.assertEqual(config.integrations.gemini_summary_requests_per_minute, 7)
            self.assertEqual(config.integrations.gemini_ragas_requests_per_minute, 5)
            self.assertEqual(
                config.integrations.gemini_ragas_embedding_requests_per_minute,
                4,
            )
            self.assertEqual(config.integrations.drive.batch_size, 11)
            self.assertEqual(
                config.integrations.drive.google_application_credentials,
                str(base / ".secrets" / "google-sa.json"),
            )
            self.assertEqual(config.integrations.drive.download_max_retries, 4)
            self.assertEqual(
                config.integrations.drive.download_retry_initial_delay_seconds,
                0.25,
            )
            self.assertEqual(
                config.integrations.drive.download_retry_max_delay_seconds,
                5.0,
            )
            self.assertEqual(
                config.integrations.drive.download_retry_backoff_multiplier,
                1.5,
            )
            self.assertEqual(config.indexing.chunking.summary_batch_size, 3)
            self.assertEqual(config.indexing.chunking.summary_llm_provider, "gemini")
            self.assertEqual(config.indexing.chunking.summary_gemini_model, "gemini-summary")
            self.assertEqual(config.indexing.chunking.summary_llama_model_path, "summary.gguf")
            self.assertEqual(config.indexing.chunking.summary_temperature, 0.1)
            self.assertEqual(config.indexing.chunking.summary_max_output_tokens, 96)
            self.assertEqual(config.indexing.chunking.summary_thinking_level, "minimal")
            self.assertEqual(config.indexing.publish.lock_ttl_seconds, 600)
            self.assertEqual(config.indexing.publish.lock_heartbeat_seconds, 30)
            self.assertEqual(config.indexing.publish.keep_releases, 3)
            self.assertTrue(config.indexing.embedding_cache.enabled)
            self.assertTrue(
                config.indexing.embedding_cache.compact_after_publish
            )
            self.assertEqual(
                config.indexing.incremental.tombstone_retention_days,
                90,
            )
            self.assertEqual(config.ops.ragas_answer_generation_batch_size, 8)
            self.assertEqual(config.ops.ragas_batch_size, 4)
            self.assertEqual(config.ops.ragas_max_workers, 6)
            self.assertEqual(config.ops.ragas_timeout_seconds, 90.0)
            self.assertEqual(config.ops.ragas_max_retries, 1)
            self.assertFalse(config.ops.ragas_answer_cache_enabled)
            self.assertEqual(
                config.ops.ragas_answer_cache_path,
                base / "data" / "eval" / "cache" / "custom_ragas_answers.jsonl",
            )
            self.assertFalse(config.ops.ragas_disable_history_for_eval)
            self.assertFalse(config.ops.ragas_metrics.answer_relevancy_enabled)
            self.assertTrue(config.ops.ragas_metrics.faithfulness_enabled)
            self.assertFalse(config.ops.ragas_metrics.context_precision_enabled)
            self.assertTrue(config.ops.ragas_metrics.context_recall_enabled)

    def test_scheduler_durability_settings_are_loaded_from_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self._prepare_base(base)
            (base / "configs" / "ops" / "scheduler.yaml").write_text(
                dedent(
                    """
                    scheduler:
                      auto_index_enabled: true
                      auto_index_time: "07:30"
                      auto_index_weekdays: [1, 3]
                      auto_index_catch_up_window_minutes: 45
                      auto_index_retry_initial_delay_seconds: 5
                      auto_index_retry_max_delay_seconds: 20
                      auto_index_retry_backoff_multiplier: 1.5
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "KUMC_DISCORD_BOT_TOKEN": "token",
                    "KUMC_GEMINI_API_KEY": "gemini-key",
                    "KUMC_OPENAI_API_KEY": "openai-key",
                    "KUMC_DRIVE_FOLDER_ID": "folder",
                },
                clear=False,
            ):
                config = load_runtime_config(base_dir=base)

            self.assertTrue(config.scheduler.auto_index_enabled)
            self.assertEqual(config.scheduler.auto_index_time, "07:30")
            self.assertEqual(config.scheduler.auto_index_weekdays, [1, 3])
            self.assertEqual(config.scheduler.auto_index_catch_up_window_minutes, 45)
            self.assertEqual(
                config.scheduler.auto_index_retry_initial_delay_seconds,
                5.0,
            )
            self.assertEqual(
                config.scheduler.auto_index_retry_max_delay_seconds,
                20.0,
            )
            self.assertEqual(
                config.scheduler.auto_index_retry_backoff_multiplier,
                1.5,
            )

    def test_weighted_rrf_settings_have_backward_compatible_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self._prepare_base(base)
            features_path = base / "configs" / "ops" / "features.yaml"
            lines = features_path.read_text(encoding="utf-8").splitlines()
            keys = {"rrf_k", "dense_rrf_weight", "sparse_rrf_weight"}
            features_path.write_text(
                "\n".join(
                    line
                    for line in lines
                    if line.strip().split(":", maxsplit=1)[0] not in keys
                )
                + "\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "KUMC_DISCORD_BOT_TOKEN": "token",
                    "KUMC_GEMINI_API_KEY": "key",
                    "KUMC_DRIVE_FOLDER_ID": "folder",
                },
                clear=False,
            ):
                config = load_runtime_config(base_dir=base)

        self.assertEqual(config.features.retrieval.rrf_k, 60)
        self.assertEqual(config.features.retrieval.dense_rrf_weight, 1.0)
        self.assertEqual(config.features.retrieval.sparse_rrf_weight, 1.0)

    def test_openclaw_default_agent_is_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self._prepare_base(base)
            with patch.dict(
                os.environ,
                {
                    "KUMC_DISCORD_BOT_TOKEN": "token",
                    "KUMC_GEMINI_API_KEY": "key",
                    "KUMC_DRIVE_FOLDER_ID": "folder",
                },
                clear=False,
            ):
                config = load_runtime_config(base_dir=base)
        self.assertEqual(config.integrations.openclaw.agent, "main")
        self.assertEqual(config.integrations.openclaw.model, "")
        self.assertEqual(config.integrations.openclaw.timeout_seconds, 120.0)
        self.assertTrue(config.integrations.openclaw.rag_worker_enabled)
        self.assertFalse(config.integrations.openclaw.rag_direct_answer_enabled)
        self.assertEqual(
            config.integrations.openclaw.rag_worker_capability_ttl_seconds,
            150.0,
        )
        self.assertEqual(
            config.integrations.openclaw.rag_worker_request_timeout_seconds,
            120.0,
        )
        self.assertEqual(
            config.integrations.openclaw.rag_worker_max_concurrent_executions,
            1,
        )
        self.assertEqual(
            config.integrations.openclaw.rag_worker_max_pending_executions,
            4,
        )
        self.assertEqual(
            config.integrations.openclaw.rag_worker_queue_timeout_seconds,
            0.25,
        )
        self.assertEqual(
            config.integrations.openclaw.rag_worker_max_connection_handlers,
            8,
        )
        self.assertEqual(
            config.integrations.openclaw.rag_worker_shutdown_timeout_seconds,
            10.0,
        )
        self.assertEqual(config.integrations.openclaw.history_max_turns, 6)
        self.assertEqual(config.integrations.openclaw.history_max_characters, 12000)
        self.assertEqual(
            config.integrations.openclaw.history_user_max_characters,
            2000,
        )
        self.assertEqual(
            config.integrations.openclaw.history_assistant_max_characters,
            4000,
        )
        self.assertEqual(config.integrations.openclaw.history_source_max_count, 5)
        self.assertEqual(
            config.integrations.openclaw.history_source_max_characters,
            300,
        )
        self.assertEqual(config.integrations.openai_api_key, "")
        self.assertEqual(
            config.integrations.openclaw.config_dir,
            base / "configs" / "openclaw",
        )

    def test_rag_generation_profiles_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self._prepare_base(base)
            with patch.dict(
                os.environ,
                {
                    "KUMC_DISCORD_BOT_TOKEN": "token",
                    "KUMC_GEMINI_API_KEY": "key",
                    "KUMC_DRIVE_FOLDER_ID": "folder",
                    "KUMC_RAG_GENERATION_NO_RAG_GEMINI_MODEL": "gemini-no-rag",
                    "KUMC_RAG_GENERATION_REFUSAL_TEMPERATURE": "0.1",
                    "KUMC_RAG_GENERATION_RAG_PROVIDER": "openai",
                    "KUMC_RAG_GENERATION_RAG_THINKING_LEVEL": "low",
                    "KUMC_OPENAI_API_KEY": "openai-key",
                },
                clear=False,
            ):
                config = load_runtime_config(base_dir=base)

            self.assertEqual(config.rag.generation.rag.prompt_name, "answer_rag")
            self.assertEqual(config.rag.generation.rag.provider, "openai")
            self.assertEqual(
                config.rag.generation.rag.openai_model,
                "gpt-6-luna",
            )
            self.assertEqual(config.rag.generation.rag.thinking_level, "low")
            self.assertEqual(
                config.rag.generation.no_rag.gemini_model,
                "gemini-no-rag",
            )
            self.assertEqual(config.rag.generation.refusal.temperature, 0.1)

    def test_openai_rag_provider_requires_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self._prepare_base(base)
            with patch.dict(
                os.environ,
                {
                    "KUMC_DISCORD_BOT_TOKEN": "token",
                    "KUMC_GEMINI_API_KEY": "key",
                    "KUMC_DRIVE_FOLDER_ID": "folder",
                    "KUMC_RAG_GENERATION_RAG_PROVIDER": "openai",
                },
                clear=True,
            ):
                with self.assertRaisesRegex(
                    ConfigLoadError,
                    "KUMC_OPENAI_API_KEY",
                ):
                    load_runtime_config(base_dir=base)

    def test_embedding_dimensions_must_be_positive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self._prepare_base(base)
            providers_path = base / "configs" / "ops" / "providers.yaml"
            providers_path.write_text(
                providers_path.read_text(encoding="utf-8").replace(
                    "dimensions: 64",
                    "dimensions: 0",
                ),
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "KUMC_DISCORD_BOT_TOKEN": "token",
                    "KUMC_GEMINI_API_KEY": "key",
                    "KUMC_DRIVE_FOLDER_ID": "folder",
                },
                clear=False,
            ):
                with self.assertRaisesRegex(
                    ConfigLoadError,
                    "embeddings.dimensions",
                ):
                    load_runtime_config(base_dir=base)


if __name__ == "__main__":
    unittest.main()
