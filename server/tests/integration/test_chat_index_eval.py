from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.runtime.container import build_runtime_context
from kumc_agent.usecases.chat.answer import ChatRequest
from kumc_agent.usecases.eval.ragas import EvaluateRagasRequest
from kumc_agent.usecases.indexing.build import BuildIndexRequest
from kumc_agent.utils.hashing import hashed_vector


class _FixtureEncoder:
    def encode(self, texts, **kwargs):
        return np.vstack([hashed_vector(text, dimensions=64) for text in texts])


class ChatIndexEvalIntegrationTests(unittest.TestCase):
    def _write_minimal_project(self, base: Path) -> None:
        (base / "configs" / "ops").mkdir(parents=True)
        (base / "assets" / "prompts").mkdir(parents=True)
        (base / "data" / "raw" / "docs").mkdir(parents=True)
        (base / "data" / "eval").mkdir(parents=True)

        (base / "assets" / "prompts" / "answer_rag.md").write_text(
            '{"answer": "...", "sources": ["1"]}', encoding="utf-8"
        )
        (base / "assets" / "prompts" / "answer_no_rag.md").write_text(
            '{"answer": "...", "sources": []}', encoding="utf-8"
        )
        (base / "assets" / "prompts" / "answer_refusal.md").write_text(
            "回答できません", encoding="utf-8"
        )
        (base / "assets" / "prompts" / "routing.md").write_text("routing", encoding="utf-8")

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
                  routing:
                    enabled: false
                  generation:
                    rag:
                      provider: "llama"
                      gemini_model: "gemini-x"
                      llama_model_path: ""
                      temperature: 0.0
                      max_output_tokens: 128
                      thinking_level: "minimal"
                      prompt_name: "answer_rag"
                    no_rag:
                      provider: "llama"
                      gemini_model: "gemini-x"
                      llama_model_path: ""
                      temperature: 0.0
                      max_output_tokens: 128
                      thinking_level: "minimal"
                      prompt_name: "answer_no_rag"
                    refusal:
                      provider: "llama"
                      gemini_model: "gemini-x"
                      llama_model_path: ""
                      temperature: 0.0
                      max_output_tokens: 128
                      thinking_level: "minimal"
                      prompt_name: "answer_refusal"
                integrations:
                  openclaw: {enabled: false}
                  discord: {bot_token: "", source_guild_allow_list: []}
                  drive: {folder_id: "", google_application_credentials: "", max_files: 0}
                  crafters_colony: {author_url: "", max_pages: 100, max_articles: 0}
                  gemini_api_key: ""
                  gemini_requests_per_minute: 60
                ops:
                  search_trace_enabled: true
                  ragas_metrics:
                    answer_relevancy_enabled: false
                    faithfulness_enabled: false
                    context_precision_enabled: false
                    context_recall_enabled: false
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
                    provider: "llama"
                    gemini_model: "gemini-x"
                    llama_model_path: ""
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
                    enabled: false
                  function_call:
                    enabled: false
                    provider: "gemini"
                    gemini_model: "gemini-x"
                    llama_model_path: ""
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
            "scheduler:\n  auto_index_enabled: false\n  auto_index_time: '03:00'\n  auto_index_weekdays: [0]\n",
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
                    mmr_lambda: 0.5
                    recency_weight_soft: 0.2
                    recency_weight_hard: 0.5
                    recency_half_life_days: 30.0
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
        (base / "data" / "raw" / "docs" / "sample.md").write_text(
            "KUMCは京都大学のMinecraftサークルです。例会は土曜日です。",
            encoding="utf-8",
        )

        (base / "data" / "eval" / "ragas.jsonl").write_text(
            json.dumps({"question": "KUMCは何のサークルですか", "ground_truth": "Minecraft"}, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )

    def test_end_to_end_build_chat_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self._write_minimal_project(base)
            with patch.dict(
                os.environ,
                {
                    "KUMC_DISCORD_BOT_TOKEN": "dummy",
                    "KUMC_GEMINI_API_KEY": "dummy",
                    "KUMC_DRIVE_FOLDER_ID": "dummy",
                },
                clear=True,
            ), patch(
                "kumc_agent.infra.embeddings.local._load_sentence_transformer",
                return_value=_FixtureEncoder(),
            ), patch(
                "kumc_agent.infra.llm.llama_cpp.LlamaCppLLM.generate",
                return_value='{"answer":"KUMCはMinecraftサークルです。","sources":["1"]}',
            ):
                context = build_runtime_context(base_dir=base)
                self.addCleanup(context.close)
                build_result = context.build_index.execute(BuildIndexRequest(refresh_sources=False))
                self.assertGreater(build_result.documents, 0)
                self.assertGreater(build_result.chunks, 0)

                answer = context.chat_answer.execute(
                    ChatRequest(
                        query="KUMCは何のサークルですか",
                        access_context=AccessContext.trusted_local(principal="test"),
                    )
                )
                self.assertTrue(answer.text)
                trace = [json.loads(line) for line in context.config.ops.search_trace_path.read_text().splitlines()]
                events = [row for row in trace if row["request_id"] == answer.metadata["request_id"]]
                self.assertIn("context.final", {row["event"] for row in events})

                eval_result = context.eval_ragas.execute(
                    EvaluateRagasRequest(eval_file=base / "data" / "eval" / "ragas.jsonl")
                )
                self.assertEqual(eval_result.total, 1)


if __name__ == "__main__":
    unittest.main()
