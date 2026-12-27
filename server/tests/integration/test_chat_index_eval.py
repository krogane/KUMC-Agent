from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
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
        shutil.copytree(ROOT / "tests" / "fixtures" / "ops", base / "configs" / "ops")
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

                # Exercise the evaluation pipeline without loading network-backed
                # tokenizer assets or using the developer's provider settings.
                metrics = SimpleNamespace(
                    answer_relevancy=object(), faithfulness=object(),
                    context_precision=object(), context_recall=object(),
                )
                calls = []

                def evaluate(dataset, *, metrics):
                    calls.append((dataset, metrics))
                    return SimpleNamespace(scores={"answer_relevancy": 0.75})

                modules = {
                    "datasets": SimpleNamespace(Dataset=SimpleNamespace(from_list=list)),
                    "ragas": SimpleNamespace(evaluate=evaluate),
                    "ragas.metrics": metrics,
                    "ragas.metrics.base": None,
                }
                with (
                    patch.dict(sys.modules, modules),
                    patch.object(context.eval_ragas, "_build_ragas_llm", return_value=None),
                    patch.object(context.eval_ragas, "_build_ragas_embeddings", return_value=None),
                ):
                    eval_result = context.eval_ragas.execute(
                        EvaluateRagasRequest(eval_file=base / "data" / "eval" / "ragas.jsonl")
                    )
                self.assertEqual(len(calls), 1)
                records, selected = calls[0]
                self.assertEqual(selected, [metrics.answer_relevancy])
                self.assertEqual(len(records), 1)
                self.assertTrue(records[0]["answer"])
                self.assertEqual(eval_result.ragas_metrics, {"answer_relevancy": 0.75})
                self.assertEqual(eval_result.total, 1)


if __name__ == "__main__":
    unittest.main()
