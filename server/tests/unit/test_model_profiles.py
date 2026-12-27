from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from kumc_agent.config.load import load_runtime_config
from kumc_agent.features.rag.components.generation import GenerationComponent
from kumc_agent.infra.llm.openai_responses import (
    OpenAIResponsesLLM,
    generate_openai_response,
)
from kumc_agent.runtime.container import _build_llm_for_route


class ModelProfileTests(unittest.TestCase):
    def test_fixture_config_reaches_structured_responses_requests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            shutil.copytree(ROOT / "tests" / "fixtures" / "ops", base / "configs" / "ops")
            with patch.dict(os.environ, {
                "KUMC_OPENAI_API_KEY": "test-key",
                "KUMC_GEMINI_API_KEY": "test-key",
                "KUMC_DISCORD_BOT_TOKEN": "test-token",
                "KUMC_DRIVE_FOLDER_ID": "test-folder",
            }, clear=True):
                config = load_runtime_config(base_dir=base)

        self.assertEqual(config.rag.routing.openai_model, "gpt-6-luna")
        self.assertEqual(config.rag.routing.reasoning_effort, "none")
        self.assertEqual(config.rag.routing.max_new_tokens, 2048)
        self.assertFalse(config.integrations.openclaw.rag_direct_answer_enabled)
        self.assertEqual(config.integrations.openclaw.reasoning_effort, "low")
        self.assertEqual(config.heavy.openclaw_model, "openai/gpt-6.1-terra")
        self.assertEqual(config.heavy.openclaw_reasoning_effort, "high")
        profiles = [
            (config.rag.generation.rag.openai_model, config.rag.generation.rag.thinking_level, "gpt-6.1-terra", "low"),
            (config.rag.generation.no_rag.openai_model, config.rag.generation.no_rag.thinking_level, "gpt-6.1-terra", "none"),
            (config.rag.generation.refusal.openai_model, config.rag.generation.refusal.thinking_level, "gpt-6.1-terra", "none"),
            (config.heavy.rag.openai_model, config.heavy.rag.reasoning_effort, "gpt-6.1-terra", "high"),
        ]
        for model, effort, expected_model, expected_effort in profiles:
            with self.subTest(model=model, effort=effort):
                llm = _build_llm_for_route(
                    provider="openai", openai_model=model, reasoning_effort=effort,
                    openai_api_key="test-key", gemini_model="", llama_model_path="",
                    gemini_api_key="", gemini_requests_per_minute=1,
                )
                client = MagicMock()
                client.responses.create.return_value = SimpleNamespace(
                    output_text='{"answer":"回答","sources":["1","2-3"]}'
                )
                with patch("kumc_agent.infra.llm.openai_responses._openai_client", return_value=client):
                    raw = llm.generate(system_prompt="system", user_prompt="question", temperature=0, max_output_tokens=8192)
                request = client.responses.create.call_args.kwargs
                self.assertEqual(request["model"], expected_model)
                self.assertEqual(request["reasoning"], {"effort": expected_effort})
                schema_format = request["text"]["format"]
                self.assertEqual(schema_format["type"], "json_schema")
                self.assertTrue(schema_format["strict"])
                self.assertEqual(schema_format["schema"]["properties"]["sources"]["items"]["type"], "string")
                answer, sources, valid, has_answer = GenerationComponent._parse_answer_payload(raw, max_source_index=2)
                self.assertTrue(valid and has_answer)
                self.assertEqual(answer, "回答")
                self.assertEqual([(s.doc_index, s.sub_index) for s in sources], [(1, None), (2, 3)])

    def test_sol_none_is_rejected_before_network_access(self) -> None:
        with self.assertRaisesRegex(ValueError, "low or higher"):
            OpenAIResponsesLLM(api_key="test-key", model="gpt-6.1-sol", reasoning_effort="none")

    def test_incomplete_response_logs_usage_and_rejects_partial_json(self) -> None:
        response = SimpleNamespace(
            status="incomplete", output_text='{"answer":"途中',
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
            usage=SimpleNamespace(input_tokens=10, output_tokens=256,
                                  output_tokens_details=SimpleNamespace(reasoning_tokens=250)),
        )
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                client = MagicMock()
                client.responses.create.return_value = (
                    iter([SimpleNamespace(type="response.incomplete", response=response)])
                    if streaming else response
                )
                with patch("kumc_agent.infra.llm.openai_responses._openai_client", return_value=client):
                    with self.assertLogs("kumc_agent.infra.llm.openai_responses", level="INFO") as logs:
                        with self.assertRaisesRegex(RuntimeError, "max_output_tokens"):
                            generate_openai_response(
                                api_key="test-key", model="gpt-6.1-sol",
                                system_prompt="system", user_prompt="question",
                                max_output_tokens=256, reasoning_effort="low",
                                text_delta_callback=(lambda _: None) if streaming else None,
                            )
                    self.assertTrue(any("reasoning_tokens=250" in line for line in logs.output))


if __name__ == "__main__":
    unittest.main()
