from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.infra.llm.openai_responses import (
    OpenAIResponsesLLM,
    generate_openai_response,
    normalize_reasoning_effort,
)


class OpenAIResponsesLLMTests(unittest.TestCase):
    def test_cancellable_stream_is_closed_and_late_output_is_discarded(self) -> None:
        token = CancellationToken()
        deltas: list[str] = []

        class _Stream:
            def __init__(self) -> None:
                self.closed = False

            def __iter__(self):
                yield SimpleNamespace(
                    type="response.output_text.delta",
                    delta='{"answer":"',
                )
                token.cancel()
                yield SimpleNamespace(
                    type="response.output_text.delta",
                    delta='late"}',
                )

            def close(self) -> None:
                self.closed = True

        stream = _Stream()
        client = MagicMock()
        client.responses.create.return_value = stream

        with patch(
            "kumc_agent.infra.llm.openai_responses._openai_client",
            return_value=client,
        ):
            with self.assertRaises(OperationCancelled):
                generate_openai_response(
                    api_key="openai-key",
                    model="gpt-6.1-sol",
                    system_prompt="system",
                    user_prompt="question",
                    max_output_tokens=128,
                    reasoning_effort="low",
                    cancel_token=token,
                    text_delta_callback=deltas.append,
                )

        self.assertTrue(stream.closed)
        self.assertEqual(deltas, ['{"answer":"'])
        self.assertTrue(client.responses.create.call_args.kwargs["stream"])

    def test_generate_uses_responses_api_with_sol(self) -> None:
        client = MagicMock()
        client.responses.create.return_value = SimpleNamespace(
            output_text='{"answer":"回答","sources":[]}'
        )
        llm = OpenAIResponsesLLM(
            api_key="openai-key",
            model="gpt-6.1-sol",
            reasoning_effort="low",
        )

        with patch(
            "kumc_agent.infra.llm.openai_responses._openai_client",
            return_value=client,
        ):
            result = llm.generate(
                system_prompt="system",
                user_prompt="question",
                temperature=0.7,
                max_output_tokens=512,
            )

        self.assertEqual(result, '{"answer":"回答","sources":[]}')
        request = client.responses.create.call_args.kwargs
        self.assertEqual(request["model"], "gpt-6.1-sol")
        self.assertEqual(request["instructions"], "system")
        self.assertEqual(request["input"], "question")
        self.assertEqual(request["max_output_tokens"], 512)
        self.assertEqual(request["reasoning"], {"effort": "low"})
        self.assertFalse(request["store"])
        self.assertNotIn("temperature", request)

    def test_generate_reports_stream_deltas_without_cancellation_token(self) -> None:
        class _Stream:
            def __iter__(self):
                yield SimpleNamespace(
                    type="response.output_text.delta",
                    delta='{"answer":"逐',
                )
                yield SimpleNamespace(
                    type="response.output_text.delta",
                    delta='次表示","sources":[]}',
                )

        client = MagicMock()
        client.responses.create.return_value = _Stream()
        deltas: list[str] = []

        with patch(
            "kumc_agent.infra.llm.openai_responses._openai_client",
            return_value=client,
        ):
            result = generate_openai_response(
                api_key="openai-key",
                model="gpt-6.1-sol",
                system_prompt="system",
                user_prompt="question",
                max_output_tokens=128,
                reasoning_effort="low",
                text_delta_callback=deltas.append,
            )

        self.assertEqual(result, '{"answer":"逐次表示","sources":[]}')
        self.assertEqual(
            deltas,
            ['{"answer":"逐', '次表示","sources":[]}'],
        )
        self.assertTrue(client.responses.create.call_args.kwargs["stream"])

    def test_structured_output_passes_strict_json_schema(self) -> None:
        client = MagicMock()
        client.responses.create.return_value = SimpleNamespace(
            output_text='{"target_model":"rag"}'
        )
        schema = {
            "type": "object",
            "properties": {
                "target_model": {
                    "type": "string",
                    "enum": ["rag", "material_search"],
                }
            },
            "required": ["target_model"],
            "additionalProperties": False,
        }

        with patch(
            "kumc_agent.infra.llm.openai_responses._openai_client",
            return_value=client,
        ):
            result = generate_openai_response(
                api_key="openai-key",
                model="gpt-6-luna",
                system_prompt="route",
                user_prompt="question",
                max_output_tokens=128,
                reasoning_effort="none",
                json_schema_name="routing_target_model",
                json_schema=schema,
            )

        self.assertEqual(result, '{"target_model":"rag"}')
        request = client.responses.create.call_args.kwargs
        self.assertEqual(request["reasoning"], {"effort": "none"})
        self.assertEqual(
            request["text"],
            {
                "format": {
                    "type": "json_schema",
                    "name": "routing_target_model",
                    "schema": schema,
                    "strict": True,
                }
            },
        )

    def test_reasoning_effort_normalization(self) -> None:
        self.assertEqual(
            normalize_reasoning_effort("minimal", default="none"),
            "low",
        )
        with self.assertRaises(ValueError):
            normalize_reasoning_effort("unsupported", default="low")


if __name__ == "__main__":
    unittest.main()
