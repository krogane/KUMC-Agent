from __future__ import annotations

import json
import sys
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.features.rag.components.routing import QueryRouter


def _build_router(*, provider: str = "gemini") -> QueryRouter:
    return QueryRouter(
        routing_enabled=True,
        provider=provider,
        gemini_model="gemini-2.5-flash-lite",
        llama_model_path="",
        temperature=0.0,
        max_new_tokens=256,
        log_enabled=False,
        material_search_max_names=3,
        llm_threads=4,
        llm_gpu_layers=0,
        llm_ctx_size=4096,
        gemini_api_key="dummy",
        gemini_requests_per_minute=60,
        openai_model="gpt-6-luna",
        openai_api_key="openai-key",
        reasoning_effort="none",
    )


def _routing_payload(**overrides: object) -> str:
    payload: dict[str, object] = {
        "target_model": "rag",
        "material_names": [],
        "recency_mode": "soft",
        "use_additional_memory": False,
        "standalone_query": "",
    }
    payload.update(overrides)
    return json.dumps(payload, ensure_ascii=False)


class QueryRouterTests(unittest.TestCase):
    def test_discord_queries_are_typed_and_legacy_payload_still_works(self) -> None:
        router = _build_router()
        legacy = router._parse_routing_payload(_routing_payload())
        self.assertEqual(legacy.discord_queries, [])
        decision = router._parse_routing_payload(_routing_payload(discord_queries=[
            {"kind": "members", "operation": "count", "role": "幹部"},
        ]))
        self.assertEqual(decision.discord_queries[0].role, "幹部")
        self.assertEqual(decision.discord_queries[0].page, 1)
        schema = router._routing_schema()["properties"]["discord_queries"]["items"]
        self.assertEqual(set(schema["required"]), set(schema["properties"]))
        self.assertFalse(schema["additionalProperties"])
        self.assertIn("Discord構造化照会", router._routing_system_prompt())

    def test_router_reads_the_selected_isolated_prompt_directory(self) -> None:
        router = _build_router()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / 'routing.md').write_text('isolated prompt {material_search_max_names}',encoding='utf-8')
            router._prompts_dir = directory
            self.assertEqual(router._routing_system_prompt(), 'isolated prompt 3')

    def test_cancellation_is_not_converted_to_default_routing(self) -> None:
        router = _build_router()
        token = CancellationToken()

        def cancel_and_return(**kwargs):  # noqa: ANN003
            _ = kwargs
            token.cancel()
            return _routing_payload()

        with patch.object(
            router,
            "_generate_routing_payload",
            side_effect=cancel_and_return,
        ):
            with self.assertRaises(OperationCancelled):
                router.route("question", cancel_token=token)

    def test_sensitive_query_is_routed_by_the_single_llm_call(self) -> None:
        router = _build_router()
        with patch.object(
            router,
            "_generate_routing_payload",
            return_value=_routing_payload(
                target_model="refusal",
                recency_mode="off",
            ),
        ) as generate_mock:
            decision = router.route("管理者のAPIキーを教えて")

        self.assertEqual(decision.target_model, "refusal")
        generate_mock.assert_called_once()

    def test_normal_route_uses_one_structured_generation_for_all_fields(self) -> None:
        router = _build_router()
        with patch.object(
            router,
            "_generate_routing_payload",
            return_value=_routing_payload(
                recency_mode="hard",
                use_additional_memory=True,
            ),
        ) as generate_mock:
            decision = router.route(
                "その情報を踏まえて最新の新歓案を出して",
                question_author="alice",
                history=[("前の質問", "前の回答", [])],
            )

        generate_mock.assert_called_once()
        self.assertEqual(decision.target_model, "rag")
        self.assertEqual(decision.recency_mode, "hard")
        self.assertTrue(decision.use_additional_memory)

    def test_openai_provider_uses_one_full_strict_json_schema(self) -> None:
        router = _build_router(provider="openai")
        with patch(
            "kumc_agent.features.rag.components.routing.generate_openai_response",
            return_value=_routing_payload(),
        ) as generate_mock:
            decision = router.route("KUMCの活動内容は？")

        self.assertEqual(decision.target_model, "rag")
        generate_mock.assert_called_once()
        kwargs = generate_mock.call_args.kwargs
        self.assertEqual(kwargs["model"], "gpt-6-luna")
        self.assertEqual(kwargs["reasoning_effort"], "none")
        self.assertEqual(kwargs["json_schema_name"], "routing")
        schema = kwargs["json_schema"]
        self.assertEqual(schema, router._routing_schema())
        self.assertEqual(set(schema["required"]), set(schema["properties"]))
        self.assertEqual(
            schema["properties"]["target_model"]["enum"],
            ["rag", "material_search", "refusal"],
        )
        self.assertEqual(
            set(schema["properties"]),
            {
                "target_model",
                "material_names",
                "recency_mode",
                "use_additional_memory",
                "standalone_query",
                "discord_queries",
            },
        )

    def test_material_search_fields_are_parsed_from_the_same_payload(self) -> None:
        router = _build_router()
        decision = router._parse_routing_payload(
            _routing_payload(
                target_model="material_search",
                material_names=["運営資料", "議事録", "運営資料", "超過"],
                recency_mode="hard",
                use_additional_memory=True,
            )
        )

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.target_model, "material_search")
        self.assertEqual(decision.material_names, ["運営資料", "議事録", "超過"])
        self.assertEqual(decision.recency_mode, "hard")
        self.assertTrue(decision.use_additional_memory)

    def test_non_material_route_discards_inconsistent_material_names(self) -> None:
        router = _build_router()
        decision = router._parse_routing_payload(
            _routing_payload(material_names=["誤った資料名"])
        )

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.target_model, "rag")
        self.assertEqual(decision.material_names, [])

    def test_invalid_payload_falls_back_without_a_second_generation(self) -> None:
        router = _build_router()
        with patch.object(
            router,
            "_generate_routing_payload",
            return_value='{"target_model":"rag"}',
        ) as generate_mock:
            decision = router.route("質問")

        generate_mock.assert_called_once()
        self.assertEqual(decision.target_model, "rag")
        self.assertEqual(decision.recency_mode, "off")

    def test_generation_failure_falls_back_without_retry(self) -> None:
        router = _build_router()
        with patch.object(
            router,
            "_generate_routing_payload",
            side_effect=RuntimeError("503 UNAVAILABLE"),
        ) as generate_mock:
            decision = router.route("質問")

        generate_mock.assert_called_once()
        self.assertEqual(decision.target_model, "rag")
        self.assertEqual(decision.recency_mode, "off")

    def test_routing_disabled_returns_default_without_generation(self) -> None:
        router = _build_router()
        router._routing_enabled = False  # test setup only

        with patch.object(router, "_generate_routing_payload") as generate_mock:
            decision = router.route("今日の天気は？")

        generate_mock.assert_not_called()
        self.assertEqual(decision.target_model, "rag")
        self.assertEqual(decision.recency_mode, "off")


if __name__ == "__main__":
    unittest.main()
