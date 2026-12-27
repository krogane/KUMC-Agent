from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.cli import (
    _build_parser,
    _build_tool_rag_payload,
    _openclaw_access_context_from_env,
    main,
)
from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.source import Source
from kumc_agent.infra.openclaw.access_proof import (
    ACCESS_CONTEXT_SIGNING_KEY_ENV,
    RAG_ACCESS_CONTEXT_ENV,
    RAG_ACCESS_CONTEXT_PROOF_ENV,
    sign_access_context,
)
from kumc_agent.infra.openclaw.rag_worker_protocol import (
    RAG_USE_ORIGINAL_QUERY_ENV,
    RAG_WORKER_CAPABILITY_ENV,
    RAG_WORKER_SOCKET_ENV,
    RAG_WORKER_TIMEOUT_ENV,
)
from kumc_agent.infra.openclaw.progress import (
    RAG_DIRECT_ANSWER_ENABLED_ENV,
    RAG_DIRECT_ANSWER_ENV,
)


class CliToolRagPayloadTests(unittest.TestCase):
    def test_index_rollback_command_is_available(self) -> None:
        args = _build_parser().parse_args(["index", "rollback"])
        self.assertEqual(args.command, "index")
        self.assertEqual(args.index_command, "rollback")

    def test_payload_exposes_only_allowlisted_metadata(self) -> None:
        answer = Answer(
            text="回答",
            route="rag",
            sources=[Source(id="source-1", label="情報源", uri="https://example.com")],
            metadata={
                "reason": "diagnostic_reason",
                "routing_decision": {"target_model": "rag"},
                "fast_mode": True,
                "raw": "internal model response",
                "contexts": ["private retrieval context"],
                "llm_prompt": {"system_prompt": "internal prompt"},
                "source_selections": ["1"],
                "answer_payload_is_json": True,
                "future_internal_field": "must stay private",
            },
        )

        payload = _build_tool_rag_payload(answer)

        self.assertEqual(payload["answer"], "回答")
        self.assertEqual(payload["route"], "rag")
        self.assertEqual(
            payload["sources"],
            [{"id": "source-1", "label": "情報源", "uri": "https://example.com"}],
        )
        self.assertNotIn("routing_decision", payload)
        self.assertTrue(payload["fast_mode"])
        self.assertEqual(payload["metadata"], {"reason": "diagnostic_reason"})

    def test_payload_uses_empty_metadata_when_no_public_key_exists(self) -> None:
        answer = Answer(
            text="回答",
            route="no_rag",
            metadata={
                "raw": "internal model response",
                "contexts": ["private retrieval context"],
                "llm_prompt": {"system_prompt": "internal prompt"},
            },
        )

        payload = _build_tool_rag_payload(answer)

        self.assertEqual(payload["metadata"], {})
        self.assertFalse(payload["fast_mode"])

    def test_worker_tool_path_does_not_build_a_second_runtime_context(self) -> None:
        payload = {
            "answer": "常駐workerの回答",
            "route": "rag",
            "sources": [],
            "fast_mode": False,
            "metadata": {},
        }
        with (
            patch.object(
                sys,
                "argv",
                ["kumc-agent", "tool", "rag-worker", "--query-from-env"],
            ),
            patch.dict(
                os.environ,
                {
                    "KUMC_OPENCLAW_RAG_QUERY": "新歓はいつ？",
                    RAG_WORKER_SOCKET_ENV: "/tmp/kumc-rag-worker-test/worker.sock",
                    RAG_WORKER_CAPABILITY_ENV: "opaque-capability",
                    RAG_WORKER_TIMEOUT_ENV: "30",
                },
                clear=False,
            ),
            patch(
                "kumc_agent.cli.request_rag_worker_from_env",
                return_value=payload,
            ) as request_worker,
            patch("kumc_agent.cli.build_runtime_context") as build_context,
            patch("builtins.print") as print_mock,
        ):
            main()

        build_context.assert_not_called()
        request_worker.assert_called_once_with("新歓はいつ？")
        output = json.loads(print_mock.call_args.args[0])
        self.assertEqual(output, payload)

    def test_worker_tool_path_fails_closed_when_worker_environment_is_missing(self) -> None:
        with (
            patch.object(
                sys,
                "argv",
                ["kumc-agent", "tool", "rag-worker", "--query-from-env"],
            ),
            patch.dict(os.environ, {}, clear=True),
            patch("kumc_agent.cli.build_runtime_context") as build_context,
        ):
            with self.assertRaises(SystemExit) as raised:
                main()

        self.assertIn("worker_environment_incomplete", str(raised.exception))
        build_context.assert_not_called()

    def test_legacy_rag_command_is_not_mistaken_for_worker_client(self) -> None:
        self.assertEqual(
            _build_parser().parse_args(
                ["tool", "rag-worker", "--query-from-env"]
            ).tool_command,
            "rag-worker",
        )
        self.assertEqual(
            _build_parser().parse_args(["tool", "rag", "--query-from-env"]).tool_command,
            "rag",
        )

    def test_worker_tool_path_passes_direct_answer_check(self) -> None:
        payload = {
            "answer": "常駐workerの直接回答",
            "route": "rag",
            "sources": [],
            "fast_mode": False,
            "metadata": {},
        }
        with (
            patch.object(
                sys,
                "argv",
                ["kumc-agent", "tool", "rag-worker", "--query-from-env"],
            ),
            patch.dict(
                os.environ,
                {
                    "KUMC_OPENCLAW_RAG_QUERY": "新歓はいつ？",
                    RAG_WORKER_SOCKET_ENV: "/tmp/kumc-rag-worker-test/worker.sock",
                    RAG_WORKER_CAPABILITY_ENV: "opaque-capability",
                    RAG_WORKER_TIMEOUT_ENV: "30",
                    RAG_DIRECT_ANSWER_ENABLED_ENV: "1",
                    RAG_DIRECT_ANSWER_ENV: "true",
                },
                clear=False,
            ),
            patch(
                "kumc_agent.cli.request_rag_worker_from_env",
                return_value=payload,
            ) as request_worker,
            patch("kumc_agent.cli._DIRECT_ANSWER_HANDOFF_GRACE_SECONDS", 0.0),
            patch("kumc_agent.cli.build_runtime_context") as build_context,
            patch("builtins.print"),
        ):
            main()

        build_context.assert_not_called()
        request_worker.assert_called_once_with(
            "新歓はいつ？",
            direct_answer=True,
        )

    def test_original_query_mode_reuses_prefetch_and_auto_enables_direct_answer(self) -> None:
        payload = {
            "answer": "先行RAGの回答",
            "route": "rag",
            "sources": [],
            "fast_mode": False,
            "metadata": {},
        }
        with (
            patch.object(
                sys,
                "argv",
                ["kumc-agent", "tool", "rag-worker", "--query-from-env"],
            ),
            patch.dict(
                os.environ,
                {
                    "KUMC_OPENCLAW_RAG_QUERY": "OpenClawが書いた値は使わない",
                    RAG_USE_ORIGINAL_QUERY_ENV: "true",
                    RAG_WORKER_SOCKET_ENV: "/tmp/kumc-rag-worker-test/worker.sock",
                    RAG_WORKER_CAPABILITY_ENV: "opaque-capability",
                    RAG_WORKER_TIMEOUT_ENV: "30",
                    RAG_DIRECT_ANSWER_ENABLED_ENV: "1",
                },
                clear=False,
            ),
            patch(
                "kumc_agent.cli.request_rag_worker_from_env",
                return_value=payload,
            ) as request_worker,
            patch("kumc_agent.cli._DIRECT_ANSWER_HANDOFF_GRACE_SECONDS", 0.0),
            patch("kumc_agent.cli.build_runtime_context") as build_context,
            patch("builtins.print"),
        ):
            main()

        build_context.assert_not_called()
        request_worker.assert_called_once_with(
            "",
            use_original_query=True,
            direct_answer=True,
        )

    def test_tool_rag_keeps_sources_structured_instead_of_embedding_them(self) -> None:
        class _FakeChatAnswer:
            def __init__(self) -> None:
                self.request = None

            def execute(self, request):  # noqa: ANN001
                self.request = request
                return Answer(
                    text="回答",
                    route="rag",
                    sources=[Source(id="s1", label="source", uri="https://example.com")],
                )

        fake_chat_answer = _FakeChatAnswer()
        context = SimpleNamespace(
            config=SimpleNamespace(
                base_dir=ROOT,
                app=SimpleNamespace(log_level="INFO"),
                security=SimpleNamespace(maintenance_command_author_ids=[42]),
            ),
            chat_answer=fake_chat_answer,
        )
        exact_query = '新歓の"場所"; $(touch /tmp/should-not-run)'
        access_payload = {
            "user_id": "7",
            "guild_id": "1",
            "channel_id": "10",
            "thread_id": "11",
            "role_ids": ["20"],
            "is_admin": False,
        }
        signing_key = "test-signing-key"
        with (
            patch("kumc_agent.cli.build_runtime_context", return_value=context),
            patch("kumc_agent.cli.configure_logging"),
            patch.object(
                sys,
                "argv",
                ["kumc-agent", "tool", "rag", "--query-from-env"],
            ),
            patch.dict(
                os.environ,
                {
                    "KUMC_OPENCLAW_RAG_QUERY": exact_query,
                    "KUMC_OPENCLAW_RAG_QUESTION_AUTHOR": "alice",
                    "KUMC_OPENCLAW_RAG_HISTORY_SCOPE": "guild:1",
                    "KUMC_OPENCLAW_RAG_FORCE_FAST_MODE": "1",
                    RAG_ACCESS_CONTEXT_ENV: json.dumps(access_payload),
                    RAG_ACCESS_CONTEXT_PROOF_ENV: sign_access_context(
                        access_payload,
                        signing_key=signing_key,
                    ),
                    ACCESS_CONTEXT_SIGNING_KEY_ENV: signing_key,
                },
                clear=False,
            ),
            patch("builtins.print") as print_mock,
        ):
            main()

        self.assertIsNotNone(fake_chat_answer.request)
        self.assertEqual(fake_chat_answer.request.query, exact_query)
        self.assertEqual(fake_chat_answer.request.question_author, "alice")
        self.assertEqual(fake_chat_answer.request.history_scope, "guild:1")
        self.assertTrue(fake_chat_answer.request.force_fast_mode)
        self.assertEqual(fake_chat_answer.request.access_context.user_id, "7")
        self.assertEqual(fake_chat_answer.request.access_context.guild_id, "1")
        self.assertEqual(fake_chat_answer.request.access_context.channel_id, "10")
        self.assertEqual(fake_chat_answer.request.access_context.thread_id, "11")
        self.assertEqual(fake_chat_answer.request.access_context.role_ids, ("20",))
        self.assertFalse(fake_chat_answer.request.access_context.is_admin)
        self.assertFalse(fake_chat_answer.request.append_sources_to_response)
        self.assertTrue(fake_chat_answer.request.disable_history)
        output = json.loads(print_mock.call_args.args[0])
        self.assertEqual(output["answer"], "回答")
        self.assertEqual(
            output["sources"],
            [{"id": "s1", "label": "source", "uri": "https://example.com"}],
        )

    def test_openclaw_admin_flag_is_verified_against_config(self) -> None:
        forged_payload = {"user_id": "7", "guild_id": "1", "is_admin": True}
        signing_key = "test-signing-key"
        with patch.dict(
            os.environ,
            {
                RAG_ACCESS_CONTEXT_ENV: json.dumps(forged_payload),
                RAG_ACCESS_CONTEXT_PROOF_ENV: sign_access_context(
                    forged_payload,
                    signing_key=signing_key,
                ),
                ACCESS_CONTEXT_SIGNING_KEY_ENV: signing_key,
            },
            clear=False,
        ):
            forged = _openclaw_access_context_from_env(admin_user_ids=[42])
        self.assertFalse(forged.is_admin)

        verified_payload = {"user_id": "42", "guild_id": "1", "is_admin": True}
        with patch.dict(
            os.environ,
            {
                RAG_ACCESS_CONTEXT_ENV: json.dumps(verified_payload),
                RAG_ACCESS_CONTEXT_PROOF_ENV: sign_access_context(
                    verified_payload,
                    signing_key=signing_key,
                ),
                ACCESS_CONTEXT_SIGNING_KEY_ENV: signing_key,
            },
            clear=False,
        ):
            verified = _openclaw_access_context_from_env(admin_user_ids=[42])
        self.assertTrue(verified.is_admin)

    def test_openclaw_access_context_tampering_fails_closed(self) -> None:
        original = {"user_id": "7", "guild_id": "1", "is_admin": False}
        tampered = {**original, "guild_id": "2"}
        signing_key = "test-signing-key"
        with patch.dict(
            os.environ,
            {
                RAG_ACCESS_CONTEXT_ENV: json.dumps(tampered),
                RAG_ACCESS_CONTEXT_PROOF_ENV: sign_access_context(
                    original,
                    signing_key=signing_key,
                ),
                ACCESS_CONTEXT_SIGNING_KEY_ENV: signing_key,
            },
            clear=False,
        ):
            access = _openclaw_access_context_from_env(admin_user_ids=[])

        self.assertEqual(access.user_id, "")
        self.assertEqual(access.guild_id, "")


if __name__ == "__main__":
    unittest.main()
