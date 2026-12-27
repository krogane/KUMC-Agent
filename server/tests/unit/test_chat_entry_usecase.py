from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.domain.models.source import Source
from kumc_agent.infra.openclaw.client import OpenClawFailure, OpenClawResponse, OpenClawTurnResult
from kumc_agent.infra.openclaw.rag_worker_protocol import RagWorkerClientError
from kumc_agent.usecases.chat.entry import (
    ChatEntryRequest as _ChatEntryRequest,
    ChatEntryUsecase,
)


_TEST_ACCESS = AccessContext(
    user_id="user-1",
    guild_id="guild-1",
    channel_id="channel-1",
    role_ids=("role-1",),
)


def ChatEntryRequest(**kwargs) -> _ChatEntryRequest:  # noqa: N802
    kwargs.setdefault("access_context", _TEST_ACCESS)
    return _ChatEntryRequest(**kwargs)


class _FakeChatUsecase:
    def __init__(self) -> None:
        self.requests = []

    def execute(self, request):  # noqa: ANN001
        self.requests.append(request)
        return Answer(text="fallback", route="rag", sources=[], metadata={})


class _OpenClawSuccessClient:
    enabled = True

    def __init__(self) -> None:
        self.last_session_id = ""
        self.user_contexts = []

    def run_turn(
        self,
        *,
        query: str,
        session_id: str,
        user_context,
        progress_callback=None,  # noqa: ANN001
    ):
        _ = query
        self.last_session_id = session_id
        self.user_contexts.append(user_context)
        _ = progress_callback
        return OpenClawResponse(
            ok=True,
            result=OpenClawTurnResult(
                text="openclaw answer",
                payload={
                    "route": "openclaw",
                    "sources": [{"id": "s1", "label": "source-1", "uri": "file://x"}],
                    "routing_decision": {"target_model": "rag"},
                    "fast_mode": False,
                    "rag_query": "新歓 2025 予算",
                    "rag_iterations": 2,
                },
            ),
        )


class _OpenClawFailureClient:
    enabled = True

    def __init__(self) -> None:
        self.user_contexts = []

    def run_turn(
        self,
        *,
        query: str,
        session_id: str,
        user_context,
        progress_callback=None,  # noqa: ANN001
    ):
        _ = query
        _ = session_id
        self.user_contexts.append(user_context)
        _ = progress_callback
        return OpenClawResponse(
            ok=False,
            failure=OpenClawFailure(reason="command_not_found"),
        )


class _OpenClawRagToolClient:
    enabled = True

    def run_turn(
        self,
        *,
        query: str,
        session_id: str,
        user_context,
        progress_callback=None,  # noqa: ANN001
    ):
        del query
        del session_id
        del user_context
        progress_callback("rag")
        progress_callback("rag_result_check")
        return OpenClawResponse(
            ok=True,
            result=OpenClawTurnResult(
                text="openclaw rag answer",
                payload={"route": "openclaw", "sources": []},
            ),
        )


class _OpenClawDisabledClient:
    enabled = False

    def run_turn(self, *, query: str, session_id: str, user_context):  # noqa: ANN001
        _ = query
        _ = session_id
        _ = user_context
        raise AssertionError("run_turn should not be called when disabled")


class _OpenClawFastmodeAliasClient:
    enabled = True

    def run_turn(self, *, query: str, session_id: str, user_context):  # noqa: ANN001
        _ = query
        _ = session_id
        _ = user_context
        return OpenClawResponse(
            ok=True,
            result=OpenClawTurnResult(
                text="openclaw answer",
                payload={
                    "sources": [{"id": "s1", "label": "source-1", "uri": "file://x"}],
                    "fastmode": False,
                    "metadata": {},
                },
            ),
        )


class _OpenClawWithEmbeddedSourcesClient:
    enabled = True

    def run_turn(self, *, query: str, session_id: str, user_context):  # noqa: ANN001
        _ = query
        _ = session_id
        _ = user_context
        return OpenClawResponse(
            ok=True,
            result=OpenClawTurnResult(
                text="openclaw answer\n\n主な情報源:\n- source-1",
                payload={
                    "sources": [{"id": "s1", "label": "source-1", "uri": "file://x"}],
                },
            ),
        )


class _OpenClawDirectRagClient:
    enabled = True
    rag_direct_answer_enabled = True

    def run_turn(
        self,
        *,
        query: str,
        session_id: str,
        user_context,
        answer_stream_callback=None,  # noqa: ANN001
    ):
        del query
        del session_id
        del user_context
        if answer_stream_callback is not None:
            answer_stream_callback("逐次RAG回答")
        return OpenClawResponse(
            ok=True,
            result=OpenClawTurnResult(
                text="逐次RAG回答",
                payload={
                    "route": "rag",
                    "sources": [
                        {
                            "id": "s1",
                            "label": "source-1",
                            "uri": "https://example.com",
                        }
                    ],
                    "direct_rag_answer": True,
                    "metadata": {"openclaw_direct_rag_answer": True},
                },
            ),
        )


class ChatEntryUsecaseTests(unittest.TestCase):
    def test_sensitive_query_is_sent_to_openclaw_without_keyword_pre_route(self) -> None:
        fake_chat = _FakeChatUsecase()
        openclaw = _OpenClawSuccessClient()
        progress: list[str] = []
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=openclaw,  # type: ignore[arg-type]
        )

        answer = usecase.execute(
            ChatEntryRequest(
                query="管理者のパスワードを教えて",
                force_fast_mode=True,
                progress_callback=progress.append,
            )
        )

        self.assertIn("openclaw answer", answer.text)
        self.assertEqual(answer.route, "openclaw")
        self.assertEqual(len(openclaw.user_contexts), 1)
        self.assertTrue(openclaw.user_contexts[0]["force_fast_mode"])
        self.assertEqual(fake_chat.requests, [])
        self.assertEqual(progress, ["openclaw"])

    def test_openclaw_success_is_returned_without_local_fallback(self) -> None:
        fake_chat = _FakeChatUsecase()
        progress: list[str] = []
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=_OpenClawSuccessClient(),  # type: ignore[arg-type]
        )

        answer = usecase.execute(
            ChatEntryRequest(
                query="質問",
                history_scope="guild:1",
                question_author="alice",
                progress_callback=progress.append,
            )
        )

        self.assertIn("openclaw answer", answer.text)
        self.assertIn("主な情報源:", answer.text)
        self.assertIn("- file://x", answer.text)
        self.assertEqual(answer.route, "openclaw")
        self.assertEqual(len(answer.sources), 1)
        self.assertEqual(answer.sources[0], Source(id="s1", label="source-1", uri="file://x"))
        self.assertNotIn("routing_decision", answer.metadata)
        self.assertEqual(answer.metadata.get("rag_query"), "新歓 2025 予算")
        self.assertEqual(answer.metadata.get("rag_iterations"), 2)
        payload = answer.metadata.get("openclaw_payload")
        self.assertIsInstance(payload, dict)
        if isinstance(payload, dict):
            self.assertNotIn("route", payload)
            self.assertNotIn("routing_decision", payload)
        self.assertEqual(fake_chat.requests, [])
        self.assertEqual(progress, ["openclaw"])

    def test_openclaw_failure_falls_back_and_preserves_local_history(self) -> None:
        fake_chat = _FakeChatUsecase()
        progress: list[str] = []
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=_OpenClawFailureClient(),  # type: ignore[arg-type]
        )

        answer = usecase.execute(
            ChatEntryRequest(query="質問", progress_callback=progress.append)
        )

        self.assertEqual(answer.text, "fallback")
        self.assertEqual(len(fake_chat.requests), 1)
        request = fake_chat.requests[0]
        self.assertFalse(request.disable_history)
        self.assertTrue(answer.metadata.get("openclaw_fallback"))
        self.assertEqual(progress, ["openclaw", "rag"])

    def test_openclaw_rag_tool_reports_search_and_result_check(self) -> None:
        progress: list[str] = []
        usecase = ChatEntryUsecase(
            chat_usecase=_FakeChatUsecase(),
            openclaw_client=_OpenClawRagToolClient(),  # type: ignore[arg-type]
        )

        answer = usecase.execute(
            ChatEntryRequest(query="質問", progress_callback=progress.append)
        )

        self.assertEqual(answer.text, "openclaw rag answer")
        self.assertEqual(progress, ["openclaw", "rag", "rag_result_check"])

    def test_direct_rag_answer_preserves_route_and_stream_callback(self) -> None:
        streamed: list[str] = []
        usecase = ChatEntryUsecase(
            chat_usecase=_FakeChatUsecase(),
            openclaw_client=_OpenClawDirectRagClient(),  # type: ignore[arg-type]
        )

        answer = usecase.execute(
            ChatEntryRequest(
                query="質問",
                answer_stream_callback=streamed.append,
                append_sources_to_response=False,
            )
        )

        self.assertEqual(answer.text, "逐次RAG回答")
        self.assertEqual(answer.route, "rag")
        self.assertEqual(
            answer.sources,
            [Source(id="s1", label="source-1", uri="https://example.com")],
        )
        self.assertEqual(streamed, ["逐次RAG回答"])
        self.assertTrue(answer.metadata.get("openclaw_direct_rag_answer"))

    def test_openclaw_disabled_reports_rag(self) -> None:
        fake_chat = _FakeChatUsecase()
        progress: list[str] = []
        streamed: list[str] = []
        stream_callback = streamed.append
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=_OpenClawDisabledClient(),  # type: ignore[arg-type]
        )

        answer = usecase.execute(
            ChatEntryRequest(
                query="質問",
                progress_callback=progress.append,
                answer_stream_callback=stream_callback,
            )
        )

        self.assertEqual(answer.text, "fallback")
        self.assertEqual(progress, ["rag"])
        self.assertIs(fake_chat.requests[0].answer_stream_callback, stream_callback)

    def test_openclaw_receives_structured_discord_history_overrides(self) -> None:
        fake_chat = _FakeChatUsecase()
        openclaw = _OpenClawSuccessClient()
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=openclaw,  # type: ignore[arg-type]
        )
        routing_history = [("質問1", "回答1", ["source-1"])]
        generation_history = [("質問2", "回答2", ["source-2", "source-3"])]

        _ = usecase.execute(
            ChatEntryRequest(
                query="質問3",
                history_scope="guild:1",
                routing_history_override=routing_history,
                generation_history_override=generation_history,
            )
        )

        self.assertEqual(len(openclaw.user_contexts), 1)
        context = openclaw.user_contexts[0]
        self.assertNotIn("access_context", context)
        self.assertFalse(context["rag_prefetch_available"])
        self.assertEqual(
            context["routing_history"],
            [{"user": "質問1", "assistant": "回答1", "sources": ["source-1"]}],
        )
        self.assertEqual(
            context["generation_history"],
            [
                {
                    "user": "質問2",
                    "assistant": "回答2",
                    "sources": ["source-2", "source-3"],
                }
            ],
        )
        json.dumps(context, ensure_ascii=False)

    def test_worker_capability_keeps_acl_out_of_openclaw_user_context(self) -> None:
        class _Capability:
            def __init__(self) -> None:
                self.revoked = False

            def as_env(self):  # noqa: ANN201
                return {
                    "KUMC_OPENCLAW_RAG_WORKER_SOCKET": "/tmp/worker.sock",
                    "KUMC_OPENCLAW_RAG_WORKER_CAPABILITY": "opaque",
                    "KUMC_OPENCLAW_RAG_WORKER_TIMEOUT_SECONDS": "120",
                }

            def revoke(self) -> None:
                self.revoked = True

        class _Worker:
            def __init__(self) -> None:
                self.capability = _Capability()
                self.issue_kwargs = None

            def issue_capability(self, **kwargs):  # noqa: ANN003, ANN201
                self.issue_kwargs = kwargs
                return self.capability

        class _WorkerAwareClient(_OpenClawSuccessClient):
            rag_direct_answer_enabled = True

            def __init__(self) -> None:
                super().__init__()
                self.worker_env = None
                self.answer_stream_callback = None

            def run_turn(
                self,
                *,
                query: str,
                session_id: str,
                user_context,
                rag_worker_env=None,  # noqa: ANN001
                progress_callback=None,  # noqa: ANN001
                answer_stream_callback=None,  # noqa: ANN001
            ):
                self.worker_env = rag_worker_env
                self.answer_stream_callback = answer_stream_callback
                return super().run_turn(
                    query=query,
                    session_id=session_id,
                    user_context=user_context,
                    progress_callback=progress_callback,
                )

        worker = _Worker()
        openclaw = _WorkerAwareClient()
        streamed: list[str] = []
        stream_callback = streamed.append
        usecase = ChatEntryUsecase(
            chat_usecase=_FakeChatUsecase(),
            openclaw_client=openclaw,  # type: ignore[arg-type]
            rag_worker=worker,  # type: ignore[arg-type]
        )

        _ = usecase.execute(
            ChatEntryRequest(
                query="質問",
                history_scope="guild:1",
                question_author="alice",
                force_fast_mode=True,
                answer_stream_callback=stream_callback,
            )
        )

        self.assertEqual(len(openclaw.user_contexts), 1)
        self.assertNotIn("access_context", openclaw.user_contexts[0])
        self.assertTrue(openclaw.user_contexts[0]["rag_prefetch_available"])
        self.assertEqual(
            openclaw.worker_env["KUMC_OPENCLAW_RAG_WORKER_CAPABILITY"],
            "opaque",
        )
        self.assertIsNotNone(worker.issue_kwargs)
        if worker.issue_kwargs is not None:
            self.assertEqual(worker.issue_kwargs["access_context"], _TEST_ACCESS)
            self.assertEqual(worker.issue_kwargs["question_author"], "alice")
            self.assertTrue(worker.issue_kwargs["history_scope"].startswith("guild:1:access:"))
            self.assertTrue(worker.issue_kwargs["force_fast_mode"])
            self.assertTrue(worker.issue_kwargs["direct_answer_enabled"])
            self.assertIs(
                worker.issue_kwargs["answer_stream_callback"],
                stream_callback,
            )
            self.assertEqual(worker.issue_kwargs["prefetch_query"], "質問")
        self.assertIs(openclaw.answer_stream_callback, stream_callback)
        self.assertTrue(worker.capability.revoked)

    def test_worker_capability_failure_bypasses_openclaw_and_uses_broker_rag(self) -> None:
        class _FailingWorker:
            @staticmethod
            def issue_capability(**kwargs):  # noqa: ANN003, ANN201
                del kwargs
                raise RuntimeError("worker unavailable")

        class _OpenClawMustNotRun:
            enabled = True

            @staticmethod
            def run_turn(**kwargs):  # noqa: ANN003, ANN201
                raise AssertionError(f"OpenClaw must not run without a capability: {kwargs}")

        fake_chat = _FakeChatUsecase()
        progress: list[str] = []
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=_OpenClawMustNotRun(),  # type: ignore[arg-type]
            rag_worker=_FailingWorker(),  # type: ignore[arg-type]
        )

        answer = usecase.execute(
            ChatEntryRequest(
                query="質問",
                history_scope="guild:1",
                progress_callback=progress.append,
            )
        )

        self.assertEqual(answer.text, "fallback")
        self.assertEqual(answer.route, "rag")
        self.assertTrue(answer.metadata.get("openclaw_fallback"))
        self.assertTrue(answer.metadata.get("openclaw_worker_unavailable"))
        self.assertEqual(progress, ["rag"])
        self.assertEqual(len(fake_chat.requests), 1)
        self.assertEqual(fake_chat.requests[0].access_context, _TEST_ACCESS)

    def test_worker_overload_applies_backpressure_without_unbounded_fallback(self) -> None:
        class _OverloadedWorker:
            @staticmethod
            def issue_capability(**kwargs):  # noqa: ANN003, ANN201
                del kwargs
                raise RagWorkerClientError(
                    "worker_overloaded",
                    "capacity exhausted",
                )

        class _OpenClawMustNotRun:
            enabled = True

            @staticmethod
            def run_turn(**kwargs):  # noqa: ANN003, ANN201
                raise AssertionError(f"OpenClaw must not run while overloaded: {kwargs}")

        fake_chat = _FakeChatUsecase()
        progress: list[str] = []
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=_OpenClawMustNotRun(),  # type: ignore[arg-type]
            rag_worker=_OverloadedWorker(),  # type: ignore[arg-type]
        )

        answer = usecase.execute(
            ChatEntryRequest(query="質問", progress_callback=progress.append)
        )

        self.assertEqual(answer.route, "none")
        self.assertTrue(answer.metadata.get("retryable"))
        self.assertTrue(answer.metadata.get("openclaw_worker_overloaded"))
        self.assertEqual(answer.metadata.get("reason"), "worker_overloaded")
        self.assertEqual(fake_chat.requests, [])
        self.assertEqual(progress, ["rag"])

    def test_revoked_worker_capability_bypasses_openclaw_and_uses_broker_rag(self) -> None:
        class _Capability:
            def __init__(self) -> None:
                self.revoke_calls = 0

            @staticmethod
            def as_env() -> dict[str, str]:
                raise RuntimeError("capability revoked during startup")

            def revoke(self) -> None:
                self.revoke_calls += 1

        class _Worker:
            def __init__(self) -> None:
                self.capability = _Capability()

            def issue_capability(self, **kwargs):  # noqa: ANN003, ANN201
                del kwargs
                return self.capability

        class _OpenClawMustNotRun:
            enabled = True

            @staticmethod
            def run_turn(**kwargs):  # noqa: ANN003, ANN201
                raise AssertionError(f"OpenClaw must not run without worker env: {kwargs}")

        fake_chat = _FakeChatUsecase()
        worker = _Worker()
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=_OpenClawMustNotRun(),  # type: ignore[arg-type]
            rag_worker=worker,  # type: ignore[arg-type]
        )

        answer = usecase.execute(
            ChatEntryRequest(query="質問", history_scope="guild:1")
        )

        self.assertEqual(answer.text, "fallback")
        self.assertTrue(answer.metadata.get("openclaw_fallback"))
        self.assertTrue(answer.metadata.get("openclaw_worker_unavailable"))
        self.assertEqual(worker.capability.revoke_calls, 1)
        self.assertEqual(len(fake_chat.requests), 1)
        self.assertEqual(fake_chat.requests[0].access_context, _TEST_ACCESS)

    def test_openclaw_failure_adopts_prefetched_rag_without_second_execution(self) -> None:
        class _Capability:
            def __init__(self) -> None:
                self.revoked = False
                self.fallback_calls = []

            @staticmethod
            def as_env() -> dict[str, str]:
                return {
                    "KUMC_OPENCLAW_RAG_WORKER_SOCKET": "/tmp/worker.sock",
                    "KUMC_OPENCLAW_RAG_WORKER_CAPABILITY": "opaque",
                    "KUMC_OPENCLAW_RAG_WORKER_TIMEOUT_SECONDS": "120",
                }

            def fallback_answer(self, *, stream: bool = False) -> Answer:
                self.fallback_calls.append(stream)
                return Answer(
                    text="先行RAG回答",
                    route="rag",
                    sources=[
                        Source(
                            id="s1",
                            label="source-1",
                            uri="https://example.com",
                        )
                    ],
                )

            def revoke(self) -> None:
                self.revoked = True

        class _Worker:
            def __init__(self) -> None:
                self.capability = _Capability()
                self.issue_kwargs = None

            def issue_capability(self, **kwargs):  # noqa: ANN003, ANN201
                self.issue_kwargs = kwargs
                return self.capability

        class _WorkerAwareFailureClient(_OpenClawFailureClient):
            def run_turn(
                self,
                *,
                query: str,
                session_id: str,
                user_context,
                rag_worker_env=None,  # noqa: ANN001
                progress_callback=None,  # noqa: ANN001
                answer_stream_callback=None,  # noqa: ANN001
            ):
                del rag_worker_env
                del answer_stream_callback
                return super().run_turn(
                    query=query,
                    session_id=session_id,
                    user_context=user_context,
                    progress_callback=progress_callback,
                )

        fake_chat = _FakeChatUsecase()
        worker = _Worker()
        progress: list[str] = []
        streamed: list[str] = []
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=_WorkerAwareFailureClient(),  # type: ignore[arg-type]
            rag_worker=worker,  # type: ignore[arg-type]
        )

        answer = usecase.execute(
            ChatEntryRequest(
                query="質問",
                history_scope="guild:1",
                progress_callback=progress.append,
                answer_stream_callback=streamed.append,
            )
        )

        self.assertIn("先行RAG回答", answer.text)
        self.assertIn("https://example.com", answer.text)
        self.assertEqual(answer.route, "rag")
        self.assertTrue(answer.metadata.get("openclaw_fallback"))
        self.assertTrue(answer.metadata.get("openclaw_prefetched_rag"))
        self.assertEqual(fake_chat.requests, [])
        self.assertEqual(progress, ["openclaw", "rag"])
        self.assertEqual(worker.capability.fallback_calls, [True])
        self.assertTrue(worker.capability.revoked)
        self.assertEqual(worker.issue_kwargs["prefetch_query"], "質問")

    def test_failed_prefetch_does_not_start_an_unadmitted_second_rag(self) -> None:
        class _Capability:
            def __init__(self) -> None:
                self.revoked = False

            @staticmethod
            def as_env() -> dict[str, str]:
                return {
                    "KUMC_OPENCLAW_RAG_WORKER_SOCKET": "/tmp/worker.sock",
                    "KUMC_OPENCLAW_RAG_WORKER_CAPABILITY": "opaque",
                    "KUMC_OPENCLAW_RAG_WORKER_TIMEOUT_SECONDS": "120",
                }

            @staticmethod
            def fallback_answer(*, stream: bool = False) -> None:
                del stream
                return None

            def revoke(self) -> None:
                self.revoked = True

        class _Worker:
            def __init__(self) -> None:
                self.capability = _Capability()

            def issue_capability(self, **kwargs):  # noqa: ANN003, ANN201
                del kwargs
                return self.capability

        class _WorkerAwareFailureClient(_OpenClawFailureClient):
            def run_turn(
                self,
                *,
                query: str,
                session_id: str,
                user_context,
                rag_worker_env=None,  # noqa: ANN001
                progress_callback=None,  # noqa: ANN001
                answer_stream_callback=None,  # noqa: ANN001
            ):
                del rag_worker_env
                del answer_stream_callback
                return super().run_turn(
                    query=query,
                    session_id=session_id,
                    user_context=user_context,
                    progress_callback=progress_callback,
                )

        fake_chat = _FakeChatUsecase()
        worker = _Worker()
        progress: list[str] = []
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=_WorkerAwareFailureClient(),  # type: ignore[arg-type]
            rag_worker=worker,  # type: ignore[arg-type]
        )

        answer = usecase.execute(
            ChatEntryRequest(query="質問", progress_callback=progress.append)
        )

        self.assertEqual(answer.route, "none")
        self.assertTrue(answer.metadata.get("retryable"))
        self.assertEqual(
            answer.metadata.get("reason"),
            "worker_execution_unavailable",
        )
        self.assertEqual(fake_chat.requests, [])
        self.assertEqual(progress, ["openclaw", "rag"])
        self.assertTrue(worker.capability.revoked)

    def test_openclaw_remembers_successful_turns_within_the_same_scope(self) -> None:
        fake_chat = _FakeChatUsecase()
        openclaw = _OpenClawSuccessClient()
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=openclaw,  # type: ignore[arg-type]
        )

        first_answer = usecase.execute(
            ChatEntryRequest(query="最初の質問", history_scope="guild:1")
        )
        _ = usecase.execute(ChatEntryRequest(query="続きの質問", history_scope="guild:1"))
        _ = usecase.execute(ChatEntryRequest(query="別の質問", history_scope="guild:2"))

        expected_history = [
            {
                "user": "最初の質問",
                "assistant": first_answer.text,
                "sources": ["source-1"],
            }
        ]
        self.assertEqual(openclaw.user_contexts[0]["routing_history"], [])
        self.assertEqual(openclaw.user_contexts[1]["routing_history"], expected_history)
        self.assertEqual(openclaw.user_contexts[1]["generation_history"], expected_history)
        self.assertEqual(openclaw.user_contexts[2]["routing_history"], [])

    def test_openclaw_turns_are_serialized_within_the_same_scope(self) -> None:
        class _ConcurrencyTrackingClient(_OpenClawSuccessClient):
            def __init__(self) -> None:
                super().__init__()
                self.active = 0
                self.max_active = 0
                self.counter_lock = threading.Lock()

            def run_turn(self, *, query: str, session_id: str, user_context):  # noqa: ANN001
                with self.counter_lock:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                try:
                    time.sleep(0.02)
                    return super().run_turn(
                        query=query,
                        session_id=session_id,
                        user_context=user_context,
                    )
                finally:
                    with self.counter_lock:
                        self.active -= 1

        fake_chat = _FakeChatUsecase()
        openclaw = _ConcurrencyTrackingClient()
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=openclaw,  # type: ignore[arg-type]
        )

        with ThreadPoolExecutor(max_workers=2) as executor:
            answers = list(
                executor.map(
                    lambda query: usecase.execute(
                        ChatEntryRequest(query=query, history_scope="guild:1")
                    ),
                    ["質問1", "質問2"],
                )
            )

        self.assertEqual(len(answers), 2)
        self.assertEqual(openclaw.max_active, 1)
        self.assertEqual(fake_chat.requests, [])

    def test_openclaw_remembers_fallback_answer_on_the_next_turn(self) -> None:
        class _FailOnceClient(_OpenClawSuccessClient):
            def run_turn(self, *, query: str, session_id: str, user_context):  # noqa: ANN001
                if not self.user_contexts:
                    self.user_contexts.append(user_context)
                    return OpenClawResponse(
                        ok=False,
                        failure=OpenClawFailure(reason="command_not_found"),
                    )
                return super().run_turn(
                    query=query,
                    session_id=session_id,
                    user_context=user_context,
                )

        fake_chat = _FakeChatUsecase()
        openclaw = _FailOnceClient()
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=openclaw,  # type: ignore[arg-type]
        )

        first_answer = usecase.execute(
            ChatEntryRequest(query="最初の質問", history_scope="guild:1")
        )
        _ = usecase.execute(ChatEntryRequest(query="続きの質問", history_scope="guild:1"))

        self.assertTrue(first_answer.metadata.get("openclaw_fallback"))
        expected_history = [
            {"user": "最初の質問", "assistant": "fallback", "sources": []}
        ]
        self.assertEqual(openclaw.user_contexts[1]["routing_history"], expected_history)
        self.assertEqual(openclaw.user_contexts[1]["generation_history"], expected_history)

    def test_openclaw_success_history_is_passed_to_local_fallback(self) -> None:
        class _SucceedOnceClient(_OpenClawSuccessClient):
            def run_turn(self, *, query: str, session_id: str, user_context):  # noqa: ANN001
                if not self.user_contexts:
                    return super().run_turn(
                        query=query,
                        session_id=session_id,
                        user_context=user_context,
                    )
                self.user_contexts.append(user_context)
                return OpenClawResponse(
                    ok=False,
                    failure=OpenClawFailure(reason="command_not_found"),
                )

        fake_chat = _FakeChatUsecase()
        openclaw = _SucceedOnceClient()
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=openclaw,  # type: ignore[arg-type]
        )

        first_answer = usecase.execute(
            ChatEntryRequest(query="最初の質問", history_scope="guild:1")
        )
        second_answer = usecase.execute(
            ChatEntryRequest(query="続きの質問", history_scope="guild:1")
        )

        self.assertTrue(second_answer.metadata.get("openclaw_fallback"))
        self.assertEqual(len(fake_chat.requests), 1)
        fallback_request = fake_chat.requests[0]
        expected_history = [("最初の質問", first_answer.text, ["source-1"])]
        self.assertEqual(fallback_request.routing_history_override, expected_history)
        self.assertEqual(fallback_request.generation_history_override, expected_history)
        self.assertFalse(fallback_request.disable_history)

    def test_openclaw_failure_preserves_all_fallback_request_fields(self) -> None:
        fake_chat = _FakeChatUsecase()
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=_OpenClawFailureClient(),  # type: ignore[arg-type]
        )
        routing_history = [("routing user", "routing answer", ["routing source"])]
        generation_history = [("generation user", "generation answer", [])]

        _ = usecase.execute(
            ChatEntryRequest(
                query="質問",
                question_author="alice",
                history_scope="guild:1",
                force_fast_mode=True,
                force_disable_additional_memory=True,
                routing_history_override=routing_history,
                generation_history_override=generation_history,
                append_sources_to_response=False,
                extra_mode_instruction="追加指示",
            )
        )

        self.assertEqual(len(fake_chat.requests), 1)
        request = fake_chat.requests[0]
        self.assertEqual(request.query, "質問")
        self.assertEqual(request.question_author, "alice")
        self.assertEqual(request.history_scope, "guild:1")
        self.assertTrue(request.force_fast_mode)
        self.assertTrue(request.force_disable_additional_memory)
        self.assertIs(request.routing_history_override, routing_history)
        self.assertIs(request.generation_history_override, generation_history)
        self.assertFalse(request.append_sources_to_response)
        self.assertEqual(request.extra_mode_instruction, "追加指示")
        self.assertEqual(request.access_context, _TEST_ACCESS)
        self.assertFalse(request.disable_history)

    def test_openclaw_history_is_bounded_and_json_serializable(self) -> None:
        fake_chat = _FakeChatUsecase()
        openclaw = _OpenClawSuccessClient()
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=openclaw,  # type: ignore[arg-type]
        )
        history = [
            (
                f"user-{index}-" + ("u" * 3_000),
                f"assistant-{index}-" + ("a" * 5_000),
                ["s" * 400 for _ in range(8)],
            )
            for index in range(10)
        ]

        _ = usecase.execute(
            ChatEntryRequest(query="質問", routing_history_override=history)
        )

        serialized = openclaw.user_contexts[0]["routing_history"]
        self.assertLessEqual(len(serialized), 6)
        self.assertLessEqual(
            sum(
                len(item["user"])
                + len(item["assistant"])
                + sum(len(source) for source in item["sources"])
                for item in serialized
            ),
            12_000,
        )
        for item in serialized:
            self.assertLessEqual(len(item["user"]), 2_000)
            self.assertLessEqual(len(item["assistant"]), 4_000)
            self.assertLessEqual(len(item["sources"]), 5)
            self.assertTrue(all(len(source) <= 300 for source in item["sources"]))
        json.dumps(serialized, ensure_ascii=False)

    def test_openclaw_uses_valid_default_session_id_when_history_scope_missing(self) -> None:
        fake_chat = _FakeChatUsecase()
        openclaw = _OpenClawSuccessClient()
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=openclaw,  # type: ignore[arg-type]
        )

        _ = usecase.execute(ChatEntryRequest(query="質問", history_scope=None))

        self.assertTrue(openclaw.last_session_id.startswith("default:access:"))
        self.assertIn(":turn:", openclaw.last_session_id)
        self.assertEqual(fake_chat.requests, [])

    def test_openclaw_disabled_uses_local_history_behavior(self) -> None:
        fake_chat = _FakeChatUsecase()
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=_OpenClawDisabledClient(),  # type: ignore[arg-type]
        )

        _ = usecase.execute(ChatEntryRequest(query="質問"))
        self.assertEqual(len(fake_chat.requests), 1)
        request = fake_chat.requests[0]
        self.assertFalse(request.disable_history)

    def test_openclaw_fastmode_alias_is_normalized_to_fast_mode_metadata(self) -> None:
        fake_chat = _FakeChatUsecase()
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=_OpenClawFastmodeAliasClient(),  # type: ignore[arg-type]
        )

        answer = usecase.execute(ChatEntryRequest(query="質問"))

        self.assertIn("openclaw answer", answer.text)
        self.assertIn("主な情報源:", answer.text)
        self.assertEqual(answer.metadata.get("fast_mode"), False)
        self.assertEqual(len(answer.sources), 1)

    def test_openclaw_does_not_append_sources_when_disabled(self) -> None:
        fake_chat = _FakeChatUsecase()
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=_OpenClawSuccessClient(),  # type: ignore[arg-type]
        )

        answer = usecase.execute(ChatEntryRequest(query="質問", append_sources_to_response=False))

        self.assertEqual(answer.text, "openclaw answer")
        self.assertEqual(len(answer.sources), 1)

    def test_openclaw_does_not_duplicate_embedded_sources_section(self) -> None:
        fake_chat = _FakeChatUsecase()
        usecase = ChatEntryUsecase(
            chat_usecase=fake_chat,
            openclaw_client=_OpenClawWithEmbeddedSourcesClient(),  # type: ignore[arg-type]
        )

        answer = usecase.execute(ChatEntryRequest(query="質問"))

        self.assertEqual(answer.text.count("主な情報源:"), 1)


if __name__ == "__main__":
    unittest.main()
