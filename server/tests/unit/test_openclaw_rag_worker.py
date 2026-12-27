from __future__ import annotations

from contextlib import contextmanager
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.cancellation import CancellationToken
from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.domain.models.source import Source
from kumc_agent.features.indexing.paths import IndexSnapshot, IndexSnapshotResolver
from kumc_agent.infra.openclaw.rag_worker import (
    OpenClawRagWorker,
    _ExecutionAdmissionController,
    _SpeculativeRagExecution,
)
from kumc_agent.infra.openclaw.rag_worker_protocol import (
    MAX_RESPONSE_BYTES,
    RAG_WORKER_CAPABILITY_ENV,
    RAG_WORKER_SOCKET_ENV,
    RAG_WORKER_TIMEOUT_ENV,
    SOCKET_DIRECTORY_PREFIX,
    SOCKET_FILE_NAME,
    RagWorkerClientError,
    receive_json_message,
    request_rag_worker_from_env,
    send_json_message,
)
from kumc_agent.utils.memory_observability import (
    CGROUP_V2_SOURCE,
    MemorySnapshot,
)
from kumc_agent.utils.search_trace import SearchTraceRecorder, current_trace, trace_span
from kumc_agent.utils.reference_time import reference_time, parse_reference_time


def _snapshot(snapshot_id: str) -> IndexSnapshot:
    root = ROOT / "data" / "index" / "releases" / snapshot_id
    return IndexSnapshot(
        snapshot_id=snapshot_id,
        release_dir=root,
        index_dir=root / "index",
        chunks_dir=root / "chunks",
        chunks_path=root / "chunks" / "chunks.jsonl",
        documents_path=root / "documents.jsonl",
        manifest_path=root / "manifest.json",
        manifest_sha256=f"sha-{snapshot_id}",
    )


class _SnapshotResolver:
    def __init__(self, snapshot: IndexSnapshot) -> None:
        self.current = snapshot
        self.pinned_ids: list[str] = []

    def resolve(self) -> IndexSnapshot:
        return self.current

    @contextmanager
    def pinned_snapshot(self, snapshot: IndexSnapshot):  # noqa: ANN201
        self.pinned_ids.append(snapshot.snapshot_id)
        yield snapshot


class _FakeChatUsecase:
    def __init__(self) -> None:
        self.requests = []

    def execute(self, request):  # noqa: ANN001, ANN201
        self.requests.append(request)
        if request.answer_stream_callback is not None:
            request.answer_stream_callback("回答")
            request.answer_stream_callback(f"回答:{request.query}")
        return Answer(
            text=f"回答:{request.query}",
            route="rag",
            sources=[Source(id="s1", label="source", uri="https://example.com")],
            metadata={"fast_mode": request.force_fast_mode},
        )


class OpenClawRagWorkerTests(unittest.TestCase):
    def test_question_reference_time_is_frozen_for_prefetch_and_rewrite(self):
        worker, chat, _, _ = self._build_worker()
        fixed = parse_reference_time(datetime(2026, 3, 31, 23, 59))
        for original in (True, False):
            with reference_time(fixed):
                capability = self._issue(worker, prefetch_query="昨年度の原稿" if original else None)
            request_rag_worker_from_env("" if original else "2025年春の原稿", env=capability.as_env(),
                                        use_original_query=original)
        self.assertEqual(len(chat.requests), 2)
        self.assertTrue(all(request.question_time == fixed for request in chat.requests))

    def test_original_and_rewritten_queries_receive_frozen_broker_history(self):
        worker, chat, _, _ = self._build_worker()
        sources = ["https://drive.google.com/file/d/map/view"]
        history = (("会場図ある？", "2025年の資料", sources),)
        for original in (True, False):
            capability = worker.issue_capability(
                access_context=AccessContext(), question_author=None, history_scope="one-user",
                force_fast_mode=False, cancel_token=None, prefetch_query="リンク出して" if original else None,
                routing_history=history, generation_history=history,
            )
            request_rag_worker_from_env("" if original else "2025年の会場図のリンク", env=capability.as_env(),
                                        use_original_query=original)
        sources.append("later-mutation")
        for request in chat.requests:
            self.assertEqual(request.routing_history_override[0][2], ("https://drive.google.com/file/d/map/view",))
            self.assertEqual(request.generation_history_override, request.routing_history_override)
            self.assertTrue(request.disable_history)
            self.assertFalse(request.force_disable_additional_memory)

    def test_rewritten_search_keeps_original_user_conditions_for_generation(self):
        worker, chat, _, _ = self._build_worker()
        original = "2026年の資料は2025年のものを再利用しました。リンクは？"
        capability = self._issue(worker, prefetch_query=original)
        request_rag_worker_from_env("2025年の資料リンク", env=capability.as_env())
        rewritten = next(request for request in chat.requests if request.query == "2025年の資料リンク")
        self.assertEqual(rewritten.original_user_query, original)
        # The source registry belongs to this one capability and survives revoke
        # for the broker's final citation binding; it never enters tool arguments.
        self.assertTrue(capability.verified_sources())
        remembered=capability.verified_sources()
        capability.revoke()
        self.assertEqual(capability.verified_sources(),remembered)
        other=self._issue(worker)
        self.assertEqual(other.verified_sources(),())

    def test_trace_context_crosses_prefetch_and_socket_rewrite_without_tool_exposure(self):
        observed = []

        class TracedChat(_FakeChatUsecase):
            def execute(self, request):
                observed.append(current_trace())
                return super().execute(request)

        worker, _, _, _ = self._build_worker(chat=TracedChat())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            with trace_span("chat", recorder=SearchTraceRecorder(path)) as root:
                original = self._issue(worker, prefetch_query="original")
                payload = request_rag_worker_from_env("", env=original.as_env(), use_original_query=True)
                rewritten = self._issue(worker)
            # Socket handler starts after the caller's context is gone.
            payload2 = request_rag_worker_from_env("rewrite", env=rewritten.as_env())
            self.assertEqual([context.request_id for context in observed], [root.request_id] * 2)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            starts = [row for row in rows if row["event"] == "worker.start"]
            self.assertEqual([row["execution_kind"] for row in starts], ["prefetch", "rewritten"])
            self.assertEqual({row["parent_span_id"] for row in starts}, {root.span_id})
            for output in (payload, payload2):
                self.assertNotIn(root.request_id, json.dumps(output))
            self.assertNotIn(original.token, path.read_text())

    def _build_worker(
        self,
        *,
        chat=None,  # noqa: ANN001
        resolver=None,  # noqa: ANN001
        invalidations=None,  # noqa: ANN001
        clock=None,  # noqa: ANN001
        max_concurrent_executions: int = 1,
        max_pending_executions: int = 4,
        queue_timeout_seconds: float = 0.25,
        max_connection_handlers: int = 8,
        shutdown_timeout_seconds: float = 10.0,
    ) -> tuple[OpenClawRagWorker, _FakeChatUsecase, _SnapshotResolver, list[str]]:
        fake_chat = chat or _FakeChatUsecase()
        fake_resolver = resolver or _SnapshotResolver(_snapshot("snapshot-a"))
        cache_invalidations = invalidations if invalidations is not None else []
        kwargs = {}
        if clock is not None:
            kwargs["clock"] = clock
        worker = OpenClawRagWorker(
            chat_usecase=fake_chat,
            snapshot_resolver=fake_resolver,
            invalidate_snapshot_cache=lambda: cache_invalidations.append("invalidated"),
            capability_ttl_seconds=10.0,
            request_timeout_seconds=5.0,
            max_concurrent_executions=max_concurrent_executions,
            max_pending_executions=max_pending_executions,
            queue_timeout_seconds=queue_timeout_seconds,
            max_connection_handlers=max_connection_handlers,
            shutdown_timeout_seconds=shutdown_timeout_seconds,
            **kwargs,
        )
        self.addCleanup(worker.stop)
        return worker, fake_chat, fake_resolver, cache_invalidations

    @staticmethod
    def _issue(
        worker: OpenClawRagWorker,
        *,
        access: AccessContext | None = None,
        cancel_token: CancellationToken | None = None,
        force_heavy_mode: bool = False,
        direct_answer_enabled: bool = False,
        answer_stream_callback=None,  # noqa: ANN001
        prefetch_query: str | None = None,
    ):
        return worker.issue_capability(
            access_context=access
            or AccessContext(
                user_id="user-1",
                guild_id="guild-1",
                channel_id="channel-1",
                role_ids=("role-1",),
            ),
            question_author="alice",
            history_scope="guild:1",
            force_fast_mode=True,
            force_heavy_mode=force_heavy_mode,
            cancel_token=cancel_token,
            direct_answer_enabled=direct_answer_enabled,
            answer_stream_callback=answer_stream_callback,
            prefetch_query=prefetch_query,
        )

    def test_worker_preserves_broker_acl_and_capability_is_single_use(self) -> None:
        worker, chat, resolver, invalidations = self._build_worker()
        access = AccessContext(
            user_id="42",
            guild_id="1",
            channel_id="10",
            thread_id="11",
            role_ids=("20", "21"),
            is_admin=True,
        )
        capability = self._issue(worker, access=access)

        self.assertEqual(stat.S_IMODE(capability.socket_path.parent.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(capability.socket_path.stat().st_mode), 0o600)

        payload = request_rag_worker_from_env("新歓はいつ？", env=capability.as_env())

        self.assertEqual(payload["answer"], "回答:新歓はいつ？")
        self.assertEqual(payload["route"], "rag")
        self.assertEqual(len(chat.requests), 1)
        request = chat.requests[0]
        self.assertEqual(request.access_context, access)
        self.assertEqual(request.question_author, "alice")
        self.assertEqual(request.history_scope, "guild:1")
        self.assertTrue(request.force_fast_mode)
        self.assertTrue(request.disable_history)
        self.assertEqual(request.routing_history_override, [])
        self.assertEqual(request.generation_history_override, [])
        self.assertEqual(resolver.pinned_ids, ["snapshot-a"])
        self.assertEqual(invalidations, [])

        with self.assertRaises(RagWorkerClientError) as raised:
            request_rag_worker_from_env("再利用", env=capability.as_env())
        self.assertEqual(raised.exception.code, "invalid_capability")
        self.assertEqual(len(chat.requests), 1)

    def test_worker_keeps_heavy_flag_for_prefetch_and_rewritten_queries(self) -> None:
        worker, chat, _, _ = self._build_worker()
        prefetched = self._issue(
            worker,
            force_heavy_mode=True,
            prefetch_query="元の質問",
        )
        request_rag_worker_from_env(
            "",
            env=prefetched.as_env(),
            use_original_query=True,
        )

        rewritten = self._issue(worker, force_heavy_mode=True)
        request_rag_worker_from_env("書き換え質問", env=rewritten.as_env())

        self.assertEqual(len(chat.requests), 2)
        self.assertEqual(
            [request.force_heavy_mode for request in chat.requests],
            [True, True],
        )

    def test_worker_streams_only_when_direct_answer_is_requested_and_enabled(self) -> None:
        worker, chat, _, _ = self._build_worker()
        streamed: list[str] = []
        stream_callback = streamed.append
        capability = self._issue(
            worker,
            direct_answer_enabled=True,
            answer_stream_callback=stream_callback,
        )

        payload = request_rag_worker_from_env(
            "新歓はいつ？",
            env=capability.as_env(),
            direct_answer=True,
        )

        self.assertEqual(payload["answer"], "回答:新歓はいつ？")
        self.assertEqual(streamed, ["回答", "回答:新歓はいつ？"])
        self.assertIs(chat.requests[0].answer_stream_callback, stream_callback)

        non_direct = self._issue(
            worker,
            direct_answer_enabled=True,
            answer_stream_callback=stream_callback,
        )
        request_rag_worker_from_env("通常確認", env=non_direct.as_env())
        self.assertEqual(streamed, ["回答", "回答:新歓はいつ？"])
        self.assertIsNone(chat.requests[1].answer_stream_callback)

    def test_original_query_reuses_rag_started_when_capability_is_issued(self) -> None:
        started = threading.Event()
        release = threading.Event()

        class _BlockingChatUsecase(_FakeChatUsecase):
            def execute(self, request):  # noqa: ANN001, ANN201
                self.requests.append(request)
                started.set()
                self.assert_released(release)
                return Answer(
                    text=f"回答:{request.query}",
                    route="rag",
                    sources=[],
                )

            @staticmethod
            def assert_released(event: threading.Event) -> None:
                if not event.wait(2.0):
                    raise AssertionError("prefetched RAG was not released")

        chat = _BlockingChatUsecase()
        worker, _, _, _ = self._build_worker(chat=chat)
        capability = self._issue(worker, prefetch_query="元の質問")

        self.assertTrue(started.wait(2.0))
        result: dict[str, object] = {}

        def _use_original() -> None:
            result.update(
                request_rag_worker_from_env(
                    "",
                    env=capability.as_env(),
                    use_original_query=True,
                )
            )

        thread = threading.Thread(target=_use_original)
        thread.start()
        release.set()
        thread.join(timeout=2.0)

        self.assertFalse(thread.is_alive())
        self.assertEqual(result["answer"], "回答:元の質問")
        self.assertEqual([request.query for request in chat.requests], ["元の質問"])

    def test_original_query_mode_fails_closed_without_prefetched_rag(self) -> None:
        worker, chat, _, _ = self._build_worker()
        capability = self._issue(worker)

        with self.assertRaises(RagWorkerClientError) as raised:
            request_rag_worker_from_env(
                "",
                env=capability.as_env(),
                use_original_query=True,
            )

        self.assertEqual(raised.exception.code, "original_query_unavailable")
        self.assertEqual(chat.requests, [])

    def test_rewritten_query_cancels_prefetch_before_starting_new_rag(self) -> None:
        prefetch_started = threading.Event()
        prefetch_stopped = threading.Event()

        class _RewriteAwareChatUsecase(_FakeChatUsecase):
            def execute(self, request):  # noqa: ANN001, ANN201
                self.requests.append(request)
                if request.query == "元の質問":
                    prefetch_started.set()
                    request.cancel_token.wait(2.0)
                    try:
                        request.cancel_token.raise_if_cancelled()
                    finally:
                        prefetch_stopped.set()
                    raise AssertionError("prefetch should have been cancelled")
                if not prefetch_stopped.is_set():
                    raise AssertionError("rewritten RAG started before prefetch stopped")
                return Answer(text=f"回答:{request.query}", route="rag", sources=[])

        chat = _RewriteAwareChatUsecase()
        worker, _, _, _ = self._build_worker(chat=chat)
        capability = self._issue(worker, prefetch_query="元の質問")

        self.assertTrue(prefetch_started.wait(2.0))
        payload = request_rag_worker_from_env(
            "履歴で補った質問",
            env=capability.as_env(),
        )

        self.assertTrue(prefetch_stopped.is_set())
        self.assertEqual(payload["answer"], "回答:履歴で補った質問")
        self.assertEqual(
            [request.query for request in chat.requests],
            ["元の質問", "履歴で補った質問"],
        )

    def test_revoke_during_prefetch_cancel_prevents_rewritten_execution(self) -> None:
        prefetch_started = threading.Event()
        cancellation_observed = threading.Event()
        allow_prefetch_stop = threading.Event()

        class _RevocationRaceChatUsecase(_FakeChatUsecase):
            def execute(self, request):  # noqa: ANN001, ANN201
                self.requests.append(request)
                if request.query != "元の質問":
                    raise AssertionError("rewritten RAG must not start after revoke")
                prefetch_started.set()
                request.cancel_token.wait(2.0)
                cancellation_observed.set()
                if not allow_prefetch_stop.wait(2.0):
                    raise AssertionError("prefetch cancellation was not released")
                request.cancel_token.raise_if_cancelled()
                raise AssertionError("cancelled prefetch must not complete")

        chat = _RevocationRaceChatUsecase()
        worker, _, _, _ = self._build_worker(chat=chat)
        capability = self._issue(worker, prefetch_query="元の質問")
        worker_env = capability.as_env()
        self.assertTrue(prefetch_started.wait(2.0))
        outcome: dict[str, object] = {}

        def _request_rewritten() -> None:
            try:
                outcome["payload"] = request_rag_worker_from_env(
                    "履歴で補った質問",
                    env=worker_env,
                )
            except Exception as exc:  # noqa: BLE001
                outcome["error"] = exc

        thread = threading.Thread(target=_request_rewritten)
        thread.start()
        self.assertTrue(cancellation_observed.wait(2.0))

        capability.revoke()
        allow_prefetch_stop.set()
        thread.join(timeout=2.0)

        self.assertFalse(thread.is_alive())
        self.assertNotIn("payload", outcome)
        self.assertIsInstance(outcome.get("error"), RagWorkerClientError)
        error = outcome.get("error")
        if isinstance(error, RagWorkerClientError):
            self.assertEqual(error.code, "cancelled")
        self.assertEqual([request.query for request in chat.requests], ["元の質問"])
        stats = worker.stats_snapshot()
        self.assertEqual(stats["consumed_capabilities"], 0)
        self.assertEqual(stats["active_capability_executions"], 0)
        self.assertEqual(stats["outstanding_capabilities"], 0)
        self.assertEqual(stats["active_executions"], 0)
        self.assertEqual(stats["pending_executions"], 0)

    def test_revoke_before_rewritten_thread_start_releases_admission(self) -> None:
        start_reached = threading.Event()
        allow_start = threading.Event()
        original_start = _SpeculativeRagExecution.start

        def _pause_rewritten_start(execution: _SpeculativeRagExecution) -> None:
            if execution.query == "履歴で補った質問":
                start_reached.set()
                if not allow_start.wait(2.0):
                    raise AssertionError("rewritten execution start was not released")
            original_start(execution)

        worker, chat, _, _ = self._build_worker()
        capability = self._issue(worker)
        worker_env = capability.as_env()
        outcome: dict[str, object] = {}

        def _request_rewritten() -> None:
            try:
                outcome["payload"] = request_rag_worker_from_env(
                    "履歴で補った質問",
                    env=worker_env,
                )
            except Exception as exc:  # noqa: BLE001
                outcome["error"] = exc

        with patch.object(
            _SpeculativeRagExecution,
            "start",
            _pause_rewritten_start,
        ):
            thread = threading.Thread(target=_request_rewritten)
            thread.start()
            self.assertTrue(start_reached.wait(2.0))

            capability.revoke()
            allow_start.set()
            thread.join(timeout=2.0)

        self.assertFalse(thread.is_alive())
        self.assertNotIn("payload", outcome)
        self.assertIsInstance(outcome.get("error"), RagWorkerClientError)
        error = outcome.get("error")
        if isinstance(error, RagWorkerClientError):
            self.assertEqual(error.code, "cancelled")
        self.assertEqual(chat.requests, [])
        stats = worker.stats_snapshot()
        self.assertEqual(stats["consumed_capabilities"], 0)
        self.assertEqual(stats["active_capability_executions"], 0)
        self.assertEqual(stats["outstanding_capabilities"], 0)
        self.assertEqual(stats["active_executions"], 0)
        self.assertEqual(stats["pending_executions"], 0)

    def test_active_admission_does_not_activate_after_stop(self) -> None:
        controller = _ExecutionAdmissionController(
            max_concurrent=1,
            max_pending=0,
            queue_timeout_seconds=1.0,
        )
        ticket = controller.reserve()
        controller.stop()

        with self.assertRaises(RagWorkerClientError) as raised:
            with ticket.activate(CancellationToken()):
                self.fail("stopped admission ticket must not activate")

        self.assertEqual(raised.exception.code, "worker_stopping")
        self.assertEqual(controller.snapshot()["active_executions"], 0)
        self.assertEqual(controller.snapshot()["pending_executions"], 0)

    def test_revoking_unused_capability_cancels_prefetched_rag(self) -> None:
        started = threading.Event()
        stopped = threading.Event()

        class _BlockingChatUsecase(_FakeChatUsecase):
            def execute(self, request):  # noqa: ANN001, ANN201
                self.requests.append(request)
                started.set()
                request.cancel_token.wait(2.0)
                try:
                    request.cancel_token.raise_if_cancelled()
                finally:
                    stopped.set()
                raise AssertionError("prefetch should have been cancelled")

        chat = _BlockingChatUsecase()
        worker, _, _, _ = self._build_worker(chat=chat)
        capability = self._issue(worker, prefetch_query="使われない質問")

        self.assertTrue(started.wait(2.0))
        capability.revoke()

        self.assertTrue(stopped.wait(2.0))
        self.assertEqual(len(chat.requests), 1)

    def test_prefetched_stream_is_hidden_until_direct_answer_adopts_it(self) -> None:
        completed = threading.Event()
        streamed: list[str] = []

        class _StreamingChatUsecase(_FakeChatUsecase):
            def execute(self, request):  # noqa: ANN001, ANN201
                self.requests.append(request)
                request.answer_stream_callback("途中")
                request.answer_stream_callback("先行RAG回答")
                completed.set()
                return Answer(text="先行RAG回答", route="rag", sources=[])

        chat = _StreamingChatUsecase()
        worker, _, _, _ = self._build_worker(chat=chat)
        capability = self._issue(
            worker,
            direct_answer_enabled=True,
            answer_stream_callback=streamed.append,
            prefetch_query="元の質問",
        )

        self.assertTrue(completed.wait(2.0))
        self.assertEqual(streamed, [])
        payload = request_rag_worker_from_env(
            "",
            env=capability.as_env(),
            direct_answer=True,
            use_original_query=True,
        )

        self.assertEqual(payload["answer"], "先行RAG回答")
        self.assertEqual(streamed, ["先行RAG回答"])

    def test_worker_rejects_non_rag_contract_without_consuming_capability(self) -> None:
        worker, chat, _, _ = self._build_worker()
        capability = self._issue(worker)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(2.0)
            client.connect(str(capability.socket_path))
            send_json_message(
                client,
                {
                    "version": 1,
                    "capability": capability.token,
                    "query": "indexを作成して",
                    "method": "index_build",
                },
            )
            try:
                client.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            response = receive_json_message(client, max_bytes=MAX_RESPONSE_BYTES)

        self.assertFalse(response["ok"])
        self.assertEqual(response["error"]["code"], "invalid_request")
        self.assertEqual(chat.requests, [])
        payload = request_rag_worker_from_env("valid query", env=capability.as_env())
        self.assertEqual(payload["answer"], "回答:valid query")

    def test_worker_rejects_wrong_protocol_types_without_consuming_capability(self) -> None:
        worker, chat, _, _ = self._build_worker()
        capability = self._issue(worker)
        invalid_requests = (
            {
                "version": "1",
                "capability": capability.token,
                "query": "query",
            },
            {
                "version": 1,
                "capability": capability.token,
                "query": {"unexpected": "object"},
            },
        )
        for invalid_request in invalid_requests:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(2.0)
                client.connect(str(capability.socket_path))
                send_json_message(client, invalid_request)
                try:
                    client.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                response = receive_json_message(
                    client,
                    max_bytes=MAX_RESPONSE_BYTES,
                )
            self.assertFalse(response["ok"])
            self.assertEqual(response["error"]["code"], "invalid_request")

        self.assertEqual(chat.requests, [])
        payload = request_rag_worker_from_env("valid query", env=capability.as_env())
        self.assertEqual(payload["answer"], "回答:valid query")

    def test_lightweight_cli_process_calls_worker_without_runtime_bootstrap(self) -> None:
        worker, chat, _, _ = self._build_worker()
        capability = self._issue(worker)
        env = dict(os.environ)
        env.update(capability.as_env())
        env["KUMC_OPENCLAW_RAG_QUERY"] = "別プロセスからの質問"
        env["PYTHONPATH"] = str(SRC)

        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "kumc_agent.cli",
                "tool",
                "rag-worker",
                "--query-from-env",
            ],
            check=False,
            capture_output=True,
            env=env,
            text=True,
            timeout=5.0,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["answer"], "回答:別プロセスからの質問")
        self.assertEqual(len(chat.requests), 1)

    def test_cache_is_invalidated_only_when_snapshot_id_changes(self) -> None:
        worker, _, resolver, invalidations = self._build_worker()

        with self.assertLogs(
            "kumc_agent.infra.openclaw.rag_worker",
            level="INFO",
        ) as captured:
            first = self._issue(worker)
            request_rag_worker_from_env("query-a1", env=first.as_env())
            second = self._issue(worker)
            request_rag_worker_from_env("query-a2", env=second.as_env())
            self.assertEqual(invalidations, [])

            resolver.current = _snapshot("snapshot-b")
            third = self._issue(worker)
            request_rag_worker_from_env("query-b1", env=third.as_env())
            fourth = self._issue(worker)
            request_rag_worker_from_env("query-b2", env=fourth.as_env())

        self.assertEqual(invalidations, ["invalidated"])
        self.assertEqual(
            resolver.pinned_ids,
            ["snapshot-a", "snapshot-a", "snapshot-b", "snapshot-b"],
        )
        log_text = "\n".join(captured.output)
        self.assertIn("cache_state=cold", log_text)
        self.assertIn("cache_state=warm", log_text)
        self.assertIn("cache_state=snapshot_switch", log_text)

    def test_worker_can_restart_and_rejects_pre_restart_capability(self) -> None:
        worker, chat, _, _ = self._build_worker()
        old_capability = self._issue(worker)
        old_socket = old_capability.socket_path

        worker.stop()

        with self.assertRaises(RagWorkerClientError):
            request_rag_worker_from_env("stale", env=old_capability.as_env())
        new_capability = self._issue(worker)
        self.assertNotEqual(new_capability.socket_path, old_socket)
        payload = request_rag_worker_from_env("after restart", env=new_capability.as_env())
        self.assertEqual(payload["answer"], "回答:after restart")
        self.assertEqual(len(chat.requests), 1)

    def test_restart_still_invalidates_cache_when_snapshot_changed(self) -> None:
        worker, _, resolver, invalidations = self._build_worker()
        first = self._issue(worker)
        request_rag_worker_from_env("before restart", env=first.as_env())

        worker.stop()
        resolver.current = _snapshot("snapshot-b")
        second = self._issue(worker)
        request_rag_worker_from_env("after restart", env=second.as_env())

        self.assertEqual(invalidations, ["invalidated"])

    def test_capability_issue_cannot_publish_a_grant_after_stop_race(self) -> None:
        resolving = threading.Event()
        release_resolve = threading.Event()

        class _BlockingSnapshotResolver(_SnapshotResolver):
            def resolve(self) -> IndexSnapshot:
                resolving.set()
                if not release_resolve.wait(2.0):
                    raise AssertionError("snapshot resolution was not released")
                return self.current

        worker, _, _, _ = self._build_worker(
            resolver=_BlockingSnapshotResolver(_snapshot("snapshot-a")),
        )
        outcome: dict[str, object] = {}

        def _issue_during_stop() -> None:
            try:
                outcome["capability"] = self._issue(worker)
            except Exception as exc:  # noqa: BLE001
                outcome["error"] = exc

        thread = threading.Thread(target=_issue_during_stop)
        thread.start()
        self.assertTrue(resolving.wait(2.0))
        worker.stop()
        release_resolve.set()
        thread.join(timeout=2.0)

        self.assertFalse(thread.is_alive())
        self.assertNotIn("capability", outcome)
        self.assertIsInstance(outcome.get("error"), RagWorkerClientError)
        error = outcome.get("error")
        if isinstance(error, RagWorkerClientError):
            self.assertEqual(error.code, "worker_stopping")
        self.assertEqual(worker.stats_snapshot()["outstanding_capabilities"], 0)

    def test_stop_cancels_active_and_pending_work_without_thread_leaks(self) -> None:
        started = threading.Event()

        class _CancellationAwareChatUsecase(_FakeChatUsecase):
            def execute(self, request):  # noqa: ANN001, ANN201
                self.requests.append(request)
                started.set()
                while not request.cancel_token.wait(0.05):
                    pass
                request.cancel_token.raise_if_cancelled()
                raise AssertionError("cancelled worker execution must not complete")

        worker, _, _, _ = self._build_worker(
            chat=_CancellationAwareChatUsecase(),
            max_concurrent_executions=1,
            max_pending_executions=2,
            queue_timeout_seconds=5.0,
            shutdown_timeout_seconds=1.0,
        )
        capabilities = [
            self._issue(worker, prefetch_query=f"query-{index}")
            for index in range(3)
        ]
        self.assertTrue(started.wait(2.0))

        worker.stop()

        stats = worker.stats_snapshot()
        self.assertEqual(stats["state"], "stopped")
        self.assertEqual(stats["active_handlers"], 0)
        self.assertEqual(stats["active_executions"], 0)
        self.assertEqual(stats["pending_executions"], 0)
        self.assertEqual(stats["outstanding_capabilities"], 0)
        self.assertFalse(
            any(
                thread.is_alive() and thread.name.startswith("kumc-rag-")
                for thread in threading.enumerate()
            )
        )
        for capability in capabilities:
            capability.revoke()

    def test_stop_is_bounded_when_execution_ignores_cancellation(self) -> None:
        started = threading.Event()
        release = threading.Event()

        class _UncooperativeChatUsecase(_FakeChatUsecase):
            def execute(self, request):  # noqa: ANN001, ANN201
                self.requests.append(request)
                started.set()
                release.wait(5.0)
                return Answer(text="late", route="rag", sources=[])

        worker, _, _, _ = self._build_worker(
            chat=_UncooperativeChatUsecase(),
            shutdown_timeout_seconds=0.05,
        )
        self.addCleanup(release.set)
        self.addCleanup(worker.stop)
        capability = self._issue(worker, prefetch_query="blocking")
        self.assertTrue(started.wait(2.0))

        started_at = time.monotonic()
        worker.stop()
        elapsed = time.monotonic() - started_at

        self.assertLess(elapsed, 0.75)
        self.assertEqual(worker.stats_snapshot()["state"], "stopped")
        with self.assertRaises(RagWorkerClientError) as stopping:
            worker.start()
        self.assertEqual(stopping.exception.code, "worker_stopping")

        release.set()
        deadline = time.monotonic() + 2.0
        while True:
            try:
                worker.start()
                break
            except RagWorkerClientError as exc:
                self.assertEqual(exc.code, "worker_stopping")
                if time.monotonic() >= deadline:
                    self.fail("worker did not release the lingering execution")
                threading.Event().wait(0.01)
        self.assertTrue(worker.is_running)
        capability.revoke()

    def test_expired_capability_fails_before_rag_execution(self) -> None:
        now = [100.0]
        worker, chat, _, _ = self._build_worker(clock=lambda: now[0])
        capability = self._issue(worker)
        now[0] = 111.0

        with self.assertRaises(RagWorkerClientError) as raised:
            request_rag_worker_from_env("expired", env=capability.as_env())

        self.assertEqual(raised.exception.code, "invalid_capability")
        self.assertEqual(chat.requests, [])

    def test_parent_cancellation_reaches_active_worker_request(self) -> None:
        started = threading.Event()

        class _BlockingChatUsecase(_FakeChatUsecase):
            def execute(self, request):  # noqa: ANN001, ANN201
                self.requests.append(request)
                started.set()
                request.cancel_token.wait(5.0)
                request.cancel_token.raise_if_cancelled()
                raise AssertionError("worker request should have been cancelled")

        parent_cancel = CancellationToken()
        chat = _BlockingChatUsecase()
        worker, _, _, _ = self._build_worker(chat=chat)
        capability = self._issue(worker, cancel_token=parent_cancel)
        result: dict[str, object] = {}

        def _call_worker() -> None:
            try:
                request_rag_worker_from_env("cancel me", env=capability.as_env())
            except RagWorkerClientError as exc:
                result["error"] = exc

        thread = threading.Thread(target=_call_worker)
        thread.start()
        self.assertTrue(started.wait(2.0))
        parent_cancel.cancel()
        thread.join(timeout=2.0)

        self.assertFalse(thread.is_alive())
        self.assertIsInstance(result.get("error"), RagWorkerClientError)
        error = result.get("error")
        if isinstance(error, RagWorkerClientError):
            self.assertEqual(error.code, "cancelled")

    def test_capability_revoke_is_idempotent_and_blocks_future_export(self) -> None:
        worker, _, _, _ = self._build_worker()
        capability = self._issue(worker)

        capability.revoke()
        capability.revoke()

        with self.assertRaises(RagWorkerClientError) as raised:
            capability.as_env()
        self.assertEqual(raised.exception.code, "invalid_capability")
        stats = worker.stats_snapshot()
        self.assertEqual(stats["capabilities_revoked_total"], 1)
        self.assertEqual(stats["outstanding_capabilities"], 0)

    def test_global_admission_bounds_active_and_pending_prefetch(self) -> None:
        first_started = threading.Event()
        first_release = threading.Event()
        second_started = threading.Event()

        class _AdmissionChatUsecase(_FakeChatUsecase):
            def execute(self, request):  # noqa: ANN001, ANN201
                self.requests.append(request)
                if request.query == "first":
                    first_started.set()
                    while not first_release.wait(0.05):
                        request.cancel_token.raise_if_cancelled()
                elif request.query == "second":
                    second_started.set()
                return Answer(text=f"回答:{request.query}", route="rag", sources=[])

        chat = _AdmissionChatUsecase()
        worker, _, _, _ = self._build_worker(
            chat=chat,
            max_concurrent_executions=1,
            max_pending_executions=1,
            queue_timeout_seconds=5.0,
        )
        first = self._issue(worker, prefetch_query="first")
        self.assertTrue(first_started.wait(2.0))
        second = self._issue(worker, prefetch_query="second")

        with self.assertRaises(RagWorkerClientError) as raised:
            self._issue(worker, prefetch_query="third")

        self.assertEqual(raised.exception.code, "worker_overloaded")
        stats = worker.stats_snapshot()
        self.assertEqual(stats["active_executions"], 1)
        self.assertEqual(stats["pending_executions"], 1)
        self.assertEqual(stats["overloaded_total"], 1)
        self.assertFalse(second_started.is_set())

        first_release.set()
        self.assertTrue(second_started.wait(2.0))
        first.revoke()
        second.revoke()

    def test_pending_execution_reports_worker_overloaded_after_queue_timeout(self) -> None:
        first_started = threading.Event()
        first_release = threading.Event()

        class _BlockingChatUsecase(_FakeChatUsecase):
            def execute(self, request):  # noqa: ANN001, ANN201
                self.requests.append(request)
                if request.query == "first":
                    first_started.set()
                    while not first_release.wait(0.05):
                        request.cancel_token.raise_if_cancelled()
                return Answer(text=f"回答:{request.query}", route="rag", sources=[])

        worker, _, _, _ = self._build_worker(
            chat=_BlockingChatUsecase(),
            max_concurrent_executions=1,
            max_pending_executions=1,
            queue_timeout_seconds=0.05,
        )
        first = self._issue(worker, prefetch_query="first")
        self.assertTrue(first_started.wait(2.0))
        second = self._issue(worker, prefetch_query="second")
        deadline = time.monotonic() + 2.0
        while (
            worker.stats_snapshot()["queue_timeout_total"] == 0
            and time.monotonic() < deadline
        ):
            threading.Event().wait(0.01)

        with self.assertRaises(RagWorkerClientError) as raised:
            request_rag_worker_from_env(
                "",
                env=second.as_env(),
                use_original_query=True,
            )

        self.assertEqual(raised.exception.code, "worker_overloaded")
        first_release.set()
        first.revoke()

    def test_snapshot_switch_waits_for_previous_snapshot_execution(self) -> None:
        first_started = threading.Event()
        first_release = threading.Event()
        second_started = threading.Event()

        class _SnapshotChatUsecase(_FakeChatUsecase):
            def execute(self, request):  # noqa: ANN001, ANN201
                self.requests.append(request)
                if request.query == "snapshot-a-query":
                    first_started.set()
                    while not first_release.wait(0.05):
                        request.cancel_token.raise_if_cancelled()
                else:
                    second_started.set()
                return Answer(text=f"回答:{request.query}", route="rag", sources=[])

        resolver = _SnapshotResolver(_snapshot("snapshot-a"))
        invalidations: list[str] = []
        worker, _, _, _ = self._build_worker(
            chat=_SnapshotChatUsecase(),
            resolver=resolver,
            invalidations=invalidations,
            max_concurrent_executions=2,
            max_pending_executions=0,
            queue_timeout_seconds=1.0,
        )
        first = self._issue(worker, prefetch_query="snapshot-a-query")
        self.assertTrue(first_started.wait(2.0))
        resolver.current = _snapshot("snapshot-b")
        second = self._issue(worker, prefetch_query="snapshot-b-query")

        self.assertFalse(second_started.wait(0.1))
        first_release.set()
        self.assertTrue(second_started.wait(2.0))
        self.assertEqual(invalidations, ["invalidated"])
        first.revoke()
        second.revoke()

    def test_connection_handler_limit_rejects_excess_connections(self) -> None:
        worker, _, _, _ = self._build_worker(max_connection_handlers=1)
        capability = self._issue(worker)
        first = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.addCleanup(first.close)
        first.settimeout(2.0)
        first.connect(str(capability.socket_path))
        deadline = time.monotonic() + 2.0
        while (
            worker.stats_snapshot()["active_handlers"] < 1
            and time.monotonic() < deadline
        ):
            threading.Event().wait(0.01)

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as second:
            second.settimeout(2.0)
            second.connect(str(capability.socket_path))
            response = receive_json_message(second, max_bytes=MAX_RESPONSE_BYTES)

        self.assertFalse(response["ok"])
        self.assertEqual(response["error"]["code"], "worker_overloaded")
        self.assertEqual(worker.stats_snapshot()["handler_overloaded_total"], 1)
        first.close()
        capability.revoke()

    def test_stop_after_accept_prevents_late_handler_registration(self) -> None:
        acquire_reached = threading.Event()
        allow_acquire = threading.Event()
        real_bounded_semaphore = threading.BoundedSemaphore

        class _PausingBoundedSemaphore:
            def __init__(self, value: int) -> None:
                self._inner = real_bounded_semaphore(value)

            def acquire(self, blocking: bool = True) -> bool:
                acquire_reached.set()
                if not allow_acquire.wait(2.0):
                    raise AssertionError("handler admission was not released")
                return self._inner.acquire(blocking=blocking)

            def release(self) -> None:
                self._inner.release()

        worker, _, _, _ = self._build_worker(shutdown_timeout_seconds=1.0)
        with patch(
            "kumc_agent.infra.openclaw.rag_worker.threading.BoundedSemaphore",
            _PausingBoundedSemaphore,
        ):
            capability = self._issue(worker)
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.addCleanup(client.close)
            client.settimeout(2.0)
            client.connect(str(capability.socket_path))
            self.assertTrue(acquire_reached.wait(2.0))

            stop_thread = threading.Thread(target=worker.stop)
            stop_thread.start()
            deadline = time.monotonic() + 2.0
            while (
                worker.stats_snapshot()["state"] != "stopping"
                and time.monotonic() < deadline
            ):
                threading.Event().wait(0.01)
            self.assertEqual(worker.stats_snapshot()["state"], "stopping")

            allow_acquire.set()
            stop_thread.join(timeout=2.0)

        self.assertFalse(stop_thread.is_alive())
        stats = worker.stats_snapshot()
        self.assertEqual(stats["state"], "stopped")
        self.assertEqual(stats["active_handlers"], 0)
        self.assertEqual(stats["active_capability_executions"], 0)
        capability.revoke()

    def test_worker_logs_memory_delta_and_oom_event_delta_per_execution(self) -> None:
        worker, _, _, _ = self._build_worker()
        capability = self._issue(worker)
        before = MemorySnapshot(
            captured_at_seconds=1.0,
            source=CGROUP_V2_SOURCE,
            source_path="/sys/fs/cgroup/test",
            current_bytes=100,
            peak_bytes=200,
            events=(("oom", 2), ("oom_kill", 3)),
        )
        after = MemorySnapshot(
            captured_at_seconds=2.0,
            source=CGROUP_V2_SOURCE,
            source_path="/sys/fs/cgroup/test",
            current_bytes=150,
            peak_bytes=260,
            events=(("oom", 3), ("oom_kill", 4)),
        )

        with (
            patch(
                "kumc_agent.infra.openclaw.rag_worker.capture_memory_snapshot",
                side_effect=[before, after],
            ),
            self.assertLogs(
                "kumc_agent.infra.openclaw.rag_worker",
                level="INFO",
            ) as captured,
        ):
            request_rag_worker_from_env("memory query", env=capability.as_env())

        log_text = "\n".join(captured.output)
        self.assertIn("current_delta=50", log_text)
        self.assertIn("peak_delta=60", log_text)
        self.assertIn("oom_delta=1", log_text)
        self.assertIn("oom_kill_delta=1", log_text)

    def test_protocol_distinguishes_invalid_timeout_and_connect_failure(self) -> None:
        with self.assertRaises(RagWorkerClientError) as missing_timeout:
            request_rag_worker_from_env(
                "query",
                env={
                    RAG_WORKER_SOCKET_ENV: "/does/not/matter",
                    RAG_WORKER_CAPABILITY_ENV: "opaque",
                },
            )
        self.assertEqual(
            missing_timeout.exception.code,
            "worker_environment_incomplete",
        )

        with self.assertRaises(RagWorkerClientError) as invalid_timeout:
            request_rag_worker_from_env(
                "query",
                env={
                    RAG_WORKER_SOCKET_ENV: "/does/not/matter",
                    RAG_WORKER_CAPABILITY_ENV: "opaque",
                    RAG_WORKER_TIMEOUT_ENV: "nan",
                },
            )
        self.assertEqual(
            invalid_timeout.exception.code,
            "worker_environment_invalid",
        )

        with tempfile.TemporaryDirectory(prefix=SOCKET_DIRECTORY_PREFIX) as tmp:
            directory = Path(tmp)
            directory.chmod(0o700)
            socket_path = directory / SOCKET_FILE_NAME
            endpoint = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            endpoint.bind(str(socket_path))
            socket_path.chmod(0o600)
            endpoint.close()
            try:
                with self.assertRaises(RagWorkerClientError) as connect_failed:
                    request_rag_worker_from_env(
                        "query",
                        env={
                            RAG_WORKER_SOCKET_ENV: str(socket_path),
                            RAG_WORKER_CAPABILITY_ENV: "opaque",
                            RAG_WORKER_TIMEOUT_ENV: "1",
                        },
                    )
                self.assertEqual(
                    connect_failed.exception.code,
                    "worker_connect_failed",
                )
            finally:
                socket_path.unlink(missing_ok=True)

    def test_resolver_can_pin_a_broker_resolved_snapshot(self) -> None:
        resolver = IndexSnapshotResolver(index_root=ROOT / "data" / "index")
        snapshot = resolver.legacy_snapshot()

        with resolver.pinned_snapshot(snapshot):
            self.assertIs(resolver.pin(), snapshot)


if __name__ == "__main__":
    unittest.main()
