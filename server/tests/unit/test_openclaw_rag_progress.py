from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import kumc_agent.cli as cli
from kumc_agent.domain.models.answer import Answer
from kumc_agent.infra.openclaw.client import (
    OpenClawClient,
    _OpenClawRagProgressMonitor,
)
from kumc_agent.infra.openclaw.progress import (
    RAG_DIRECT_ANSWER_ENABLED_ENV,
    RAG_DIRECT_ANSWER_ENV,
    RAG_PROGRESS_PATH_ENV,
    emit_rag_progress,
    rag_direct_answer_requested,
)


class _FakeChatAnswer:
    def __init__(
        self,
        *,
        monitor: _OpenClawRagProgressMonitor,
        progress: list[str],
    ) -> None:
        self._monitor = monitor
        self._progress = progress
        self.progress_during_execution: list[str] = []

    def execute(self, request):  # noqa: ANN001
        del request
        self._monitor.poll()
        self.progress_during_execution = list(self._progress)
        return Answer(text="RAG回答", route="rag", sources=[], metadata={})


class OpenClawRagProgressTests(unittest.TestCase):
    def _client(self, *, direct_answer: bool = False) -> OpenClawClient:
        config_dir = ROOT / "configs" / "openclaw"
        try:
            (config_dir / "openclaw.json").lstat()
        except FileNotFoundError:
            # Only inject the synthetic policy into this test client. Keep the
            # runtime's fail-closed policy and normal discovery path unchanged.
            temp = tempfile.TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            config_dir = Path(temp.name)
            fixture = ROOT / "tests" / "fixtures" / "openclaw" / "openclaw.contract.json"
            (config_dir / "openclaw.json").write_bytes(fixture.read_bytes())
        return OpenClawClient(
            enabled=True,
            agent="main",
            config_dir=config_dir,
            rag_direct_answer_enabled=direct_answer,
        )

    def test_direct_answer_request_requires_parent_enable_flag(self) -> None:
        self.assertFalse(
            rag_direct_answer_requested({RAG_DIRECT_ANSWER_ENV: "true"})
        )
        self.assertTrue(
            rag_direct_answer_requested(
                {
                    RAG_DIRECT_ANSWER_ENV: "true",
                    RAG_DIRECT_ANSWER_ENABLED_ENV: "1",
                }
            )
        )

    def test_monitored_subprocess_inherits_progress_path(self) -> None:
        progress: list[str] = []
        monitor = _OpenClawRagProgressMonitor(progress.append)
        self.addCleanup(monitor.close)
        client = self._client()
        script = (
            "from kumc_agent.infra.openclaw.progress import emit_rag_progress; "
            "emit_rag_progress('rag_started'); "
            "emit_rag_progress('rag_completed'); "
            "print('done')"
        )

        completed, failure = client._run_command(  # noqa: SLF001
            [sys.executable, "-c", script],
            progress_monitor=monitor,
        )

        self.assertIsNone(failure)
        self.assertIsNotNone(completed)
        self.assertEqual(completed.stdout.strip(), "done")
        self.assertEqual(progress, ["rag", "rag_result_check"])

    def test_direct_rag_answer_streams_and_skips_result_check(self) -> None:
        progress: list[str] = []
        streamed: list[str] = []
        monitor = _OpenClawRagProgressMonitor(
            progress.append,
            answer_callback=streamed.append,
            direct_answer_enabled=True,
        )
        self.addCleanup(monitor.close)
        self.assertIsNotNone(monitor.path)

        with patch.dict(
            os.environ,
            {RAG_PROGRESS_PATH_ENV: str(monitor.path)},
            clear=False,
        ):
            emit_rag_progress("rag_started")
            emit_rag_progress("rag_answer_delta", text="RAG")
            emit_rag_progress("rag_answer_delta", text="回答")
            emit_rag_progress(
                "rag_completed",
                direct_answer=True,
                payload={
                    "answer": "RAG回答",
                    "route": "rag",
                    "sources": [],
                    "metadata": {},
                },
            )

        monitor.poll()

        self.assertEqual(progress, ["rag"])
        self.assertEqual(streamed, ["RAG", "RAG回答"])
        self.assertEqual(
            monitor.direct_answer_payload,
            {
                "answer": "RAG回答",
                "route": "rag",
                "sources": [],
                "metadata": {},
            },
        )

    def test_direct_event_is_ignored_when_setting_is_disabled(self) -> None:
        progress: list[str] = []
        streamed: list[str] = []
        monitor = _OpenClawRagProgressMonitor(
            progress.append,
            answer_callback=streamed.append,
            direct_answer_enabled=False,
        )
        self.addCleanup(monitor.close)
        self.assertIsNotNone(monitor.path)

        with patch.dict(
            os.environ,
            {RAG_PROGRESS_PATH_ENV: str(monitor.path)},
            clear=False,
        ):
            emit_rag_progress("rag_answer_delta", text="無視される回答")
            emit_rag_progress(
                "rag_completed",
                direct_answer=True,
                payload={"answer": "無視される回答", "sources": []},
            )

        monitor.poll()

        self.assertEqual(progress, ["rag_result_check"])
        self.assertEqual(streamed, [])
        self.assertIsNone(monitor.direct_answer_payload)

    def test_direct_rag_completion_terminates_openclaw_process(self) -> None:
        progress: list[str] = []
        streamed: list[str] = []
        monitor = _OpenClawRagProgressMonitor(
            progress.append,
            answer_callback=streamed.append,
            direct_answer_enabled=True,
        )
        self.addCleanup(monitor.close)
        client = self._client(direct_answer=True)
        script = (
            "import time; "
            "from kumc_agent.infra.openclaw.progress import emit_rag_progress; "
            "emit_rag_progress('rag_started'); "
            "emit_rag_progress('rag_answer_delta', text='逐'); "
            "emit_rag_progress('rag_completed', direct_answer=True, "
            "payload={'answer':'逐次RAG回答','route':'rag','sources':[],"
            "'fast_mode':False,'metadata':{}}); "
            "time.sleep(30)"
        )

        started_at = time.monotonic()
        completed, failure = client._run_command(  # noqa: SLF001
            [sys.executable, "-c", script],
            progress_monitor=monitor,
        )

        self.assertIsNone(failure)
        self.assertIsNotNone(completed)
        assert completed is not None
        self.assertLess(time.monotonic() - started_at, 3.0)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["text"], "逐次RAG回答")
        self.assertEqual(payload["route"], "rag")
        self.assertTrue(payload["direct_rag_answer"])
        self.assertEqual(progress, ["rag"])
        self.assertEqual(streamed, ["逐", "逐次RAG回答"])

    def test_cli_reports_start_before_rag_and_completion_after_answer(self) -> None:
        progress: list[str] = []
        monitor = _OpenClawRagProgressMonitor(progress.append)
        self.addCleanup(monitor.close)
        self.assertIsNotNone(monitor.path)
        fake_chat_answer = _FakeChatAnswer(monitor=monitor, progress=progress)
        context = SimpleNamespace(
            config=SimpleNamespace(
                base_dir=ROOT,
                app=SimpleNamespace(log_level="INFO"),
                security=SimpleNamespace(maintenance_command_author_ids=[]),
            ),
            chat_answer=fake_chat_answer,
        )

        with (
            patch.object(sys, "argv", ["kumc-agent", "tool", "rag", "--query", "質問"]),
            patch.object(cli, "build_runtime_context", return_value=context),
            patch.object(cli, "configure_logging"),
            patch.dict(
                os.environ,
                {RAG_PROGRESS_PATH_ENV: str(monitor.path)},
                clear=False,
            ),
            redirect_stdout(io.StringIO()) as stdout,
        ):
            cli.main()

        monitor.poll()
        self.assertEqual(fake_chat_answer.progress_during_execution, ["rag"])
        self.assertEqual(progress, ["rag", "rag_result_check"])
        self.assertEqual(json.loads(stdout.getvalue())["answer"], "RAG回答")

    def test_legacy_cli_streams_direct_rag_answer(self) -> None:
        class _StreamingChatAnswer:
            def execute(self, request):  # noqa: ANN001
                self.assert_callback(request.answer_stream_callback)
                request.answer_stream_callback("逐")
                request.answer_stream_callback("逐次RAG回答")
                return Answer(
                    text="逐次RAG回答",
                    route="rag",
                    sources=[],
                    metadata={},
                )

            @staticmethod
            def assert_callback(callback):  # noqa: ANN001
                if callback is None:
                    raise AssertionError("answer stream callback is required")

        progress: list[str] = []
        streamed: list[str] = []
        monitor = _OpenClawRagProgressMonitor(
            progress.append,
            answer_callback=streamed.append,
            direct_answer_enabled=True,
        )
        self.addCleanup(monitor.close)
        self.assertIsNotNone(monitor.path)
        context = SimpleNamespace(
            config=SimpleNamespace(
                base_dir=ROOT,
                app=SimpleNamespace(log_level="INFO"),
                security=SimpleNamespace(maintenance_command_author_ids=[]),
            ),
            chat_answer=_StreamingChatAnswer(),
        )

        with (
            patch.object(
                sys,
                "argv",
                ["kumc-agent", "tool", "rag", "--query-from-env"],
            ),
            patch.object(cli, "build_runtime_context", return_value=context),
            patch.object(cli, "configure_logging"),
            patch.object(cli, "_DIRECT_ANSWER_HANDOFF_GRACE_SECONDS", 0.0),
            patch.dict(
                os.environ,
                {
                    "KUMC_OPENCLAW_RAG_QUERY": "質問",
                    RAG_PROGRESS_PATH_ENV: str(monitor.path),
                    RAG_DIRECT_ANSWER_ENABLED_ENV: "1",
                    RAG_DIRECT_ANSWER_ENV: "true",
                },
                clear=True,
            ),
            redirect_stdout(io.StringIO()) as stdout,
        ):
            cli.main()

        monitor.poll()
        self.assertEqual(json.loads(stdout.getvalue())["answer"], "逐次RAG回答")
        self.assertEqual(progress, ["rag"])
        self.assertEqual(streamed, ["逐", "逐次RAG回答"])
        self.assertEqual(
            monitor.direct_answer_payload.get("answer")
            if monitor.direct_answer_payload is not None
            else None,
            "逐次RAG回答",
        )

    def test_openclaw_turn_forwards_tool_progress_to_callback(self) -> None:
        progress: list[str] = []
        client = self._client()

        def _run_command(cmd, **kwargs):  # noqa: ANN001
            monitor = kwargs["progress_monitor"]
            self.assertIsNotNone(monitor.path)
            message = cmd[cmd.index("--message") + 1]
            payload = json.loads(message)
            self.assertEqual(
                payload["user_context"]["rag_progress_path"],
                str(monitor.path),
            )
            with patch.dict(
                os.environ,
                {RAG_PROGRESS_PATH_ENV: str(monitor.path)},
                clear=False,
            ):
                emit_rag_progress("rag_started")
                emit_rag_progress("rag_completed")
            monitor.poll()
            return (
                subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout=json.dumps(
                        {"status": "ok", "text": "OpenClaw回答", "sources": []}
                    ),
                    stderr="",
                ),
                None,
            )

        with patch.object(client, "_run_command", side_effect=_run_command):
            response = client.run_turn(
                query="質問",
                session_id="guild:1",
                progress_callback=progress.append,
            )

        self.assertTrue(response.ok)
        self.assertEqual(progress, ["rag", "rag_result_check"])

    def test_openclaw_message_exposes_direct_answer_setting(self) -> None:
        client = self._client(direct_answer=True)

        def _run_command(cmd, **kwargs):  # noqa: ANN001
            monitor = kwargs["progress_monitor"]
            message = json.loads(cmd[cmd.index("--message") + 1])
            self.assertTrue(
                message["user_context"]["rag_direct_answer_enabled"]
            )
            self.assertEqual(
                message["user_context"]["rag_progress_path"],
                str(monitor.path),
            )
            return (
                subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout=json.dumps(
                        {"status": "ok", "text": "OpenClaw回答", "sources": []}
                    ),
                    stderr="",
                ),
                None,
            )

        with patch.object(client, "_run_command", side_effect=_run_command):
            response = client.run_turn(query="質問", session_id="guild:1")

        self.assertTrue(response.ok)


if __name__ == "__main__":
    unittest.main()
