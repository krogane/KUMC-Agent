from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.domain.models.source import Source
from kumc_agent.features.indexing.paths import IndexSnapshot
from kumc_agent.infra.openclaw.rag_worker import OpenClawRagWorker


OPENCLAW_VERSION = "2026.7.1-2"
QUESTION = "KUMCの例会について教えて"
BROKER_ANSWER = "KUMCの例会は毎週土曜日に開催されます。"
SOURCE_URI = "https://kumc.example.test/meetings"
MODEL_ID = "kumc-e2e-model"
PROVIDER_ID = "kumc-e2e"
TOOL_NAME = "kumc_rag_query"


def _snapshot(snapshot_id: str) -> IndexSnapshot:
    release = ROOT / "data" / "index" / "releases" / snapshot_id
    return IndexSnapshot(
        snapshot_id=snapshot_id,
        release_dir=release,
        index_dir=release / "index",
        chunks_dir=release / "chunks",
        chunks_path=release / "chunks" / "chunks.jsonl",
        documents_path=release / "documents.jsonl",
        manifest_path=release / "manifest.json",
        manifest_sha256=f"sha-{snapshot_id}",
    )


class _SnapshotResolver:
    def __init__(self) -> None:
        self.snapshot = _snapshot("openclaw-e2e-snapshot")
        self.pinned_ids: list[str] = []

    def resolve(self) -> IndexSnapshot:
        return self.snapshot

    @contextmanager
    def pinned_snapshot(self, snapshot: IndexSnapshot):  # noqa: ANN201
        self.pinned_ids.append(snapshot.snapshot_id)
        yield snapshot


class _BrokerChatUsecase:
    def __init__(self) -> None:
        self.requests: list[Any] = []
        self._lock = threading.Lock()

    def execute(self, request):  # noqa: ANN001, ANN201
        with self._lock:
            self.requests.append(request)
        return Answer(
            text=BROKER_ANSWER,
            route="rag",
            sources=[
                Source(
                    id="broker-source",
                    label="KUMC例会情報",
                    uri=SOURCE_URI,
                )
            ],
            metadata={"fast_mode": request.force_fast_mode},
        )


class _FakeOpenAIModel:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _ModelHandler)
        self._server.daemon_threads = True
        self._server.fake_model = self  # type: ignore[attr-defined]
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="openclaw-e2e-model",
            daemon=True,
        )

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)

    def record(
        self,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> int:
        with self._lock:
            self.requests.append(payload)
            self.headers.append(headers)
            return len(self.requests)


class _ModelHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802
        if self.path != "/v1/models":
            self.send_error(404)
            return
        self._write_json(
            {
                "object": "list",
                "data": [{"id": MODEL_ID, "object": "model"}],
            }
        )

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        raw_length = self.headers.get("Content-Length", "0")
        payload = json.loads(self.rfile.read(int(raw_length)).decode("utf-8"))
        model: _FakeOpenAIModel = self.server.fake_model  # type: ignore[attr-defined]
        request_number = model.record(
            payload,
            {key.lower(): value for key, value in self.headers.items()},
        )

        if request_number == 1:
            self._write_completion(
                payload,
                content=None,
                tool_call={
                    "id": "call-kumc-rag-once",
                    "type": "function",
                    "function": {
                        "name": TOOL_NAME,
                        "arguments": json.dumps(
                            {"mode": "original"},
                            separators=(",", ":"),
                        ),
                    },
                },
            )
            return
        if request_number == 2:
            self._write_completion(
                payload,
                content=json.dumps(
                    {
                        "answer": BROKER_ANSWER,
                        "sources": [SOURCE_URI],
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                tool_call=None,
            )
            return
        self._write_json(
            {"error": {"message": "unexpected extra model request"}},
            status=500,
        )

    def log_message(self, _format: str, *_args: object) -> None:
        return

    def _write_completion(
        self,
        request: dict[str, Any],
        *,
        content: str | None,
        tool_call: dict[str, Any] | None,
    ) -> None:
        if request.get("stream") is True:
            self._write_stream(content=content, tool_call=tool_call)
            return
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_call is not None:
            message["tool_calls"] = [tool_call]
        self._write_json(
            {
                "id": "chatcmpl-kumc-e2e",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": MODEL_ID,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": (
                            "tool_calls" if tool_call is not None else "stop"
                        ),
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
        )

    def _write_stream(
        self,
        *,
        content: str | None,
        tool_call: dict[str, Any] | None,
    ) -> None:
        delta: dict[str, Any] = {"role": "assistant"}
        if tool_call is not None:
            delta["tool_calls"] = [{"index": 0, **tool_call}]
        else:
            delta["content"] = content
        finish_reason = "tool_calls" if tool_call is not None else "stop"
        events = [
            {
                "id": "chatcmpl-kumc-e2e",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": MODEL_ID,
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": None}
                ],
            },
            {
                "id": "chatcmpl-kumc-e2e",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": MODEL_ID,
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": finish_reason}
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        ]
        encoded = b"".join(
            f"data: {json.dumps(event, separators=(',', ':'))}\n\n".encode()
            for event in events
        ) + b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _write_json(self, payload: dict[str, Any], *, status: int = 200) -> None:
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def _openclaw_command() -> list[str]:
    cli = ROOT / "openclaw-plugins" / "kumc-rag" / "node_modules" / "openclaw" / "openclaw.mjs"
    if not cli.is_file():
        raise unittest.SkipTest("OpenClaw plugin-local CLI is not installed")

    candidates = [
        os.getenv("OPENCLAW_E2E_NODE", "").strip(),
        shutil.which("node") or "",
    ]
    failures: list[str] = []
    for raw_candidate in candidates:
        if not raw_candidate:
            continue
        candidate = Path(raw_candidate).expanduser()
        if not candidate.is_file():
            failures.append(f"{candidate}: missing")
            continue
        probe = subprocess.run(
            [str(candidate), str(cli), "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if probe.returncode == 0 and OPENCLAW_VERSION in probe.stdout:
            return [str(candidate), str(cli)]
        detail = (probe.stderr or probe.stdout).strip().splitlines()
        failures.append(f"{candidate}: {detail[0] if detail else 'probe failed'}")
    raise unittest.SkipTest(
        "OpenClaw 2026.7.1-2 requires a compatible Node runtime; "
        + "; ".join(failures)
    )


def _write_openclaw_config(
    path: Path,
    *,
    workspace: Path,
    model_base_url: str,
) -> None:
    payload = {
        "agents": {
            "defaults": {
                "workspace": str(workspace),
                "model": {"primary": f"{PROVIDER_ID}/{MODEL_ID}"},
            }
        },
        "models": {
            "mode": "replace",
            "providers": {
                PROVIDER_ID: {
                    "baseUrl": model_base_url,
                    "api": "openai-completions",
                    "authHeader": False,
                    "agentRuntime": {"id": "openclaw"},
                    "models": [
                        {
                            "id": MODEL_ID,
                            "name": "KUMC OpenClaw E2E",
                            "reasoning": False,
                            "input": ["text"],
                            "cost": {
                                "input": 0,
                                "output": 0,
                                "cacheRead": 0,
                                "cacheWrite": 0,
                            },
                            "contextWindow": 131072,
                            "maxTokens": 4096,
                        }
                    ],
                }
            },
        },
        "plugins": {
            "enabled": True,
            "allow": ["kumc-rag"],
            "load": {
                "paths": [str(ROOT / "openclaw-plugins" / "kumc-rag")]
            },
            "entries": {"kumc-rag": {"enabled": True}},
        },
        "tools": {
            "profile": "minimal",
            "alsoAllow": [TOOL_NAME],
            "deny": [
                "session_status",
                "exec",
                "process",
                "read",
                "write",
                "edit",
                "apply_patch",
            ],
            "elevated": {"enabled": False},
        },
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    path.chmod(0o600)


class OpenClawWorkerEndToEndTests(unittest.TestCase):
    def test_native_plugin_calls_real_worker_once_without_leaking_capability(self) -> None:
        if not hasattr(socket, "AF_UNIX"):
            self.skipTest("Unix domain sockets are required")
        command = _openclaw_command()
        plugin_entry = ROOT / "openclaw-plugins" / "kumc-rag" / "dist" / "index.js"
        if not plugin_entry.is_file():
            self.skipTest("kumc-rag native plugin has not been built")

        fake_model = _FakeOpenAIModel()
        fake_model.start()
        self.addCleanup(fake_model.stop)

        chat = _BrokerChatUsecase()
        resolver = _SnapshotResolver()
        worker = OpenClawRagWorker(
            chat_usecase=chat,
            snapshot_resolver=resolver,
            invalidate_snapshot_cache=lambda: None,
            capability_ttl_seconds=30.0,
            request_timeout_seconds=15.0,
        )
        self.addCleanup(worker.stop)
        capability = worker.issue_capability(
            access_context=AccessContext(
                user_id="e2e-user",
                guild_id="e2e-guild",
                channel_id="e2e-channel",
                role_ids=("e2e-role",),
            ),
            question_author="e2e-author",
            history_scope="e2e-scope",
            force_fast_mode=True,
            cancel_token=None,
            prefetch_query=QUESTION,
        )

        with tempfile.TemporaryDirectory(prefix="kumc-openclaw-e2e-") as raw_tmp:
            temp_root = Path(raw_tmp)
            config_dir = temp_root / "config"
            workspace = temp_root / "workspace"
            state_dir = temp_root / "state"
            for directory in (config_dir, workspace, state_dir):
                directory.mkdir(mode=0o700)
            config_path = config_dir / "openclaw.json"
            _write_openclaw_config(
                config_path,
                workspace=workspace,
                model_base_url=fake_model.base_url,
            )

            secret_marker = "e2e-secret-that-must-not-leak"
            env = dict(os.environ)
            for key in (
                "OPENAI_API_KEY",
                "KUMC_OPENAI_API_KEY",
                "OPENAI_ACCESS_TOKEN",
            ):
                env.pop(key, None)
            env.update(
                {
                    "OPENCLAW_CONFIG_PATH": str(config_path),
                    "OPENCLAW_STATE_DIR": str(state_dir),
                    "OPENCLAW_WORKSPACE_DIR": str(workspace),
                    "KUMC_AGENT_PROJECT_ROOT": str(ROOT),
                    "KUMC_E2E_SECRET_MARKER": secret_marker,
                    "NO_PROXY": "127.0.0.1,localhost",
                    "no_proxy": "127.0.0.1,localhost",
                    **capability.as_env(),
                }
            )
            completed = subprocess.run(
                [
                    *command,
                    "agent",
                    "--local",
                    "--agent",
                    "main",
                    "--model",
                    f"{PROVIDER_ID}/{MODEL_ID}",
                    "--session-key",
                    "agent:main:kumc-openclaw-worker-e2e",
                    "--message",
                    QUESTION,
                    "--thinking",
                    "off",
                    "--timeout",
                    "30",
                    "--json",
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )

        output = f"{completed.stdout}\n{completed.stderr}"
        self.assertEqual(completed.returncode, 0, output)
        result = json.loads(completed.stdout)
        rendered_result = json.dumps(result, ensure_ascii=False)
        self.assertIn(BROKER_ANSWER, rendered_result)
        self.assertIn(SOURCE_URI, rendered_result)

        self.assertEqual(len(fake_model.requests), 2)
        first_request, second_request = fake_model.requests
        tool_names = [
            tool.get("function", {}).get("name")
            for tool in first_request.get("tools", [])
        ]
        self.assertEqual(tool_names, [TOOL_NAME])
        emitted_tool_calls = [
            tool_call
            for message in second_request.get("messages", [])
            if message.get("role") == "assistant"
            for tool_call in message.get("tool_calls", [])
        ]
        self.assertEqual(len(emitted_tool_calls), 1)
        self.assertEqual(
            emitted_tool_calls[0].get("function", {}).get("name"),
            TOOL_NAME,
        )
        self.assertEqual(
            json.loads(
                emitted_tool_calls[0].get("function", {}).get("arguments", "")
            ),
            {"mode": "original"},
        )
        self.assertEqual(
            sum(
                message.get("role") == "tool"
                for message in second_request.get("messages", [])
            ),
            1,
        )
        rendered_second_request = json.dumps(second_request, ensure_ascii=False)
        self.assertIn(BROKER_ANSWER, rendered_second_request)
        self.assertIn(SOURCE_URI, rendered_second_request)

        stats = worker.stats_snapshot()
        self.assertEqual(stats["capabilities_consumed_total"], 1)
        self.assertEqual(stats["executions_completed_total"], 1)
        self.assertEqual(len(chat.requests), 1)
        self.assertEqual(resolver.pinned_ids, ["openclaw-e2e-snapshot"])

        model_traffic = json.dumps(
            {"requests": fake_model.requests, "headers": fake_model.headers},
            ensure_ascii=False,
        )
        self.assertNotIn(capability.token, output)
        self.assertNotIn(capability.token, model_traffic)
        self.assertNotIn(str(capability.socket_path), output)
        self.assertNotIn(str(capability.socket_path), model_traffic)
        self.assertNotIn("e2e-user", model_traffic)
        self.assertNotIn(secret_marker, output)
        self.assertNotIn(secret_marker, model_traffic)
        for headers in fake_model.headers:
            self.assertNotIn("authorization", headers)


if __name__ == "__main__":
    unittest.main()
