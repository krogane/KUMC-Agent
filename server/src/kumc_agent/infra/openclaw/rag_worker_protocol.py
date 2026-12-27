from __future__ import annotations

import json
import math
import os
from pathlib import Path
import socket
import stat
import tempfile
from typing import Mapping

RAG_WORKER_SOCKET_ENV = "KUMC_OPENCLAW_RAG_WORKER_SOCKET"
RAG_WORKER_CAPABILITY_ENV = "KUMC_OPENCLAW_RAG_WORKER_CAPABILITY"
RAG_WORKER_TIMEOUT_ENV = "KUMC_OPENCLAW_RAG_WORKER_TIMEOUT_SECONDS"
RAG_USE_ORIGINAL_QUERY_ENV = "KUMC_OPENCLAW_RAG_USE_ORIGINAL_QUERY"
RAG_WORKER_ENV_KEYS = frozenset(
    {
        RAG_WORKER_SOCKET_ENV,
        RAG_WORKER_CAPABILITY_ENV,
        RAG_WORKER_TIMEOUT_ENV,
    }
)

PROTOCOL_VERSION = 1
SOCKET_DIRECTORY_PREFIX = "kumc-rag-worker-"
SOCKET_FILE_NAME = "worker.sock"
MAX_REQUEST_BYTES = 256 * 1024
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_QUERY_CHARACTERS = 64 * 1024


class RagWorkerClientError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = str(code or "execution_failed")


def rag_use_original_query_requested(
    env: Mapping[str, str] | None = None,
) -> bool:
    values = env if env is not None else os.environ
    return str(values.get(RAG_USE_ORIGINAL_QUERY_ENV) or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def request_rag_worker_from_env(
    query: str,
    *,
    env: Mapping[str, str] | None = None,
    direct_answer: bool = False,
    use_original_query: bool = False,
) -> dict[str, object]:
    values = env if env is not None else os.environ
    socket_value = str(values.get(RAG_WORKER_SOCKET_ENV) or "").strip()
    capability = str(values.get(RAG_WORKER_CAPABILITY_ENV) or "").strip()
    raw_timeout = str(values.get(RAG_WORKER_TIMEOUT_ENV) or "").strip()
    if not socket_value or not capability or not raw_timeout:
        raise RagWorkerClientError(
            "worker_environment_incomplete",
            "RAG worker socket, capability, and timeout must all be present",
        )
    try:
        timeout_seconds = float(raw_timeout)
        if not math.isfinite(timeout_seconds) or timeout_seconds < 1.0:
            raise ValueError("timeout must be finite and at least one second")
    except (TypeError, ValueError, OverflowError) as exc:
        raise RagWorkerClientError(
            "worker_environment_invalid",
            "RAG worker timeout is invalid",
        ) from exc
    socket_path = Path(socket_value)
    validate_worker_socket_path(socket_path)
    request = {
        "version": PROTOCOL_VERSION,
        "capability": capability,
        "query": str(query or ""),
    }
    if direct_answer:
        request["direct_answer"] = True
    if use_original_query:
        request["use_original_query"] = True
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout_seconds)
        try:
            client.connect(str(socket_path))
        except (socket.timeout, TimeoutError) as exc:
            raise RagWorkerClientError(
                "worker_connect_timeout",
                "Timed out while connecting to the RAG worker",
            ) from exc
        except OSError as exc:
            raise RagWorkerClientError(
                "worker_connect_failed",
                f"Unable to connect to the RAG worker: {type(exc).__name__}",
            ) from exc
        try:
            send_json_message(client, request)
            try:
                client.shutdown(socket.SHUT_WR)
            except OSError:
                # A fast fail-closed server can send and close its response
                # after the newline frame before this half-close reaches it.
                # Continue reading any buffered response instead of replacing
                # the server's stable error code with a transport race.
                pass
            response = receive_json_message(client, max_bytes=MAX_RESPONSE_BYTES)
        except (socket.timeout, TimeoutError) as exc:
            raise RagWorkerClientError(
                "worker_read_timeout",
                "Timed out while waiting for the RAG worker response",
            ) from exc
        except OSError as exc:
            raise RagWorkerClientError(
                "worker_connection_lost",
                f"RAG worker connection failed: {type(exc).__name__}",
            ) from exc
    if response.get("ok") is not True:
        error = response.get("error")
        if isinstance(error, Mapping):
            code = str(error.get("code") or "execution_failed")
            message = str(error.get("message") or "RAG worker request failed")
        else:
            code = "execution_failed"
            message = "RAG worker request failed"
        raise RagWorkerClientError(code, message)
    payload = response.get("payload")
    if not isinstance(payload, Mapping):
        raise RagWorkerClientError(
            "invalid_response",
            "RAG worker response does not contain a payload",
        )
    return {str(key): value for key, value in payload.items()}


def validate_worker_socket_path(socket_path: Path) -> None:
    if not socket_path.is_absolute():
        raise RagWorkerClientError(
            "invalid_socket_path",
            "RAG worker socket path must be absolute",
        )
    try:
        temp_root = Path(tempfile.gettempdir()).resolve(strict=True)
        parent = socket_path.parent.resolve(strict=True)
        parent_stat = parent.stat()
        socket_stat = socket_path.lstat()
    except OSError as exc:
        raise RagWorkerClientError(
            "invalid_socket_path",
            "RAG worker socket path does not exist",
        ) from exc
    if (
        parent.parent != temp_root
        or not parent.name.startswith(SOCKET_DIRECTORY_PREFIX)
        or socket_path.name != SOCKET_FILE_NAME
    ):
        raise RagWorkerClientError(
            "invalid_socket_path",
            "RAG worker socket path is outside the managed directory",
        )
    if not stat.S_ISSOCK(socket_stat.st_mode):
        raise RagWorkerClientError(
            "invalid_socket_path",
            "RAG worker endpoint is not a Unix socket",
        )
    if stat.S_IMODE(parent_stat.st_mode) & 0o077:
        raise RagWorkerClientError(
            "insecure_socket_path",
            "RAG worker socket directory permissions are too broad",
        )
    if stat.S_IMODE(socket_stat.st_mode) & 0o177:
        raise RagWorkerClientError(
            "insecure_socket_path",
            "RAG worker socket permissions are too broad",
        )
    if hasattr(os, "getuid"):
        uid = os.getuid()
        if parent_stat.st_uid != uid or socket_stat.st_uid != uid:
            raise RagWorkerClientError(
                "insecure_socket_path",
                "RAG worker socket is owned by another user",
            )


def send_json_message(
    connection: socket.socket,
    payload: Mapping[str, object],
) -> None:
    encoded = (
        json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    connection.sendall(encoded)


def receive_json_message(
    connection: socket.socket,
    *,
    max_bytes: int,
) -> dict[str, object]:
    buffer = bytearray()
    while True:
        chunk = connection.recv(min(64 * 1024, max_bytes + 1 - len(buffer)))
        if not chunk:
            break
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise RagWorkerClientError(
                "message_too_large",
                "RAG worker message is too large",
            )
        if b"\n" in chunk:
            break
    if b"\n" not in buffer:
        raise RagWorkerClientError("invalid_message", "RAG worker message is incomplete")
    line, remainder = bytes(buffer).split(b"\n", 1)
    if remainder.strip():
        raise RagWorkerClientError(
            "invalid_message",
            "RAG worker accepts one request per connection",
        )
    try:
        decoded = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RagWorkerClientError(
            "invalid_message",
            "RAG worker message is not valid JSON",
        ) from exc
    if not isinstance(decoded, dict):
        raise RagWorkerClientError(
            "invalid_message",
            "RAG worker message must be a JSON object",
        )
    return {str(key): value for key, value in decoded.items()}


def error_response(code: str, message: str) -> dict[str, object]:
    return {
        "ok": False,
        "error": {
            "code": str(code or "execution_failed"),
            "message": str(message or "RAG worker request failed"),
        },
    }
