from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping

from kumc_agent.domain.cancellation import CancellationToken
from kumc_agent.infra.openclaw.access_proof import (
    ACCESS_CONTEXT_SIGNING_KEY_ENV,
    RAG_ACCESS_CONTEXT_ENV,
    RAG_ACCESS_CONTEXT_PROOF_ENV,
)
from kumc_agent.infra.openclaw.progress import (
    RAG_DIRECT_ANSWER_ENABLED_ENV,
    RAG_DIRECT_ANSWER_ENV,
    RAG_PROGRESS_DIRECTORY_PREFIX,
    RAG_PROGRESS_FILE_NAME,
    RAG_PROGRESS_PATH_ENV,
)
from kumc_agent.infra.openclaw.rag_worker_protocol import (
    RAG_USE_ORIGINAL_QUERY_ENV,
    RAG_WORKER_ENV_KEYS,
)
from kumc_agent.utils.memory_observability import (
    MemorySnapshot,
    MemoryTerminationCause,
    capture_memory_snapshot,
    classify_memory_termination,
    diff_memory_snapshots,
)

logger = logging.getLogger(__name__)

_TRACE_FILENAME = "openclaw_trace.jsonl"
_TRACE_PATH_ENV = "KUMC_OPENCLAW_TRACE_LOG_PATH"
_DEBUG_ENV = "DEBUG"
_OPENCLAW_CONFIG_PATH_ENV = "OPENCLAW_CONFIG_PATH"
_OPENCLAW_STATE_DIR_ENV = "OPENCLAW_STATE_DIR"
_OPENCLAW_WORKSPACE_DIR_ENV = "OPENCLAW_WORKSPACE_DIR"
_OPENCLAW_CONFIG_FILE_NAME = "openclaw.json"
_REQUIRED_OPENCLAW_VERSION = "2026.7.1-2"
_REQUIRED_NODE_VERSION = "24.15.0"
_RUNTIME_VERSION_PROBE_TIMEOUT_SECONDS = 10.0
_REDACTED = "***REDACTED***"
_MAX_STRING_LENGTH = 6000
_FAILURE_RESPONSE_STATUSES = frozenset(
    {
        "error",
        "failed",
        "tool_error",
        "timeout",
        "aborted",
        "cancelled",
        "canceled",
    }
)
_ABORTED_RESPONSE_STATUSES = frozenset(
    {"timeout", "aborted", "cancelled", "canceled"}
)
_SENSITIVE_KEY_TOKENS = (
    "token",
    "secret",
    "password",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "proof",
    "capability",
)
_STRING_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b[\w.\-]+@[\w.\-]+\.\w+\b"), "<redacted-email>"),
    (re.compile(r"sk-[A-Za-z0-9]{16,}"), "<redacted-openai-key>"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{16,}"), "<redacted-google-key>"),
    (
        re.compile(r"\b[\w-]{20,}\.[\w-]{6,}\.[\w-]{20,}\b"),
        "<redacted-discord-token>",
    ),
    (
        re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._\-~+/]+=*"),
        r"\1 <redacted-token>",
    ),
    (
        re.compile(
            r'(?i)"((?:access_)?token|api[_-]?key|secret|password|authorization|cookie|credential)"\s*:\s*"[^"]*"'
        ),
        r'"\1":"***REDACTED***"',
    ),
)


def _is_truthy(value: str | None) -> bool:
    token = str(value or "").strip().lower()
    return token in {"1", "true", "yes", "on"}


def _truncate(text: str, *, limit: int = _MAX_STRING_LENGTH) -> str:
    if len(text) <= limit:
        return text
    remaining = len(text) - limit
    return f"{text[:limit]}...(truncated {remaining} chars)"


def _mask_string(text: str) -> str:
    masked = text
    for pattern, replacement in _STRING_REDACTION_PATTERNS:
        masked = pattern.sub(replacement, masked)
    return _truncate(masked)


def _is_sensitive_key(key: str) -> bool:
    lowered = str(key or "").strip().lower()
    return any(token in lowered for token in _SENSITIVE_KEY_TOKENS)


def _sanitize_for_trace(value: Any, *, key_hint: str | None = None) -> Any:
    if key_hint and _is_sensitive_key(key_hint):
        return _REDACTED
    if isinstance(value, str):
        return _mask_string(value)
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    if isinstance(value, Mapping):
        return {
            str(key): _sanitize_for_trace(item, key_hint=str(key))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_trace(item) for item in value]
    return _truncate(repr(value))


def _command_for_trace(command: list[str]) -> list[str]:
    summarized = list(command)
    for index, argument in enumerate(summarized[:-1]):
        if argument not in {"--message", "-m"}:
            continue
        message = str(summarized[index + 1])
        summarized[index + 1] = f"<message:{len(message)} characters>"
    return summarized


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class _OpenClawTraceLogger:
    def __init__(self, *, enabled: bool, file_path: Path) -> None:
        self._enabled = bool(enabled)
        self._file_path = Path(file_path)
        self._lock = threading.Lock()
        self._warned = False

    @classmethod
    def from_env(cls) -> "_OpenClawTraceLogger":
        enabled = _is_truthy(os.getenv(_DEBUG_ENV))
        raw_path = str(os.getenv(_TRACE_PATH_ENV) or "").strip()
        if raw_path:
            file_path = Path(raw_path).expanduser()
        else:
            file_path = Path.cwd() / "logs" / _TRACE_FILENAME
        return cls(enabled=enabled, file_path=file_path)

    def write(self, event: str, **fields: Any) -> None:
        if not self._enabled:
            return
        record: dict[str, Any] = {"ts": _now_iso(), "event": str(event)}
        for key, value in fields.items():
            record[str(key)] = _sanitize_for_trace(value, key_hint=str(key))
        payload = json.dumps(record, ensure_ascii=False)
        try:
            with self._lock:
                self._file_path.parent.mkdir(parents=True, exist_ok=True)
                with self._file_path.open("a", encoding="utf-8") as fp:
                    fp.write(payload)
                    fp.write("\n")
        except OSError as exc:
            if self._warned:
                return
            self._warned = True
            logger.warning(
                "Failed to append OpenClaw trace log. path=%s error=%s",
                self._file_path,
                exc,
            )


@dataclass(frozen=True)
class OpenClawFailure:
    reason: str
    detail: str = ""
    return_code: int | None = None
    stdout: str = ""
    stderr: str = ""


@dataclass(frozen=True)
class OpenClawTurnResult:
    text: str
    payload: dict[str, object]


@dataclass(frozen=True)
class OpenClawResponse:
    ok: bool
    result: OpenClawTurnResult | None = None
    failure: OpenClawFailure | None = None


class _OpenClawRagProgressMonitor:
    _STAGES = {
        "rag_started": "rag",
    }

    def __init__(
        self,
        callback: Callable[[str], None] | None,
        *,
        answer_callback: Callable[[str], None] | None = None,
        direct_answer_enabled: bool = False,
    ) -> None:
        self._callback = callback
        self._answer_callback = answer_callback
        self._direct_answer_enabled = bool(direct_answer_enabled)
        self._direct_answer_payload: dict[str, object] | None = None
        self._streamed_answer = ""
        self._processed_line_count = 0
        self._temporary_directory: tempfile.TemporaryDirectory[str] | None = None
        self.path: Path | None = None
        if (
            callback is not None
            or answer_callback is not None
            or self._direct_answer_enabled
        ):
            self._temporary_directory = tempfile.TemporaryDirectory(
                prefix=RAG_PROGRESS_DIRECTORY_PREFIX,
            )
            self.path = Path(self._temporary_directory.name) / RAG_PROGRESS_FILE_NAME
            self.path.touch(mode=0o600)

    @property
    def enabled(self) -> bool:
        return self.path is not None

    @property
    def direct_answer_payload(self) -> dict[str, object] | None:
        if self._direct_answer_payload is None:
            return None
        return dict(self._direct_answer_payload)

    def poll(self) -> None:
        if not self.enabled or self.path is None:
            return
        try:
            content = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return
        lines = content.splitlines()
        if content and not content.endswith("\n"):
            lines = lines[:-1]
        pending = lines[self._processed_line_count :]
        self._processed_line_count = len(lines)
        for line in pending:
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Ignoring malformed OpenClaw RAG progress event.")
                continue
            if not isinstance(payload, dict):
                continue
            event = str(payload.get("event") or "")
            if event == "rag_answer_delta":
                if not self._direct_answer_enabled:
                    continue
                delta = payload.get("text")
                if isinstance(delta, str) and delta:
                    self._report_answer(self._streamed_answer + delta)
                continue
            if event == "rag_answer_snapshot":
                if not self._direct_answer_enabled:
                    continue
                answer = payload.get("text")
                if isinstance(answer, str) and answer:
                    self._report_answer(answer)
                continue
            if event == "rag_completed":
                direct_payload = self._extract_direct_answer_payload(payload)
                if direct_payload is not None:
                    self._direct_answer_payload = direct_payload
                    final_answer = str(direct_payload.get("answer") or "")
                    if final_answer and final_answer != self._streamed_answer:
                        self._report_answer(final_answer)
                    continue
                self._report_progress("rag_result_check")
                continue
            stage = self._STAGES.get(event)
            if stage is not None:
                self._report_progress(stage)

    def _extract_direct_answer_payload(
        self,
        event: Mapping[str, object],
    ) -> dict[str, object] | None:
        if not self._direct_answer_enabled or event.get("direct_answer") is not True:
            return None
        raw_payload = event.get("payload")
        if not isinstance(raw_payload, Mapping):
            logger.warning("Ignoring OpenClaw direct RAG event without a payload.")
            return None
        answer = raw_payload.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            logger.warning("Ignoring OpenClaw direct RAG event without answer text.")
            return None
        return {str(key): value for key, value in raw_payload.items()}

    def _report_progress(self, stage: str) -> None:
        if self._callback is None:
            return
        try:
            self._callback(stage)
        except Exception:
            logger.exception(
                "Failed to report OpenClaw RAG progress. stage=%s",
                stage,
            )

    def _report_answer(self, text: str) -> None:
        self._streamed_answer = str(text or "")
        if self._answer_callback is None or not self._streamed_answer:
            return
        try:
            self._answer_callback(self._streamed_answer)
        except Exception:
            logger.exception("Failed to report the streamed OpenClaw RAG answer.")

    def close(self) -> None:
        self.poll()
        if self._temporary_directory is not None:
            self._temporary_directory.cleanup()
            self._temporary_directory = None
            self.path = None


class OpenClawClient:
    def __init__(
        self,
        *,
        enabled: bool,
        agent: str,
        model: str = "",
        reasoning_effort: str = "low",
        openai_api_key: str = "",
        config_dir: Path | str | None = None,
        timeout_seconds: float = 120.0,
        command: str = "openclaw",
        rag_direct_answer_enabled: bool = False,
    ) -> None:
        self._enabled = bool(enabled)
        self._agent = str(agent or "").strip() or "main"
        self._model = self._normalize_model(model)
        self._reasoning_effort = reasoning_effort
        self._openai_api_key = str(openai_api_key or "").strip()
        self._project_root = Path(__file__).resolve().parents[4]
        self._project_src = self._project_root / "src"
        requested_config_dir = (
            config_dir
            if str(config_dir or "").strip()
            else self._project_root / "configs" / "openclaw"
        )
        self._config_dir = self._resolve_config_dir(requested_config_dir)
        self._runtime_config_path = (
            self._config_dir / _OPENCLAW_CONFIG_FILE_NAME
            if self._config_dir is not None
            else None
        )
        self._state_dir = self._project_root / "data" / "openclaw-state"
        requested_timeout_seconds = max(1.0, float(timeout_seconds))
        self._agent_timeout_seconds = max(1, int(requested_timeout_seconds))
        self._timeout_seconds = max(
            requested_timeout_seconds + 10.0,
            float(self._agent_timeout_seconds + 10),
        )
        self._command = self._resolve_command(command)
        self._rag_direct_answer_enabled = bool(rag_direct_answer_enabled)
        self._trace = _OpenClawTraceLogger.from_env()
        self._runtime_version_lock = threading.Lock()
        self._runtime_version_checked = False
        self._runtime_version_failure_cached: OpenClawFailure | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def agent(self) -> str:
        return self._agent

    @property
    def rag_direct_answer_enabled(self) -> bool:
        return self._rag_direct_answer_enabled

    @staticmethod
    def _normalize_model(model: str) -> str:
        raw = str(model or "").strip()
        lowered = raw.lower()
        if lowered.startswith("gemini/"):
            return f"google/{raw.split('/', 1)[1]}"
        if raw and "/" not in raw and lowered.startswith("gemini-"):
            return f"google/{raw}"
        if raw and "/" not in raw and lowered.startswith("gpt-"):
            return f"openai/{raw}"
        return raw

    @staticmethod
    def _resolve_config_dir(config_dir: Path | str | None) -> Path | None:
        raw = str(config_dir or "").strip()
        if not raw:
            return None
        resolved = Path(raw).expanduser()
        if not resolved.exists():
            logger.warning(
                "Configured OpenClaw config directory does not exist; OpenClaw will fail closed. path=%s",
                resolved,
            )
            return None
        if not resolved.is_dir():
            logger.warning(
                "Configured OpenClaw config path is not a directory; OpenClaw will fail closed. path=%s",
                resolved,
            )
            return None
        return resolved.resolve()

    def _runtime_config_failure(self) -> OpenClawFailure | None:
        if self._config_dir is None or self._runtime_config_path is None:
            return OpenClawFailure(
                reason="runtime_config_unavailable",
                detail="the dedicated OpenClaw config directory is unavailable",
            )
        try:
            payload = json.loads(self._runtime_config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            return OpenClawFailure(
                reason="runtime_config_unavailable",
                detail=(
                    f"unable to read {_OPENCLAW_CONFIG_FILE_NAME}: "
                    f"{type(exc).__name__}"
                ),
            )
        if not isinstance(payload, dict):
            return OpenClawFailure(
                reason="runtime_config_unavailable",
                detail=f"{_OPENCLAW_CONFIG_FILE_NAME} root must be an object",
            )
        if not self._has_required_runtime_policy(payload):
            return OpenClawFailure(
                reason="runtime_config_unsafe",
                detail=(
                    f"{_OPENCLAW_CONFIG_FILE_NAME} does not enforce the "
                    "local native-tool security boundary"
                ),
            )
        return None

    @staticmethod
    def _has_required_runtime_policy(payload: Mapping[str, object]) -> bool:
        try:
            if set(payload) != {"agents", "models", "plugins", "tools"}:
                return False
            agents = payload["agents"]
            models = payload["models"]
            plugins = payload["plugins"]
            tools = payload["tools"]
            if not all(
                isinstance(item, Mapping)
                for item in (agents, models, plugins, tools)
            ):
                return False
            assert isinstance(agents, Mapping)
            assert isinstance(models, Mapping)
            assert isinstance(plugins, Mapping)
            assert isinstance(tools, Mapping)
            if (
                set(agents) != {"defaults"}
                or set(models) != {"providers"}
                or set(plugins) != {"enabled", "allow", "load", "entries"}
                or set(tools)
                != {"profile", "elevated", "alsoAllow", "deny", "web"}
            ):
                return False
            defaults = agents["defaults"]
            providers = models["providers"]
            entries = plugins["entries"]
            load = plugins["load"]
            if not all(
                isinstance(item, Mapping)
                for item in (defaults, providers, entries, load)
            ):
                return False
            assert isinstance(defaults, Mapping)
            assert isinstance(providers, Mapping)
            assert isinstance(entries, Mapping)
            assert isinstance(load, Mapping)
            if (
                set(defaults) != {"workspace"}
                or set(providers) != {"openai"}
                or set(entries) != {"kumc-rag"}
                or set(load) != {"paths"}
            ):
                return False
            openai = providers["openai"]
            kumc_rag = entries["kumc-rag"]
            if not isinstance(openai, Mapping) or not isinstance(kumc_rag, Mapping):
                return False
            if set(openai) not in ({"agentRuntime"}, {"agentRuntime", "models"}) or set(kumc_rag) != {"enabled"}:
                return False
            # Explicit catalog rows let the pinned runtime use newer OpenAI
            # models. They must not change the endpoint, credentials, harness,
            # headers or tool policy inherited from the bundled provider.
            if "models" in openai:
                catalog = openai["models"]
                if not isinstance(catalog, list) or not catalog:
                    return False
                for model in catalog:
                    if not isinstance(model, Mapping) or set(model) != {
                        "id", "name", "api", "reasoning", "input"
                    }:
                        return False
                    if not (
                        isinstance(model["id"], str) and model["id"].strip()
                        and "/" not in model["id"]
                        and isinstance(model["name"], str) and model["name"].strip()
                        and model["api"] == "openai-responses"
                        and isinstance(model["reasoning"], bool)
                        and model["input"] == ["text"]
                    ):
                        return False
            runtime = openai["agentRuntime"]
            elevated = tools.get("elevated")
            web = tools.get("web")
            if not all(
                isinstance(item, Mapping) for item in (runtime, elevated, web)
            ):
                return False
            assert isinstance(runtime, Mapping)
            assert isinstance(elevated, Mapping)
            assert isinstance(web, Mapping)
            if set(runtime) != {"id"} or set(elevated) != {"enabled"}:
                return False
            if set(web) != {"search", "fetch"}:
                return False
            web_search = web.get("search")
            web_fetch = web.get("fetch")
            if not isinstance(web_search, Mapping) or not isinstance(
                web_fetch, Mapping
            ):
                return False
            if set(web_search) != {
                "enabled",
                "maxResults",
                "timeoutSeconds",
                "cacheTtlMinutes",
            } or set(web_fetch) != {"enabled"}:
                return False
            required_denials = {
                "session_status",
                "exec",
                "process",
                "code_execution",
                "read",
                "write",
                "edit",
                "apply_patch",
                "web_fetch",
                "x_search",
                "browser",
            }
            return bool(
                defaults.get("workspace")
                == "${KUMC_AGENT_PROJECT_ROOT}/configs/openclaw"
                and runtime.get("id") == "openclaw"
                and plugins.get("enabled") is True
                and plugins.get("allow") == ["kumc-rag", "openai"]
                and load.get("paths")
                == ["${KUMC_AGENT_PROJECT_ROOT}/openclaw-plugins/kumc-rag"]
                and kumc_rag.get("enabled") is True
                and tools.get("profile") == "minimal"
                and elevated.get("enabled") is False
                and "allow" not in tools
                and tools.get("alsoAllow")
                == ["kumc_rag_query", "web_search"]
                and isinstance(tools.get("deny"), list)
                and required_denials.issubset(set(tools["deny"]))
                and "web_search" not in tools["deny"]
                and web_search.get("enabled") is True
                and web_search.get("maxResults") == 5
                and web_search.get("timeoutSeconds") == 15
                and web_search.get("cacheTtlMinutes") == 15
                and web_fetch.get("enabled") is False
            )
        except (KeyError, TypeError, AssertionError):
            return False

    def _runtime_version_failure(self) -> OpenClawFailure | None:
        with self._runtime_version_lock:
            if not self._runtime_version_checked:
                self._runtime_version_failure_cached = (
                    self._probe_runtime_version_failure()
                )
                self._runtime_version_checked = True
            return self._runtime_version_failure_cached

    def _probe_runtime_version_failure(self) -> OpenClawFailure | None:
        node_command = shutil.which("node")
        if not node_command:
            return OpenClawFailure(
                reason="runtime_version_unavailable",
                detail=f"Node.js {_REQUIRED_NODE_VERSION} is required",
            )
        probe_env = dict(os.environ)
        for key in (
            *RAG_WORKER_ENV_KEYS,
            RAG_DIRECT_ANSWER_ENV,
            RAG_DIRECT_ANSWER_ENABLED_ENV,
            RAG_PROGRESS_PATH_ENV,
            RAG_USE_ORIGINAL_QUERY_ENV,
            ACCESS_CONTEXT_SIGNING_KEY_ENV,
            RAG_ACCESS_CONTEXT_ENV,
            RAG_ACCESS_CONTEXT_PROOF_ENV,
        ):
            probe_env.pop(key, None)
        try:
            node_probe = subprocess.run(
                [node_command, "--version"],
                check=False,
                capture_output=True,
                env=probe_env,
                text=True,
                timeout=_RUNTIME_VERSION_PROBE_TIMEOUT_SECONDS,
            )
            openclaw_probe = subprocess.run(
                [self._command, "--version"],
                check=False,
                capture_output=True,
                env=probe_env,
                text=True,
                timeout=_RUNTIME_VERSION_PROBE_TIMEOUT_SECONDS,
            )
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired) as exc:
            return OpenClawFailure(
                reason="runtime_version_unavailable",
                detail=f"unable to verify pinned OpenClaw runtime: {type(exc).__name__}",
            )
        node_version = (node_probe.stdout or node_probe.stderr or "").strip()
        openclaw_output = (
            openclaw_probe.stdout or openclaw_probe.stderr or ""
        ).strip()
        openclaw_match = re.search(
            r"\b(\d{4}\.\d+\.\d+(?:-\d+)?)\b",
            openclaw_output,
        )
        openclaw_version = openclaw_match.group(1) if openclaw_match else ""
        if (
            node_probe.returncode != 0
            or node_version.removeprefix("v") != _REQUIRED_NODE_VERSION
            or openclaw_probe.returncode != 0
            or openclaw_version != _REQUIRED_OPENCLAW_VERSION
        ):
            return OpenClawFailure(
                reason="runtime_version_incompatible",
                detail=(
                    f"required Node.js {_REQUIRED_NODE_VERSION} and OpenClaw "
                    f"{_REQUIRED_OPENCLAW_VERSION}"
                ),
            )
        return None

    def run_turn(
        self,
        *,
        query: str,
        session_id: str,
        user_context: dict[str, object] | None = None,
        rag_worker_env: Mapping[str, str] | None = None,
        model_override: str | None = None,
        reasoning_effort_override: str | None = None,
        cancel_token: CancellationToken | None = None,
        progress_callback: Callable[[str], None] | None = None,
        answer_stream_callback: Callable[[str], None] | None = None,
    ) -> OpenClawResponse:
        progress_monitor = _OpenClawRagProgressMonitor(
            progress_callback,
            answer_callback=(
                None if rag_worker_env else answer_stream_callback
            ),
            direct_answer_enabled=self._rag_direct_answer_enabled,
        )
        try:
            return self._run_turn_impl(
                query=query,
                session_id=session_id,
                user_context=user_context,
                rag_worker_env=rag_worker_env,
                model_override=model_override,
                reasoning_effort_override=reasoning_effort_override,
                cancel_token=cancel_token,
                progress_monitor=progress_monitor,
            )
        finally:
            progress_monitor.close()

    def _run_turn_impl(
        self,
        *,
        query: str,
        session_id: str,
        user_context: dict[str, object] | None,
        rag_worker_env: Mapping[str, str] | None,
        model_override: str | None,
        reasoning_effort_override: str | None,
        cancel_token: CancellationToken | None,
        progress_monitor: _OpenClawRagProgressMonitor,
    ) -> OpenClawResponse:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if not self._enabled:
            self._trace.write("run_turn_skipped", reason="disabled")
            return OpenClawResponse(ok=False, failure=OpenClawFailure(reason="disabled"))

        config_failure = self._runtime_config_failure()
        if config_failure is not None:
            self._trace.write(
                "run_turn_skipped",
                reason=config_failure.reason,
                detail=config_failure.detail,
            )
            return OpenClawResponse(ok=False, failure=config_failure)

        cleaned_query = str(query or "").strip()
        if not cleaned_query:
            self._trace.write("run_turn_skipped", reason="empty_query")
            return OpenClawResponse(
                ok=False,
                failure=OpenClawFailure(reason="empty_query"),
            )

        normalized_session = str(session_id or "").strip() or "default"
        sanitized_user_context = dict(user_context or {})
        sanitized_user_context["project_src"] = str(self._project_src)
        sanitized_user_context["rag_direct_answer_enabled"] = bool(
            self._rag_direct_answer_enabled and progress_monitor.path is not None
        )
        if progress_monitor.path is not None:
            sanitized_user_context["rag_progress_path"] = str(progress_monitor.path)
        normalized_rag_worker_env = {
            key: str((rag_worker_env or {}).get(key) or "").strip()
            for key in RAG_WORKER_ENV_KEYS
            if str((rag_worker_env or {}).get(key) or "").strip()
        }
        if normalized_rag_worker_env and (
            set(normalized_rag_worker_env) != set(RAG_WORKER_ENV_KEYS)
        ):
            return OpenClawResponse(
                ok=False,
                failure=OpenClawFailure(
                    reason="rag_worker_environment_invalid",
                    detail="RAG worker environment is incomplete",
                ),
            )
        active_model = (
            self._normalize_model(model_override)
            if str(model_override or "").strip()
            else self._model
        )
        active_reasoning_effort = reasoning_effort_override or self._reasoning_effort
        if normalized_rag_worker_env and not active_model.lower().startswith("openai/"):
            return OpenClawResponse(
                ok=False,
                failure=OpenClawFailure(
                    reason="unsafe_agent_runtime",
                    detail=(
                        "worker capabilities require an openai/* model whose "
                        "agentRuntime is pinned to openclaw"
                    ),
                ),
            )
        if normalized_rag_worker_env:
            version_failure = self._runtime_version_failure()
            if version_failure is not None:
                return OpenClawResponse(ok=False, failure=version_failure)
        # ACL and its proof belong to the in-process broker.  OpenClaw only
        # receives a one-shot opaque capability; the removed legacy cold path
        # must not be revived by caller-provided context fields.
        sanitized_user_context.pop("access_context", None)
        sanitized_user_context.pop("access_context_proof", None)
        access_context: dict[str, object] = {}
        fast_mode_requested = _is_truthy(
            str(sanitized_user_context.get("force_fast_mode", ""))
        )
        active_agent = self._agent

        trace_user_context = dict(sanitized_user_context)
        trace_user_context["access_context"] = {
            "present": bool(access_context),
        }
        for history_key in ("routing_history", "generation_history"):
            history = trace_user_context.get(history_key)
            if isinstance(history, (list, tuple)):
                trace_user_context[history_key] = {"entry_count": len(history)}
            elif history is not None:
                trace_user_context[history_key] = {"entry_count": 0}

        self._trace.write(
            "run_turn_start",
            session_id=normalized_session,
            session_key=normalized_session,
            configured_agent=self._agent,
            active_agent=active_agent,
            active_model=active_model,
            agent_timeout_seconds=self._agent_timeout_seconds,
            fast_mode_requested=fast_mode_requested,
            query=cleaned_query,
            user_context=trace_user_context,
            config_dir=str(self._config_dir) if self._config_dir is not None else "",
        )
        message = self._build_message(
            query=cleaned_query,
            session_id=normalized_session,
            user_context=sanitized_user_context,
        )
        self._trace.write("message_built", message_characters=len(message))

        # OpenClaw is an embedded runtime in this application.  Always select
        # it explicitly so a transient/local Gateway can never become an
        # implicit execution boundary for per-turn capabilities.
        local_mode = True
        cmd = self._build_command(
            session_key=normalized_session,
            message=message,
            agent=active_agent,
            model=active_model,
            reasoning_effort=active_reasoning_effort,
            local=local_mode,
        )
        self._trace.write(
            "command_prepared",
            command=_command_for_trace(cmd),
            local_mode=local_mode,
        )
        completed, failure = self._run_command(
            cmd,
            extra_env=normalized_rag_worker_env,
            cancel_token=cancel_token,
            progress_monitor=progress_monitor,
        )
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if failure is not None:
            self._trace.write(
                "command_failed",
                reason=failure.reason,
                detail=failure.detail,
                return_code=failure.return_code,
                stdout=failure.stdout,
                stderr=failure.stderr,
            )
            return OpenClawResponse(
                ok=False,
                failure=failure,
            )
        assert completed is not None

        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        self._trace.write(
            "command_completed",
            return_code=completed.returncode,
            stdout=stdout,
            stderr=stderr,
            local_mode=local_mode,
            active_agent=active_agent,
        )

        if (
            completed.returncode != 0
            and active_agent
            and self._is_unknown_agent_error(stdout=stdout, stderr=stderr)
        ):
            logger.warning(
                "Configured OpenClaw agent '%s' was not found. Retrying with OpenClaw default agent.",
                active_agent,
            )
            self._trace.write(
                "retry_unknown_agent",
                previous_agent=active_agent,
                return_code=completed.returncode,
                stderr=stderr,
            )
            active_agent = ""
            retry_cmd = self._build_command(
                session_key=normalized_session,
                message=message,
                agent=active_agent,
                model=active_model,
                reasoning_effort=active_reasoning_effort,
                local=local_mode,
            )
            self._trace.write(
                "command_prepared",
                command=_command_for_trace(retry_cmd),
                local_mode=local_mode,
            )
            retried, retry_failure = self._run_command(
                retry_cmd,
                extra_env=normalized_rag_worker_env,
                cancel_token=cancel_token,
                progress_monitor=progress_monitor,
            )
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            if retry_failure is not None:
                self._trace.write(
                    "command_failed",
                    reason=retry_failure.reason,
                    detail=retry_failure.detail,
                    return_code=retry_failure.return_code,
                    stdout=retry_failure.stdout,
                    stderr=retry_failure.stderr,
                )
                return OpenClawResponse(ok=False, failure=retry_failure)
            assert retried is not None
            completed = retried
            stdout = completed.stdout or ""
            stderr = completed.stderr or ""
            self._trace.write(
                "command_completed",
                return_code=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                local_mode=local_mode,
                active_agent=active_agent,
            )

        if completed.returncode != 0 and self._is_lock_error(stdout=stdout, stderr=stderr):
            logger.warning("OpenClaw session lock detected. Retrying once after short backoff.")
            self._trace.write(
                "retry_session_lock",
                return_code=completed.returncode,
                stderr=stderr,
            )
            if cancel_token is None:
                time.sleep(1.0)
            elif cancel_token.wait(1.0):
                cancel_token.raise_if_cancelled()
            retry_cmd = self._build_command(
                session_key=normalized_session,
                message=message,
                agent=active_agent,
                model=active_model,
                reasoning_effort=active_reasoning_effort,
                local=local_mode,
            )
            self._trace.write(
                "command_prepared",
                command=_command_for_trace(retry_cmd),
                local_mode=local_mode,
            )
            retried, retry_failure = self._run_command(
                retry_cmd,
                extra_env=normalized_rag_worker_env,
                cancel_token=cancel_token,
                progress_monitor=progress_monitor,
            )
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            if retry_failure is not None:
                self._trace.write(
                    "command_failed",
                    reason=retry_failure.reason,
                    detail=retry_failure.detail,
                    return_code=retry_failure.return_code,
                    stdout=retry_failure.stdout,
                    stderr=retry_failure.stderr,
                )
                return OpenClawResponse(ok=False, failure=retry_failure)
            assert retried is not None
            completed = retried
            stdout = completed.stdout or ""
            stderr = completed.stderr or ""
            self._trace.write(
                "command_completed",
                return_code=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                local_mode=local_mode,
                active_agent=active_agent,
            )

        if completed.returncode != 0:
            self._trace.write(
                "run_turn_failed",
                reason="non_zero_exit",
                return_code=completed.returncode,
                stdout=stdout,
                stderr=stderr,
            )
            return OpenClawResponse(
                ok=False,
                failure=OpenClawFailure(
                    reason="non_zero_exit",
                    detail=f"openclaw exited with code {completed.returncode}",
                    return_code=completed.returncode,
                    stdout=stdout,
                    stderr=stderr,
                ),
            )

        payload = self._extract_json(stdout)
        if payload is None:
            self._trace.write(
                "run_turn_failed",
                reason="invalid_json",
                stdout=stdout,
                stderr=stderr,
            )
            return OpenClawResponse(
                ok=False,
                failure=OpenClawFailure(
                    reason="invalid_json",
                    detail="unable to parse JSON response from openclaw",
                    return_code=completed.returncode,
                    stdout=stdout,
                    stderr=stderr,
                ),
            )

        payload = self._normalize_payload(payload)
        response_status = str(payload.get("status") or "").strip().lower()
        if self._payload_is_aborted(payload) or response_status in _ABORTED_RESPONSE_STATUSES:
            reason = "timeout" if response_status == "timeout" else "aborted"
            error_detail = self._extract_failure_detail(payload)
            if not error_detail:
                error_detail = "OpenClaw turn was aborted before completion"
            self._trace.write(
                "run_turn_failed",
                reason=reason,
                detail=error_detail,
                payload=payload,
                stderr=stderr,
            )
            return OpenClawResponse(
                ok=False,
                failure=OpenClawFailure(
                    reason=reason,
                    detail=error_detail,
                    return_code=completed.returncode,
                    stdout=stdout,
                    stderr=stderr,
                ),
            )
        if response_status in {"error", "failed", "tool_error"}:
            metadata = payload.get("metadata")
            error_detail = ""
            if isinstance(metadata, Mapping):
                error_detail = str(metadata.get("error") or "").strip()
            if not error_detail:
                error_detail = "OpenClaw could not complete the requested tool operation"
            self._trace.write(
                "run_turn_failed",
                reason="tool_error",
                detail=error_detail,
                payload=payload,
                stderr=stderr,
            )
            return OpenClawResponse(
                ok=False,
                failure=OpenClawFailure(
                    reason="tool_error",
                    detail=error_detail,
                    return_code=completed.returncode,
                    stdout=stdout,
                    stderr=stderr,
                ),
            )
        text = self._extract_text(payload)
        if not text and response_status == "refused":
            text = "この質問には回答できません。"
        if not text:
            self._trace.write(
                "run_turn_failed",
                reason="empty_response",
                payload=payload,
                stderr=stderr,
            )
            return OpenClawResponse(
                ok=False,
                failure=OpenClawFailure(
                    reason="empty_response",
                    detail="openclaw response did not contain answer text",
                    return_code=completed.returncode,
                    stdout=stdout,
                    stderr=stderr,
                ),
            )

        thought_trace = self._extract_thought_trace(payload)
        self._trace.write(
            "run_turn_success",
            route=payload.get("route"),
            response_text=text,
            thought_trace=thought_trace,
            payload=payload,
        )
        return OpenClawResponse(ok=True, result=OpenClawTurnResult(text=text, payload=payload))

    @staticmethod
    def _resolve_command(command: str) -> str:
        cleaned = str(command or "").strip() or "openclaw"
        explicit = Path(cleaned).expanduser()
        if explicit.exists():
            return str(explicit)
        if shutil.which(cleaned):
            return cleaned
        if cleaned == "openclaw":
            candidates = (
                Path(sys.executable).resolve().parent / "openclaw",
                Path.cwd() / "app" / ".venv" / "bin" / "openclaw",
            )
            for candidate in candidates:
                if candidate.exists():
                    return str(candidate)
        return cleaned

    def _build_command(
        self,
        *,
        session_key: str,
        message: str,
        agent: str,
        model: str,
        reasoning_effort: str = "low",
        local: bool = False,
    ) -> list[str]:
        cmd = [self._command, "agent"]
        if local:
            cmd.append("--local")
        if agent:
            cmd.extend(["--agent", agent])
        if model:
            cmd.extend(["--model", model])
        thinking = "off" if reasoning_effort == "none" else reasoning_effort
        cmd.extend(["--thinking", thinking])
        cmd.extend(
            [
                "--session-key",
                session_key,
                "--message",
                message,
                "--timeout",
                str(self._agent_timeout_seconds),
                "--json",
            ]
        )
        return cmd

    def _run_command(
        self,
        cmd: list[str],
        *,
        extra_env: Mapping[str, str] | None = None,
        cancel_token: CancellationToken | None = None,
        progress_monitor: _OpenClawRagProgressMonitor | None = None,
    ) -> tuple[subprocess.CompletedProcess[str] | None, OpenClawFailure | None]:
        env = dict(os.environ)
        assert self._runtime_config_path is not None
        assert self._config_dir is not None
        env[_OPENCLAW_CONFIG_PATH_ENV] = str(self._runtime_config_path)
        env[_OPENCLAW_STATE_DIR_ENV] = str(self._state_dir)
        env[_OPENCLAW_WORKSPACE_DIR_ENV] = str(self._config_dir)
        for key in RAG_WORKER_ENV_KEYS:
            env.pop(key, None)
        for key in (RAG_DIRECT_ANSWER_ENV, RAG_DIRECT_ANSWER_ENABLED_ENV):
            env.pop(key, None)
        env.pop(RAG_USE_ORIGINAL_QUERY_ENV, None)
        for key in (
            ACCESS_CONTEXT_SIGNING_KEY_ENV,
            RAG_ACCESS_CONTEXT_ENV,
            RAG_ACCESS_CONTEXT_PROOF_ENV,
        ):
            env.pop(key, None)
        for key, value in (extra_env or {}).items():
            if key in RAG_WORKER_ENV_KEYS and str(value or "").strip():
                env[key] = str(value)
        if progress_monitor is not None and progress_monitor.path is not None:
            env[RAG_PROGRESS_PATH_ENV] = str(progress_monitor.path)
        if self._rag_direct_answer_enabled:
            env[RAG_DIRECT_ANSWER_ENABLED_ENV] = "1"
        # OpenClaw's Ollama provider expects an API key placeholder even for local usage.
        env.setdefault("OLLAMA_API_KEY", "ollama-local")
        env["KUMC_AGENT_PROJECT_ROOT"] = str(self._project_root)
        env["KUMC_AGENT_PROJECT_SRC"] = str(self._project_src)
        existing_pythonpath = str(env.get("PYTHONPATH", "")).strip()
        if existing_pythonpath:
            pythonpath_entries = existing_pythonpath.split(os.pathsep)
            if str(self._project_src) not in pythonpath_entries:
                env["PYTHONPATH"] = os.pathsep.join(
                    [str(self._project_src), *pythonpath_entries]
                )
        else:
            env["PYTHONPATH"] = str(self._project_src)
        gemini_api_key = str(env.get("GEMINI_API_KEY", "")).strip()
        if not gemini_api_key:
            kumc_gemini_api_key = str(env.get("KUMC_GEMINI_API_KEY", "")).strip()
            if kumc_gemini_api_key:
                env["GEMINI_API_KEY"] = kumc_gemini_api_key
            else:
                google_api_key = str(env.get("GOOGLE_API_KEY", "")).strip()
                if google_api_key:
                    env["GEMINI_API_KEY"] = google_api_key
        openai_api_key = str(env.get("OPENAI_API_KEY", "")).strip()
        if not openai_api_key:
            if self._openai_api_key:
                env["OPENAI_API_KEY"] = self._openai_api_key
            else:
                kumc_openai_api_key = str(env.get("KUMC_OPENAI_API_KEY", "")).strip()
                if kumc_openai_api_key:
                    env["OPENAI_API_KEY"] = kumc_openai_api_key
        memory_before = capture_memory_snapshot()
        from kumc_agent.utils.evaluation_budget import current_evaluation_budget, EvaluationHalted
        evaluation = current_evaluation_budget()
        if evaluation is not None:
            evaluation.check()
            transport = getattr(evaluation, "native_transport", None)
            if transport is None:
                raise EvaluationHalted("Native evaluation transport is not budgeted")
            env = transport.environment(env)
        if cancel_token is not None or bool(
            progress_monitor is not None and progress_monitor.enabled
        ):
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            result = self._run_cancellable_command(
                cmd,
                env=env,
                cancel_token=cancel_token,
                progress_monitor=progress_monitor,
            )
            return self._observe_command_memory(result, before=memory_before)
        try:
            completed = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                env=env,
                text=True,
                timeout=self._timeout_seconds,
            )
            result = (completed, None)
        except FileNotFoundError:
            result = (
                None,
                OpenClawFailure(
                    reason="command_not_found",
                    detail=f"{self._command!r} was not found",
                ),
            )
        except subprocess.TimeoutExpired as exc:
            result = (
                None,
                OpenClawFailure(
                    reason="timeout",
                    detail=f"timeout after {self._timeout_seconds:.1f}s",
                    stdout=str(exc.stdout or ""),
                    stderr=str(exc.stderr or ""),
                ),
            )
        except Exception as exc:
            logger.exception("OpenClaw invocation crashed.")
            result = (
                None,
                OpenClawFailure(
                    reason="execution_error",
                    detail=f"{type(exc).__name__}: {exc}",
                ),
            )
        return self._observe_command_memory(result, before=memory_before)

    def _observe_command_memory(
        self,
        result: tuple[subprocess.CompletedProcess[str] | None, OpenClawFailure | None],
        *,
        before: MemorySnapshot,
    ) -> tuple[subprocess.CompletedProcess[str] | None, OpenClawFailure | None]:
        completed, failure = result
        after = capture_memory_snapshot()
        delta = diff_memory_snapshots(before, after)
        return_code = (
            completed.returncode
            if completed is not None
            else failure.return_code if failure is not None else None
        )
        cause = classify_memory_termination(return_code, delta)
        self._trace.write(
            "command_memory_observed",
            before=before.as_dict(),
            after=after.as_dict(),
            delta=delta.as_dict(),
            termination_cause=cause.value,
        )
        if completed is None or cause is MemoryTerminationCause.NOT_SIGKILL:
            return result
        reason_by_cause = {
            MemoryTerminationCause.CGROUP_OOM_KILL: "cgroup_oom_kill",
            MemoryTerminationCause.POSSIBLE_CGROUP_OOM: "possible_cgroup_oom",
            MemoryTerminationCause.SIGKILL_UNKNOWN: "process_sigkill",
        }
        reason = reason_by_cause[cause]
        return (
            None,
            OpenClawFailure(
                reason=reason,
                detail=f"OpenClaw terminated by SIGKILL ({cause.value})",
                return_code=completed.returncode,
                stdout=completed.stdout or "",
                stderr=completed.stderr or "",
            ),
        )

    def _run_cancellable_command(
        self,
        cmd: list[str],
        *,
        env: dict[str, str],
        cancel_token: CancellationToken | None,
        progress_monitor: _OpenClawRagProgressMonitor | None = None,
    ) -> tuple[subprocess.CompletedProcess[str] | None, OpenClawFailure | None]:
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True,
                start_new_session=True,
            )
        except FileNotFoundError:
            return (
                None,
                OpenClawFailure(
                    reason="command_not_found",
                    detail=f"{self._command!r} was not found",
                ),
            )
        except Exception as exc:
            logger.exception("OpenClaw invocation crashed.")
            return (
                None,
                OpenClawFailure(
                    reason="execution_error",
                    detail=f"{type(exc).__name__}: {exc}",
                ),
            )

        deadline = time.monotonic() + self._timeout_seconds
        while True:
            if progress_monitor is not None:
                progress_monitor.poll()
                direct_payload = progress_monitor.direct_answer_payload
                if direct_payload is not None:
                    _, stderr = self._terminate_process(process)
                    return (
                        self._direct_answer_completed_process(
                            cmd,
                            payload=direct_payload,
                            stderr=stderr,
                        ),
                        None,
                    )
            if cancel_token is not None and cancel_token.is_cancelled:
                stdout, stderr = self._terminate_process(process)
                return (
                    None,
                    OpenClawFailure(
                        reason="cancelled",
                        detail="OpenClaw turn was cancelled",
                        return_code=process.returncode,
                        stdout=stdout,
                        stderr=stderr,
                    ),
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stdout, stderr = self._terminate_process(process)
                return (
                    None,
                    OpenClawFailure(
                        reason="timeout",
                        detail=f"timeout after {self._timeout_seconds:.1f}s",
                        return_code=process.returncode,
                        stdout=stdout,
                        stderr=stderr,
                    ),
                )
            try:
                stdout, stderr = process.communicate(timeout=min(0.1, remaining))
            except subprocess.TimeoutExpired:
                continue
            if progress_monitor is not None:
                progress_monitor.poll()
                direct_payload = progress_monitor.direct_answer_payload
                if direct_payload is not None:
                    return (
                        self._direct_answer_completed_process(
                            cmd,
                            payload=direct_payload,
                            stderr=str(stderr or ""),
                        ),
                        None,
                    )
            return (
                subprocess.CompletedProcess(
                    args=cmd,
                    returncode=int(process.returncode or 0),
                    stdout=stdout,
                    stderr=stderr,
                ),
                None,
            )

    @staticmethod
    def _direct_answer_completed_process(
        cmd: list[str],
        *,
        payload: Mapping[str, object],
        stderr: str,
    ) -> subprocess.CompletedProcess[str]:
        direct_payload = {str(key): value for key, value in payload.items()}
        answer = str(direct_payload.get("answer") or "")
        direct_payload["status"] = "ok"
        direct_payload["text"] = answer
        direct_payload["route"] = str(direct_payload.get("route") or "rag")
        direct_payload["sources"] = (
            direct_payload.get("sources")
            if isinstance(direct_payload.get("sources"), list)
            else []
        )
        direct_payload["direct_rag_answer"] = True
        metadata = (
            dict(direct_payload.get("metadata"))
            if isinstance(direct_payload.get("metadata"), Mapping)
            else {}
        )
        metadata["openclaw_direct_rag_answer"] = True
        direct_payload["metadata"] = metadata
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=json.dumps(direct_payload, ensure_ascii=False) + "\n",
            stderr=str(stderr or ""),
        )

    @staticmethod
    def _terminate_process(process: subprocess.Popen[str]) -> tuple[str, str]:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (OSError, ProcessLookupError):
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
        try:
            stdout, stderr = process.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (OSError, ProcessLookupError):
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
            stdout, stderr = process.communicate()
        return str(stdout or ""), str(stderr or "")

    @staticmethod
    def _is_unknown_agent_error(*, stdout: str, stderr: str) -> bool:
        merged = f"{stdout}\n{stderr}".lower()
        return "unknown agent id" in merged

    @staticmethod
    def _is_lock_error(*, stdout: str, stderr: str) -> bool:
        merged = f"{stdout}\n{stderr}".lower()
        return (
            "session file locked" in merged
            or "sessions.json.lock" in merged
            or (".lock" in merged and "operation not permitted" in merged)
        )

    @staticmethod
    def _build_message(
        *,
        query: str,
        session_id: str,
        user_context: dict[str, object],
    ) -> str:
        payload = {
            "kind": "kumc_user_query",
            "query": query,
            "history_scope": session_id,
            "user_context": user_context,
        }
        return json.dumps(payload, ensure_ascii=False)

    @staticmethod
    def _extract_json(stdout: str) -> dict[str, object] | None:
        text = str(stdout or "").strip()
        if not text:
            return None

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return OpenClawClient._extract_json_object_from_text(text)
        if isinstance(parsed, dict):
            return parsed
        return None

    @staticmethod
    def _extract_json_object_from_text(text: str) -> dict[str, object] | None:
        # Prefer whole top-level objects. A pretty-printed source entry on its
        # own line is not the response envelope. Last top-level object wins
        # when the CLI emits diagnostic objects before the final response.
        for candidate in reversed(OpenClawClient._iter_json_object_candidates(text)):
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
        return None

    @staticmethod
    def _iter_json_object_candidates(text: str) -> list[str]:
        raw = str(text or "")
        out: list[str] = []
        cursor = 0
        length = len(raw)
        while cursor < length:
            start = raw.find("{", cursor)
            if start < 0:
                break
            depth = 0
            in_string = False
            escaped = False
            end = start
            while end < length:
                char = raw[end]
                if in_string:
                    if escaped:
                        escaped = False
                    elif char == "\\":
                        escaped = True
                    elif char == '"':
                        in_string = False
                    end += 1
                    continue
                if char == '"':
                    in_string = True
                elif char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        out.append(raw[start : end + 1].strip())
                        cursor = end + 1
                        break
                end += 1
            else:
                cursor = start + 1
        return out

    @staticmethod
    def _extract_text(payload: dict[str, object]) -> str:
        search_keys = (
            "answer",
            "text",
            "replyText",
            "reply",
            "reply_text",
            "finalText",
            "final",
            "final_text",
            "outputText",
            "output_text",
            "message",
            "response",
            "output",
            "content",
            "summary",
        )
        for key in search_keys:
            value = payload.get(key)
            text = OpenClawClient._extract_text_from_value(value)
            if text:
                return text
        payload_text = OpenClawClient._extract_text_from_payloads(payload.get("payloads"))
        if payload_text:
            return payload_text
        for container_key in (
            "result",
            "response",
            "data",
            "assistant",
            "message",
            "output",
            "meta",
            "delivery",
        ):
            nested = payload.get(container_key)
            text = OpenClawClient._extract_text_from_value(nested)
            if text:
                return text
        for list_key in ("payloads", "messages", "choices", "outputs", "items", "candidates", "parts"):
            value = payload.get(list_key)
            if list_key == "payloads":
                text = OpenClawClient._extract_text_from_payloads(value)
            else:
                text = OpenClawClient._extract_text_from_messages(value)
            if text:
                return text
        return ""

    @staticmethod
    def _normalize_payload(payload: dict[str, object]) -> dict[str, object]:
        embedded = OpenClawClient._extract_embedded_payload(payload)
        if embedded is None:
            merged = dict(payload)
        else:
            merged = dict(payload)
            for key in ("text", "answer", "route", "sources", "routing_decision", "fast_mode", "metadata"):
                value = embedded.get(key)
                if value is None:
                    continue
                if OpenClawClient._is_empty_payload_value(merged.get(key)):
                    merged[key] = value
            outer_status = str(payload.get("status") or "").strip().lower()
            outer_status_is_failure = outer_status in _FAILURE_RESPONSE_STATUSES
            embedded_status = embedded.get("status")
            if embedded_status is not None and not outer_status_is_failure:
                merged["status"] = embedded_status
            embedded_metadata = embedded.get("metadata")
            if isinstance(embedded_metadata, Mapping):
                outer_metadata = (
                    dict(payload.get("metadata"))
                    if isinstance(payload.get("metadata"), Mapping)
                    else {}
                )
                if outer_status_is_failure:
                    merged_metadata = dict(embedded_metadata)
                    merged_metadata.update(outer_metadata)
                else:
                    merged_metadata = outer_metadata
                    merged_metadata.update(embedded_metadata)
                merged["metadata"] = merged_metadata
            if OpenClawClient._is_empty_payload_value(merged.get("fast_mode")):
                embedded_fast_mode = embedded.get("fastmode")
                if embedded_fast_mode is not None:
                    merged["fast_mode"] = embedded_fast_mode
        if OpenClawClient._is_empty_payload_value(merged.get("fast_mode")):
            payload_fast_mode = merged.get("fastmode")
            if payload_fast_mode is not None:
                merged["fast_mode"] = payload_fast_mode
        return merged

    @staticmethod
    def _payload_is_aborted(payload: Mapping[str, object]) -> bool:
        containers: list[Mapping[str, object]] = [payload]
        for container in containers:
            for key in ("meta", "metadata", "result", "response", "data"):
                nested = container.get(key)
                if isinstance(nested, Mapping):
                    containers.append(nested)
        for container in containers:
            value = container.get("aborted")
            if value is True:
                return True
            if isinstance(value, str) and _is_truthy(value):
                return True
        return False

    @staticmethod
    def _extract_failure_detail(payload: Mapping[str, object]) -> str:
        containers: list[Mapping[str, object]] = [payload]
        for container in containers:
            for key in ("meta", "metadata", "result", "response", "data"):
                nested = container.get(key)
                if isinstance(nested, Mapping):
                    containers.append(nested)
        for container in containers:
            for key in ("error", "detail", "reason"):
                value = container.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        return ""

    @staticmethod
    def _extract_embedded_payload(payload: dict[str, object]) -> dict[str, object] | None:
        payloads = payload.get("payloads")
        if isinstance(payloads, list):
            for item in reversed(payloads):
                if not isinstance(item, dict):
                    continue
                parsed = OpenClawClient._parse_json_object_string(item.get("text"))
                if parsed is not None:
                    return parsed
        for key in ("text", "answer", "response", "output", "message", "content"):
            parsed = OpenClawClient._parse_json_object_string(payload.get(key))
            if parsed is not None:
                return parsed
        return None

    @staticmethod
    def _parse_json_object_string(value: object) -> dict[str, object] | None:
        if not isinstance(value, str):
            return None
        stripped = value.strip()
        if not stripped:
            return None
        parsed = OpenClawClient._extract_json(stripped)
        if parsed is None:
            return None
        return parsed

    @staticmethod
    def _is_empty_payload_value(value: object) -> bool:
        if value is None:
            return True
        if isinstance(value, str):
            return not value.strip()
        if isinstance(value, (list, dict)):
            return len(value) == 0
        return False

    @staticmethod
    def _extract_text_from_value(value: object) -> str:
        if isinstance(value, str):
            parsed = OpenClawClient._parse_json_object_string(value)
            if parsed is not None:
                text = OpenClawClient._extract_text_from_value(parsed)
                if text:
                    return text
            return value.strip()
        if isinstance(value, list):
            parts: list[str] = []
            for item in value:
                text = OpenClawClient._extract_text_from_value(item)
                if text:
                    parts.append(text)
            if parts:
                return "\n".join(parts).strip()
            return ""
        if not isinstance(value, dict):
            return ""

        preferred_keys = (
            "text",
            "answer",
            "replyText",
            "reply",
            "reply_text",
            "finalText",
            "final",
            "final_text",
            "outputText",
            "output_text",
            "content",
            "message",
            "response",
            "output",
            "result",
            "summary",
        )
        for key in preferred_keys:
            if key not in value:
                continue
            text = OpenClawClient._extract_text_from_value(value.get(key))
            if text:
                return text

        payload_text = OpenClawClient._extract_text_from_payloads(value.get("payloads"))
        if payload_text:
            return payload_text

        return OpenClawClient._extract_text_from_messages(value.get("messages"))

    @staticmethod
    def _extract_text_from_messages(value: object) -> str:
        if not isinstance(value, list):
            return ""
        assistant_first = []
        others = []
        for item in value:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").strip().lower()
            if role == "assistant":
                assistant_first.append(item)
            else:
                others.append(item)

        for item in list(reversed(assistant_first)) + list(reversed(others)):
            text = OpenClawClient._extract_text_from_value(item)
            if text:
                return text
        return ""

    @staticmethod
    def _extract_text_from_payloads(value: object) -> str:
        if not isinstance(value, list):
            return ""

        chunks: list[str] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            text = OpenClawClient._extract_text_from_value(item.get("text"))
            media_lines: list[str] = []

            media_url = item.get("mediaUrl")
            if isinstance(media_url, str) and media_url.strip():
                media_lines.append(f"MEDIA:{media_url.strip()}")

            media_urls = item.get("mediaUrls")
            if isinstance(media_urls, list):
                for url in media_urls:
                    if isinstance(url, str) and url.strip():
                        media_lines.append(f"MEDIA:{url.strip()}")

            if text:
                chunks.append(text)
            if media_lines:
                chunks.extend(media_lines)

        return "\n".join(chunks).strip()

    @staticmethod
    def _extract_thought_trace(payload: dict[str, object]) -> dict[str, object]:
        out: dict[str, object] = {}
        sources: list[tuple[str, Mapping[str, object]]] = [("payload", payload)]
        metadata = payload.get("metadata")
        if isinstance(metadata, Mapping):
            sources.append(("metadata", metadata))
        result = payload.get("result")
        if isinstance(result, Mapping):
            sources.append(("result", result))

        key_groups: tuple[tuple[str, tuple[str, ...]], ...] = (
            (
                "intent",
                (
                    "intent",
                    "intent_classification",
                    "intent_label",
                    "classified_intent",
                ),
            ),
            (
                "tool_selection",
                (
                    "tool",
                    "tools",
                    "selected_tool",
                    "selected_tools",
                    "tool_selection",
                    "tool_choice",
                    "tool_selection_reason",
                ),
            ),
            (
                "prompt",
                (
                    "prompt",
                    "prompt_text",
                    "system_prompt",
                    "user_prompt",
                    "messages",
                ),
            ),
            (
                "routing",
                (
                    "route",
                    "routing_decision",
                    "decision_reason",
                    "fast_mode",
                ),
            ),
        )

        for group_name, keys in key_groups:
            group_values: dict[str, object] = {}
            for source_name, source in sources:
                for key in keys:
                    if key in source:
                        group_values[f"{source_name}.{key}"] = source[key]
            if group_values:
                out[group_name] = group_values
        return out
