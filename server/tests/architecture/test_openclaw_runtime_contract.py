from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OPENCLAW_CONFIG = ROOT / "configs" / "openclaw" / "openclaw.json"
FIXTURES = ROOT / "tests" / "fixtures" / "openclaw"


def _contract_files(example: Path, deployment: Path):
    # Always validate the build/test fixture. A present but invalid deployment
    # must fail the same checks, including unreadable or broken symlink targets.
    yield example
    try:
        deployment.lstat()
    except FileNotFoundError:
        return
    yield deployment


def test_openclaw_runtime_is_local_plugin_only_and_broker_scoped() -> None:
    for path in _contract_files(FIXTURES / "openclaw.contract.json", OPENCLAW_CONFIG):
        _assert_runtime_policy(json.loads(path.read_text(encoding="utf-8")))


def _assert_runtime_policy(payload: dict) -> None:
    assert set(payload) == {"agents", "models", "plugins", "tools"}
    assert set(payload["agents"]) == {"defaults"}
    assert set(payload["agents"]["defaults"]) == {"workspace"}
    assert payload["models"]["providers"]["openai"]["agentRuntime"] == {
        "id": "openclaw"
    }
    assert set(payload["models"]) == {"providers"}
    assert set(payload["models"]["providers"]) == {"openai"}
    assert set(payload["models"]["providers"]["openai"]) == {"agentRuntime", "models"}
    assert payload["models"]["providers"]["openai"]["models"] == [{
        "id": "gpt-6.1-terra", "name": "GPT-6.1 Terra",
        "api": "openai-responses", "reasoning": True, "input": ["text"],
    }]
    assert payload["agents"]["defaults"]["workspace"] == (
        "${KUMC_AGENT_PROJECT_ROOT}/configs/openclaw"
    )
    plugins = payload["plugins"]
    assert set(plugins) == {"enabled", "allow", "entries", "load"}
    assert set(plugins["entries"]) == {"kumc-rag"}
    assert set(plugins["entries"]["kumc-rag"]) == {"enabled"}
    assert set(plugins["load"]) == {"paths"}
    assert plugins["enabled"] is True
    # The bundled OpenAI provider is allowlisted only as a provider plugin; it
    # registers no tools.  The sole non-bundled tool plugin is kumc-rag.
    assert plugins["allow"] == ["kumc-rag", "openai"]
    assert plugins["entries"]["kumc-rag"]["enabled"] is True
    assert plugins["load"]["paths"] == [
        "${KUMC_AGENT_PROJECT_ROOT}/openclaw-plugins/kumc-rag"
    ]

    tools = payload["tools"]
    assert set(tools) == {"profile", "elevated", "alsoAllow", "deny", "web"}
    assert tools["profile"] == "minimal"
    assert tools["elevated"] == {"enabled": False}
    assert "allow" not in tools
    assert tools["alsoAllow"] == ["kumc_rag_query", "web_search"]
    assert {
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
    }.issubset(set(tools["deny"]))
    assert "web_search" not in tools["deny"]
    assert tools["web"] == {
        "search": {
            "enabled": True,
            "maxResults": 5,
            "timeoutSeconds": 15,
            "cacheTtlMinutes": 15,
        },
        "fetch": {"enabled": False},
    }
    assert "channels" not in payload
    assert "cron" not in payload


def test_openclaw_deployment_is_pinned_and_does_not_mount_user_state() -> None:
    dockerfile = (ROOT / "docker" / "DockerFile").read_text(encoding="utf-8")
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")

    assert "node:24.15.0-bookworm-slim@sha256:" in dockerfile
    assert "ARG OPENCLAW_VERSION=2026.7.1-2" in dockerfile
    assert "openclaw@latest" not in dockerfile
    assert "npm --prefix /app/openclaw-plugins/kumc-rag ci --omit=dev" in dockerfile
    assert "node_modules/openclaw" in dockerfile
    assert "openclaw plugins inspect kumc-rag --runtime --json" in dockerfile
    assert "**/node_modules/" in dockerignore
    for path in _contract_files(FIXTURES / "compose.contract.yml", ROOT / "docker-compose.yml"):
        _assert_volume_policy(path.read_text(encoding="utf-8"))


def _assert_volume_policy(compose: str) -> None:
    assert ".openclaw:/root/.openclaw" not in compose
    assert "- /app/openclaw-plugins/kumc-rag\n" in compose
    assert "/app/openclaw-plugins/kumc-rag/node_modules" not in compose


def test_plugin_build_uses_locked_sources_and_temporary_policy() -> None:
    dockerfile = (ROOT / "docker" / "DockerFile").read_text(encoding="utf-8")
    builder, runtime = dockerfile.split("FROM python:", 1)
    assert "FROM node-runtime AS plugin-build" in builder
    assert builder.index("package-lock.json") < builder.index("npm ci --include=dev")
    assert builder.index("npm ci --include=dev") < builder.index("npm run build")
    assert "COPY --from=plugin-build /build/kumc-rag/dist/ /app/openclaw-plugins/kumc-rag/dist/" in runtime
    assert "npm --prefix /app/openclaw-plugins/kumc-rag ci --omit=dev" in runtime
    assert "COPY . " not in dockerfile
    assert "COPY configs" not in dockerfile
    assert "openclaw config validate" in runtime
    fixture = "tests/fixtures/openclaw/openclaw.contract.json"
    assert f"--mount=type=bind,source={fixture},target=/tmp/openclaw.contract.json,ro" in runtime
    assert "OPENCLAW_CONFIG_PATH=/tmp/openclaw.contract.json" in runtime
    rules = [line.strip() for line in (ROOT / ".dockerignore").read_text(
        encoding="utf-8"
    ).splitlines() if line.strip() and not line.startswith("#")]
    assert rules[0] == "**"
    assert "!assets/prompts/*.md" not in rules
    assert "!assets/prompts/circle_basic_info.md" not in rules
    for prompt in ("routing", "answer_rag", "answer_no_rag", "answer_refusal", "system_rules"):
        assert f"!assets/prompts/{prompt}.md" in rules
    assert f"!{fixture}" in rules
    assert {"configs/", "**/.env", "**/.env.*", "**/.secrets/", "**/.openclaw/"} <= set(rules)
