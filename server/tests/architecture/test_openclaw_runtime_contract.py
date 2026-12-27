from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OPENCLAW_CONFIG = ROOT / "configs" / "openclaw" / "openclaw.json"


def test_openclaw_runtime_is_local_plugin_only_and_broker_scoped() -> None:
    payload = json.loads(OPENCLAW_CONFIG.read_text(encoding="utf-8"))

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
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")

    assert "node:24.15.0-bookworm-slim@sha256:" in dockerfile
    assert "ARG OPENCLAW_VERSION=2026.7.1-2" in dockerfile
    assert "openclaw@latest" not in dockerfile
    assert "npm --prefix /app/openclaw-plugins/kumc-rag ci --omit=dev" in dockerfile
    assert "node_modules/openclaw" in dockerfile
    assert "openclaw plugins inspect kumc-rag --runtime --json" in dockerfile
    assert ".openclaw:/root/.openclaw" not in compose
    assert "- /app/openclaw-plugins/kumc-rag\n" in compose
    assert "/app/openclaw-plugins/kumc-rag/node_modules" not in compose
    assert "**/node_modules/" in dockerignore
