"""Channel-scoped bridge to a separate, budgeted search runtime.

Only the existing Discord frontend receives messages. The worker has no Discord
connection, and failures in the selected channel never fall back to old search.
This module also works with the pre-rollout ChatEntryRequest/Answer schema.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import time
from uuid import uuid4

import yaml

from kumc_agent.domain.cancellation import OperationCancelled
from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.source import Source


UNAVAILABLE = "検索改善の試験利用を一時停止しています。再開までしばらくお待ちください。"
MAX_RESPONSE_BYTES = 2_000_000


def load_settings(path: Path) -> dict:
    settings = yaml.safe_load(path.read_text())
    if not isinstance(settings, dict):
        raise ValueError("Invalid canary settings")
    for name in ("guild_id", "channel_id"):
        if not str(settings.get(name, "")).isdigit():
            raise ValueError("Canary requires exact Discord IDs")
    return settings


def matches_target(settings: dict, access) -> bool:
    return (
        str(access.guild_id) == str(settings["guild_id"])
        and str(access.channel_id) == str(settings["channel_id"])
        and not access.thread_id
        and bool(access.user_id)
    )


def active(settings: dict, base: Path) -> bool:
    if settings.get("enabled") is not True:
        return False
    expires = datetime.fromisoformat(str(settings["expires_at"]).replace("Z", "+00:00"))
    if expires.tzinfo is None:
        raise ValueError("Canary expiry requires a timezone")
    return datetime.now(timezone.utc) < expires and not (base / settings["stop_file"]).exists()


class CanaryChatEntry:
    def __init__(self, baseline, *, base_dir: Path):
        self.baseline = baseline
        self.base = base_dir
        self.path = base_dir / "configs/ops/search_canary.yaml"

    def execute(self, request) -> Answer:
        if not self.path.exists():
            return self.baseline.execute(request)
        try:
            settings = load_settings(self.path)
            if not matches_target(settings, request.access_context):
                return self.baseline.execute(request)
            if not active(settings, self.base):
                return self.unavailable("disabled_or_expired")
            return self._execute_remote(request, settings)
        except OperationCancelled:
            raise
        except Exception:
            # No private error text or candidate context is sent to baseline.
            return self.unavailable("worker_unavailable")

    @staticmethod
    def unavailable(reason: str) -> Answer:
        return Answer(text=UNAVAILABLE, route="canary_stopped", metadata={"canary_stop_reason": reason})

    def _execute_remote(self, request, settings: dict) -> Answer:
        token = request.cancel_token
        if token is not None:
            token.raise_if_cancelled()
        question_time = getattr(request, "question_time", None) or datetime.now(timezone.utc)
        access = request.access_context
        payload = {
            "request_id": uuid4().hex,
            "query": request.query,
            "access_context": access.as_dict(),
            "question_time": question_time.isoformat(),
            "question_author": request.question_author,
            "force_fast_mode": request.force_fast_mode,
            "force_heavy_mode": request.force_heavy_mode,
            "force_disable_additional_memory": request.force_disable_additional_memory,
            "append_sources_to_response": request.append_sources_to_response,
            "extra_mode_instruction": request.extra_mode_instruction,
        }
        # History overrides from the old runtime are deliberately not imported.
        encoded = json.dumps(payload, ensure_ascii=False).encode() + b"\n"
        if len(encoded) > int(settings["max_request_bytes"]):
            return self.unavailable("request_too_large")
        deadline = time.monotonic() + float(settings["timeout_seconds"])
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(1)
            connection.connect(str(self.base / settings["socket_path"]))
            connection.sendall(encoded)
            connection.settimeout(0.2)
            data = bytearray()
            while b"\n" not in data:
                if token is not None:
                    token.raise_if_cancelled()
                if time.monotonic() > deadline or not active(settings, self.base):
                    raise TimeoutError("Canary stopped or timed out")
                try:
                    chunk = connection.recv(65536)
                except socket.timeout:
                    continue
                if not chunk:
                    raise ConnectionError("Canary disconnected")
                data.extend(chunk)
                if len(data) > MAX_RESPONSE_BYTES:
                    raise ValueError("Canary response too large")
        result = json.loads(bytes(data).split(b"\n", 1)[0])
        if result.get("request_id") != payload["request_id"]:
            raise ValueError("Canary response identity mismatch")
        row = result["answer"]
        if token is not None:
            token.raise_if_cancelled()
        return Answer(text=str(row["text"]), route=str(row["route"]),
                      sources=[Source(**source) for source in row.get("sources", [])],
                      metadata=dict(row.get("metadata", {})))
