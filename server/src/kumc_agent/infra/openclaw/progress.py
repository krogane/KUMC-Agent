from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Literal, Mapping

logger = logging.getLogger(__name__)

RAG_PROGRESS_PATH_ENV = "KUMC_OPENCLAW_RAG_PROGRESS_PATH"
RAG_PROGRESS_FILE_NAME = "progress.jsonl"
RAG_PROGRESS_DIRECTORY_PREFIX = "kumc-openclaw-rag-progress-"
RAG_DIRECT_ANSWER_ENV = "KUMC_OPENCLAW_RAG_DIRECT_ANSWER"
RAG_DIRECT_ANSWER_ENABLED_ENV = "KUMC_OPENCLAW_RAG_DIRECT_ANSWER_ENABLED"
RagProgressEvent = Literal[
    "rag_started",
    "rag_answer_delta",
    "rag_answer_snapshot",
    "rag_completed",
]


def _is_truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def rag_direct_answer_requested(env: Mapping[str, str] | None = None) -> bool:
    values = env if env is not None else os.environ
    return bool(
        rag_direct_answer_enabled(values)
        and _is_truthy(values.get(RAG_DIRECT_ANSWER_ENV))
    )


def rag_direct_answer_enabled(env: Mapping[str, str] | None = None) -> bool:
    values = env if env is not None else os.environ
    return _is_truthy(values.get(RAG_DIRECT_ANSWER_ENABLED_ENV))


def emit_rag_progress(
    event: RagProgressEvent,
    *,
    text: str = "",
    direct_answer: bool = False,
    payload: Mapping[str, object] | None = None,
) -> None:
    raw_path = str(os.getenv(RAG_PROGRESS_PATH_ENV) or "").strip()
    if not raw_path:
        return
    try:
        path = Path(raw_path).resolve(strict=True)
        temp_root = Path(tempfile.gettempdir()).resolve(strict=True)
        if (
            path.name != RAG_PROGRESS_FILE_NAME
            or not path.parent.name.startswith(RAG_PROGRESS_DIRECTORY_PREFIX)
            or path.parent.parent != temp_root
            or not path.is_file()
        ):
            raise ValueError("RAG progress path is outside the managed directory")
        flags = os.O_WRONLY | os.O_APPEND
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
            record: dict[str, object] = {"event": event}
            if event in {"rag_answer_delta", "rag_answer_snapshot"}:
                record["text"] = str(text or "")
            if event == "rag_completed" and direct_answer:
                record["direct_answer"] = True
                if payload is not None:
                    record["payload"] = dict(payload)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
    except Exception:
        logger.exception("Failed to emit OpenClaw RAG progress. event=%s", event)
