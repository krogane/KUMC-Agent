from __future__ import annotations

from functools import lru_cache
from kumc_agent.utils.operation_budget import current_budget
import logging
import re
from typing import Any
from collections.abc import Callable

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.domain.ports.llms import LLMPort, LLMTextDeltaCallback
from kumc_agent.utils.search_trace import trace_event, traced_operation
from kumc_agent.utils.evaluation_budget import (
    EvaluationHalted, current_evaluation_budget, text_token_ceiling,
)

logger = logging.getLogger(__name__)

_SUPPORTED_REASONING_EFFORTS = {"none", "low", "medium", "high", "xhigh", "max"}
_SCHEMA_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
ANSWER_JSON_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "sources": {
            "type": "array",
            "items": {"type": "string", "pattern": r"^[1-9][0-9]*(?:-[1-9][0-9]*)?$"},
        },
    },
    "required": ["answer", "sources"],
    "additionalProperties": False,
}


def normalize_reasoning_effort(value: str, *, default: str, model: str = "") -> str:
    normalized = str(value or "").strip().lower()
    if not normalized:
        normalized = default
    if normalized == "minimal":
        normalized = "low"
    if normalized not in _SUPPORTED_REASONING_EFFORTS:
        supported = ", ".join(sorted(_SUPPORTED_REASONING_EFFORTS))
        raise ValueError(
            f"Unsupported OpenAI reasoning effort: {value!r}. Use one of: {supported}."
        )
    model_id = str(model).strip().lower().split("/")[-1]
    if normalized == "none" and (
        model_id == "gpt-6.1-sol" or model_id.startswith("gpt-6.1-sol-")
    ):
        raise ValueError("GPT-6.1 Sol requires reasoning effort low or higher.")
    return normalized


@lru_cache(maxsize=4)
def _openai_client(api_key: str):
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - depends on runtime environment
        raise RuntimeError("openai package is required for OpenAI access.") from exc
    return OpenAI(api_key=api_key)


def _response_output_text(response: object) -> str:
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    text_parts: list[str] = []
    output = getattr(response, "output", None)
    if not isinstance(output, list):
        return ""
    for item in output:
        content = (
            item.get("content")
            if isinstance(item, dict)
            else getattr(item, "content", None)
        )
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict):
                text = part.get("text") or part.get("refusal")
            else:
                text = getattr(part, "text", None) or getattr(part, "refusal", None)
            if isinstance(text, str) and text.strip():
                text_parts.append(text.strip())
    return "\n".join(text_parts).strip()


def _response_field(value: object, name: str) -> object:
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def _check_response(response: object) -> None:
    usage = _response_field(response, "usage")
    if usage is not None:
        trace_event(
            "llm.usage", provider="openai",
            model=_response_field(response, "model"),
            input_tokens=_response_field(usage, "input_tokens"),
            output_tokens=_response_field(usage, "output_tokens"),
            reasoning_tokens=_response_field(
                _response_field(usage, "output_tokens_details"), "reasoning_tokens"
            ),
        )
        logger.info(
            "OpenAI usage: input_tokens=%s output_tokens=%s reasoning_tokens=%s",
            _response_field(usage, "input_tokens"),
            _response_field(usage, "output_tokens"),
            _response_field(
                _response_field(usage, "output_tokens_details"), "reasoning_tokens"
            ),
        )
    status = _response_field(response, "status")
    if status in {"incomplete", "failed"}:
        reason = _response_field(_response_field(response, "incomplete_details"), "reason")
        logger.warning("OpenAI response status=%s reason=%s", status, reason)
        raise RuntimeError(f"OpenAI response was {status}: {reason or 'unknown'}")


def _stream_output_text(
    stream: object,
    *,
    cancel_token: CancellationToken | None,
    text_delta_callback: LLMTextDeltaCallback | None = None,
    response_callback: Callable[[object], None] | None = None,
) -> str:
    text_parts: list[str] = []
    completed_response: object | None = None
    try:
        for event in stream:
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            event_type = (
                event.get("type")
                if isinstance(event, dict)
                else getattr(event, "type", None)
            )
            if event_type == "response.output_text.delta":
                delta = (
                    event.get("delta")
                    if isinstance(event, dict)
                    else getattr(event, "delta", None)
                )
                if isinstance(delta, str):
                    text_parts.append(delta)
                    if text_delta_callback is not None:
                        try:
                            text_delta_callback(delta)
                        except Exception:
                            logger.exception("Failed to report OpenAI text delta.")
            elif event_type in {
                "response.completed",
                "response.done",
                "response.incomplete",
                "response.failed",
            }:
                completed_response = (
                    event.get("response")
                    if isinstance(event, dict)
                    else getattr(event, "response", None)
                )
                if response_callback is not None:
                    response_callback(completed_response)
                _check_response(completed_response)
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                logger.debug("Failed to close cancelled OpenAI stream.", exc_info=True)
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    streamed_text = "".join(text_parts).strip()
    if streamed_text:
        return streamed_text
    return _response_output_text(completed_response) if completed_response is not None else ""


@traced_operation("llm.openai")
def generate_openai_response(
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_output_tokens: int,
    reasoning_effort: str,
    json_schema_name: str | None = None,
    json_schema: dict[str, object] | None = None,
    cancel_token: CancellationToken | None = None,
    text_delta_callback: LLMTextDeltaCallback | None = None,
) -> str:
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    normalized_api_key = str(api_key or "").strip()
    if not normalized_api_key:
        raise RuntimeError("KUMC_OPENAI_API_KEY is not set.")

    normalized_model = str(model or "").strip()
    if not normalized_model:
        raise RuntimeError("OpenAI model is not set.")

    request: dict[str, Any] = {
        "model": normalized_model,
        "input": str(user_prompt or ""),
        "max_output_tokens": max(1, int(max_output_tokens)),
        "reasoning": {
            "effort": normalize_reasoning_effort(
                reasoning_effort, default="low", model=normalized_model
            )
        },
        "store": False,
    }
    normalized_system_prompt = str(system_prompt or "").strip()
    if normalized_system_prompt:
        request["instructions"] = normalized_system_prompt

    if (json_schema_name is None) != (json_schema is None):
        raise ValueError("json_schema_name and json_schema must be provided together.")
    if json_schema_name is not None and json_schema is not None:
        normalized_schema_name = str(json_schema_name).strip()
        if not _SCHEMA_NAME_PATTERN.fullmatch(normalized_schema_name):
            raise ValueError(
                "OpenAI JSON schema name must contain only letters, numbers, '_' or '-'."
            )
        request["text"] = {
            "format": {
                "type": "json_schema",
                "name": normalized_schema_name,
                "schema": json_schema,
                "strict": True,
            }
        }

    client = _openai_client(normalized_api_key)
    budget = current_budget()
    if budget is not None:
        client = client.with_options(timeout=budget.remaining(), max_retries=0)
    spending = current_evaluation_budget()
    reservation = None
    if spending is not None:
        request["service_tier"] = "default"
        client = client.with_options(max_retries=0, timeout=budget.remaining() if budget else 120.0)
        reservation = spending.reserve("openai", normalized_model, text_token_ceiling(request),
                                       request["max_output_tokens"])

    def account(response: object) -> None:
        if reservation is not None:
            usage = _response_field(response, "usage")
            reservation.finish(_response_field(usage, "input_tokens"),
                               _response_field(usage, "output_tokens"))

    try:
        if cancel_token is None and text_delta_callback is None:
            response = client.responses.create(**request)
            account(response)
            _check_response(response)
            text = _response_output_text(response)
        else:
            stream = client.responses.create(**request, stream=True)
            text = _stream_output_text(
                stream, cancel_token=cancel_token,
                text_delta_callback=text_delta_callback, response_callback=account,
            )
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
        if not text:
            raise RuntimeError("OpenAI response did not contain text output.")
        if reservation is not None and not reservation.finished:
            reservation.finish()  # Missing terminal usage keeps the full charge.
    except Exception as exc:
        if reservation is not None:
            if (isinstance(exc, OperationCancelled) and not isinstance(exc, EvaluationHalted)
                    and cancel_token is not None and cancel_token.is_cancelled):
                # Rewritten RAG intentionally cancels its speculative predecessor.
                # Keep its full charge when terminal usage is unavailable, but do
                # not mistake this local cancellation for a provider failure.
                if not reservation.finished:
                    reservation.finish()
                raise
            reservation.fail(exc)
            raise EvaluationHalted(spending.summary()["stop_reason"]) from exc
        raise
    return text


class OpenAIResponsesLLM(LLMPort):
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        reasoning_effort: str = "low",
        json_schema_name: str | None = None,
        json_schema: dict[str, object] | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._reasoning_effort = normalize_reasoning_effort(
            reasoning_effort,
            default="low",
            model=model,
        )
        self._json_schema_name = json_schema_name
        self._json_schema = json_schema

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_output_tokens: int,
        cancel_token: CancellationToken | None = None,
        text_delta_callback: LLMTextDeltaCallback | None = None,
    ) -> str:
        del temperature  # OpenAI profiles use reasoning effort, not sampling controls.
        try:
            return generate_openai_response(
                api_key=self._api_key,
                model=self._model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_output_tokens=max_output_tokens,
                reasoning_effort=self._reasoning_effort,
                json_schema_name=self._json_schema_name,
                json_schema=self._json_schema,
                cancel_token=cancel_token,
                text_delta_callback=text_delta_callback,
            )
        except OperationCancelled:
            raise
        except Exception:  # pragma: no cover - network/model dependent
            logger.exception("OpenAI generation failed")
            return "OpenAIでの回答生成に失敗しました。"
