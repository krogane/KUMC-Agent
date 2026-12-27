from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.domain.ports.llms import LLMPort, LLMTextDeltaCallback
from kumc_agent.infra.llm.gemini_rate_limit import wait_for_gemini_rate_limit

logger = logging.getLogger(__name__)


def _merge_system_prompt_into_user_prompt(*, system_prompt: str, user_prompt: str) -> str:
    normalized_system_prompt = (system_prompt or "").strip()
    normalized_user_prompt = (user_prompt or "").strip()
    if not normalized_system_prompt:
        return normalized_user_prompt
    if not normalized_user_prompt:
        return normalized_system_prompt
    return (
        "[System Instructions]\n"
        f"{normalized_system_prompt}\n\n"
        "[User Prompt]\n"
        f"{normalized_user_prompt}"
    )


def _is_developer_instruction_disabled_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "developer instruction is not enabled" in message


class GeminiLLM(LLMPort):
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        requests_per_minute: int = 60,
        limiter_name: str | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._requests_per_minute = max(0, int(requests_per_minute))
        self._limiter_name = (limiter_name or "").strip()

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
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if not self._api_key:
            return "Gemini APIキーが未設定のため、ローカルフォールバック回答です。"
        try:
            from google import genai

            client = genai.Client(api_key=self._api_key)
            contents = [{"role": "user", "parts": [{"text": user_prompt}]}]
            config_kwargs: dict[str, Any] = {
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
            if system_prompt:
                config_kwargs["system_instruction"] = system_prompt
            try:
                response = self._generate_content(
                    client=client,
                    genai=genai,
                    contents=contents,
                    config_kwargs=config_kwargs,
                    cancel_token=cancel_token,
                    text_delta_callback=text_delta_callback,
                )
            except Exception as exc:
                if not system_prompt or not _is_developer_instruction_disabled_error(exc):
                    raise
                logger.warning(
                    "Gemini model does not support system instruction. "
                    "Retrying with merged prompt."
                )
                fallback_contents = [
                    {
                        "role": "user",
                        "parts": [
                            {
                                "text": _merge_system_prompt_into_user_prompt(
                                    system_prompt=system_prompt,
                                    user_prompt=user_prompt,
                                )
                            }
                        ],
                    }
                ]
                fallback_config_kwargs: dict[str, Any] = {
                    "temperature": temperature,
                    "max_output_tokens": max_output_tokens,
                }
                response = self._generate_content(
                    client=client,
                    genai=genai,
                    contents=fallback_contents,
                    config_kwargs=fallback_config_kwargs,
                    cancel_token=cancel_token,
                    text_delta_callback=text_delta_callback,
                )
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            return (response.text or "").strip()
        except OperationCancelled:
            raise
        except Exception:  # pragma: no cover - network/model dependent
            logger.exception("Gemini generation failed")
            return "Geminiでの回答生成に失敗しました。"

    def _generate_content(
        self,
        *,
        client,
        genai,
        contents: list[dict[str, Any]],
        config_kwargs: dict[str, Any],
        cancel_token: CancellationToken | None,
        text_delta_callback: LLMTextDeltaCallback | None,
    ):
        limiter_kwargs: dict[str, object] = {
            "max_requests_per_minute": self._requests_per_minute,
            "limiter_name": self._limiter_name,
        }
        if cancel_token is not None:
            limiter_kwargs["cancel_token"] = cancel_token
        wait_for_gemini_rate_limit(**limiter_kwargs)
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if cancel_token is not None or text_delta_callback is not None:
            chunks = client.models.generate_content_stream(
                model=self._model,
                contents=contents,
                config=genai.types.GenerateContentConfig(**config_kwargs),
            )
            text_parts: list[str] = []
            try:
                for chunk in chunks:
                    if cancel_token is not None:
                        cancel_token.raise_if_cancelled()
                    text = getattr(chunk, "text", None)
                    if isinstance(text, str):
                        text_parts.append(text)
                        if text_delta_callback is not None:
                            try:
                                text_delta_callback(text)
                            except Exception:
                                logger.exception("Failed to report Gemini text delta.")
            finally:
                close = getattr(chunks, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        logger.debug(
                            "Failed to close cancelled Gemini stream.",
                            exc_info=True,
                        )
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            return SimpleNamespace(text="".join(text_parts))
        return client.models.generate_content(
            model=self._model,
            contents=contents,
            config=genai.types.GenerateContentConfig(**config_kwargs),
        )
