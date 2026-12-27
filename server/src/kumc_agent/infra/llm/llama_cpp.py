from __future__ import annotations

import logging

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.domain.ports.llms import LLMPort, LLMTextDeltaCallback

logger = logging.getLogger(__name__)


class LlamaCppLLM(LLMPort):
    def __init__(self, *, model_path: str) -> None:
        self._model_path = model_path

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
        if not self._model_path:
            return "llama.cppモデルが未設定のため、ローカルフォールバック回答です。"
        try:
            from llama_cpp import Llama

            llm = Llama(model_path=self._model_path)
            completion_kwargs: dict[str, object] = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": max_output_tokens,
                "temperature": temperature,
            }
            if cancel_token is not None:
                try:
                    from llama_cpp import StoppingCriteriaList
                except ImportError:
                    StoppingCriteriaList = None  # type: ignore[misc,assignment]
                if StoppingCriteriaList is not None:
                    completion_kwargs["stopping_criteria"] = StoppingCriteriaList(
                        [lambda _tokens, _scores: cancel_token.is_cancelled]
                    )
            result = llm.create_chat_completion(
                **completion_kwargs,
            )
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            text = (
                (result.get("choices", [{}])[0].get("message", {}) or {}).get("content")
                or ""
            ).strip()
            if text and text_delta_callback is not None:
                try:
                    text_delta_callback(text)
                except Exception:
                    logger.exception("Failed to report llama.cpp text output.")
            return text
        except OperationCancelled:
            raise
        except Exception:  # pragma: no cover - model/runtime dependent
            logger.exception("llama.cpp generation failed")
            return "llama.cppでの回答生成に失敗しました。"
