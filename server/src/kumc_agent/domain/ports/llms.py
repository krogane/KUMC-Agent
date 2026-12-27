from __future__ import annotations

from typing import Callable, Protocol

from kumc_agent.domain.cancellation import CancellationToken

LLMTextDeltaCallback = Callable[[str], None]


class LLMPort(Protocol):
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
        ...
