from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class HeavyUsageDecision:
    allowed: bool
    used: int
    limit: int
    usage_date: str

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)


class HeavyUsageStorePort(Protocol):
    def consume(self, *, principal_id: str, daily_limit: int) -> HeavyUsageDecision:
        """Atomically consume one daily heavy-mode use when capacity remains."""


class HeavyUsageStoreError(RuntimeError):
    pass
