from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal


IndexProgressPhase = Literal[
    "preparing",
    "source_fetch",
    "initial_chunk",
    "summary_chunk",
    "embedding",
]


@dataclass(frozen=True)
class IndexProgress:
    phase: IndexProgressPhase
    item: str = ""
    current: int = 0
    total: int = 0


IndexProgressCallback = Callable[[IndexProgress], None]


def report_index_progress(
    callback: IndexProgressCallback | None,
    *,
    phase: IndexProgressPhase,
    item: str = "",
    current: int = 0,
    total: int = 0,
) -> None:
    if callback is None:
        return
    callback(
        IndexProgress(
            phase=phase,
            item=item,
            current=current,
            total=total,
        )
    )
