"""Request-scoped reference time, independent of the machine's timezone."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from zoneinfo import ZoneInfo

JST = ZoneInfo("Asia/Tokyo")
_REFERENCE_TIME: ContextVar[datetime | None] = ContextVar("question_reference_time", default=None)


def reference_now() -> datetime:
    return _REFERENCE_TIME.get() or datetime.now(JST)


def parse_reference_time(value: str | datetime) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    if result.tzinfo is None:
        result = result.replace(tzinfo=JST)
    return result.astimezone(JST)


@contextmanager
def reference_time(value: datetime | None = None):
    token = _REFERENCE_TIME.set(parse_reference_time(value) if value is not None else reference_now())
    try:
        yield reference_now()
    finally:
        _REFERENCE_TIME.reset(token)
