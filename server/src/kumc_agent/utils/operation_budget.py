"""Cooperative deadline shared by retry planning and retrieval HTTP calls."""
from contextlib import contextmanager
from contextvars import ContextVar
import time
import threading

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled


class BudgetExceeded(OperationCancelled):
    pass


class BudgetToken(CancellationToken):
    def __init__(self, *, seconds: float, parent: CancellationToken | None):
        super().__init__()
        self.deadline = time.monotonic() + max(0.0, seconds)
        self.parent = parent

    def remaining(self) -> float:
        self.raise_if_cancelled()
        return max(0.0, self.deadline - time.monotonic())

    def raise_if_cancelled(self) -> None:
        if self.parent is not None:
            self.parent.raise_if_cancelled()
        super().raise_if_cancelled()
        if time.monotonic() >= self.deadline:
            raise BudgetExceeded("Additional search time budget exhausted")

    def wait(self, timeout: float | None = None) -> bool:
        until = min(self.deadline, time.monotonic() + timeout) if timeout is not None else self.deadline
        while time.monotonic() < until:
            self.raise_if_cancelled()
            if self.event.wait(min(0.1, max(0.0, until-time.monotonic()))):
                return True
        self.raise_if_cancelled()
        return False


_CURRENT: ContextVar[BudgetToken | None] = ContextVar("operation_budget", default=None)


def current_budget() -> BudgetToken | None:
    return _CURRENT.get()


@contextmanager
def operation_budget(*, seconds: float, parent: CancellationToken | None = None):
    outer = current_budget()
    if outer is not None:
        seconds = min(seconds, outer.remaining())
    budget = BudgetToken(seconds=seconds, parent=parent or outer)
    token = _CURRENT.set(budget)
    try:
        yield budget
    finally:
        _CURRENT.reset(token)


class RetryAllowance:
    """One turn's retry count/deadline, shared by speculative and rewritten RAG."""
    def __init__(self):
        self._lock = threading.Lock()
        self._deadline: float | None = None
        self._limit = 0
        self._queries: set[str] = set()
        self._used = 0

    def begin(self, *, seconds: float, limit: int, initial_queries: set[str]) -> float:
        with self._lock:
            if self._deadline is None:
                self._deadline = time.monotonic() + seconds
                self._limit = limit
            self._queries.update(initial_queries)
            return max(0.0, self._deadline - time.monotonic())

    def reserve(self, query: str) -> str | None:
        with self._lock:
            if self._used >= self._limit:
                return "search_limit"
            if not query or query in self._queries:
                return "duplicate_or_empty_query"
            self._queries.add(query)
            self._used += 1
            return None

    @property
    def used(self) -> int:
        with self._lock:
            return self._used


_RETRY_ALLOWANCE: ContextVar[RetryAllowance | None] = ContextVar("retry_allowance", default=None)


def current_retry_allowance() -> RetryAllowance | None:
    return _RETRY_ALLOWANCE.get()


@contextmanager
def bind_retry_allowance(allowance: RetryAllowance | None):
    token = _RETRY_ALLOWANCE.set(allowance)
    try:
        yield
    finally:
        _RETRY_ALLOWANCE.reset(token)
