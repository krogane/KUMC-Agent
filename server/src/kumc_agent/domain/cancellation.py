from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import threading


class OperationCancelled(RuntimeError):
    """Raised when a cooperative operation cancellation is acknowledged."""


class CancellationToken:
    """Thread-safe cancellation signal shared across synchronous boundaries."""

    def __init__(self, event: threading.Event | None = None) -> None:
        self._event = event or threading.Event()
        self._state_lock = threading.Lock()

    @property
    def event(self) -> threading.Event:
        return self._event

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> None:
        with self._state_lock:
            self._event.set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled:
            raise OperationCancelled("Operation cancelled.")

    @contextmanager
    def commit_guard(self) -> Iterator[None]:
        """Serialize an irreversible commit with a cancellation request."""

        with self._state_lock:
            self.raise_if_cancelled()
            yield
