"""Single-event-loop admission and drain. No transport or deployment side effects."""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from functools import partial, wraps


class MaintenanceGate:
    def __init__(self) -> None:
        self.state = "standby"
        self._activation = asyncio.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        self._leases: set[object] = set()
        self._lease = ContextVar("maintenance_lease", default=None)
        self._children: set[asyncio.Task] = set()
        self.failed = False
        self.ready = False

    @property
    def accepting(self) -> bool:
        return self.state == "active" and not self.failed

    @property
    def pending(self) -> int:
        return len(self._leases)

    def activate(self) -> None:
        if self.state != "standby" or self.failed:
            raise RuntimeError("activation refused")
        self.state = "active"
        self._activation.set()

    def mark_ready(self):
        if self.accepting:
            self.ready = True

    def fail(self):
        self.failed = True
        self.close()

    def close(self) -> None:
        self.ready = False
        self.state = "draining"
        self._activation.set()

    async def wait_for_activation(self) -> bool:
        await self._activation.wait()
        return self.accepting

    def _begin(self):
        lease = object()
        self._leases.add(lease)
        self._idle.clear()
        return lease

    def _finish(self, lease) -> None:
        self._leases.remove(lease)
        if not self._leases:
            self._idle.set()

    def ingress(self, fn):
        handler = self.admit(fn)

        @wraps(fn)
        async def receive(*args, **kwargs):
            if self.ready:
                return await handler(*args, **kwargs)

        return receive

    def admit(self, fn):
        @wraps(fn)
        async def guarded(*args, **kwargs):
            if not self.accepting:
                return None
            lease = self._begin()
            token = self._lease.set(lease)
            try:
                return await fn(*args, **kwargs)
            finally:
                self._lease.reset(token)
                self._finish(lease)

        return guarded

    def spawn(self, coro, *, detached=True):
        # Reserve before create_task. Already admitted operations may finish
        # after close, but must never become invisible to drain.
        if not self.accepting and self._lease.get() not in self._leases:
            coro.close()
            raise RuntimeError("admission closed")
        lease = self._begin()
        token = self._lease.set(lease)
        try:
            child = asyncio.create_task(coro)
        except BaseException:
            coro.close()
            self._finish(lease)
            raise
        finally:
            self._lease.reset(token)
        self._children.add(child)
        child.add_done_callback(partial(self._done, lease, detached))
        return child

    def _done(self, lease, detached, task):
        self._children.discard(task)
        if task.cancelled() or (task.exception() is not None and detached):
            self.failed = True
            self.close()
        self._finish(lease)

    def supervise(self, coro, *, enabled):
        # Sleeping loops do not block drain. Their individual ticks do.
        # A disabled loop may finish normally without failing readiness.
        task = asyncio.create_task(coro)

        def completed(job):
            error = not job.cancelled() and job.exception() is not None
            if error or (enabled and self.accepting):
                self.fail()

        task.add_done_callback(completed)
        return task

    async def offload(self, fn, *args, **kwargs):
        # Cancelling the waiter does not stop Python's executor thread.
        job = self.spawn(asyncio.to_thread(fn, *args, **kwargs), detached=False)
        return await asyncio.shield(job)

    async def drain(self, seconds: float) -> bool:
        self.close()
        try:
            await asyncio.wait_for(self._idle.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            return False
        return self.pending == 0 and not self.failed
